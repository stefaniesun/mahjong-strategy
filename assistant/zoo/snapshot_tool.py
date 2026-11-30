"""一键冻结当前工作区(或指定历史 git commit)的辅助器策略到 assistant/zoo/<version>/。

示例:
    # 1) 归档当前最新策略为 v4_xxx
    python -m assistant.zoo.snapshot_tool --name v4_my_upgrade --note "升级说明"

    # 2) 从历史 git commit 补档归档 (例如把旧版 8cb0cfc 存为 v2_ev_base)
    python -m assistant.zoo.snapshot_tool --name v2_ev_base --git-ref 8cb0cfc --note "初代完整 AssistantPolicy"
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ZOO_DIR = Path(__file__).resolve().parent

# AssistantPolicy 运行时所需的全部 assistant/ 内部模块(完全自包含)
RUNTIME_FILES = (
    "alerts.py",
    "bot.py",
    "counting.py",
    "danger.py",
    "discard_v2.py",
    "flush_odds.py",
    "known_holdings.py",
    "opponent_read.py",
    "own_hand.py",
    "report.py",
    "state.py",
    "swap_v1.py",
    "swap_v2.py",
    "tactics.py",
    "tiles.py",
    "void_v3.py",
    "winner_inference.py",
    "adapters/from_engine.py",
)

# 保持指向共享的 PublicRecorder, 使不同版本快照能接入同一套对局记录器
KEEP_SHARED = {"recorder"}


def _git_output(args: list[str]) -> str:
    res = subprocess.run(
        ["git", *args],
        cwd=str(ROOT),
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    return res.stdout


def _read_source(rel_path: str, git_ref: str | None, src_dir: Path | None = None) -> str:
    if src_dir is not None:
        return (src_dir / rel_path).read_text(encoding="utf-8")
    if git_ref is None:
        return (ROOT / "assistant" / rel_path).read_text(encoding="utf-8")
    return _git_output(["show", f"{git_ref}:assistant/{rel_path}"])


_LOCAL_IMPORT_RE = re.compile(r"^\s*from assistant\.([a-zA-Z0-9_.]+) import", re.MULTILINE)


def _resolve_runtime_files(src_dir: Path | None, git_ref: str | None) -> list[str]:
    """以 RUNTIME_FILES 为种子, 沿 `from assistant.X import` 求依赖闭包。

    目的: 参选者若新增了辅助模块(如 `assistant/my_helper.py`)并被运行时模块引用,
    冻结时必须自动收录, 否则快照加载即 ModuleNotFoundError。
    历史教训: v8/v9 因手工 cp 漏了 flush_odds.py, 直到加载时才炸。
    """
    seen: dict[str, str] = {}
    queue = list(RUNTIME_FILES)

    def _exists(rel: str) -> bool:
        if src_dir is not None:
            return (src_dir / rel).exists()
        if git_ref is not None:
            try:
                _git_output(["cat-file", "-e", f"{git_ref}:assistant/{rel}"])
                return True
            except subprocess.CalledProcessError:
                return False
        return (ROOT / "assistant" / rel).exists()

    while queue:
        rel = queue.pop()
        if rel in seen:
            continue
        try:
            src = _read_source(rel, git_ref, src_dir)
        except (FileNotFoundError, subprocess.CalledProcessError):
            raise FileNotFoundError(f"运行时依赖缺失: {rel}") from None
        seen[rel] = src
        for mod in _LOCAL_IMPORT_RE.findall(src):
            top = mod.split(".", 1)[0]
            if top in KEEP_SHARED:
                continue
            for cand in (mod.replace(".", "/") + ".py",
                         mod.replace(".", "/") + "/__init__.py"):
                if cand in seen or cand in queue:
                    break
                if _exists(cand):
                    queue.append(cand)
                    break
            else:
                raise FileNotFoundError(
                    f"{rel} 引用了 assistant.{mod}, 但 assistant/{mod.replace('.', '/')}.py 不存在"
                )
    return sorted(seen)


def _rewrite_imports(src: str, is_adapter: bool) -> str:
    """将 `from assistant.xxx import ...` / `import assistant.xxx` 重写为包内相对导入,
    实现 100% 版本隔离。漏改任何一种写法, 快照就会在运行时悄悄用主线代码。
    """
    prefix = ".." if is_adapter else "."

    def _repl(match: re.Match[str]) -> str:
        indent = match.group(1)
        mod = match.group(2)
        top = mod.split(".", 1)[0]
        if top in KEEP_SHARED:
            return match.group(0)
        return f"{indent}from {prefix}{mod} import"

    src = re.sub(
        r"^(\s*)from assistant\.([a-zA-Z0-9_.]+) import", _repl, src, flags=re.MULTILINE
    )

    def _repl_bare(match: re.Match[str]) -> str:
        indent, mod, alias = match.group(1), match.group(2), match.group(3) or ""
        top = mod.split(".", 1)[0]
        if top in KEEP_SHARED:
            return match.group(0)
        if "." in mod:
            raise ValueError(f"不支持多层裸导入: import assistant.{mod}")
        return f"{indent}from {prefix} import {mod}{alias}"

    return re.sub(
        r"^(\s*)import assistant\.([a-zA-Z0-9_]+)(\s+as\s+[a-zA-Z0-9_]+)?",
        _repl_bare,
        src,
        flags=re.MULTILINE,
    )


def create_snapshot(
    name: str,
    *,
    note: str = "",
    git_ref: str | None = None,
    benchmark: dict | None = None,
    overwrite: bool = False,
    src_dir: Path | None = None,
) -> Path:
    """冻结成 <zoo>/<name>/。

    src_dir 给出时, 从该目录读取源码(参选者的独立副本), **完全不读仓库主线
    assistant/**, 从而实现「参选者互不影响、不动主线」的隔离交付。
    """
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_]*", name):
        raise ValueError(f"版本名必须是合法 Python 模块名(字母/数字/下划线): {name!r}")

    target = ZOO_DIR / name
    if target.exists() and not overwrite:
        raise FileExistsError(f"版本目录已存在: {target} (如需覆盖请加 --overwrite)")

    commit_hash = _git_output(["rev-parse", "--short", git_ref or "HEAD"]).strip()
    commit_subject = _git_output(["log", "-1", "--format=%s", git_ref or "HEAD"]).strip()

    files = _resolve_runtime_files(src_dir, git_ref)

    pkg_dir = target / "pkg"
    (pkg_dir / "adapters").mkdir(parents=True, exist_ok=True)
    (pkg_dir / "__init__.py").write_text('"""Frozen assistant runtime snapshot."""\n', encoding="utf-8")
    (pkg_dir / "adapters" / "__init__.py").write_text("", encoding="utf-8")

    for rel in files:
        raw = _read_source(rel, git_ref, src_dir)
        rewritten = _rewrite_imports(raw, is_adapter=rel.startswith("adapters/"))
        out_path = pkg_dir / rel
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(rewritten, encoding="utf-8", newline="\n")

    init_code = f'''"""冻结策略版本: {name} (git {commit_hash})。"""
from __future__ import annotations

from .pkg.bot import AssistantPolicy


def build_policy(
    *,
    stochastic: bool = False,
    seed: int | None = None,
    exact_swap_live: bool = False,
) -> AssistantPolicy:
    return AssistantPolicy(
        stochastic=stochastic,
        seed=seed,
        exact_swap_live=exact_swap_live,
    )


__all__ = ["AssistantPolicy", "build_policy"]
'''
    (target / "__init__.py").write_text(init_code, encoding="utf-8", newline="\n")

    manifest = {
        "version": name,
        "git_commit": commit_hash,
        "git_subject": commit_subject,
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "note": note or commit_subject,
        "benchmark": benchmark or {},
    }
    if src_dir is not None:
        manifest["source_dir"] = str(src_dir)
    (target / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description="冻结当前(或指定 commit)的辅助器策略到 assistant/zoo/")
    parser.add_argument("--name", required=True, help="版本文件夹名, 如 v4_endgame_plus")
    parser.add_argument("--note", default="", help="版本升级说明")
    parser.add_argument("--git-ref", default=None, help="可选: 从历史 git commit 打包(默认打包当前工作区)")
    parser.add_argument(
        "--src-dir",
        default=None,
        help="可选: 从该目录读取 assistant 源码(参选者的独立副本), 不读仓库主线",
    )
    parser.add_argument("--overwrite", action="store_true", help="允许覆盖已有同名版本")
    args = parser.parse_args()

    src = Path(args.src_dir) if args.src_dir else None
    if src is not None and not (src / "bot.py").is_file():
        parser.error(f"--src-dir 指向的目录里没有 bot.py: {src}")
    out = create_snapshot(
        args.name, note=args.note, git_ref=args.git_ref, overwrite=args.overwrite, src_dir=src
    )
    print(f"已归档冻结策略快照: {out}")
    if src is not None:
        print(f"源码来源: {src} (仓库主线 assistant/ 未被读取)")


if __name__ == "__main__":
    main()
