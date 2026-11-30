"""参选版本准入校验：确认一个 v11 版本真的自包含、没碰主线、交付物齐全。

背景
----
多模型并行改造时最大风险不是"改得差", 而是**悄悄共用主线代码**:
参选者在自己副本里改了 assistant/discard_v2.py, 冻结时若漏了一份、或
保留了 `from assistant.xxx import`, 运行时就会悄悄用主线代码——
分数看起来变了, 但变的不是它自己的版本, 而且主线一改它跟着变。

本工具把这件事查死: 静态扫描 + 子进程隔离加载 + 运行时文件路径核对。

用法
----
    python tools/check_contender.py assistant/zoo/v11_xxx

    # 检查交付目录是否只新增了这一个版本(主办方侧, 需要 git)
    python tools/check_contender.py assistant/zoo/v11_xxx --git-clean-check

退出码 0 = 全部通过, 1 = 有失败项。
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SHARED_OK = {"recorder"}  # 唯一允许跨版本共享的模块
REQUIRED_CHANGELOG_SECTIONS = ["一句话", "改了什么", "依据", "预期影响", "自检结果"]


class Result:
    def __init__(self) -> None:
        self.items: list[tuple[bool, str, str]] = []

    def add(self, ok: bool, name: str, detail: str = "") -> None:
        self.items.append((ok, name, detail))

    @property
    def failed(self) -> list[tuple[bool, str, str]]:
        return [x for x in self.items if not x[0]]

    def report(self) -> int:
        for ok, name, detail in self.items:
            print(f"[{'PASS' if ok else 'FAIL'}] {name}")
            if detail:
                for line in detail.splitlines():
                    print(f"       {line}")
        bad = self.failed
        print()
        if bad:
            print(f"结论: 不通过（{len(bad)} 项失败，共 {len(self.items)} 项）")
            return 1
        print(f"结论: 通过（{len(self.items)} 项全过）")
        return 0


def _pkg_files(pkg: Path) -> list[Path]:
    return sorted(p for p in pkg.rglob("*.py") if "__pycache__" not in p.parts)


def check_structure(target: Path, r: Result) -> None:
    if not target.is_dir():
        r.add(False, "目录存在", f"找不到 {target}")
        return
    r.add(True, "目录存在")

    man = target / "manifest.json"
    if not man.is_file():
        r.add(False, "manifest.json", "缺失")
        return
    try:
        meta = json.loads(man.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        r.add(False, "manifest.json", f"不是合法 JSON: {e}")
        return
    ok = meta.get("version") == target.name
    r.add(ok, "manifest.json", "" if ok else f"version={meta.get('version')!r} 与目录名 {target.name!r} 不符")

    pkg = target / "pkg"
    has_bot = (pkg / "bot.py").is_file()
    r.add(has_bot, "pkg/bot.py", "" if has_bot else "缺失，快照不完整")


def check_imports(pkg: Path, r: Result) -> None:
    """静态检查 1：不允许任何形式引用主线（recorder 除外）。

    三种写法都要拦：
      from assistant.xxx import ...   (最常见)
      import assistant.xxx
      from assistant import xxx
    """
    bad = []
    p_from_mod = re.compile(r"^\s*from\s+assistant\.([a-zA-Z0-9_.]+)\s+import", re.MULTILINE)
    p_import = re.compile(r"^\s*import\s+assistant\.([a-zA-Z0-9_.]+)", re.MULTILINE)
    p_from_pkg = re.compile(r"^\s*from\s+assistant\s+import\s+([^\n#]+)", re.MULTILINE)

    for f in _pkg_files(pkg):
        src = f.read_text(encoding="utf-8")
        rel = f.relative_to(pkg.parent)

        for m in p_from_mod.finditer(src):
            if m.group(1).split(".")[0] in SHARED_OK:
                continue
            line_no = src[: m.start()].count("\n") + 1
            bad.append(f"{rel}:{line_no}  from assistant.{m.group(1)} import")

        for m in p_import.finditer(src):
            if m.group(1).split(".")[0] in SHARED_OK:
                continue
            line_no = src[: m.start()].count("\n") + 1
            bad.append(f"{rel}:{line_no}  import assistant.{m.group(1)}")

        for m in p_from_pkg.finditer(src):
            names = [n.strip().split(" as ")[0].strip() for n in m.group(1).split(",")]
            leaked = [n for n in names if n and n not in SHARED_OK]
            if leaked:
                line_no = src[: m.start()].count("\n") + 1
                bad.append(f"{rel}:{line_no}  from assistant import {', '.join(leaked)}")

    r.add(not bad, "静态隔离（无主线引用）",
          "" if not bad else "以下引用会悄悄用主线代码：\n" + "\n".join(bad[:10]))

    """静态检查 2：包内相对导入的目标必须真的存在。"""
    missing = []
    rel_pat = re.compile(r"^\s*from\s+(\.+)([a-zA-Z0-9_.]*)\s+import", re.MULTILINE)
    for f in _pkg_files(pkg):
        src = f.read_text(encoding="utf-8")
        for m in rel_pat.finditer(src):
            dots, mod = m.group(1), m.group(2)
            # 相对导入基准：文件所在目录，每多一个点就再上跳一层
            base_dir = f.parent
            for _ in range(len(dots) - 1):
                base_dir = base_dir.parent
            if not mod:  # from . import x
                continue
            rel = mod.replace(".", "/")
            cands = [base_dir / f"{rel}.py", base_dir / rel / "__init__.py"]
            if not any(c.exists() for c in cands):
                line_no = src[: m.start()].count("\n") + 1
                missing.append(f"{f.relative_to(pkg.parent)}:{line_no}  from {dots}{mod} import")
    r.add(not missing, "相对导入完整性",
          "" if not missing else "以下导入找不到目标文件：\n" + "\n".join(missing[:10]))


def check_isolated_load(target: Path, r: Result) -> None:
    """动态检查：子进程加载版本，确认所有 pkg.* 模块都从本版本目录加载。"""
    code = f'''
import json, sys
from pathlib import Path
from assistant.zoo import load_version
name = {target.name!r}
p = load_version(name, stochastic=False)
pkg_dir = (Path("assistant/zoo") / name / "pkg").resolve()
leaked = []
inside = 0
for mod, m in list(sys.modules.items()):
    if not mod.startswith(f"assistant.zoo.{{name}}.pkg"):
        continue
    f = getattr(m, "__file__", None)
    if not f:
        continue
    fp = Path(f).resolve()
    if pkg_dir in fp.parents:
        inside += 1
    else:
        leaked.append(str(fp))
print(json.dumps({{"cls": type(p).__name__, "inside": inside, "leaked": leaked}}))
'''
    try:
        out = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(ROOT), capture_output=True, text=True, encoding="utf-8", timeout=180,
        )
    except subprocess.TimeoutExpired:
        r.add(False, "隔离加载", "加载超时（180s）")
        return
    if out.returncode != 0:
        tail = (out.stderr or "").strip().splitlines()[-6:]
        r.add(False, "隔离加载", "加载失败：\n" + "\n".join(tail))
        return
    try:
        data = json.loads(out.stdout.strip().splitlines()[-1])
    except (json.JSONDecodeError, IndexError):
        r.add(False, "隔离加载", f"无法解析输出：{out.stdout[-200:]}")
        return
    ok = not data["leaked"] and data["inside"] > 0
    detail = f"pkg 内模块 {data['inside']} 个，全部从本版本目录加载"
    if data["leaked"]:
        detail = "以下模块文件不在本版本目录：\n" + "\n".join(data["leaked"][:5])
    r.add(ok, "隔离加载", detail)


def check_changelog(target: Path, r: Result) -> None:
    f = target / "CHANGELOG.md"
    if not f.is_file():
        r.add(False, "CHANGELOG.md", "缺失")
        return
    text = f.read_text(encoding="utf-8")
    missing = [s for s in REQUIRED_CHANGELOG_SECTIONS if s not in text]
    r.add(not missing, "CHANGELOG 完整", "" if not missing else "缺少小节：" + "、".join(missing))


def check_git_clean(target: Path, r: Result) -> None:
    """确认交付只新增了这一个版本目录，主线与工具未被改动。"""
    try:
        out = subprocess.run(
            ["git", "status", "--porcelain"], cwd=str(ROOT),
            capture_output=True, text=True, encoding="utf-8",
        )
    except OSError as e:
        r.add(False, "工作区检查", f"无法执行 git: {e}")
        return
    if out.returncode != 0:
        r.add(False, "工作区检查", out.stderr.strip()[:300])
        return
    allowed_prefix = f"assistant/zoo/{target.name}/"
    offending = []
    for line in out.stdout.splitlines():
        if not line.strip():
            continue
        path = line[3:].strip().strip('"')
        if path.startswith(allowed_prefix):
            continue
        offending.append(line.strip())
    r.add(not offending, "未改动主线/工具",
          "" if not offending else "以下改动不属于本参选版本，必须剔除：\n" + "\n".join(offending[:10]))


def main() -> None:
    ap = argparse.ArgumentParser(description="参选版本准入校验")
    ap.add_argument("target", help="版本目录，如 assistant/zoo/v11_xxx")
    ap.add_argument("--git-clean-check", action="store_true",
                    help="额外检查工作区是否只新增了该版本目录（主办方侧使用）")
    args = ap.parse_args()

    target = Path(args.target)
    if not target.is_absolute():
        target = (Path.cwd() / target).resolve()
    pkg = target / "pkg"

    r = Result()
    check_structure(target, r)
    if pkg.is_dir():
        check_imports(pkg, r)
        check_isolated_load(target, r)
    check_changelog(target, r)
    if args.git_clean_check:
        check_git_clean(target, r)
    sys.exit(r.report())


if __name__ == "__main__":
    main()
