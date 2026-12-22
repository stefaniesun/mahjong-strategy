"""四川麻将 AI 持续迭代与训练成果看板网页服务。

用法:
    python -m dashboard.server              # 默认 http://127.0.0.1:8780
    python -m dashboard.server --port 8780 --no-browser
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import threading
import time
import webbrowser
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, HTMLResponse

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.promote_v7_gen import (
    DEFAULT_REGISTRY,
    diagnose_arena_losses,
    load_registry,
    paired_margin_from_arena,
    summarize_arena_policy,
)

STATIC = Path(__file__).resolve().parent / "static"
ARTIFACTS_DIR = ROOT / "training_artifacts"
OUTPUTS_DIR = ROOT / "outputs"
ZOO_DIR = ROOT / "assistant" / "zoo"
DRIVE_V7_FOLDER_ID = "11UxqXkH2ilPrTKFQAh9gYpcUhq09Amy1"

ALLOWED_ROOTS = (ARTIFACTS_DIR, OUTPUTS_DIR, ZOO_DIR, ROOT / "docs")


def _rel(path: Path) -> str:
    return path.resolve().relative_to(ROOT.resolve()).as_posix()


def _safe_path(rel_path: str) -> Path:
    """Resolve a workspace-relative path and enforce strict confinement to allowed dirs."""
    cleaned = rel_path.strip().lstrip("/\\")
    target = (ROOT / cleaned).resolve()
    root_res = ROOT.resolve()
    try:
        target.relative_to(root_res)
    except ValueError as exc:
        raise HTTPException(403, "Path outside workspace") from exc
    if not any(_is_under(target, allowed.resolve()) for allowed in ALLOWED_ROOTS):
        raise HTTPException(403, "Path not in allowed artifact directories")
    if not target.is_file():
        raise HTTPException(404, f"File not found: {rel_path}")
    return target


def _is_under(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
        return True
    except ValueError:
        return False


def _fmt_size(n: int) -> str:
    if n < 1024:
        return f"{n} B"
    if n < 1024**2:
        return f"{n / 1024:.1f} KB"
    if n < 1024**3:
        return f"{n / (1024**2):.2f} MB"
    return f"{n / (1024**3):.2f} GB"


def _mtime_str(path: Path) -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(path.stat().st_mtime))


def _read_json_safe(path: Path) -> Any | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _list_files_in(base: Path, max_files: int = 80) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    if not base.exists():
        return items
    for p in sorted(base.rglob("*"), key=lambda x: x.stat().st_mtime if x.is_file() else 0, reverse=True):
        if not p.is_file():
            continue
        if any(part.startswith(".") or part == "__pycache__" for part in p.parts):
            continue
        st = p.stat()
        ext = p.suffix.lower()
        items.append(
            {
                "name": p.name,
                "rel": _rel(p),
                "ext": ext,
                "bytes": st.st_size,
                "size": _fmt_size(st.st_size),
                "mtime": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(st.st_mtime)),
                "previewable": ext in {".json", ".md", ".log", ".txt", ".yaml", ".yml", ".jsonl"},
            }
        )
        if len(items) >= max_files:
            break
    return items


def _scan_training_runs() -> list[dict[str, Any]]:
    """Auto-discover all S4 / S5 / v7 training run directories under training_artifacts/."""
    runs: list[dict[str, Any]] = []
    if not ARTIFACTS_DIR.exists():
        return runs

    # 1) v7 runs (training_artifacts/v7_rust_run1 + any v7_* dirs)
    for d in sorted(ARTIFACTS_DIR.glob("v7_*"), reverse=True):
        if not d.is_dir() or d.name == "v7_league":
            continue
        files = _list_files_in(d)
        total_bytes = sum(f["bytes"] for f in files)
        curves: dict[str, Any] = {}
        for hp in d.rglob("v7_ppo_history.json"):
            h = _read_json_safe(hp)
            if isinstance(h, list) and h:
                curves[f"ppo:{hp.parent.parent.name}"] = h
        for hp in d.rglob("v7_sl_history.json"):
            h = _read_json_safe(hp)
            if isinstance(h, list) and h:
                curves[f"sl:{hp.parent.parent.name}"] = h

        pt_files = [f for f in files if f["ext"] == ".pt"]
        metrics: dict[str, Any] = {
            "checkpoints": len(pt_files),
            "total_size": _fmt_size(total_bytes),
        }
        runs.append(
            {
                "id": d.name,
                "family": "v7 Rust + TileSeqNet",
                "title": d.name,
                "rel": _rel(d),
                "mtime": _mtime_str(d),
                "total_bytes": total_bytes,
                "total_size": _fmt_size(total_bytes),
                "metrics": metrics,
                "curves": curves,
                "files": files,
            }
        )

    # 2) S4 runs
    s4_root = ARTIFACTS_DIR / "S4"
    if s4_root.is_dir():
        for d in sorted((p for p in s4_root.iterdir() if p.is_dir()), reverse=True):
            files = _list_files_in(d)
            total_bytes = sum(f["bytes"] for f in files)
            metrics: dict[str, Any] = {}
            curves: dict[str, Any] = {}

            r_v2 = _read_json_safe(d / "reports" / "s4_v2_report.json")
            r_v1 = _read_json_safe(d / "reports" / "s4_training_report.json")
            if isinstance(r_v2, dict):
                tm = r_v2.get("test_metrics") or {}
                data_info = r_v2.get("data") or {}
                metrics = {
                    "arch": r_v2.get("architecture"),
                    "encoder": r_v2.get("encoder_version"),
                    "games": data_info.get("games"),
                    "samples": data_info.get("decision_records"),
                    "best_val_nf": round(float(r_v2.get("best_val_non_forced_acc", 0.0)), 4),
                    "test_top1": round(float(tm.get("top1_accuracy", 0.0)), 4) if tm else None,
                    "test_nf": round(float(tm.get("non_forced_accuracy", 0.0)), 4) if tm else None,
                }
                if isinstance(r_v2.get("history"), list):
                    curves["s4_v2_sl"] = r_v2["history"]
            elif isinstance(r_v1, dict):
                pm = r_v1.get("policy_metrics") or {}
                metrics = {
                    "arch": "s4_v1",
                    "games": (r_v1.get("dataset") or {}).get("games"),
                    "test_top1": round(float(pm.get("top1_accuracy", 0.0)), 4) if pm else None,
                    "test_nf": round(float(pm.get("non_forced_accuracy", 0.0)), 4) if pm else None,
                }
                if isinstance(r_v1.get("policy_history"), list):
                    curves["s4_v1_policy"] = r_v1["policy_history"]

            for cp in (d / "evals").glob("*eval_curve*.json") if (d / "evals").is_dir() else ():
                cv = _read_json_safe(cp)
                if cv:
                    curves[cp.stem] = cv

            runs.append(
                {
                    "id": f"S4/{d.name}",
                    "family": "S4 / S4 v2",
                    "title": d.name,
                    "rel": _rel(d),
                    "mtime": _mtime_str(d),
                    "total_bytes": total_bytes,
                    "total_size": _fmt_size(total_bytes),
                    "metrics": metrics,
                    "curves": curves,
                    "files": files,
                }
            )

    # 3) S5 runs
    s5_root = ARTIFACTS_DIR / "S5"
    if s5_root.is_dir():
        for d in sorted((p for p in s5_root.iterdir() if p.is_dir()), reverse=True):
            files = _list_files_in(d)
            total_bytes = sum(f["bytes"] for f in files)
            runs.append(
                {
                    "id": f"S5/{d.name}",
                    "family": "S5 Prep",
                    "title": d.name,
                    "rel": _rel(d),
                    "mtime": _mtime_str(d),
                    "total_bytes": total_bytes,
                    "total_size": _fmt_size(total_bytes),
                    "metrics": {"files": len(files)},
                    "curves": {},
                    "files": files,
                }
            )

    return runs


def _scan_arenas() -> list[dict[str, Any]]:
    """Find full arena tournament JSONs (with `games` list) across training_artifacts/ and outputs/."""
    found: list[dict[str, Any]] = []
    search_roots = [ARTIFACTS_DIR, OUTPUTS_DIR]
    seen: set[str] = set()
    for base in search_roots:
        if not base.is_dir():
            continue
        for p in sorted(base.rglob("*arena*.json"), key=lambda x: x.stat().st_mtime, reverse=True):
            if p.name.endswith(".ckpt.json") or p.name.endswith(".summary.json"):
                continue
            rp = _rel(p)
            if rp in seen:
                continue
            seen.add(rp)
            data = _read_json_safe(p)
            if not isinstance(data, dict) or not isinstance(data.get("games"), list):
                continue
            found.append(
                {
                    "name": p.name,
                    "rel": rp,
                    "games": len(data["games"]),
                    "deals": data.get("deals"),
                    "policies": data.get("policies") or [],
                    "size": _fmt_size(p.stat().st_size),
                    "mtime": _mtime_str(p),
                }
            )
    return found


def _scan_datasets_and_zoo() -> dict[str, Any]:
    """Scan local datasets under outputs/ and rule versions under assistant/zoo/."""
    datasets: list[dict[str, Any]] = []
    if OUTPUTS_DIR.is_dir():
        for d in sorted((p for p in OUTPUTS_DIR.iterdir() if p.is_dir()), key=lambda x: x.stat().st_mtime, reverse=True):
            shards = list(d.glob("*.npz")) + list(d.glob("shards/*.npz")) + list(d.glob("*.jsonl"))
            files = [f for f in d.rglob("*") if f.is_file()]
            total_b = sum(f.stat().st_size for f in files)
            manifest = _read_json_safe(d / "manifest.json")
            datasets.append(
                {
                    "name": d.name,
                    "rel": _rel(d),
                    "file_count": len(files),
                    "shard_count": len(shards),
                    "size": _fmt_size(total_b),
                    "bytes": total_b,
                    "mtime": _mtime_str(d),
                    "games": manifest.get("games") if isinstance(manifest, dict) else None,
                    "samples": manifest.get("samples") or manifest.get("decision_records") if isinstance(manifest, dict) else None,
                }
            )

    zoo_versions: list[dict[str, Any]] = []
    if ZOO_DIR.is_dir():
        for d in sorted((p for p in ZOO_DIR.iterdir() if p.is_dir()), reverse=True):
            mf = _read_json_safe(d / "manifest.json")
            if not isinstance(mf, dict):
                continue
            zoo_versions.append(
                {
                    "id": d.name,
                    "status": mf.get("status", "active"),
                    "summary": mf.get("summary") or mf.get("description") or "",
                    "created": mf.get("created") or mf.get("date") or "",
                    "rel": _rel(d / "manifest.json"),
                }
            )

    # Human play feedback & decision logs
    feedback_count = 0
    decision_count = 0
    fb_path = OUTPUTS_DIR / "play" / "feedback_inbox.jsonl"
    dc_path = OUTPUTS_DIR / "play" / "decisions.jsonl"
    if fb_path.is_file():
        feedback_count = sum(1 for _ in fb_path.open(encoding="utf-8", errors="ignore"))
    if dc_path.is_file():
        decision_count = sum(1 for _ in dc_path.open(encoding="utf-8", errors="ignore"))

    return {
        "datasets": datasets[:30],
        "zoo": zoo_versions,
        "play_feedback": {
            "marks": feedback_count,
            "decisions": decision_count,
            "marks_rel": _rel(fb_path) if fb_path.is_file() else None,
        },
    }


def _git_history(limit: int = 30) -> list[dict[str, str]]:
    try:
        out = subprocess.check_output(
            ["git", "log", f"-n{limit}", "--pretty=format:%h|%ad|%s", "--date=format:%Y-%m-%d %H:%M"],
            cwd=str(ROOT),
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=5,
        )
        rows = []
        for line in out.splitlines():
            parts = line.split("|", 2)
            if len(parts) == 3:
                rows.append({"hash": parts[0], "date": parts[1], "subject": parts[2]})
        return rows
    except Exception:
        return []


def _sync_drive_readonly() -> dict[str, Any]:
    """Pull lightweight JSON reports/registries from Drive v7_rust_run1 into drive_sync/ (read-only)."""
    sync_dir = ARTIFACTS_DIR / "v7_rust_run1" / "drive_sync"
    sync_dir.mkdir(parents=True, exist_ok=True)
    synced: list[str] = []
    errors: list[str] = []

    def _gd(args: list[str]) -> tuple[int, str]:
        p = subprocess.run(["gdrive", *args], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30)
        return p.returncode, (p.stdout or "") + (p.stderr or "")

    # Search lightweight json reports inside Drive v7_rust_run1
    targets = [
        ("v7_league_registry.json", "v7_league_registry.json"),
        ("v7_ppo_history.json", "v7_ppo_history.json"),
        ("v7_sl_history.json", "v7_sl_history.json"),
    ]
    for query_name, out_name in targets:
        rc, out = _gd(["readonly", "search", "--name-contains", query_name, "--json"])
        if rc != 0:
            errors.append(f"search {query_name}: {out.strip()[:160]}")
            if "403" in out or "RATE_LIMIT" in out:
                break
            continue
        try:
            items = json.loads(out)
        except Exception:
            continue
        if not isinstance(items, list):
            continue
        for idx, it in enumerate(items[:4]):
            fid = it.get("id") or it.get("ID")
            fname = it.get("name") or out_name
            if not fid:
                continue
            dst = sync_dir / (fname if idx == 0 else f"{Path(fname).stem}_{idx}{Path(fname).suffix}")
            rc2, out2 = _gd(["readonly", "download", str(fid), "--out", str(dst)])
            if rc2 == 0:
                synced.append(_rel(dst))
            else:
                errors.append(f"download {fname}: {out2.strip()[:160]}")
                if "403" in out2 or "RATE_LIMIT" in out2:
                    break

    return {"ok": len(errors) == 0, "synced": synced, "errors": errors, "sync_dir": _rel(sync_dir)}


def create_app() -> FastAPI:
    app = FastAPI(title="四川麻将 AI · 训练与持续迭代看板")

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        return HTMLResponse(
            (STATIC / "index.html").read_text(encoding="utf-8"),
            headers={"Cache-Control": "no-store, must-revalidate"},
        )

    @app.get("/api/overview")
    def overview() -> dict[str, Any]:
        reg = load_registry(DEFAULT_REGISTRY)
        runs = _scan_training_runs()
        arenas = _scan_arenas()
        ds_zoo = _scan_datasets_and_zoo()
        commits = _git_history(30)

        # Merge any Drive-synced league registry if present
        drive_reg_path = ARTIFACTS_DIR / "v7_rust_run1" / "drive_sync" / "v7_league_registry.json"
        drive_reg = _read_json_safe(drive_reg_path) if drive_reg_path.is_file() else None

        total_bytes = sum(r["total_bytes"] for r in runs)
        total_arena_games = sum(a["games"] for a in arenas)
        champ_id = reg.get("current_champion")
        champ = next((g for g in reg.get("generations", []) if g.get("gen_id") == champ_id), None)

        return {
            "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "registry": reg,
            "drive_registry": drive_reg,
            "champion": champ,
            "kpis": {
                "generations": len(reg.get("generations", [])),
                "runs": len(runs),
                "total_artifact_size": _fmt_size(total_bytes),
                "arena_files": len(arenas),
                "arena_games": total_arena_games,
                "zoo_versions": len(ds_zoo["zoo"]),
            },
            "runs": runs,
            "arenas": arenas,
            "datasets": ds_zoo["datasets"],
            "zoo": ds_zoo["zoo"],
            "play_feedback": ds_zoo["play_feedback"],
            "commits": commits,
        }

    @app.get("/api/arena")
    def arena_detail(path: str = Query(...), target: str = Query("v7_ppo")) -> dict[str, Any]:
        fp = _safe_path(path)
        data = _read_json_safe(fp)
        if not isinstance(data, dict) or not isinstance(data.get("games"), list):
            raise HTTPException(400, "Not a valid arena tournament JSON")
        games = data["games"]
        policies = list(data.get("policies") or [])
        if not policies:
            pol_set: set[str] = set()
            for g in games:
                for s in g.get("seats", ()):
                    if s.get("policy"):
                        pol_set.add(str(s["policy"]))
            policies = sorted(pol_set)

        leaderboard = []
        for p in policies:
            st = summarize_arena_policy(games, p)
            st["policy"] = p
            leaderboard.append(st)
        leaderboard.sort(key=lambda x: float(x.get("net_score", -999)), reverse=True)

        matrix: dict[str, dict[str, Any]] = {}
        for pa in policies:
            matrix[pa] = {}
            for pb in policies:
                if pa == pb:
                    matrix[pa][pb] = None
                else:
                    matrix[pa][pb] = paired_margin_from_arena(games, pa, pb)

        diag_target = target if target in policies else (policies[0] if policies else "")
        diag = diagnose_arena_losses(games, diag_target, top_worst=12) if diag_target else {}

        return {
            "path": path,
            "games": len(games),
            "deals": data.get("deals"),
            "policies": policies,
            "leaderboard": leaderboard,
            "matrix": matrix,
            "diagnose": diag,
        }

    @app.get("/api/file")
    def preview_file(path: str = Query(...), max_bytes: int = Query(180_000, ge=1024, le=500_000)) -> dict[str, Any]:
        fp = _safe_path(path)
        size = fp.stat().st_size
        raw = fp.read_bytes()[:max_bytes]
        text = raw.decode("utf-8", errors="replace")
        return {
            "path": path,
            "name": fp.name,
            "bytes": size,
            "size": _fmt_size(size),
            "truncated": size > max_bytes,
            "content": text,
        }

    @app.get("/api/download")
    def download_file(path: str = Query(...)) -> FileResponse:
        fp = _safe_path(path)
        return FileResponse(fp, filename=fp.name)

    @app.post("/api/sync_drive")
    def sync_drive() -> dict[str, Any]:
        return _sync_drive_readonly()

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="四川麻将 AI 训练与迭代看板")
    parser.add_argument("--port", type=int, default=8780)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()

    url = f"http://{args.host}:{args.port}"
    print(f"四川麻将 AI 训练与迭代看板已启动: {url}", flush=True)
    if not args.no_browser:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    uvicorn.run(create_app(), host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
