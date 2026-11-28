"""人机对局网页服务。

用法:
    python -m play.server                       # 对手为 S4 v5
    python -m play.server --ai rule             # 对手为 S3 规则 AI(启动快,调试用)
    python -m play.server --ai s5 --checkpoint path/to/s5-step-900.pt
浏览器打开 http://127.0.0.1:8770
"""
from __future__ import annotations

import argparse
import json
import threading
import time
import webbrowser
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import Body, FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse

from play.ai import load_ai
from play.session import GameSession

ROOT = Path(__file__).resolve().parents[1]
STATIC = Path(__file__).resolve().parent / "static"
TILES = ROOT / "tools" / "mahjong_tiles"


def create_app(session: GameSession) -> FastAPI:
    app = FastAPI(title="四川麻将 · 血战到底")
    lock = threading.Lock()

    def respond(events: list[dict[str, Any]] | None = None) -> dict[str, Any]:
        return {"events": events or [], "view": session.view()}

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        return HTMLResponse(
            (STATIC / "index.html").read_text(encoding="utf-8"),
            headers={"Cache-Control": "no-store, must-revalidate"},
        )

    @app.get("/tiles/{name}")
    def tile(name: str) -> FileResponse:
        path = TILES / Path(name).name
        if path.suffix != ".png" or not path.is_file():
            raise HTTPException(404)
        return FileResponse(path, headers={"Cache-Control": "max-age=86400"})

    @app.get("/api/state")
    def state() -> dict[str, Any]:
        with lock:
            return respond()

    @app.post("/api/advance")
    def advance() -> dict[str, Any]:
        with lock:
            return respond(session.advance())

    @app.post("/api/act")
    def act(payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
        with lock:
            try:
                events = session.act(payload)
            except (ValueError, KeyError) as exc:
                raise HTTPException(400, str(exc)) from exc
            return respond(events)

    @app.post("/api/next_hand")
    def next_hand() -> dict[str, Any]:
        with lock:
            if not session.state.finished:
                raise HTTPException(400, "这一局还没结束")
            session.new_hand()
            return respond()

    @app.post("/api/mark")
    def mark(payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
        with lock:
            return session.mark(
                str(payload.get("note", "")).strip(),
                tag=str(payload.get("tag", "")).strip(),
                expected_action=str(payload.get("expected_action", "")).strip(),
            )

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="四川麻将人机对局 + 打牌辅助器")
    parser.add_argument(
        "--ai",
        default="top_mix",
        help="对手类型: top_mix (默认: 每局随机分配 v5/v4/v3 头部强策略) / assistant / zoo:<版本名> / s4 / s5 / rule_plus / rule",
    )
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--port", type=int, default=8770)
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="监听地址。默认只监听本机;需要同局域网其他设备访问时显式传 0.0.0.0",
    )
    parser.add_argument("--seed", type=int, default=None, help="固定随机种子,便于复现")
    parser.add_argument("--log-dir", type=Path, default=None)
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument(
        "--restore",
        type=Path,
        default=None,
        help="从快照 json 恢复牌局(配合 /api/mark 导出的 replay),重启后接着打同一局",
    )
    args = parser.parse_args()

    print("正在加载 AI 模型…", flush=True)
    ai, ai_name = load_ai(args.ai, args.checkpoint)
    log_dir = args.log_dir or ROOT / "outputs" / "play" / time.strftime("%Y%m%d_%H%M%S")
    session = GameSession(ai, ai_name=ai_name, log_dir=log_dir, rng_seed=args.seed)
    if args.restore:
        payload = json.loads(args.restore.read_text(encoding="utf-8"))
        session.restore(payload)
        print(
            f"已恢复牌局:{args.restore}\n"
            f"  第 {session.hand_no} 局 seed={session.seed} 庄家={session.dealer} "
            f"已重放 {len(session.log.steps)} 步 余牌={len(session.state.wall)} 阶段={session.state.phase}",
            flush=True,
        )
    url = f"http://127.0.0.1:{args.port}"
    print(f"对手:{ai_name}\n对局记录与标记保存在:{log_dir}\n打开 {url}", flush=True)
    if not args.no_browser:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    uvicorn.run(create_app(session), host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
