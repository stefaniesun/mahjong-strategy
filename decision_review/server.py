"""Run the independent review table with python -m decision_review.server."""

from __future__ import annotations

import argparse
import threading
import time
import webbrowser
from pathlib import Path
from typing import Literal

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from decision_review.session import DecisionReviewSession
from play.ai import DEFAULT_V7_PPO, load_ai

ROOT = Path(__file__).resolve().parents[1]
STATIC = Path(__file__).resolve().parent / "static"


class Step(BaseModel):
    position_id: str


class Selection(Step):
    action_id: int
    paced: bool = False


class Feedback(BaseModel):
    position_id: str
    status: Literal["correct", "wrong", "uncertain"]
    section: Literal["advice", "opponents", "wall", "trace"] = "advice"
    tags: list[str] = Field(default_factory=list, max_length=12)
    expected_action: str = Field(default="", max_length=200)
    note: str = Field(default="", max_length=4000)


def create_app(session: DecisionReviewSession) -> FastAPI:
    app = FastAPI(title="川麻 · 决策复核")
    lock = threading.Lock()

    @app.get("/")
    def index():
        return FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-store"})

    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    app.mount("/tiles", StaticFiles(directory=ROOT / "tools" / "mahjong_tiles"), name="tiles")

    def respond(position_id: str | None = None):
        return JSONResponse(session.view(position_id), headers={"Cache-Control": "no-store"})

    @app.get("/api/state")
    def state(position_id: str | None = None):
        with lock:
            try:
                return respond(position_id)
            except ValueError as exc:
                raise HTTPException(404, str(exc)) from exc

    @app.post("/api/advance")
    def advance(step: Step | None = None):
        with lock:
            if step:
                try:
                    session.require_current(step.position_id)
                except ValueError as exc:
                    raise HTTPException(409, str(exc)) from exc
            session.advance(paced=step is not None)
            return respond()

    @app.post("/api/act")
    def act(selection: Selection):
        with lock:
            try:
                session.act(selection.position_id, selection.action_id, paced=selection.paced)
            except ValueError as exc:
                raise HTTPException(409, str(exc)) from exc
            return respond()

    @app.post("/api/new_hand")
    def new_hand():
        with lock:
            if not session.state.finished:
                raise HTTPException(409, "这一局还没结束")
            session.new_hand()
            return respond()

    @app.post("/api/review/feedback")
    def mark(payload: Feedback):
        with lock:
            try:
                return session.mark(payload.model_dump())
            except ValueError as exc:
                raise HTTPException(409, str(exc)) from exc

    @app.get("/api/review/export")
    def export_reviews():
        with lock:
            return JSONResponse(
                {"reviews": session.export_reviews()},
                headers={"Content-Disposition": 'attachment; filename="decision-review.json"',
                         "Cache-Control": "no-store"},
            )

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="川麻决策复核台")
    parser.add_argument(
        "--ai",
        default="v7_ppo" if DEFAULT_V7_PPO.is_file() else "rule",
        help="v7_ppo (Gen4 V8 总冠军) / human_league (拟人麻将馆多风格混编) / human_flush / human_qidu / human_greed / human_pong / top_mix / assistant / rule_plus / rule",
    )
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--port", type=int, default=8790)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--seed", type=int, default=None, help="固定会话随机种子")
    parser.add_argument("--log-dir", type=Path, default=None)
    parser.add_argument("--resume", type=Path, default=None, help="从指定日志目录恢复未打完的牌局")
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    ai, ai_name = load_ai(args.ai, args.checkpoint)
    log_dir = args.log_dir or args.resume or (ROOT / "outputs" / "decision_review" / time.strftime("%Y%m%d_%H%M%S"))
    session = DecisionReviewSession(ai, ai_name=ai_name, log_dir=log_dir, rng_seed=args.seed)
    resumed = bool(args.resume and session.resume_from(args.resume))
    url = f"http://127.0.0.1:{args.port}"
    status = f"（已恢复第 {session.game_session.hand_no} 局第 {len(session.game_session.log.steps)} 步）" if resumed else ""
    print(f"对手 {ai_name}\n审核记录 {log_dir}{status}\n打开 {url}", flush=True)
    if not args.no_browser:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    uvicorn.run(create_app(session), host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
