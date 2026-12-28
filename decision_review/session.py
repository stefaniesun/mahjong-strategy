"""A single local table with immutable, reviewable pre-action positions."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from uuid import uuid4

from assistant.tiles import label
from decision_core import build_decision_snapshot
from decision_core.opening_assist import compare_openings
from decision_core.inference.own_hand import observed_hand
from decision_core.types import DecisionSnapshot, PublicEvent
from decision_strategy import recommend
from decision_strategy.endgame import enumerate_endgame
from engine.actions import Action, ActionKind
from engine.config import RuleConfig
from engine.fan_calc import WinContext, calculate_fan
from engine.hand import Hand
from engine.tiles import parse_tile, tile_to_str
from engine.ting_check import ting_tiles
from play.session import GameSession, HUMAN, action_to_dict, next_actor
from state.action_space import action_to_index


@dataclass
class Position:
    view: dict
    snapshot: dict
    opening: list[dict]
    strategy: dict
    truth: dict
    enumeration: dict | None = None
    chosen: dict | None = None

    def context(self) -> dict:
        snapshot = self.snapshot
        candidates = snapshot["candidates"]["table"]
        return {
            **snapshot["derived"],
            "contract_version": snapshot["contract_version"],
            "contract_digest": snapshot["contract_digest"],
            "inference_trace": snapshot["metadata"]["inference_trace"],
            "candidate_table": candidates,
            "opening": self.opening,
            "strategy": self.strategy,
            "endgame_enumeration": self.enumeration,
            "recommended_action_ids": self.strategy["recommended_action_ids"],
            **{key: snapshot["beliefs"][key] for key in (
                "opponent_hand_structure", "opponent_hand_type", "opponent_wait", "tile_location"
            )},
        }


def _public_events(events: list[dict], kong_income: dict | None = None) -> list[PublicEvent]:
    result = []
    for seq, event in enumerate(events):
        kind = event["type"]
        seat = event["seat"]
        mode = None
        if kind == "discard":
            mode = "tsumogiri" if event["tsumogiri"] else "tedashi"
        result.append(PublicEvent(
            kind={"self_win": "self_draw", "rob_kong_win": "rob_kong"}.get(kind, kind),
            player_id=seat, sequence=seq, mode=mode, from_player=event.get("from"),
            tile=event.get("tile"),
            kong_kind=event.get("kong_kind"),
            kong_income=(kong_income or {}).get((seat, event.get("tile"))) if kind == "kong" else None,
        ))
    return result


def _append(path: Path, record: dict) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")


def _wait_fans(snapshot: DecisionSnapshot, rules: RuleConfig) -> dict[str, dict[str, int]]:
    """Ordinary discard-win fan for each ready hand in the public analysis."""
    own = snapshot.public.players[HUMAN]
    if own.won.value or snapshot.public.phase.value != "play":
        return {}
    waits = {c.action["tile"]: c.extensions["useful_tiles"]
             for c in snapshot.candidates["table"].candidates if c.kind == "discard" and c.hand_shape.keeps_ting}
    current = snapshot.derived["own_hand_structure"].ting_tiles
    if current:
        waits["current"] = current
    result = {}
    for discard, codes in waits.items():
        hand = observed_hand(own)
        if discard != "current":
            hand.remove(parse_tile(discard))
        result[discard] = {}
        for code in codes:
            tile = parse_tile(code)
            hand.add(tile)
            result[discard][code] = calculate_fan(hand, WinContext(), rules).fan
            hand.remove(tile)
    return result


_PATTERN_NAMES = {
    "seven_pairs": "七对",
    "jin_gou_diao": "金钩钓",
    "all_pongs": "对对胡",
    "ping_hu": "平胡",
    "pure_suit": "清一色",
    "after_kong": "杠上花",
    "robbing_kong": "抢杠",
    "haidi": "海底",
}


def _settlement_pattern(state: Any, seat: int, rules: RuleConfig) -> str:
    hand = state.hands[seat]
    void = state.void_suits[seat]
    if state.won[seat]:
        rec = state.win_records[seat]
        trial = Hand(counts=list(hand.counts), melds=list(hand.melds))
        if rec is not None and rec.tile is not None and rec.kind != "self_draw":
            trial.add(rec.tile)
        try:
            res = calculate_fan(
                trial,
                WinContext(
                    self_draw=bool(rec and rec.kind == "self_draw"),
                    robbing_kong=bool(rec and rec.kind == "rob_kong"),
                ),
                rules,
            )
            roots = res.patterns.count("root")
            names = [_PATTERN_NAMES[p] for p in res.patterns if p in _PATTERN_NAMES]
            if roots == 1:
                names.append("带根")
            elif roots > 1:
                names.append(f"带{roots}根")
            pat = " · ".join(names) if names else "胡牌"
            return f"{pat}（{res.fan}番）"
        except Exception:
            return "胡牌"
    waits = sorted(ting_tiles(hand, void), key=lambda t: t.index)
    if waits:
        return "听 " + "、".join(label(tile_to_str(t)) for t in waits[:6])
    return "未听牌"


def _records(path: Path):
    if path.is_file():
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    yield json.loads(line)


class DecisionReviewSession:
    """Only game mechanics and opponent selection are shared with play."""

    def __init__(self, ai: Any, *, ai_name: str, log_dir: Path, rng_seed: int | None = None) -> None:
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.reviews = self.log_dir / "reviews.jsonl"
        self.decisions = self.log_dir / "decisions.jsonl"
        self.review_count = sum(1 for _ in _records(self.reviews))
        self.game_session = GameSession(ai, ai_name=ai_name, log_dir=self.log_dir / "game", rng_seed=rng_seed)
        self.positions: dict[str, Position] = {}
        self.hand_id = uuid4().hex

    @property
    def state(self):
        return self.game_session.state

    @property
    def position_id(self) -> str:
        return f"{self.hand_id}-{len(self.game_session.log.steps)}"

    def require_current(self, position_id: str) -> None:
        if position_id != self.position_id:
            raise ValueError("牌局已推进，请刷新后再操作")

    def new_hand(self, seed: int | None = None) -> None:
        if not self.state.finished:
            raise ValueError("本局尚未结束")
        self.game_session.new_hand(seed)
        self.positions.clear()
        self.hand_id = uuid4().hex

    def _legal(self) -> dict[int, Action]:
        return {
            action_to_index(action_to_dict(a)): a
            for a in self.game_session.human_legal()
        }

    def advance(self, *, paced: bool = False) -> None:
        """Stop at human choices, or after one visible AI event in paced play."""
        for _ in range(500):
            actor = next_actor(self.game_session.game)
            if actor is None:
                return
            if actor == HUMAN:
                actions = self.game_session.human_legal()
                if len(actions) != 1 or actions[0].kind is not ActionKind.PASS:
                    return
            events = self.game_session.advance(max_steps=1)
            if paced and events:
                return
        raise RuntimeError("未能在 500 步内到达下一决策点")

    def act(self, position_id: str, action_id: int, *, paced: bool = False) -> None:
        self.require_current(position_id)
        action = self._legal().get(action_id)
        if action is None:
            raise ValueError("当前局面不能执行这个动作")
        position = self._position(position_id)
        chosen = {"action_id": action_id, **action_to_dict(action)}
        # GameSession.act calls the legacy assistant and writes to outputs/play.
        # Use the shared mechanical step only, after checking the legal action ID.
        _append(self.decisions, {
            "position_id": position_id, "hand_no": self.game_session.hand_no,
            "step": position.view["step"], "seed": self.game_session.seed,
            "actual_action": chosen, "decision_snapshot": position.snapshot,
            "opening": position.opening, "strategy": position.strategy,
            "endgame_enumeration": position.enumeration,
        })
        self.game_session._step(HUMAN, action)
        position.chosen = chosen
        if not paced:
            self.advance()

    def _position(self, position_id: str) -> Position:
        if position_id in self.positions:
            return self.positions[position_id]
        self.require_current(position_id)
        session = self.game_session
        events = _public_events(session.recorder.events, session.recorder.kong_income)
        legal = list(self._legal().values())
        if len(legal) == 1 and legal[0].kind is ActionKind.PASS:
            legal = []
        snapshot = build_decision_snapshot(self.state, HUMAN, legal_actions=legal, public_events=events)
        # Construct the board from the masked contract. Whitelist the extra
        # presentation fields needed from play, even after settlement.
        base = session.view(include_report=False)
        view = {key: base[key] for key in (
            "hand_no", "phase", "finished", "current", "dealer", "wall", "ai_name",
            "drawn", "hand", "pending", "swap_info", "swap_direction", "dice", "rules", "totals",
        )}
        view.update(position_id=position_id, step=len(session.log.steps), seats=[], events=[],
                    automatic=not legal and not self.state.finished, wait_fans=_wait_fans(snapshot, session.game.config))
        for event in base["events"]:
            item = {key: event[key] for key in ("n", "kind", "seat", "tile", "text")}
            if item["kind"] == "kong" and item["text"].endswith("暗杠") and item["tile"]:
                item["text"] += " " + label(item["tile"])
            view["events"].append(item)
        for player in snapshot.public.players:
            seat = player.player_id
            seat_entry = {
                "seat": seat, "score": player.score.value, "void": player.void_suit.value,
                "won": player.won.value, "win": base["seats"][seat]["win"],
                "known_tiles": base["seats"][seat]["known_tiles"],
                "hidden": player.concealed_count.value, "river": list(player.river.value),
                "melds": [m.to_dict() for m in player.melds.value],
            }
            if self.state.finished:
                seat_entry["revealed_hand"] = base["seats"][seat]["hand"] or []
                seat_entry["settlement_pattern"] = _settlement_pattern(self.state, seat, session.game.config)
            view["seats"].append(seat_entry)
        opening = compare_openings(snapshot)
        enumeration = enumerate_endgame(snapshot.public)
        strategy = recommend(snapshot, openings=opening, endgame=enumeration)
        position = Position(view, snapshot.to_dict(), opening, strategy, session._ground_truth_snapshot(),
                            enumeration=enumeration)
        self.positions[position_id] = position
        return position

    def view(self, position_id: str | None = None) -> dict:
        position = self._position(position_id or self.position_id)
        history = [
            {"id": key, "step": pos.view["step"], "action": pos.chosen,
             "disagreement": pos.strategy["disagreement"],
             "critical": pos.snapshot["derived"]["decision_importance"]["critical"]}
            for key, pos in self.positions.items() if pos.chosen
        ]
        return {
            "view": {**position.view, "live_id": self.position_id, "history": history,
                     "actual_action": position.chosen, "review_count": self.review_count},
            "decision_snapshot": position.snapshot,
            "review_context": position.context(),
        }

    def mark(self, payload: dict) -> dict:
        position_id = payload["position_id"]
        pos = self._position(position_id)
        step = pos.view["step"]
        record = {
            "time": time.strftime("%Y-%m-%d %H:%M:%S"),
            "position_id": position_id, "hand_no": pos.view["hand_no"], "step": step,
            "phase": pos.view["phase"], "status": payload["status"],
            "section": payload.get("section", "advice"),
            "tags": payload.get("tags", []), "note": payload.get("note", "").strip(),
            "expected_action": payload.get("expected_action", "").strip(),
            "actual_action": pos.chosen, "public_view": pos.view,
            "contract_digest": pos.snapshot["contract_digest"], "decision_snapshot": pos.snapshot,
            "opening": pos.opening, "strategy": pos.strategy,
            "endgame_enumeration": pos.enumeration,
            "recommended_action_ids": pos.strategy["recommended_action_ids"],
        }
        # Private replay and truth never cross the HTTP boundary.
        session = self.game_session
        _append(self.reviews, {
            "review": record, "ground_truth": pos.truth, "seed": session.seed,
            "replay": {"seed": session.seed, "dealer": session.dealer, "steps": session.log.steps[:step]},
        })
        self.review_count += 1
        return {"ok": True, "count": self.review_count}

    def export_reviews(self) -> list[dict]:
        # A note may precede a choice. Join by the original position, even
        # after a new hand starts or the service is relaunched on this log.
        rows = [entry["review"] for entry in _records(self.reviews) if "review" in entry]
        pending = {row["position_id"] for row in rows if not row["actual_action"]}
        if pending:
            chosen = {entry["position_id"]: entry["actual_action"] for entry in _records(self.decisions)
                      if entry["position_id"] in pending}
            for row in rows:
                if row["position_id"] in pending:
                    row["actual_action"] = chosen.get(row["position_id"])
        return rows
