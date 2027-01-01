"""A single local table with immutable, reviewable pre-action positions."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from uuid import uuid4

from assistant.counting import compute_counts
from assistant.known_holdings import swap_floors
from assistant.tiles import label
from assistant.winner_inference import infer_winners
from decision_core import build_decision_snapshot
from decision_core.opening_assist import compare_openings
from decision_core.inference.own_hand import observed_hand
from decision_core.types import DecisionSnapshot, PublicEvent
from decision_review.neural_advisor import get_neural_advisor
from decision_strategy import recommend
from decision_strategy.endgame import enumerate_endgame
from decision_strategy.projection import assistant_view
from engine.actions import Action, ActionKind
from engine.config import RuleConfig
from engine.fan_calc import WinContext, calculate_fan
from engine.hand import Hand
from engine.tiles import parse_tile, tile_to_str
from engine.ting_check import ting_tiles
from play.session import GameSession, HUMAN, action_from_dict, action_to_dict, next_actor
from state.action_space import action_to_index


@dataclass
class Position:
    view: dict
    snapshot: dict
    opening: list[dict]
    strategy: dict
    truth: dict
    enumeration: dict | None = None
    winner_beliefs: list[dict] | None = None
    neural_advisor: dict | None = None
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
            "winner_beliefs": self.winner_beliefs or [],
            "neural_advisor": self.neural_advisor or {"available": False},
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


def _winner_beliefs(snapshot: DecisionSnapshot) -> list[dict]:
    """Infer pure-suit probabilities and locked suit counts for already-won opponents strictly from public state."""
    public = snapshot.public
    if not any(p.relative_position != 0 and bool(p.won.value) for p in public.players):
        return []
    state = assistant_view(public)
    counts = compute_counts(state)
    floors = swap_floors(state)
    inferences = infer_winners(state, counts, floors=floors)
    suit_codes = ("W", "T", "B")
    out: list[dict] = []
    for wi in inferences:
        if wi.seat == HUMAN:
            continue
        pv = state.players[wi.seat]
        meld_suits = {m.tile[-1] for m in pv.melds if m.tile}
        win_suit = wi.tile[-1] if wi.tile else None
        exp_suits = [round(sum(wi.expected[s * 9 : (s + 1) * 9]), 2) for s in range(3)]
        tot_exp = max(1e-6, sum(exp_suits))
        all_discards = pv.discards or pv.river
        tsumo_flags = pv.discard_tsumogiri if len(pv.discard_tsumogiri) == len(all_discards) else (False,) * len(all_discards)
        non_void_discards = [
            (t, bool(is_tsumo))
            for t, is_tsumo in zip(all_discards, tsumo_flags)
            if pv.void_suit is None or t[-1] != pv.void_suit
        ]
        pure: list[float] = []
        for s_idx, s_code in enumerate(suit_codes):
            if (
                pv.void_suit == s_code
                or (meld_suits - {s_code})
                or (win_suit is not None and win_suit != s_code)
            ):
                pure.append(0.0)
                continue
            exact_mass: float | None = None
            if wi.complete and wi.candidates.shape[0] > 0:
                other_cols = [j for j in range(27) if j // 9 != s_idx]
                is_pure = wi.candidates[:, other_cols].sum(axis=1) == 0
                exact_mass = float(wi.weights[is_pure].sum())
                if exact_mass <= 1e-6:
                    pure.append(0.0)
                    continue
                if exact_mass >= 0.995:
                    pure.append(1.0)
                    continue

            # Calibrated full-discard (including ponged/konged discards!) + meld flush signal
            m_s = sum(1 for m in pv.melds if m.tile and m.tile[-1] == s_code)
            target_disc = [(t, ts) for t, ts in non_void_discards if t[-1] == s_code]
            other_disc = [t for t, _ in non_void_discards if t[-1] != s_code]
            n_target = len(target_disc)
            eff_target = sum(0.5 if ts else 1.0 for _, ts in target_disc)
            n_other = len(other_disc)
            other_mid = sum(1 for t in other_disc if "3" <= t[0] <= "7")
            target_mid = sum(0.5 if ts else 1.0 for t, ts in target_disc if "3" <= t[0] <= "7")
            if n_target == 0 and (m_s >= 1 or n_other >= 2):
                flush_sig = min(0.95, 0.22 + 0.22 * min(3, m_s) + 0.11 * min(5, n_other) + 0.06 * min(3, other_mid))
            elif n_other > eff_target:
                flush_sig = min(
                    0.86,
                    0.16 + 0.18 * min(3, m_s) + 0.08 * (n_other - eff_target) + 0.04 * min(3, other_mid) - 0.10 * target_mid,
                )
            else:
                flush_sig = max(0.02, 0.12 + 0.10 * min(2, m_s) - 0.08 * eff_target - 0.06 * target_mid)
            flush_sig = max(0.0, min(0.95, flush_sig))

            if exact_mass is not None:
                # Gate behavioral signal by combinatorial feasibility so near-impossible pools stay low
                feas = min(1.0, exact_mass / 0.08)
                est = max(exact_mass, (0.30 * exact_mass + 0.70 * flush_sig) * feas)
                if flush_sig >= 0.75 and exact_mass >= 0.15:
                    est = max(est, flush_sig * 0.92)
            else:
                share = exp_suits[s_idx] / tot_exp
                est = 0.35 * (share ** 1.5) + 0.65 * flush_sig
            pure.append(round(max(0.0, min(0.98, est)), 4))
        certain_tiles: list[str] = []
        high_tiles: list[dict] = []
        impossible_tiles: list[str] = []
        for ti in range(27):
            c_cnt = int(wi.certain[ti]) if ti < len(wi.certain) else 0
            code = f"{ti % 9 + 1}{suit_codes[ti // 9]}"
            if c_cnt > 0:
                certain_tiles.extend([code] * c_cnt)
            else:
                prob = float(wi.hold_prob[ti]) if wi.hold_prob is not None else min(1.0, float(wi.expected[ti]))
                if prob >= 0.70:
                    high_tiles.append({"tile": code, "prob": round(prob, 2)})
                elif wi.complete and wi.candidates.shape[0] > 0 and float(wi.expected[ti]) <= 1e-9:
                    impossible_tiles.append(code)
        high_tiles.sort(key=lambda item: (-item["prob"], item["tile"]))
        # Exact post-win seven-pairs probability for concealed winners
        seven_pairs_prob = 0.0
        if not pv.melds and wi.complete and wi.candidates.shape[0] > 0:
            win_ti = parse_tile(wi.tile).index if wi.tile else None
            cands_full = wi.candidates.copy()
            if win_ti is not None and int(cands_full[0].sum()) == 13:
                cands_full[:, win_ti] += 1
            is_qidu = (((cands_full == 2).sum(axis=1) + (cands_full == 4).sum(axis=1) * 2) == 7) & (
                cands_full.sum(axis=1) == 14
            )
            seven_pairs_prob = round(float(wi.weights[is_qidu].sum()), 4)

        out.append({
            "player_id": wi.seat,
            "win_tile": wi.tile,
            "pure_suit": pure,
            "seven_pairs": seven_pairs_prob,
            "expected_suit_counts": exp_suits,
            "certain_tiles": certain_tiles,
            "high_tiles": high_tiles[:6],
            "impossible_tiles": impossible_tiles,
            "status": wi.status,
            "exact_candidates": int(wi.candidates.shape[0]) if wi.complete else None,
        })
    return out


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
        self.checkpoint = self.log_dir / "live_state.json"
        self.review_count = sum(1 for _ in _records(self.reviews))
        self.game_session = GameSession(ai, ai_name=ai_name, log_dir=self.log_dir / "game", rng_seed=rng_seed)
        self.positions: dict[str, Position] = {}
        self.hand_id = uuid4().hex

    def _save_checkpoint(self) -> None:
        gs = self.game_session
        payload = {
            "hand_no": gs.hand_no,
            "totals": list(gs.totals),
            "history": list(gs.history),
            "replay": gs.log.to_dict(),
        }
        tmp = self.checkpoint.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
        tmp.replace(self.checkpoint)

    def resume_from(self, source_dir: Path) -> bool:
        """Restore the exact live hand from `live_state.json` or replay `decisions.jsonl`."""
        src = Path(source_dir)
        ckpt = src / "live_state.json"
        if ckpt.is_file():
            payload = json.loads(ckpt.read_text(encoding="utf-8"))
            self.game_session.restore(payload)
            self.positions.clear()
            self.hand_id = uuid4().hex
            self._save_checkpoint()
            return True

        dec_path = src / "decisions.jsonl"
        rows = list(_records(dec_path))
        if not rows:
            return False
        last_hand = max(int(r["hand_no"]) for r in rows)
        hand_rows = [r for r in rows if int(r["hand_no"]) == last_hand]
        seed = int(hand_rows[0]["seed"])
        dealer = int(hand_rows[0]["decision_snapshot"]["public"]["dealer"]["value"])
        # Reconstruct cumulative totals & history from completed hand logs in src/game/
        totals = [0, 0, 0, 0]
        history: list[dict[str, Any]] = []
        game_dir = src / "game"
        if game_dir.is_dir():
            for path in sorted(game_dir.glob("hand*.json")):
                try:
                    data = json.loads(path.read_text(encoding="utf-8"))
                    h_no = int(data.get("hand_no") or 0)
                    if 0 < h_no < last_hand:
                        if isinstance(data.get("totals"), list) and len(data["totals"]) == 4:
                            totals = [int(x) for x in data["totals"]]
                        elif isinstance(data.get("scores"), list) and len(data["scores"]) == 4:
                            totals = [totals[i] + int(data["scores"][i]) for i in range(4)]
                        history.append({"hand_no": h_no, "scores": data.get("scores")})
                except Exception:
                    continue

        self.game_session.restore({
            "hand_no": last_hand,
            "totals": totals,
            "history": history,
            "replay": {"seed": seed, "dealer": dealer, "steps": []},
        })
        self.positions.clear()
        self.hand_id = uuid4().hex
        for rec in hand_rows:
            self.advance(paced=False)
            act = action_from_dict(rec["actual_action"])
            self.game_session._step(HUMAN, act)
        self.advance(paced=False)
        self._save_checkpoint()
        return True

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
        self._save_checkpoint()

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
                self._save_checkpoint()
                return
            if actor == HUMAN:
                actions = self.game_session.human_legal()
                if len(actions) != 1 or actions[0].kind is not ActionKind.PASS:
                    self._save_checkpoint()
                    return
            events = self.game_session.advance(max_steps=1)
            if paced and events:
                self._save_checkpoint()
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
        self._save_checkpoint()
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
        opening = compare_openings(snapshot)
        enumeration = enumerate_endgame(snapshot.public)
        winner_beliefs = _winner_beliefs(snapshot)
        wb_by_seat = {row["player_id"]: row for row in winner_beliefs}
        for player in snapshot.public.players:
            seat = player.player_id
            known_list = list(base["seats"][seat]["known_tiles"] or ())
            inferred_list: list[str] = []
            if not self.state.finished and seat != HUMAN and seat in wb_by_seat:
                rem_known: dict[str, int] = {}
                for code in known_list:
                    rem_known[code] = rem_known.get(code, 0) + 1
                for code in wb_by_seat[seat].get("certain_tiles") or ():
                    if rem_known.get(code, 0) > 0:
                        rem_known[code] -= 1
                    else:
                        inferred_list.append(code)
            seat_entry = {
                "seat": seat, "score": player.score.value if self.state.finished else 0, "void": player.void_suit.value,
                "won": player.won.value, "win": base["seats"][seat]["win"],
                "known_tiles": known_list,
                "inferred_tiles": inferred_list,
                "hidden": player.concealed_count.value, "river": list(player.river.value),
                "melds": [m.to_dict() for m in player.melds.value],
            }
            if self.state.finished:
                seat_entry["revealed_hand"] = base["seats"][seat]["hand"] or []
                seat_entry["settlement_pattern"] = _settlement_pattern(self.state, seat, session.game.config)
            view["seats"].append(seat_entry)
        strategy = recommend(snapshot, openings=opening, endgame=enumeration)
        snap_dict = snapshot.to_dict()
        known_by_seat = {
            s["seat"]: list(s["known_tiles"]) for s in view["seats"] if s["seat"] != HUMAN
        }
        neural_adv = get_neural_advisor().evaluate(
            self.state,
            session.recorder,
            HUMAN,
            legal,
            snapshot_dict=snap_dict,
            strategy_dict=strategy,
            enumeration=enumeration,
            winner_beliefs=winner_beliefs,
            known_tiles_by_seat=known_by_seat,
        )
        position = Position(view, snap_dict, opening, strategy, session._ground_truth_snapshot(),
                            enumeration=enumeration, winner_beliefs=winner_beliefs, neural_advisor=neural_adv)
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
