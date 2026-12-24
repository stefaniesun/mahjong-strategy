"""Resolve legal win, kong and pong windows before ranking discards."""

from __future__ import annotations

from assistant.alerts import _best_shanten_after_discard
from assistant.counting import compute_counts
from assistant.danger import analyze_danger
from assistant.known_holdings import swap_floors
from assistant.opponent_read import read_all_opponents
from assistant.own_hand import analyze_own_hand, build_own_hand, copy_hand, fast_shanten_hand, own_void
from assistant.state import AssistantState
from assistant.tactics import advise_kong, advise_pong, advise_win_or_pass
from assistant.tiles import from_label, tidx
from assistant.winner_inference import infer_winners
from decision_core.candidates import ActionCandidate
from engine.fan_calc import WinContext, calculate_fan
from engine.tiles import SUITS, parse_tile


def win_choice(state: AssistantState, win: ActionCandidate, skip: ActionCandidate | None) -> tuple[int, dict]:
    if win.kind in {"self_win", "rob_kong_win"}:
        reason = "自摸，直接胡牌。" if win.kind == "self_win" else "抢杠胡，直接胡牌。"
        return win.action_id, {"action_id": win.action_id, "verdict": "建议直接胡", "summary": reason}
    hand = build_own_hand(state)
    tile = parse_tile(state.pending_discard[1])
    trial = copy_hand(hand)
    trial.add(tile)
    result = calculate_fan(
        trial, WinContext(after_kong=state.pending_after_kong, haidi=state.pending_last_wall),
        state.rule_config,
    )
    detail = {"action_id": win.action_id, "fan": result.fan, "score_per_payer": result.score_per_payer,
              "verdict": "建议直接胡", "summary": ""}
    if skip and result.fan == 0 and state.wall_count >= 24 and len(state.active_opponents()) >= 2:
        reads = read_all_opponents(state, swap_floors(state))
        detail.update(advise_win_or_pass(state, hand, tile, result.fan, result.score_per_payer, reads))
        if detail["verdict"] == "建议弃0番搏大":
            return skip.action_id, detail
    if not detail["summary"]:
        detail["summary"] = f"当前可胡 {result.fan} 番，收 {result.score_per_payer} 分，直接胡牌。"
    return win.action_id, detail


class PlayAnalysis:
    """Compute shared public evidence once for all play options at this node."""

    def __init__(self, state: AssistantState):
        self.state = state
        self.hand = build_own_hand(state)
        self.counts = compute_counts(state)
        self.floors = swap_floors(state)
        self.winners = infer_winners(state, self.counts, floors=self.floors)
        self.reads = read_all_opponents(state, self.floors)
        self.danger, _ = analyze_danger(state, self.counts, self.winners, self.floors, opponent_reads=self.reads)
        self.risks = {tidx(from_label(r["tile"])): r.get("total_dealin_prob", 0.) for r in self.danger}

    def discards(self) -> list[dict]:
        info, _ = analyze_own_hand(
            self.state, self.counts, winners=self.winners, floors=self.floors,
            danger_rows=self.danger, opp_reads=self.reads,
        )
        return info["discard_v2_options"]

    def pong(self, candidate: ActionCandidate) -> dict:
        effective = tuple(max(0, n - sum(w.certain[i] for w in self.winners))
                          for i, n in enumerate(self.counts.unseen))
        advice = advise_pong(
            self.state, self.hand, parse_tile(candidate.action["tile"]), self.state.pending_discard[0],
            effective, self.risks, counts=self.counts, danger_rows=self.danger,
            opp_reads=self.reads, floors=self.floors,
        )
        return {"action_id": candidate.action_id, **advice}

    def kong(self, candidate: ActionCandidate) -> dict:
        tile = parse_tile(candidate.action["tile"])
        kind = candidate.action["kong_kind"]
        void = own_void(self.state)
        void_idx = SUITS.index(void) if void is not None else None
        melds = len(self.hand.melds)
        before = (fast_shanten_hand(self.hand.counts, melds, void_idx) if kind == "exposed"
                  else _best_shanten_after_discard(self.hand, void))
        counts = list(self.hand.counts)
        counts[tile.index] += candidate.extensions["hand_size_delta"]
        after = fast_shanten_hand(counts, melds + candidate.extensions["meld_count_delta"], void_idx)
        advice = advise_kong(
            self.state, self.hand, tile, kind, before, after, self.reads,
            tile_dealin_prob=self.risks.get(tile.index, 0.),
        )
        return {"action_id": candidate.action_id, "before": before, "after": after, **advice}
