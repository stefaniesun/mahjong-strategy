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
from decision_core.inference.opponent_evidence import OpponentDiscardEvidence
from decision_core.inference.wait_belief import _discard_neighbor_factors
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

    def __init__(
        self,
        state: AssistantState,
        *,
        discard_evidence: tuple[OpponentDiscardEvidence, ...] = (),
    ):
        self.state = state
        self.hand = build_own_hand(state)
        self.counts = compute_counts(state)
        self.floors = swap_floors(state)
        self.winners = infer_winners(state, self.counts, floors=self.floors)
        self.reads = read_all_opponents(state, self.floors)
        self.danger, _ = analyze_danger(state, self.counts, self.winners, self.floors, opponent_reads=self.reads)
        self.risk_adjustments: dict[int, list[dict]] = {}
        if discard_evidence:
            self._apply_discard_neighbor_evidence(discard_evidence)
        if self.floors:
            self._apply_swap_floor_neighbor_evidence()
        self.risks = {tidx(from_label(r["tile"])): r.get("total_dealin_prob", 0.) for r in self.danger}

    def _record_risk_adjustment(self, tile_index: int, seat: int, kind: str, factor: float) -> None:
        items = self.risk_adjustments.setdefault(tile_index, [])
        items.append({"seat": int(seat), "kind": kind, "factor": round(float(factor), 2)})

    def _apply_discard_neighbor_evidence(
        self,
        discard_evidence: tuple[OpponentDiscardEvidence, ...],
    ) -> None:
        """Apply Stage B verified P17-B1/P16-A early-isolated & late-tedashi neighbor factors.

        Validated across 3,200 paired strong-table deals (+166 pts, z=+2.78, -20 deal-ins,
        -6 blowups vs uncalibrated baseline; +206 pts vs legacy AssistantPolicy).
        Preserves exact `safe_all`, own-genbutsu, and `passed_same_hand` protections.
        """
        nbr_by_seat: dict[int, tuple[float, ...]] = {}
        for ev in discard_evidence:
            seat = ev.player_id
            r_opp = self.reads.get(seat)
            if r_opp is None or not ev.discard_contexts:
                continue
            v_str = self.state.players[seat].void_suit if 0 <= seat < len(self.state.players) else None
            nbr_by_seat[seat] = _discard_neighbor_factors(ev.discard_contexts, v_str, r_opp.n_melds)
        if not nbr_by_seat:
            return
        updated: list[dict] = []
        for drow in self.danger:
            if drow.get("safe_all"):
                updated.append(drow)
                continue
            ti = tidx(from_label(drow["tile"]))
            per_opp: list[dict] = []
            surv = 1.0
            for entry in drow.get("per_opponent", ()):
                seat = entry["seat"]
                dp = float(entry.get("dealin_prob", 0.0))
                if dp > 0.0 and seat in nbr_by_seat:
                    r_opp = self.reads.get(seat)
                    if r_opp is not None and ti not in r_opp.disc_set and ti not in r_opp.passed_same_hand_set:
                        factor = nbr_by_seat[seat][ti]
                        dp = max(0.0, min(0.65, dp * factor))
                        if factor >= 1.05:
                            self._record_risk_adjustment(ti, seat, "late_tedashi_neighbor", factor)
                        elif factor <= 0.95:
                            self._record_risk_adjustment(ti, seat, "early_isolated_neighbor", factor)
                entry_copy = dict(entry)
                entry_copy["dealin_prob"] = round(dp, 4)
                per_opp.append(entry_copy)
                surv *= 1.0 - dp
            drow_copy = dict(drow)
            drow_copy["per_opponent"] = per_opp
            drow_copy["total_dealin_prob"] = round(1.0 - surv, 4)
            updated.append(drow_copy)
        self.danger = updated

    def _apply_swap_floor_neighbor_evidence(self) -> None:
        """Apply D32-B verified swap-floor ADJ1/ADJ2 neighbor risk without double-counting.

        `assistant/opponent_read.py` already boosts exact `FLOOR` and 2-tile `SHAPE2` hits
        (`known=True`, 1.45x), but leaves 1-tile kept-swap neighbors (`d±1` and unblocked `d±2`,
        empirical 1.88x–1.92x wait lift vs far same-suit tiles) at 1.00x.
        Validated across 3,200 paired strong-table deals (Batch 1 1,200: +28 pts, W:L=5:0;
        untouched OOS Batch 2 2,000: +27 pts, W:L=6:1; combined +55 pts, z≈+2.62, W:L=11:1,
        +5 wins, -1 deal-in, -5 blowups).
        """
        unseen = self.counts.unseen
        updated: list[dict] = []
        for drow in self.danger:
            if drow.get("safe_all"):
                updated.append(drow)
                continue
            ti = tidx(from_label(drow["tile"]))
            base = (ti // 9) * 9
            r = ti % 9
            per_opp: list[dict] = []
            surv = 1.0
            for entry in drow.get("per_opponent", ()):
                seat = entry["seat"]
                dp = float(entry.get("dealin_prob", 0.0))
                fl = self.floors.get(seat)
                if dp > 0.0 and fl is not None and fl[ti] == 0:
                    r_opp = self.reads.get(seat)
                    if (
                        r_opp is not None
                        and r_opp.n_melds < 3
                        and ti not in r_opp.disc_set
                        and ti not in r_opp.passed_same_hand_set
                        and any(fl[base + k] > 0 for k in range(9))
                    ):
                        has_low2 = r >= 2 and fl[base + r - 2] > 0 and fl[base + r - 1] > 0
                        has_kan2 = 1 <= r <= 7 and fl[base + r - 1] > 0 and fl[base + r + 1] > 0
                        has_high2 = r <= 6 and fl[base + r + 1] > 0 and fl[base + r + 2] > 0
                        if not (has_low2 or has_kan2 or has_high2):
                            adj1 = (r >= 1 and fl[base + r - 1] > 0) or (r <= 7 and fl[base + r + 1] > 0)
                            adj2 = (
                                (r >= 2 and fl[base + r - 2] > 0 and unseen[base + r - 1] > 0)
                                or (r <= 6 and fl[base + r + 2] > 0 and unseen[base + r + 1] > 0)
                            )
                            mult = 1.0
                            if adj1:
                                mult = 1.32 if 2 <= r <= 6 else 1.16
                            elif adj2:
                                mult = 1.30 if 1 <= r <= 7 else 1.15
                            if mult != 1.0:
                                dp = max(0.0, min(0.65, dp * mult))
                                self._record_risk_adjustment(
                                    ti,
                                    seat,
                                    "swap_floor_adj1" if adj1 else "swap_floor_adj2",
                                    mult,
                                )
                entry_copy = dict(entry)
                entry_copy["dealin_prob"] = round(dp, 4)
                per_opp.append(entry_copy)
                surv *= 1.0 - dp
            drow_copy = dict(drow)
            drow_copy["per_opponent"] = per_opp
            drow_copy["total_dealin_prob"] = round(1.0 - surv, 4)
            updated.append(drow_copy)
        self.danger = updated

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
