"""Opening costs stay in their native units and ranking order."""

from assistant.state import AssistantState
from assistant.swap_v2 import score_swap_candidates_v2
from assistant.void_v3 import score_void_candidates_v3
from decision_core.candidates import ActionCandidate
from engine.hand import Hand


def opening_scores(state: AssistantState, candidates: list[ActionCandidate]) -> list[dict]:
    counts = Hand.from_strings(list(state.own_hand)).counts
    dealer = state.dealer == state.perspective
    direction = state.swap_direction
    if state.phase == "swap_three":
        legal = {tuple(sorted(c.action["tiles"])): c.action_id for c in candidates}
        scores = score_swap_candidates_v2(
            counts, is_dealer=dealer, swap_direction=direction,
            receiver_is_dealer=direction is not None and (state.perspective - direction) % 4 == state.dealer,
            exact_live=True,
        )
        keys = ("total_cost", "self_cost", "gift_cost", "gift_shape", "exp_shanten",
                "exp_void_cnt", "exp_flush_rate", "exp_jam_rate")
        pairs = ((legal.get(tuple(sorted(s["tiles"]))), s) for s in scores)
    else:
        legal = {c.action["suit"]: c.action_id for c in candidates}
        scores = score_void_candidates_v3(
            counts, is_dealer=dealer, swap_direction=direction,
            swap_out_suit=state.swap.given[0][-1] if state.swap else None,
            swap_in_suit=state.swap.received[0][-1] if state.swap else None,
        )
        keys = ("total_cost", "base_cost", "ctx_cost", "ctx_note", "void_cnt", "live", "shanten")
        pairs = ((legal.get(s["suit_code"]), s) for s in scores)
    return [{"action_id": aid, **{key: score[key] for key in keys}}
            for aid, score in pairs if aid is not None]
