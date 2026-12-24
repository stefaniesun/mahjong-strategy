from __future__ import annotations

from math import prod
from typing import Mapping

from decision_core.candidates import (
    DefenseEffect,
    FutureEffect,
    HandShapeDelta,
    ScoreEffect,
    build_candidate_table,
)
from decision_core.contract import DecisionContract, decision_contract_v1
from decision_core.inference.tile_location import TileLocationBelief
from decision_core.inference.own_hand import analyze_shape, observed_hand
from decision_core.inference.wait_belief import OpponentWaitBelief
from decision_core.types import DecisionSnapshot, ObservationStatus, PublicGameState
from engine.hand import Hand
from engine.tiles import SUITS, Tile, parse_tile


def build_discard_candidate_table(
    public: PublicGameState,
    *,
    tile_locations: tuple[TileLocationBelief, ...] = (),
    opponent_waits: tuple[OpponentWaitBelief, ...] = (),
    contract: DecisionContract | None = None,
):
    """Build action-conditioned features for legal discard actions.

    This reference implementation intentionally keeps the components separate.
    A later evaluator may combine them into EV, but no policy receives a hidden
    opaque score from this module.
    """

    contract = contract or decision_contract_v1()
    if public.legal_actions.status is ObservationStatus.UNKNOWN or public.legal_actions.value is None:
        return build_candidate_table((), contract=contract)
    own = next(player for player in public.players if player.relative_position == 0)
    if own.concealed_hand.status is ObservationStatus.UNKNOWN or own.concealed_hand.value is None:
        return build_candidate_table(public.legal_actions.value, contract=contract)
    hand = observed_hand(own)
    own_void = None
    if own.void_suit.status is not ObservationStatus.UNKNOWN and own.void_suit.value is not None:
        own_void = next(suit for suit in SUITS if suit.value == own.void_suit.value)
    pre_shanten, _ = analyze_shape(hand, own_void)
    location_by_index = {item.tile_index: item for item in tile_locations}
    # The posterior may not exactly match the wall size after a bounded
    # propagation pass. Normalize by its own mass, not by all 108 tiles.
    wall_mass = {
        item.tile_index: item.unresolved_count * item.probabilities["wall"]
        for item in tile_locations
    }
    total_wall_mass = sum(wall_mass.values())
    shape: dict[int, HandShapeDelta] = {}
    defense: dict[int, DefenseEffect] = {}
    future: dict[int, FutureEffect] = {}
    extensions: dict[int, dict[str, object]] = {}
    for action in public.legal_actions.value:
        action_id = _action_id(action)
        extensions[action_id] = _action_extensions(action, public)
        if action.get("kind") != "discard" or action.get("tile") is None:
            continue
        tile = parse_tile(str(action["tile"]))
        if hand.count(tile) <= 0:
            continue
        trial = Hand(counts=list(hand.counts), melds=list(hand.melds))
        trial.remove(tile)
        post_shanten, useful = analyze_shape(trial, own_void)
        extensions[action_id]["useful_tiles"] = list(useful)
        # A concealed triplet is a future kong resource.  The discard table
        # must expose that consequence explicitly so a policy can compare it
        # with the extra shape outs reported by the legacy EV scorer.
        count_before = hand.count(tile)
        if count_before == 3:
            location = location_by_index.get(tile.index)
            unresolved = int(location.unresolved_count) if location is not None else 0
            wall_probability = (
                float(location.probabilities.get("wall", 0.0))
                if location is not None else 0.0
            )
            extensions[action_id].update(
                {
                    "breaks_concealed_triplet": True,
                    "triplet_count_before": count_before,
                    "kong_fourth_unresolved": unresolved,
                    "kong_fourth_wall_probability": wall_probability,
                    "kong_fourth_expected_wall_copies": unresolved * wall_probability,
                }
            )
        useful_indices = [parse_tile(text).index for text in useful]
        useful_live = sum(
            location_by_index[index].unresolved_count
            for index in useful_indices if index in location_by_index
        ) if location_by_index else None
        shape[action_id] = HandShapeDelta(
            pre_shanten=pre_shanten,
            post_shanten=post_shanten,
            useful_live_count=float(useful_live) if useful_live is not None else None,
            keeps_ting=post_shanten == 0 and bool(useful),
        )
        opponent_probs = tuple(
            max(0.0, min(1.0, wait.tile_probabilities[tile.index]))
            for wait in opponent_waits
        )
        defense[action_id] = DefenseEffect(
            safe_against_all=all(probability == 0.0 for probability in opponent_probs),
            max_dealin_probability=max(opponent_probs, default=0.0),
            multi_ron_probability=1.0 - prod(1.0 - probability for probability in opponent_probs),
            opponent_probabilities=opponent_probs,
        )
        wall_probability = None
        if public.wall_count.value == 0:
            wall_probability = 0.0
        elif public.wall_count.value is not None and total_wall_mass > 0:
            useful_mass = sum(wall_mass.get(index, 0.0) for index in useful_indices)
            wall_probability = min(1.0, useful_mass / total_wall_mass)
        future[action_id] = FutureEffect(
            wall_draw_probability=wall_probability,
            active_player_change=0,
            pattern_preservation={"void_suit": 1.0 if own_void is None or tile.suit is not own_void else 0.0},
        )
    return build_candidate_table(
        public.legal_actions.value,
        contract=contract,
        hand_shape_by_action=shape,
        defense_by_action=defense,
        score_by_action={action_id: ScoreEffect(None, None) for action_id in shape},
        future_by_action=future,
        extensions_by_action=extensions,
    )


def _action_extensions(action: Mapping[str, object], public: PublicGameState) -> dict[str, object]:
    """Return typed, action-specific consequences without collapsing them to EV.

    The common candidate components remain comparable across action kinds. This
    extension map carries consequences that only make sense for one route,
    such as a replacement draw after a kong or pass-hu locking. New rules can
    add keys here while preserving existing candidate fields and action ids.
    """

    kind = str(action.get("kind", ""))
    active_players = sum(not bool(player.won.value) for player in public.players)
    extension: dict[str, object] = {
        "action_kind": kind,
        "terminal": kind in {"win", "self_win", "rob_kong_win"},
        "active_players_before": active_players,
        "active_players_after": active_players,
        "hand_size_delta": 0,
        "meld_count_delta": 0,
        "requires_replacement_draw": False,
        "requires_response_window": False,
        "pass_hu_lock": False,
    }
    if kind == "discard":
        extension.update({"hand_size_delta": -1, "active_player_after": "next"})
    elif kind == "draw":
        extension.update({"hand_size_delta": 1, "active_player_after": "self"})
    elif kind == "pong":
        extension.update(
            {
                "hand_size_delta": -2,
                "meld_count_delta": 1,
                "consumes_pending_discard": True,
                "active_player_after": "self",
            }
        )
    elif kind == "kong":
        kong_kind = str(action.get("kong_kind", ""))
        concealed_delta = {"exposed": -3, "concealed": -4, "added": -1}.get(kong_kind, 0)
        extension.update(
            {
                "kong_kind": kong_kind,
                "hand_size_delta": concealed_delta,
                "meld_count_delta": 1 if kong_kind in {"exposed", "concealed"} else 0,
                "requires_replacement_draw": True,
                "active_player_after": "self",
                "requires_response_window": kong_kind == "added",
                "rob_kong_window": kong_kind == "added",
                "kong_income": _kong_income(public, kong_kind, action.get("tile")),
            }
        )
    elif kind in {"win", "self_win", "rob_kong_win"}:
        extension.update(
            {
                "winner_transition": "self",
                "requires_hand_score_evaluation": True,
                "active_players_after": max(0, active_players - 1),
            }
        )
    elif kind == "pass":
        extension.update(
            {
                "pass_hu_lock": _has_pending_win(public),
                "active_player_after": "pending",
            }
        )
    elif kind == "swap_three":
        extension.update(
            {
                "selection_count": len(action.get("tiles", ())),
                "suit": _tile_suit(action.get("tiles", ())),
                "active_player_after": "phase",
            }
        )
    elif kind == "declare_void":
        extension.update({"void_suit": action.get("suit"), "active_player_after": "phase"})
    return extension


def _has_pending_win(public: PublicGameState) -> bool:
    return any(action["kind"] in {"win", "rob_kong_win"} for action in public.legal_actions.value or ())


def _tile_suit(tiles: object) -> str | None:
    if not isinstance(tiles, (tuple, list)) or not tiles:
        return None
    text = str(tiles[0])
    return text[-1:] or None


def _kong_income(public: PublicGameState, kong_kind: str, tile: object) -> dict[str, int]:
    config = public.rule_config.value if public.rule_config.value is not None else {}
    if not isinstance(config, Mapping):
        return {"min": 0, "max": 0, "payer_count": 0}
    base_score = int(config.get("base_score", 1) or 1)
    active_opponents = sum(
        not bool(player.won.value)
        for player in public.players
        if player.relative_position != 0
    )
    if kong_kind == "exposed":
        # The discarder alone pays an exposed kong.
        return {"min": base_score * 2, "max": base_score * 2, "payer_count": 1}
    if kong_kind == "concealed":
        amount = base_score * 2 * active_opponents
        return {"min": amount, "max": amount, "payer_count": active_opponents}
    # Only the actor can distinguish an immediate upgrade from a delayed one.
    turn = public.own_turn.value or {}
    if "last_drawn" in turn:
        key = "ming_gang_each" if turn["last_drawn"] == tile else "buji_gang_each"
        amount = base_score * int(config.get(key, 0)) * active_opponents
        return {"min": amount, "max": amount, "payer_count": active_opponents}
    minimum = base_score * int(config.get("buji_gang_each", 0) or 0) * active_opponents
    maximum = base_score * int(config.get("ming_gang_each", 0) or 0) * active_opponents
    return {"min": minimum, "max": maximum, "payer_count": active_opponents}


def _action_id(action: Mapping[str, object]) -> int:
    from state.action_space import action_to_index

    return action_to_index({key: value for key, value in action.items() if key not in {"conditionally_legal", "depends_on"}})
