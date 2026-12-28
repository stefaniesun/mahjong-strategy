from __future__ import annotations

from dataclasses import dataclass, replace
from math import floor
from typing import Any

from decision_core.candidates import ActionCandidate, CandidateTable
from decision_core.inference.endgame import EndgameAnalysis
from decision_core.inference.own_hand import OwnHandStructure, OwnHandTypeBelief
from decision_core.inference.suit_pressure import SuitPressureTable
from decision_core.strategy_context import StrategyContext
from decision_core.types import DecisionSnapshot


@dataclass(frozen=True, slots=True)
class BigHandRoute:
    route: str
    probability: float
    expected_fan: float
    completion_probability: float
    speed_value: float
    risk_penalty: float
    score_value: float
    reasons: tuple[str, ...]
    expected_score: float = 0.0
    single_way: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "route": self.route,
            "probability": self.probability,
            "expected_fan": self.expected_fan,
            "completion_probability": self.completion_probability,
            "speed_value": self.speed_value,
            "risk_penalty": self.risk_penalty,
            "score_value": self.score_value,
            "reasons": list(self.reasons),
            "expected_score": self.expected_score,
            "single_way": self.single_way,
        }


@dataclass(frozen=True, slots=True)
class BigHandDecision:
    recommended_mode: str
    recommended_route: str
    confidence: float
    routes: tuple[BigHandRoute, ...]
    recommended_action_ids: tuple[int, ...]
    reasons: tuple[str, ...]
    single_way: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "recommended_mode": self.recommended_mode,
            "recommended_route": self.recommended_route,
            "confidence": self.confidence,
            "routes": [route.to_dict() for route in self.routes],
            "recommended_action_ids": list(self.recommended_action_ids),
            "reasons": list(self.reasons),
            "single_way": self.single_way,
        }


def simulate_big_hand_assist(snapshot: DecisionSnapshot) -> BigHandDecision:
    """Simulate route-level big-hand assistance from one decision snapshot.

    The result exposes route components separately. It is a transparent
    strategy view for review and shadow evaluation. It does not replace a
    learned policy or exact score search.
    """

    own_hand = snapshot.derived.get("own_hand_structure")
    own_type = snapshot.derived.get("own_hand_type")
    pressure = snapshot.derived.get("suit_pressure")
    strategy = snapshot.derived.get("strategy_context")
    endgame = snapshot.derived.get("endgame_analysis")
    table = snapshot.candidates.get("table")
    if not isinstance(own_hand, OwnHandStructure) or not isinstance(own_type, OwnHandTypeBelief):
        return BigHandDecision(
            recommended_mode="unknown",
            recommended_route="unknown",
            confidence=0.0,
            routes=(),
            recommended_action_ids=(),
            reasons=("own hand is unavailable",),
        )
    if not isinstance(pressure, SuitPressureTable):
        return BigHandDecision(
            recommended_mode="unknown",
            recommended_route="unknown",
            confidence=0.0,
            routes=(),
            recommended_action_ids=(),
            reasons=("suit pressure is unavailable",),
        )
    strategy = strategy if isinstance(strategy, StrategyContext) else None
    endgame = endgame if isinstance(endgame, EndgameAnalysis) else None
    risk = strategy.deal_in_risk if strategy is not None else 0.0
    if endgame is not None:
        risk = max(risk, endgame.max_wait_tile_risk, endgame.multi_ron_risk)
    horizon = 1.0 - (endgame.wall_count / 108.0) if endgame is not None else 0.0
    rule_cfg = snapshot.public.rule_config.value if snapshot.public.rule_config.value is not None else {}
    max_fan = float(rule_cfg.get("max_fan", 3) if isinstance(rule_cfg, dict) else 3)
    base_score = float(rule_cfg.get("base_score", 1) if isinstance(rule_cfg, dict) else 1)
    base_score = max(1.0, base_score)
    pure_suit_fan = min(max_fan, 2.5)
    seven_pairs_fan = min(max_fan, 2.0)
    all_triplets_fan = min(max_fan, 1.2)
    active_opponents = sum(
        not bool(player.won.value)
        for player in snapshot.public.players
        if player.relative_position != 0
    )
    self_draw_mode = rule_cfg.get("self_draw_mode", "add_di") if isinstance(rule_cfg, dict) else "add_di"

    def score_for_fan(fan: float) -> float:
        """Interpolate the engine's integer fan scores for a route estimate."""
        capped = min(max_fan, max(0.0, fan))
        low = floor(capped)
        high = min(int(max_fan), low + 1)
        fraction = capped - low
        return base_score * ((2.0 ** low) + fraction * ((2.0 ** high) - (2.0 ** low)))

    def expected_payout(expected_fan: float) -> float:
        """Expected points for one completed route, before completion probability.

        Fan is converted through the actual exponential score rule. The route
        does not assume every win is a self-draw, so a conservative blend of a
        discard win and a self-draw is used. This keeps a high-fan route's
        value visible without letting a small probability dominate by itself.
        """
        fan = min(max_fan, max(0.0, expected_fan))
        ron_score = score_for_fan(fan)
        if self_draw_mode == "add_fan" and fan < max_fan:
            tsumo_score = score_for_fan(min(max_fan, fan + 1.0))
        else:
            # add_di mode always adds one base score. At the cap, add_fan
            # follows the engine and also falls back to the extra base score.
            tsumo_score = ron_score + base_score
        ron_weight = 0.65
        tsumo_weight = 1.0 - ron_weight
        return ron_score * ron_weight + tsumo_score * tsumo_weight * max(1, active_opponents)

    def route_suit_total(suit: str) -> int:
        own = next(player for player in snapshot.public.players if player.relative_position == 0)
        concealed = sum(tile.endswith(suit) for tile in (own.concealed_hand.value or ()))
        exposed = sum(
            tile.endswith(suit)
            for meld in (own.melds.value or ())
            for tile in meld.tiles
        )
        return concealed + exposed

    def supply_multiplier(item, own_total: int) -> tuple[float, float]:
        # Competition & remaining-supply adjustment:
        # 1) Active opponents NOT voiding this suit compete for its tiles (4-way contested
        #    suits suffer heavy discount; 2-way / true single-way suits get a supply boost).
        # 2) Depletion reduces completion probability instead of rewarding past releases:
        #    compare remaining_count against the maximum possible unseen pool (36 - own_total).
        competitors = max(0, item.active_non_void_count - 1)
        f_comp = (1.18, 1.06, 0.90, 0.72)[min(3, competitors)]
        cap = max(1, 36 - own_total)
        live_ratio = min(1.0, max(0.0, item.remaining_count / cap))
        f_live = max(0.45, min(1.0, live_ratio / 0.75))
        need = max(0, 14 - own_total)
        k = min(1.0, max(0.0, (need - 1) / 3.0))
        mult = 1.0 + k * (f_comp * f_live - 1.0)
        return max(0.45, min(1.25, mult)), live_ratio

    routes: list[BigHandRoute] = []
    live_ratios: dict[str, float] = {}
    for index, suit in enumerate(("W", "T", "B")):
        item = pressure.get(suit)
        own_total = route_suit_total(suit)
        mult, live_ratio = supply_multiplier(item, own_total)
        live_ratios[suit] = live_ratio
        probability = own_type.pure_suit[index]
        completion = min(0.98, own_type.completion_probability * probability * mult)
        payout = expected_payout(pure_suit_fan)
        expected_score = completion * payout
        # SuitPressure.defense_value is high when a suit is heavily voided/discarded (safe).
        # Therefore suit danger scales with (1 - defense_value), not +defense_value.
        suit_danger = max(0.0, min(1.0, 1.0 - item.defense_value))
        routes.append(
            BigHandRoute(
                route=f"pure_suit_{suit}",
                probability=probability,
                expected_fan=pure_suit_fan,
                completion_probability=completion,
                speed_value=completion * (1.0 - 0.45 * horizon),
                risk_penalty=risk * (1.0 + 0.35 * suit_danger),
                score_value=expected_score - risk * 0.7,
                reasons=_suit_reasons(own_hand, item, suit, own_total),
                expected_score=expected_score,
            )
        )
    ordinary_completion = own_type.completion_probability * own_type.ordinary_fast_win
    ordinary_score = ordinary_completion * expected_payout(0.6)
    routes.extend(
        [
            BigHandRoute(
                route="seven_pairs",
                probability=own_type.seven_pairs,
                expected_fan=seven_pairs_fan,
                completion_probability=own_type.completion_probability * own_type.seven_pairs,
                speed_value=own_type.completion_probability * own_type.seven_pairs * 0.9,
                risk_penalty=risk,
                score_value=(own_type.completion_probability * own_type.seven_pairs * expected_payout(seven_pairs_fan)) - risk * 0.55,
                reasons=(f"pair_count={own_hand.pair_count}",),
                expected_score=own_type.completion_probability * own_type.seven_pairs * expected_payout(seven_pairs_fan),
            ),
            BigHandRoute(
                route="all_triplets",
                probability=own_type.all_triplets,
                expected_fan=all_triplets_fan,
                completion_probability=own_type.completion_probability * own_type.all_triplets,
                speed_value=own_type.completion_probability * own_type.all_triplets * 0.75,
                risk_penalty=risk,
                score_value=(own_type.completion_probability * own_type.all_triplets * expected_payout(all_triplets_fan)) - risk * 0.6,
                reasons=(f"triplet_count={own_hand.triplet_count}",),
                expected_score=own_type.completion_probability * own_type.all_triplets * expected_payout(all_triplets_fan),
            ),
            BigHandRoute(
                route="ordinary_fast_win",
                probability=own_type.ordinary_fast_win,
                expected_fan=0.6,
                completion_probability=own_type.completion_probability * own_type.ordinary_fast_win,
                speed_value=own_type.completion_probability * own_type.ordinary_fast_win,
                risk_penalty=risk * 0.75,
                score_value=ordinary_score - risk * 0.35,
                reasons=(f"shanten={own_hand.shanten}", f"useful_tiles={len(own_hand.useful_tiles)}"),
                expected_score=ordinary_score,
            ),
        ]
    )
    best_big = max(routes[:-1], key=lambda route: route.score_value)
    fast = routes[-1]
    other_big = max((route for route in routes[:-1] if route is not best_big), key=lambda route: route.score_value, default=None)
    target_suit = best_big.route[-1] if best_big.route.startswith("pure_suit_") else None
    route_total = route_suit_total(target_suit) if target_suit else 0
    route_void_count = pressure.get(target_suit).active_void_count if target_suit else 0
    route_live_ratio = live_ratios.get(target_suit, 1.0) if target_suit else 1.0
    route_has_feed = route_void_count >= 2
    # Do not lock single_way into a 4-way contested (0 void opponents) or heavily depleted
    # suit (<45% remaining supply) unless the hand is already nearly pure (>=12 tiles).
    supply_ok = (route_total >= 12) or (route_void_count >= 1 and route_live_ratio >= 0.45)
    single_way = bool(
        best_big.route.startswith("pure_suit_")
        and supply_ok
        and (route_total >= 10 or (route_total >= 9 and route_has_feed))
        and best_big.completion_probability >= (0.15 if route_total == 9 else 0.08)
        and best_big.score_value >= fast.score_value + (0.15 if route_total == 9 else 0.08)
        and (other_big is None or best_big.score_value >= other_big.score_value + 0.10)
    )
    # Mark the selected route explicitly so the review surface can distinguish
    # a genuinely one-way big-hand route from a merely high prior.
    if best_big.route.startswith("pure_suit_"):
        best_big = replace(best_big, single_way=single_way)
        routes = [best_big if item.route == best_big.route else item for item in routes]
    if single_way:
        mode = "pursue_big_hand"
        route = best_big.route
        reasons = ("single_way_big_hand", "expected payout exceeds fast-win value") + best_big.reasons
    elif strategy is not None and strategy.recommended_mode == "defense":
        mode = "defense"
        route = "defense_fallback"
        reasons = ("table strategy context prefers defense", f"deal_in_risk={risk:.3f}")
    elif best_big.score_value > fast.score_value + 0.12 and best_big.completion_probability >= 0.12:
        mode = "pursue_big_hand"
        route = best_big.route
        reasons = ("big-hand route exceeds fast-win value",) + best_big.reasons
    elif fast.speed_value >= best_big.speed_value + 0.08:
        mode = "switch_fast_win"
        route = fast.route
        reasons = ("fast-win completion and speed lead",) + fast.reasons
    else:
        mode = "balanced"
        route = best_big.route if best_big.score_value >= fast.score_value else fast.route
        reasons = ("big-hand and fast-win values are close",)
    action_ids = _recommend_actions(table, route, own_hand, preserve_route=single_way)
    if action_ids and route == "ordinary_fast_win":
        reasons = ("fast_win_draw_risk",) + reasons
    if action_ids and own_hand.void_tile_count and own_hand.void_suit:
        first = table.by_action_id(action_ids[0])
        if first.action["tile"].endswith(own_hand.void_suit):
            reasons = ("clear_void_first",) + reasons
    confidence = min(
        0.95,
        0.35
        + abs(best_big.score_value - fast.score_value)
        + (strategy.mode_confidence * 0.25 if strategy is not None else 0.0),
    )
    return BigHandDecision(
        recommended_mode=mode,
        recommended_route=route,
        confidence=confidence,
        routes=tuple(sorted(routes, key=lambda item: item.route)),
        recommended_action_ids=action_ids,
        reasons=tuple(reasons),
        single_way=single_way,
    )


def _suit_reasons(own: OwnHandStructure, pressure, suit: str, route_total: int) -> tuple[str, ...]:
    count = own.suit_counts[{"W": 0, "T": 1, "B": 2}[suit]]
    return (
        f"concealed_suit_count={count}",
        f"route_suit_total={route_total}",
        f"remaining_supply={pressure.remaining_count}",
        f"active_void_count={pressure.active_void_count}",
        f"attack_value={pressure.attack_value:.3f}",
    )


def _recommend_actions(
    table: CandidateTable | None,
    route: str,
    own: OwnHandStructure,
    *,
    preserve_route: bool = False,
) -> tuple[int, ...]:
    if not isinstance(table, CandidateTable):
        return ()
    discard_candidates = [candidate for candidate in table.candidates if candidate.kind == "discard"]
    if not discard_candidates:
        return ()
    # Follow the established discard_v2 policy on all routes. This is a
    # recommendation filter only: the full table remains available for review.
    if own.void_suit and own.void_tile_count:
        void_discards = [c for c in discard_candidates if c.action["tile"].endswith(own.void_suit)]
        if void_discards:
            discard_candidates = void_discards
    if preserve_route and route.startswith("pure_suit_"):
        target = route[-1]
        route_preserving = [c for c in discard_candidates if not str(c.action.get("tile", "")).endswith(target)]
        # A high-confidence single-way route must keep its target suit when
        # there is any legal off-suit discard. This is a route constraint,
        # while the remaining candidates are still ranked by shape and risk.
        if route_preserving:
            discard_candidates = route_preserving

    def rank(candidate: ActionCandidate) -> tuple[float, float, float, int]:
        post_shanten = candidate.hand_shape.post_shanten
        distance = float(post_shanten if post_shanten is not None else 8)
        useful = candidate.hand_shape.useful_live_count or 0.0
        risk = candidate.defense.multi_ron_probability or 0.0
        if route == "ordinary_fast_win":
            # At equal shanten a tiny risk difference must not override the
            # entire improvement distribution. Keep the existing risk weight.
            draw = candidate.future.wall_draw_probability or 0.0
            return (-distance, draw - 2.0 * risk, useful, -candidate.action_id)
        if preserve_route and route.startswith("pure_suit_"):
            # A single-way route already decided the target suit. Within that
            # suit constraint, keep the widest live wait and its draw/risk
            # balance instead of letting low risk alone choose a narrow wait.
            draw = candidate.future.wall_draw_probability or 0.0
            return (-distance, draw - 2.0 * risk, useful, -candidate.action_id)
        tile = str(candidate.action.get("tile", ""))
        route_penalty = 0.0
        if route.startswith("pure_suit_"):
            target = route[-1]
            if tile.endswith(target):
                route_penalty += 0.5
        if route == "seven_pairs" and tile in own.singleton_tiles:
            route_penalty -= 0.1
        return (
            -(distance + risk * 2.0 + route_penalty),
            0.0,
            useful,
            -candidate.action_id,
        )
    ranked = sorted(discard_candidates, key=rank, reverse=True)
    return tuple(candidate.action_id for candidate in ranked[:3])
