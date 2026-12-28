from __future__ import annotations

from dataclasses import dataclass
from math import exp

from decision_core.inference.tile_location import (
    RELATIVE_TO_SLOT,
    _visible_counts,
    compute_swap_floors_by_slot,
)
from decision_core.types import ObservationStatus, PublicGameState, PublicPlayerState
from engine.tiles import SUITS, Tile


@dataclass(frozen=True, slots=True)
class SuitPressure:
    suit: str
    own_count: int
    visible_count: int
    remaining_count: int
    active_void_count: int
    active_non_void_count: int
    release_rate: float
    retention_rate: float
    flush_pressure_by_player: tuple[float, float, float, float]
    attack_value: float
    defense_value: float
    confidence: float

    def to_dict(self) -> dict:
        return {
            "suit": self.suit,
            "own_count": self.own_count,
            "visible_count": self.visible_count,
            "remaining_count": self.remaining_count,
            "active_void_count": self.active_void_count,
            "active_non_void_count": self.active_non_void_count,
            "release_rate": self.release_rate,
            "retention_rate": self.retention_rate,
            "flush_pressure_by_player": list(self.flush_pressure_by_player),
            "attack_value": self.attack_value,
            "defense_value": self.defense_value,
            "confidence": self.confidence,
        }


@dataclass(frozen=True, slots=True)
class SuitPressureTable:
    suits: tuple[SuitPressure, SuitPressure, SuitPressure]

    def get(self, suit: str) -> SuitPressure:
        for item in self.suits:
            if item.suit == suit:
                return item
        raise KeyError(suit)

    def to_dict(self) -> dict[str, dict]:
        return {item.suit: item.to_dict() for item in self.suits}


def _player_discard_events(public: PublicGameState, player: PublicPlayerState) -> list[tuple[str, str | None]]:
    """Chronological `(tile, mode)` discards for `player` from public events (fallback to river)."""
    ev_discards = [
        (e.tile, e.mode)
        for e in public.events
        if e.kind == "discard" and e.player_id == player.player_id and e.tile
    ]
    river = tuple(player.river.value or ()) if player.river.value is not None else ()
    if len(ev_discards) >= len(river):
        return ev_discards
    return [(t, None) for t in river]


def _midgame_flush_pressure(
    public: PublicGameState,
    player: PublicPlayerState,
    suit_code: str,
    *,
    remaining_count: int,
    active_void_count: int,
    table_suit_releases: int,
    table_total_releases: int,
) -> float:
    """Calibrated mid-game flush likelihood combining P01-B (OOS ROC 0.864) and 5 public signals:
      1. Non-void discard asymmetry (excludes early dingque clearings from denominator);
      2. Same-suit meld reinforcement vs cross-suit meld structural cap (preserving active
         non-void ordering above void_suit for downstream hand_structure.suit_distribution);
      3. Pool conservation impossibility (`remaining_count < concealed_count -> 0.0`)
         and abnormal table hoarding when >=2 opponents are void in this suit;
      4. Hand-discarded (`tedashi`) middle tiles (3..7) in the non-target non-void suit;
      5. Early middle-tile release penalty vs mild late terminal-only adjustment penalty.
    """
    if player.relative_position == 0 or bool(player.won.value):
        return 0.5
    void = player.void_suit.value if player.void_suit.status is not ObservationStatus.UNKNOWN else None
    if void == suit_code:
        return 0.05

    concealed = int(player.concealed_count.value or 0) if player.concealed_count.value is not None else 0
    if concealed > 0 and remaining_count < concealed:
        return 0.0

    melds = player.melds.value or ()
    meld_suits = [m.tiles[0][-1] for m in melds if m.tiles]
    m_s = sum(1 for s in meld_suits if s == suit_code)
    m_other = sum(1 for s in meld_suits if s != suit_code)

    discards = _player_discard_events(public, player)
    # Exclude void-suit discards so early dingque clearing never distorts flush reads.
    non_void = [(t, mode) for t, mode in discards if void is None or t[-1] != void]
    target_discards = [(pos, t, mode) for pos, (t, mode) in enumerate(non_void) if t[-1] == suit_code]
    other_discards = [(pos, t, mode) for pos, (t, mode) in enumerate(non_void) if t[-1] != suit_code]

    n_target = len(target_discards)
    n_other = len(other_discards)

    if m_other > 0:
        # Pure suit in `suit_code` is structurally impossible once another suit is melded.
        # Keep a small non-zero value above void_suit (0.05) so downstream suit_distribution
        # still distinguishes active non-void suits from the void suit.
        return max(0.06, min(0.18, 0.12 + 0.025 * min(2, m_s) - 0.015 * min(4, n_target)))

    other_tedashi_mid = sum(
        1 for _, t, mode in other_discards
        if mode == "tedashi" and "3" <= t[0] <= "7"
    )
    target_early_mid = sum(
        1 for pos, t, _ in target_discards
        if pos < 6 and "3" <= t[0] <= "7"
    )
    late_single_terminal = (
        n_target == 1
        and n_other >= 4
        and target_discards[0][0] >= 4
        and target_discards[0][1][0] in {"1", "9"}
    )

    # When void_suit is unknown, discards outside `suit_code` mix two suits (one likely void).
    eff_other = float(n_other) if void is not None else 0.5 * float(n_other)
    other_weight = 0.72 if n_target == 0 else 0.42
    target_pen = 0.25 if late_single_terminal else (0.85 * min(5.0, float(n_target)) + 0.20 * min(2, target_early_mid))
    hoard_bonus = 0.0
    if active_void_count >= 2 and table_total_releases >= 12 and n_target == 0:
        suit_flow_rate = table_suit_releases / float(table_total_releases)
        if suit_flow_rate < 0.18:
            hoard_bonus = 0.28

    logit = (
        -1.15
        + other_weight * min(5.5, eff_other)
        - target_pen
        + 0.95 * min(3.5, float(m_s))
        + 0.18 * min(3, other_tedashi_mid)
        + hoard_bonus
    )
    return max(0.0, min(0.98, _sigmoid(logit)))


def infer_suit_pressure(public: PublicGameState) -> SuitPressureTable:
    own = next(player for player in public.players if player.relative_position == 0)
    active = [player for player in public.players if not bool(player.won.value)]
    table_total_releases = sum(
        len(player.river.value or ())
        for player in public.players
        if player.river.value is not None
    )
    pressures: list[SuitPressure] = []
    discards_by_player = {
        player.player_id: _player_discards(public, player)
        for player in public.players
    }
    meld_suits_by_player = {
        player.player_id: tuple(
            meld.tiles[0][-1]
            for meld in (player.melds.value or ())
            if meld.tiles
        )
        for player in public.players
    }
    swap_floors = compute_swap_floors_by_slot(public)
    vis_counts = _visible_counts(public)
    for suit_idx, suit in enumerate(SUITS):
        suit_code = suit.value
        s_base = suit_idx * 9
        own_count = _player_suit_count(own, suit_code)
        visible_count = sum(vis_counts[s_base : s_base + 9])
        remaining_count = max(0, 36 - visible_count)
        active_void_count = sum(
            player.void_suit.value == suit_code
            for player in active
            if player.void_suit.status is not ObservationStatus.UNKNOWN
        )
        active_non_void_count = len(active) - active_void_count
        table_suit_releases = sum(
            sum(tile[-1] == suit_code for tile in (player.river.value or ()))
            for player in public.players
            if player.river.value is not None
        )
        release_rates: list[float] = []
        retention: list[float] = []
        player_pressure: list[float] = []
        for player in public.players:
            discards = discards_by_player[player.player_id]
            total = len(discards)
            releases = sum(tile[-1] == suit_code for tile in discards)
            release_rate = releases / total if total else 0.0
            release_rates.append(release_rate)
            retention.append(1.0 - release_rate if total else 0.5)
            player_slot = RELATIVE_TO_SLOT.get(player.relative_position)
            other_swap_suit = sum(
                sum(vec[s_base : s_base + 9])
                for sl, vec in swap_floors.items()
                if sl != player_slot
            )
            player_available = max(0, remaining_count - other_swap_suit)
            pressure = _midgame_flush_pressure(
                public,
                player,
                suit_code,
                remaining_count=player_available,
                active_void_count=active_void_count,
                table_suit_releases=table_suit_releases,
                table_total_releases=table_total_releases,
            )
            player_pressure.append(pressure)
        release_rate = (sum(release_rates) - release_rates[own.player_id]) / 3.0
        retention_rate = (sum(retention) - retention[own.player_id]) / 3.0
        attack_value = max(0.0, min(1.0, (own_count / 14.0) * (remaining_count / 36.0)))
        defense_value = max(
            0.0,
            min(1.0, (active_void_count / 3.0) * 0.6 + release_rate * 0.4),
        )
        pressures.append(
            SuitPressure(
                suit=suit_code,
                own_count=own_count,
                visible_count=visible_count,
                remaining_count=remaining_count,
                active_void_count=active_void_count,
                active_non_void_count=active_non_void_count,
                release_rate=release_rate,
                retention_rate=retention_rate,
                flush_pressure_by_player=tuple(player_pressure),
                attack_value=attack_value,
                defense_value=defense_value,
                confidence=1.0,
            )
        )
    return SuitPressureTable(tuple(pressures))


def _player_discards(public: PublicGameState, player: PublicPlayerState) -> tuple[str, ...]:
    """Return full chronological discards for a player, recovering claimed tiles from events."""
    river = tuple(player.river.value or ()) if player.river.value is not None else ()
    history = tuple(
        event.tile
        for event in public.events
        if event.kind == "discard"
        and event.player_id == player.player_id
        and event.tile
        and event.sequence is not None
    )
    return history if len(history) >= len(river) else river


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + exp(-max(-20.0, min(20.0, x))))


def _compute_player_flush_pressure(
    *,
    player: PublicPlayerState,
    suit_code: str,
    void_suit: str | None,
    discards: tuple[str, ...],
    meld_suits: tuple[str, ...],
) -> float:
    """Estimate single-suit flush concentration from non-void discards and exposed melds.

    Uses only leak-free public facts:
    1. Void-suit discards are excluded from the flush denominator so clearing a void suit
       never triggers false pure-suit pressure, while dumping the other non-void suit
       immediately after clearing void (including deceptive dingque) is detected sharply.
    2. Exposed melds in another suit rule out pure suit (capped low while keeping non-void
       ordering above the void suit for downstream suit_distribution).
    3. Exposed melds concentrated in `suit_code` add strong evidence for `suit_code`.
    """
    if player.relative_position == 0 or bool(player.won.value):
        return 0.5
    if void_suit == suit_code:
        return 0.05

    nv_s = sum(1 for tile in discards if tile[-1] == suit_code)
    nv_other = sum(
        1
        for tile in discards
        if tile[-1] != suit_code and (void_suit is None or tile[-1] != void_suit)
    )
    m_s = sum(1 for ms in meld_suits if ms == suit_code)
    m_other = sum(1 for ms in meld_suits if ms != suit_code)

    if m_other > 0:
        # Pure suit in `suit_code` is structurally impossible once another suit is melded.
        # Keep a small non-zero value above void_suit (0.05) so downstream suit_distribution
        # still distinguishes active non-void suits from the void suit.
        return max(0.06, min(0.18, 0.12 + 0.025 * min(2, m_s) - 0.015 * min(4, nv_s)))

    # When void_suit is unknown, discards outside `suit_code` mix two suits (one likely void).
    eff_other = float(nv_other) if void_suit is not None else 0.5 * float(nv_other)
    other_weight = 0.72 if nv_s == 0 else 0.42
    logit = (
        -1.15
        + other_weight * min(5.5, eff_other)
        - 0.85 * min(5.0, float(nv_s))
        + 0.95 * min(3.5, float(m_s))
    )
    return max(0.0, min(1.0, _sigmoid(logit)))


def _player_suit_count(player: PublicPlayerState, suit: str) -> int:
    if player.concealed_hand.status is ObservationStatus.UNKNOWN or player.concealed_hand.value is None:
        return 0
    return sum(tile[-1] == suit for tile in player.concealed_hand.value)


def _visible_suit_count(public: PublicGameState, suit: str) -> int:
    total = 0
    for player in public.players:
        if player.concealed_hand.status is ObservationStatus.OBSERVED and player.concealed_hand.value is not None:
            total += sum(tile[-1] == suit for tile in player.concealed_hand.value)
        if player.river.value is not None:
            total += sum(tile[-1] == suit for tile in player.river.value)
        if player.melds.value is not None:
            total += sum(tile[-1] == suit for meld in player.melds.value for tile in meld.tiles)
    return total
