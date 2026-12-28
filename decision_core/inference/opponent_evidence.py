from __future__ import annotations

from dataclasses import dataclass

from decision_core.types import ObservationStatus, PublicEvent, PublicGameState, PublicPlayerState
from engine.tiles import SUITS


@dataclass(frozen=True, slots=True)
class DiscardEventContext:
    """Per-discard public context observed at the moment an opponent released a tile.

    Built strictly from public events and visible table facts (zero hidden-state leakage).
    Covers both still-playing and already-won opponents so historical river evidence can
    weight concealed-hand hypotheses across all seats.
    """

    tile_index: int
    tile: str
    turn_rank: int
    recency: float
    sequence: int | None = None
    mode: str | None = None
    prior_visible_count: int = 0
    suji_partner_visible: bool = False
    claimed_by_meld: bool = False

    def to_dict(self) -> dict:
        return {
            "tile_index": self.tile_index,
            "tile": self.tile,
            "turn_rank": self.turn_rank,
            "recency": self.recency,
            "sequence": self.sequence,
            "mode": self.mode,
            "prior_visible_count": self.prior_visible_count,
            "suji_partner_visible": self.suji_partner_visible,
            "claimed_by_meld": self.claimed_by_meld,
        }


@dataclass(frozen=True, slots=True)
class OpponentDiscardEvidence:
    player_id: int
    relative_position: int
    discard_count: int
    suit_counts: tuple[int, int, int]
    suit_release_rates: tuple[float, float, float]
    suit_retention_rates: tuple[float, float, float]
    early_suit_retention: tuple[float, float, float]
    late_release_suit: int | None
    repeated_tile_count: int
    evidence: tuple[str, ...]
    confidence: float
    tedashi_count: int = 0
    tsumogiri_count: int = 0
    mode_observation_count: int = 0
    wait_change_signal: float = 0.0
    tile_discard_counts: tuple[int, ...] = (0,) * 27
    discard_contexts: tuple[DiscardEventContext, ...] = ()
    passed_since_tedashi: tuple[str, ...] = ()

    def to_dict(self) -> dict:
        return {
            "player_id": self.player_id,
            "relative_position": self.relative_position,
            "discard_count": self.discard_count,
            "suit_counts": list(self.suit_counts),
            "suit_release_rates": list(self.suit_release_rates),
            "suit_retention_rates": list(self.suit_retention_rates),
            "early_suit_retention": list(self.early_suit_retention),
            "late_release_suit": self.late_release_suit,
            "repeated_tile_count": self.repeated_tile_count,
            "evidence": list(self.evidence),
            "confidence": self.confidence,
            "tedashi_count": self.tedashi_count,
            "tsumogiri_count": self.tsumogiri_count,
            "mode_observation_count": self.mode_observation_count,
            "wait_change_signal": self.wait_change_signal,
            "tile_discard_counts": list(self.tile_discard_counts),
            "discard_contexts": [item.to_dict() for item in self.discard_contexts],
            "passed_since_tedashi": list(self.passed_since_tedashi),
        }


def _build_chronological_discard_contexts(
    public: PublicGameState,
) -> tuple[dict[int, tuple[DiscardEventContext, ...]], dict[int, tuple[str, ...]]]:
    """Reconstruct exact at-discard public visibility, claim context, and passed-since-tedashi.

    Scans sequenced `public.events` chronologically so `prior_visible_count`,
    `suji_partner_visible`, `claimed_by_meld`, and `passed_since_tedashi` reflect only
    what was publicly known (zero hidden-state leakage).
    """
    sequenced = [e for e in public.events if e.sequence is not None]
    if not sequenced:
        return {}, {}

    ordered = sorted(sequenced, key=lambda e: int(e.sequence or 0))
    pending = public.pending_discard.value
    player_ids = tuple(p.player_id for p in public.players)
    passed: dict[int, set[str]] = {pid: set() for pid in player_ids}
    table_visible = [0] * 27
    per_player_raw: dict[int, list[dict]] = {}

    for pos, event in enumerate(ordered):
        if event.kind in {"pong", "kong"}:
            if event.player_id in passed:
                passed[event.player_id].clear()
        if event.kind == "discard" and event.tile:
            idx = _tile_index(event.tile)
            suit_base = (idx // 9) * 9
            rank = idx % 9
            prior_vis = table_visible[idx]
            suji_vis = False
            if rank >= 3 and table_visible[suit_base + rank - 3] > 0:
                suji_vis = True
            if rank <= 5 and table_visible[suit_base + rank + 3] > 0:
                suji_vis = True

            # Check if the immediately following public action claimed this discard via pong/kong
            claimed = False
            if pos + 1 < len(ordered):
                nxt = ordered[pos + 1]
                if (
                    nxt.kind in {"pong", "kong"}
                    and nxt.player_id != event.player_id
                    and nxt.tile == event.tile
                    and (nxt.from_player is None or nxt.from_player == event.player_id)
                ):
                    claimed = True

            mode = _discard_mode(event.mode)
            if mode != "tsumogiri" and event.player_id in passed:
                passed[event.player_id].clear()
            # Completed discards are soft public evidence that other seats did not ron them.
            if not (pending and pos == len(ordered) - 1):
                for other_pid in player_ids:
                    if other_pid != event.player_id:
                        passed[other_pid].add(event.tile)

            per_player_raw.setdefault(event.player_id, []).append(
                {
                    "tile_index": idx,
                    "tile": event.tile,
                    "sequence": event.sequence,
                    "mode": mode,
                    "prior_visible_count": prior_vis,
                    "suji_partner_visible": suji_vis,
                    "claimed_by_meld": claimed,
                }
            )
            table_visible[idx] = min(4, table_visible[idx] + 1)
        elif event.kind == "pong" and event.tile:
            idx = _tile_index(event.tile)
            table_visible[idx] = min(4, table_visible[idx] + 2)
        elif event.kind == "kong" and event.tile:
            idx = _tile_index(event.tile)
            add = 4 if event.kong_kind == "concealed" else 1 if event.kong_kind == "added" else 3
            table_visible[idx] = min(4, table_visible[idx] + add)
        elif event.kind in {"self_draw", "self_win", "rob_kong"} and event.tile:
            idx = _tile_index(event.tile)
            table_visible[idx] = min(4, table_visible[idx] + 1)

    out: dict[int, tuple[DiscardEventContext, ...]] = {}
    for pid, rows in per_player_raw.items():
        n = len(rows)
        out[pid] = tuple(
            DiscardEventContext(
                tile_index=r["tile_index"],
                tile=r["tile"],
                turn_rank=i,
                recency=round((i + 1) / n, 4) if n > 0 else 0.0,
                sequence=r["sequence"],
                mode=r["mode"],
                prior_visible_count=r["prior_visible_count"],
                suji_partner_visible=r["suji_partner_visible"],
                claimed_by_meld=r["claimed_by_meld"],
            )
            for i, r in enumerate(rows)
        )
    passed_out = {pid: tuple(sorted(tiles)) for pid, tiles in passed.items()}
    return out, passed_out


def analyze_opponent_discard_evidence(public: PublicGameState) -> tuple[OpponentDiscardEvidence, ...]:
    contexts_by_player, passed_by_player = _build_chronological_discard_contexts(public)
    result: list[OpponentDiscardEvidence] = []
    for player in public.players:
        if player.relative_position == 0:
            continue
        result.append(
            _analyze_player(
                player,
                tuple(event for event in public.events if event.player_id == player.player_id),
                contexts_by_player.get(player.player_id, ()),
                passed_by_player.get(player.player_id, ()),
            )
        )
    return tuple(result)


def _analyze_player(
    player: PublicPlayerState,
    events: tuple[PublicEvent, ...] = (),
    chronological_contexts: tuple[DiscardEventContext, ...] = (),
    passed_since_tedashi: tuple[str, ...] = (),
) -> OpponentDiscardEvidence:
    river = tuple(player.river.value or ()) if player.river.value is not None else ()
    # Claimed discards disappear from the river but remain evidence of a release.
    history = tuple(e.tile for e in events if e.kind == "discard" and e.tile and e.sequence is not None)
    if len(history) >= len(river):
        river = history
    if chronological_contexts and len(chronological_contexts) >= len(river):
        discard_contexts = chronological_contexts
    else:
        n = len(river)
        discard_contexts = tuple(
            DiscardEventContext(
                tile_index=_tile_index(tile_text),
                tile=tile_text,
                turn_rank=i,
                recency=round((i + 1) / n, 4) if n > 0 else 0.0,
            )
            for i, tile_text in enumerate(river)
        )

    suit_counts = tuple(sum(tile[-1] == suit.value for tile in river) for suit in SUITS)
    total = len(river)
    rates = tuple(count / total if total else 0.0 for count in suit_counts)
    retention = tuple(1.0 - rate if total else 0.5 for rate in rates)
    early = river[: min(6, len(river))]
    early_counts = tuple(sum(tile[-1] == suit.value for tile in early) for suit in SUITS)
    early_total = len(early)
    early_retention = tuple(1.0 - count / early_total if early_total else 0.5 for count in early_counts)
    late = river[max(0, len(river) - 4) :]
    late_counts = tuple(sum(tile[-1] == suit.value for tile in late) for suit in SUITS)
    late_release_suit = None if not late else max(range(3), key=lambda index: late_counts[index])
    repeated = len(river) - len(set(river))
    tile_discard_counts = [0] * 27
    for tile_text in river:
        tile_discard_counts[_tile_index(tile_text)] += 1
    mode_events = [event for event in events if event.kind == "discard" and event.mode is not None]
    tedashi_count = sum(_discard_mode(event.mode) == "tedashi" for event in mode_events)
    tsumogiri_count = sum(_discard_mode(event.mode) == "tsumogiri" for event in mode_events)
    mode_observation_count = tedashi_count + tsumogiri_count
    evidence: list[str] = []
    if total >= 4:
        for index, suit in enumerate(SUITS):
            if suit_counts[index] == 0:
                evidence.append(f"retains_{suit.value}_through_opening")
    if repeated:
        evidence.append("repeated_tile_release")
    if late_release_suit is not None and late_counts[late_release_suit] >= 2:
        evidence.append(f"late_release_{SUITS[late_release_suit].value}")
    if tsumogiri_count:
        evidence.append("tsumogiri_observed")
    if tedashi_count:
        evidence.append("tedashi_observed")
    if any(ctx.claimed_by_meld for ctx in discard_contexts):
        evidence.append("discard_claimed_by_meld")
    wait_change_signal = min(
        0.9,
        repeated * 0.12
        + max(0, total - 7) * 0.025
        + (0.08 if tedashi_count >= 2 and tsumogiri_count >= 1 else 0.0),
    )
    if wait_change_signal >= 0.2:
        evidence.append("possible_wait_change")
    return OpponentDiscardEvidence(
        player_id=player.player_id,
        relative_position=player.relative_position,
        discard_count=total,
        suit_counts=suit_counts,
        suit_release_rates=rates,
        suit_retention_rates=retention,
        early_suit_retention=early_retention,
        late_release_suit=late_release_suit,
        repeated_tile_count=repeated,
        evidence=tuple(evidence),
        confidence=1.0 if player.river.status is ObservationStatus.OBSERVED else player.river.confidence,
        tedashi_count=tedashi_count,
        tsumogiri_count=tsumogiri_count,
        mode_observation_count=mode_observation_count,
        wait_change_signal=wait_change_signal,
        tile_discard_counts=tuple(tile_discard_counts),
        discard_contexts=discard_contexts,
        passed_since_tedashi=passed_since_tedashi,
    )


def _discard_mode(mode: str | None) -> str | None:
    if mode is None:
        return None
    normalized = str(mode).lower()
    if normalized in {"tedashi", "hand", "manual", "discard_from_hand"}:
        return "tedashi"
    if normalized in {"tsumogiri", "draw", "drawn", "discard_drawn"}:
        return "tsumogiri"
    return None


def _tile_index(tile_text: str) -> int:
    suit = tile_text[-1]
    rank = int(tile_text[:-1])
    return SUITS.index(next(item for item in SUITS if item.value == suit)) * 9 + rank - 1
