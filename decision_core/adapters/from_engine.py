from __future__ import annotations

from typing import Any, Mapping, Sequence

from decision_core.contract import DecisionContract, decision_contract_v1
from decision_core.types import (
    DecisionSnapshot,
    ObservationValue,
    PublicEvent,
    PublicGameState,
    PublicMeld,
    PublicPlayerState,
)
from engine.state import GameState
from engine.tiles import tile_to_str


def from_engine(
    state: GameState,
    perspective_player: int,
    *,
    contract: DecisionContract | None = None,
    legal_actions: Sequence[Mapping[str, Any]] | None = None,
) -> DecisionSnapshot:
    """Build a leak-free decision snapshot from one engine state.

    Opponent concealed hands are deliberately discarded at this boundary. The
    inference layer can only consume public evidence and the perspective
    player's own concealed hand.
    """

    if not 0 <= perspective_player < 4:
        raise ValueError("perspective_player must be in [0, 3]")
    contract = contract or decision_contract_v1()
    players = tuple(_player_view(state, player_id, perspective_player) for player_id in range(4))
    events = _public_events(state)
    swap_choices = _swap_views(state, perspective_player)
    pending_discard = _pending_discard(state)
    pending_rob_kong = _pending_rob_kong(state)
    rule_config = state.rule_config
    rule_payload = {
        name: getattr(rule_config, name)
        for name in rule_config.__dataclass_fields__
    } if rule_config is not None else {}

    current = state.current_player == perspective_player
    drawn = state.last_drawn[perspective_player] if current else None
    public = PublicGameState(
        perspective_player=perspective_player,
        phase=ObservationValue.observed(state.phase),
        current_player=ObservationValue.observed(state.current_player),
        dealer=ObservationValue.observed(state.dealer),
        wall_count=ObservationValue.observed(len(state.wall)),
        players=players,
        events=events,
        swap_choices=swap_choices,
        pending_discard=pending_discard,
        pending_rob_kong=pending_rob_kong,
        legal_actions=(
            ObservationValue.observed(tuple(dict(action) for action in legal_actions))
            if legal_actions is not None
            else ObservationValue.unknown()
        ),
        win_order=ObservationValue.observed(tuple(state.win_order)),
        rule_config=ObservationValue.observed(rule_payload),
        swap_direction=ObservationValue.observed(state.swap_direction),
        own_turn=ObservationValue.observed({
            "last_drawn": tile_to_str(drawn) if drawn else None,
            "draw_after_kong": current and state.current_draw_after_kong,
            "draw_was_last": current and state.current_draw_last_wall,
            "passed_hu_lock": state.passed_hu_lock[perspective_player],
            "passed_fan": state.passed_fan[perspective_player],
        }),
    )
    return DecisionSnapshot(
        contract=contract,
        public=public,
        metadata={"source": "engine", "perspective_player": perspective_player},
    )


def _player_view(state: GameState, player_id: int, perspective_player: int) -> PublicPlayerState:
    hand = state.hands[player_id]
    own = player_id == perspective_player
    concealed = (
        ObservationValue.observed(tuple(tile_to_str(tile) for tile in hand.tiles()))
        if own
        else ObservationValue.unknown()
    )
    melds = tuple(
        PublicMeld(
            kind=meld.kind.value,
            # Here exposed distinguishes the kong type. Once declared, all
            # four copies are public even for a concealed kong.
            tiles=tuple(tile_to_str(tile) for tile in meld.tiles),
            exposed=meld.exposed,
            from_player=meld.from_player,
        )
        for meld in hand.melds
    )
    void = state.void_suits[player_id]
    return PublicPlayerState(
        player_id=player_id,
        relative_position=(player_id - perspective_player) % 4,
        concealed_hand=concealed,
        concealed_count=ObservationValue.observed(hand.size),
        melds=ObservationValue.observed(melds),
        river=ObservationValue.observed(tuple(tile_to_str(tile) for tile in state.rivers[player_id])),
        void_suit=(
            ObservationValue.unknown()
            if not own and state.phase == "declare_void"
            else ObservationValue.observed(void.value if void is not None else None)
        ),
        won=ObservationValue.observed(state.won[player_id]),
        score=ObservationValue.observed(state.scores[player_id]),
    )


def _public_events(state: GameState) -> tuple[PublicEvent, ...]:
    event_log = getattr(state, "event_log", None)
    if event_log:
        events: list[PublicEvent] = []
        public_kinds = {
            "discard",
            "pong",
            "kong",
            "win",
            "self_win",
            "self_draw",
            "rob_kong",
            "swap_three",
            "declare_void",
        }
        for fallback_sequence, event in enumerate(event_log):
            if not isinstance(event, Mapping):
                continue
            kind = str(event.get("type", event.get("kind", "event")))
            if kind not in public_kinds:
                continue
            tile = event.get("tile")
            if tile is not None and not isinstance(tile, str):
                try:
                    tile = tile_to_str(tile)
                except (AttributeError, TypeError, ValueError):
                    tile = str(tile)
            events.append(
                PublicEvent(
                    kind=kind,
                    player_id=int(event.get("player", event.get("player_id", 0))),
                    tile=None if tile is None else str(tile),
                    sequence=int(event.get("seq", event.get("sequence", fallback_sequence))),
                    mode=None if event.get("mode") is None else str(event["mode"]),
                    kong_kind=event.get("kong_kind"),
                    kong_income=event.get("kong_income"),
                    from_player=(
                        None
                        if event.get("from_player") is None
                        else int(event["from_player"])
                    ),
                )
            )
        if events:
            return tuple(events)
    events: list[PublicEvent] = []
    # GameState keeps per-player rivers, not a global event log. Sequence is
    # therefore intentionally absent until the recorder supplies chronology.
    for player_id, river in enumerate(state.rivers):
        for tile in river:
            events.append(PublicEvent(kind="discard", player_id=player_id, tile=tile_to_str(tile)))
    for player_id, record in enumerate(state.win_records):
        if record is None:
            continue
        events.append(
            PublicEvent(
                kind="win" if record.kind == "discard" else record.kind,
                player_id=player_id,
                tile=None if record.tile is None else tile_to_str(record.tile),
                from_player=record.from_player,
            )
        )
    return tuple(events)


def _swap_views(state: GameState, perspective_player: int) -> tuple[ObservationValue[tuple[str, ...]], ...]:
    exchanged = all(choice is not None for choice in state.swap_choices)
    source = (perspective_player + state.swap_direction) % 4
    result: list[ObservationValue[tuple[str, ...]]] = []
    for player_id, choice in enumerate(state.swap_choices):
        if choice is None or (player_id != perspective_player and not (exchanged and player_id == source)):
            result.append(ObservationValue.unknown())
        else:
            result.append(ObservationValue.observed(tuple(tile_to_str(tile) for tile in choice)))
    return tuple(result)


def _pending_discard(state: GameState) -> ObservationValue[dict[str, Any]]:
    pending = state.pending_discard
    if pending is None:
        return ObservationValue.observed(None)
    return ObservationValue.observed(
        {"discarder": pending.discarder, "tile": tile_to_str(pending.tile),
         "after_kong": state.pending_discard_after_kong, "last_wall": state.pending_discard_last_wall}
    )


def _pending_rob_kong(state: GameState) -> ObservationValue[dict[str, Any]]:
    pending = state.pending_rob_kong
    if pending is None:
        return ObservationValue.observed(None)
    return ObservationValue.observed(
        {
            "kong_player": pending.kong_player,
            "tile": tile_to_str(pending.tile),
            "immediate": pending.immediate,
        }
    )
