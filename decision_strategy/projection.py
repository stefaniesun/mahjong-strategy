"""Read the legacy evaluators' inputs exclusively from one player's snapshot."""

from __future__ import annotations

from assistant.state import AssistantState, MeldView, PlayerView, SwapInfo, WinRecord
from decision_core.types import PublicGameState
from engine.config import RuleConfig, active_rule_config


def assistant_view(public: PublicGameState) -> AssistantState:
    actor = public.perspective_player
    pending = public.pending_discard.value
    rob = public.pending_rob_kong.value
    turn = public.own_turn.value or {}
    direction = public.swap_direction.value
    swap = None
    if direction is not None and public.phase.value != "swap_three":
        giver = (actor + direction) % 4
        given = public.swap_choices[actor].value
        received = public.swap_choices[giver].value
        if given and received:
            swap = SwapInfo(given, (actor - direction) % 4, received, giver)

    wins = []
    kongs = {}
    discards = [[] for _ in range(4)]
    modes = [[] for _ in range(4)]
    passed = [set() for _ in range(4)]
    for i, event in enumerate(public.events):
        seat = event.player_id
        if event.kind in {"win", "rob_kong", "self_win", "self_draw"}:
            wins.append(WinRecord(seat, event.tile, event.kind in {"self_draw", "self_win"},
                                  event.from_player, event.kind == "rob_kong"))
        if event.kind in {"pong", "kong"}:
            passed[seat].clear()
            if event.kind == "kong" and event.tile:
                kongs[seat, event.tile] = event
        if event.kind != "discard" or not event.tile:
            continue
        discards[seat].append(event.tile)
        if event.mode is not None:
            modes[seat].append(event.mode == "tsumogiri")
        if event.mode != "tsumogiri":
            passed[seat].clear()
        # A completed discard is soft public evidence only. Do not infer who
        # had a legal WIN from the engine response queue or private pass locks.
        if event.sequence is not None and not (pending and i == len(public.events) - 1):
            for other in range(4):
                if other != seat:
                    passed[other].add(event.tile)

    players = []
    for player in public.players:
        seat = player.player_id
        melds = []
        for meld in player.melds.value or ():
            if not meld.tiles:
                raise ValueError("declared meld is missing its public tile")
            tile = meld.tiles[0]
            event = kongs.get((seat, tile))
            melds.append(MeldView(meld.kind, tile, not meld.exposed, meld.from_player,
                                  added=bool(event and event.kong_kind == "added"),
                                  income=event.kong_income if event else None))
        hidden = player.concealed_count.value or 0
        if player.won.value:
            revealed = any(w.seat == seat and w.tile for w in wins)
            hidden = (13 if revealed else 14) - 3 * len(player.melds.value or ())
        players.append(PlayerView(
            seat=seat, melds=tuple(melds), river=player.river.value or (),
            discards=tuple(discards[seat]) or player.river.value or (),
            void_suit=player.void_suit.value, won=bool(player.won.value),
            hidden_count=0 if seat == actor else hidden,
            discard_tsumogiri=tuple(modes[seat]) if len(modes[seat]) == len(discards[seat]) else (),
            passed_since_tedashi=tuple(sorted(passed[seat])),
        ))
    rules = public.rule_config.value
    return AssistantState(
        perspective=actor, phase=public.phase.value, players=tuple(players),
        own_hand=public.players[actor].concealed_hand.value or (),
        wins=tuple(wins), wall_count=public.wall_count.value, current_player=public.current_player.value,
        dealer=public.dealer.value, swap=swap, swap_direction=direction,
        pending_discard=(pending["discarder"], pending["tile"]) if pending else None,
        pending_after_kong=bool(pending and pending.get("after_kong")),
        pending_last_wall=bool(pending and pending.get("last_wall")),
        pending_rob_kong=(rob["kong_player"], rob["tile"]) if rob else None,
        draw_after_kong=turn.get("draw_after_kong", False), draw_was_last=turn.get("draw_was_last", False),
        passed_hu_lock=turn.get("passed_hu_lock", False), passed_fan=turn.get("passed_fan", 0),
        own_last_drawn=turn.get("last_drawn"),
        rule_config=RuleConfig.from_mapping(rules) if rules else active_rule_config(),
    )
