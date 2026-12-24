from __future__ import annotations

from copy import deepcopy

from decision_core.adapters.from_engine import from_engine
from decision_core.contract import decision_contract_v1
from engine.game import Game


def test_engine_adapter_builds_complete_public_snapshot() -> None:
    game = Game(seed=17)
    state = game.reset()
    snapshot = from_engine(state, perspective_player=0, contract=decision_contract_v1())

    assert snapshot.contract.version == "decision.v1"
    assert snapshot.public.phase.value == "swap_three"
    assert snapshot.public.wall_count.value == len(state.wall)
    assert len(snapshot.public.players) == 4
    assert snapshot.public.players[0].relative_position == 0
    assert snapshot.public.players[0].concealed_hand.status.value == "observed"
    assert snapshot.public.players[1].concealed_hand.status.value == "unknown"
    assert snapshot.public.players[0].concealed_count.value == state.hands[0].size
    assert snapshot.public.events == ()


def test_snapshot_is_jsonable_and_contains_only_public_opponent_fields() -> None:
    game = Game(seed=19)
    state = game.reset()
    snapshot = from_engine(state, perspective_player=2)
    payload = snapshot.to_dict()

    assert payload["public"]["perspective_player"] == 2
    assert payload["public"]["players"][0]["relative_position"] == 2
    for player in payload["public"]["players"]:
        if player["relative_position"] != 0:
            assert player["concealed_hand"]["status"] == "unknown"
            assert "concealed_tiles" not in player


def test_pending_and_swap_visibility_are_perspective_bound() -> None:
    game = Game(seed=23)
    state = game.reset()
    own_swap = tuple(state.hands[0].tiles()[:3])
    state.swap_choices[0] = own_swap

    snapshot = from_engine(state, perspective_player=0)
    assert snapshot.public.swap_choices[0].status.value == "observed"
    assert snapshot.public.swap_choices[1].status.value == "unknown"

