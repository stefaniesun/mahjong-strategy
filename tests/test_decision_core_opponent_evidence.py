from __future__ import annotations

from decision_core.adapters.from_engine import from_engine
from decision_core.inference.opponent_evidence import analyze_opponent_discard_evidence
from engine.game import Game
from engine.tiles import Tile


def test_opponent_discard_evidence_tracks_suit_retention_and_repetition() -> None:
    game = Game(seed=53)
    state = game.reset()
    state.rivers[1].extend([Tile.from_index(0), Tile.from_index(1), Tile.from_index(10), Tile.from_index(0)])
    public = from_engine(state, perspective_player=0).public
    rows = analyze_opponent_discard_evidence(public)
    row = next(item for item in rows if item.player_id == 1)

    assert row.discard_count == 4
    assert row.suit_counts[0] == 3
    assert row.repeated_tile_count == 1
    assert row.evidence


def test_opponent_discard_evidence_tracks_modes_and_specific_tile_release() -> None:
    game = Game(seed=54)
    state = game.reset()
    state.rivers[1].extend([Tile.from_index(0), Tile.from_index(1), Tile.from_index(2)])
    state.event_log = [
        {"seq": 0, "type": "discard", "player": 1, "tile": "1W", "mode": "tsumogiri"},
        {"seq": 1, "type": "discard", "player": 1, "tile": "2W", "mode": "tedashi"},
        {"seq": 2, "type": "discard", "player": 1, "tile": "3W", "mode": "tedashi"},
    ]
    public = from_engine(state, perspective_player=0).public
    row = next(item for item in analyze_opponent_discard_evidence(public) if item.player_id == 1)

    assert row.tsumogiri_count == 1
    assert row.tedashi_count == 2
    assert row.mode_observation_count == 3
    assert row.tile_discard_counts[0] == 1
    assert row.tile_discard_counts[1] == 1
    assert row.wait_change_signal > 0.0
