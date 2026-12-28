from __future__ import annotations

from decision_core.adapters.from_engine import from_engine
from decision_core.inference.suit_pressure import infer_suit_pressure
from engine.game import Game
from engine.tiles import Suit, parse_tile


def test_suit_pressure_exposes_dingque_concentration() -> None:
    game = Game(seed=47)
    state = game.reset()
    state.void_suits = [Suit.WAN, Suit.WAN, Suit.WAN, Suit.TIAO]
    public = from_engine(state, perspective_player=0).public
    table = infer_suit_pressure(public)

    wan = table.get("W")
    bing = table.get("B")
    assert wan.active_void_count == 3
    assert wan.active_non_void_count == 1
    assert wan.defense_value > bing.defense_value
    assert len(wan.flush_pressure_by_player) == 4


def test_pressure_follows_the_player_when_the_viewpoint_rotates():
    from decision_core import build_from_game

    game = Game(seed=82)
    state = game.reset()
    state.rivers[0] = [parse_tile("2W"), parse_tile("4W")]
    state.rivers[1] = [parse_tile("3T"), parse_tile("6T"), parse_tile("8B"), parse_tile("5B")]
    snapshot = build_from_game(game, 2)
    pressure = snapshot.derived["suit_pressure"].get("W")
    assert pressure.release_rate == 1 / 3
    beliefs = {item.player_id: item for item in snapshot.beliefs["opponent_hand_type"]}
    assert beliefs[1].pure_suit[0] > beliefs[0].pure_suit[0]


def test_void_clearing_does_not_trigger_false_flush_while_post_void_dump_does() -> None:
    from decision_core import build_decision_snapshot

    game = Game(seed=91)
    state = game.reset()
    state.phase = "play"
    state.void_suits = [Suit.WAN, Suit.BING, Suit.WAN, Suit.TIAO]
    # Seat 1 clears 4 void (BING) tiles only -> zero non-void discards, must NOT trigger pure_suit paths.
    state.rivers[1] = [parse_tile("1B"), parse_tile("4B"), parse_tile("7B"), parse_tile("9B")]
    snap_void_only = build_decision_snapshot(state, perspective_player=0)
    sp_void = snap_void_only.derived["suit_pressure"]
    st_void = next(s for s in snap_void_only.beliefs["opponent_hand_structure"] if s.player_id == 1)
    assert sp_void.get("T").flush_pressure_by_player[1] < 0.35
    assert sp_void.get("W").flush_pressure_by_player[1] < 0.35
    assert "pure_suit_T" not in st_void.structure_paths
    assert "pure_suit_W" not in st_void.structure_paths

    # Seat 1 then immediately dumps 3 WAN tiles after clearing BING (inflection / deceptive dingque).
    state.rivers[1].extend([parse_tile("2W"), parse_tile("5W"), parse_tile("8W")])
    snap_inflect = build_decision_snapshot(state, perspective_player=0)
    sp_inflect = snap_inflect.derived["suit_pressure"]
    st_inflect = next(s for s in snap_inflect.beliefs["opponent_hand_structure"] if s.player_id == 1)
    ht_inflect = next(h for h in snap_inflect.beliefs["opponent_hand_type"] if h.player_id == 1)
    assert sp_inflect.get("T").flush_pressure_by_player[1] >= 0.70
    assert sp_inflect.get("W").flush_pressure_by_player[1] < 0.10
    assert "pure_suit_T" in st_inflect.structure_paths
    assert ht_inflect.pure_suit[1] > 0.65


def test_suit_pressure_respects_melds_and_claimed_event_discards() -> None:
    from decision_core import build_decision_snapshot
    from engine.meld import Meld, MeldKind

    game = Game(seed=93)
    state = game.reset()
    state.phase = "play"
    state.void_suits = [Suit.WAN, Suit.BING, Suit.WAN, Suit.TIAO]
    # Seat 1 has 2 TIAO melds -> strong TIAO flush pressure, and WAN pure_suit ruled out.
    state.hands[1].add_meld(Meld(MeldKind.PONG, (parse_tile("2T"),) * 3, exposed=True))
    state.hands[1].add_meld(Meld(MeldKind.PONG, (parse_tile("8T"),) * 3, exposed=True))
    # Seat 2 has melds in BOTH TIAO and BING -> neither can have high flush_pressure,
    # yet both non-void suits remain well above void WAN in suit_distribution.
    state.hands[2].add_meld(Meld(MeldKind.PONG, (parse_tile("3T"),) * 3, exposed=True))
    state.hands[2].add_meld(Meld(MeldKind.PONG, (parse_tile("4B"),) * 3, exposed=True))
    # Seat 3's 3 WAN discards were all claimed by melds (disappeared from river, only in event_log).
    state.event_log = [
        {"seq": 0, "type": "discard", "player": 3, "tile": "2W"},
        {"seq": 1, "type": "pong", "player": 1, "tile": "2W", "from_player": 3},
        {"seq": 2, "type": "discard", "player": 3, "tile": "5W"},
        {"seq": 3, "type": "pong", "player": 1, "tile": "5W", "from_player": 3},
        {"seq": 4, "type": "discard", "player": 3, "tile": "8W"},
        {"seq": 5, "type": "pong", "player": 1, "tile": "8W", "from_player": 3},
    ]

    snap = build_decision_snapshot(state, perspective_player=0)
    sp = snap.derived["suit_pressure"]
    st_by_p = {s.player_id: s for s in snap.beliefs["opponent_hand_structure"]}

    assert sp.get("T").flush_pressure_by_player[1] >= 0.65
    assert sp.get("W").flush_pressure_by_player[1] < 0.20
    assert sp.get("T").flush_pressure_by_player[2] < 0.20
    assert sp.get("B").flush_pressure_by_player[2] < 0.20
    # Seat 2's non-void suits (T, B) still outweigh void suit (W) in suit_distribution
    assert st_by_p[2].suit_distribution[1] > st_by_p[2].suit_distribution[0] * 3.0
    assert st_by_p[2].suit_distribution[2] > st_by_p[2].suit_distribution[0] * 3.0
    # Seat 3's claimed WAN discards boost BING flush pressure even with an empty river
    assert sp.get("B").flush_pressure_by_player[3] >= 0.70
    assert sp.get("W").flush_pressure_by_player[3] < 0.10
