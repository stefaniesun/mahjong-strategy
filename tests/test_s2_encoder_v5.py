from dataclasses import replace

from engine.hand import Hand
from engine.state import GameState
from engine.tiles import Suit, Tile, parse_tile
from state.adapters.from_engine import from_engine
from state.encoder import (
    ENCODER_V5_VERSION,
    ENCODER_VERSION,
    encode_state,
    encode_state_v5,
    encoding_size,
    encoding_size_v5,
    encoding_table_v5,
)
from state.observation_degradation import MidGameSnapshot, VisionNoise
from state.protocol import ObservedValue
from state.tile_belief import with_prior_beliefs


def _make_engine_state():
    es = GameState(
        hands=[
            Hand.from_strings(["1W", "1W", "2W", "3W", "4W", "5T", "6T", "7T", "2B", "3B", "4B", "9W", "9W", "9W"]),
            Hand.from_strings(["3W", "3W", "4T", "5T"]),
            Hand.from_strings(["6W", "6W", "7B", "8B"]),
            Hand.from_strings(["1T", "2T", "3T", "4B", "5B"]),
        ],
        wall=[parse_tile(t) for t in ["9T", "9B", "8W"]],
        dealer=0,
        current_player=0,
        phase="play",
        void_suits=[Suit.BING, Suit.WAN, Suit.TIAO, Suit.BING],
    )
    es.rivers = [[parse_tile("5W")], [parse_tile("2W")], [], []]
    es.event_log = [
        {"seq": 0, "type": "discard", "player": 0, "tile": "5W"},
        {"seq": 1, "type": "discard", "player": 1, "tile": "2W"},
    ]
    return es


def test_encoder_v5_shape_prefix_and_sections():
    assert encoding_size() == 893
    assert encoding_size_v5() == 1090
    table = encoding_table_v5()
    assert table[-1]["end"] == 1090
    assert [s["name"] for s in table[-4:]] == [
        "winner_inference_features",
        "wall_and_opp_inference",
        "endgame_and_run_features",
        "swap_floor_features",
    ]

    state = from_engine(_make_engine_state(), player_id=0)
    v4 = encode_state(state)
    v5 = encode_state_v5(state)
    assert v4.version == ENCODER_VERSION
    assert v5.version == ENCODER_V5_VERSION
    assert v4.size == 893
    assert v5.size == 1090
    assert v5.values[:893] == v4.values


def test_encoder_v5_never_peeks_hidden_opponent_or_wall_tiles():
    es1 = _make_engine_state()
    es2 = _make_engine_state()
    # 交换对手 1 和 2 的暗手牌(各自张数保持 4 张不变)
    es2.hands[1] = Hand.from_strings(["7B", "8B", "4T", "5T"])
    es2.hands[2] = Hand.from_strings(["3W", "3W", "6W", "6W"])

    s1 = from_engine(es1, player_id=0)
    s2 = from_engine(es2, player_id=0)
    assert encode_state_v5(s1).values == encode_state_v5(s2).values


def test_encoder_v5_handles_degraded_and_missing_observations_safely():
    state = from_engine(_make_engine_state(), player_id=0)
    masked = replace(state, facts=replace(state.facts, wall_count=ObservedValue.unknown()))
    midgame = with_prior_beliefs(MidGameSnapshot(k=1).apply(state))
    noisy = VisionNoise(confusion_matrix={"5W": {"6W": 1.0}}, seed=1).apply(state)

    for variant in (masked, midgame, noisy):
        enc = encode_state_v5(variant)
        assert enc.size == 1090
        assert all(0.0 <= v <= 1.0 for v in enc.values)

    masked_enc = encode_state_v5(masked)
    sec = masked_enc.section("wall_and_opp_inference")
    assert masked_enc.values[sec.end - 2] == 1.0  # unknown flag
    assert masked_enc.values[sec.end - 1] == 0.0  # confidence
