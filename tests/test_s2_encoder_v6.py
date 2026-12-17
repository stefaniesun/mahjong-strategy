from __future__ import annotations

from engine.game import Game
from state.adapters.from_engine import from_engine
from state.encoder import (
    ENCODER_V6_VERSION,
    encode_state_v5,
    encode_state_v6,
    encoding_size_v5,
    encoding_size_v6,
)
from state.observation_degradation import MidGameSnapshot


def _advance_to_play(seed: int = 42, play_steps: int = 20):
    game = Game(seed=seed)
    state = game.reset()
    steps = 0
    while not state.finished:
        if state.phase == "play" and steps >= play_steps:
            break
        actor = None
        for p in range(4):
            if game.legal_actions(p):
                actor = p
                break
        if actor is None:
            break
        legal = game.legal_actions(actor)
        game.step(actor, legal[0])
        if state.phase == "play":
            steps += 1
    return state


def test_encoder_v6_dimensions_and_bounds():
    assert encoding_size_v5() == 1090
    assert encoding_size_v6() == 1209

    state = _advance_to_play(seed=42, play_steps=24)
    p_state = from_engine(state, player_id=state.current_player)
    enc5 = encode_state_v5(p_state)
    enc6 = encode_state_v6(p_state)

    assert enc6.version == ENCODER_V6_VERSION
    assert len(enc6.values) == 1209
    assert enc6.values[:1090] == enc5.values
    assert all(0.0 <= v <= 1.0 for v in enc6.values)

    defense_sec = next(s for s in enc6.sections if s.name == "tile_defense_features")
    threat_sec = next(s for s in enc6.sections if s.name == "opponent_threat_features")
    assert defense_sec.size == 83
    assert threat_sec.size == 36
    # On clean play state, unknown flag should be 0.0
    assert enc6.values[defense_sec.end - 2] == 0.0
    assert enc6.values[threat_sec.end - 2] == 0.0


def test_encoder_v6_degraded_state_safe_fallback():
    state = _advance_to_play(seed=42, play_steps=24)
    p_state = from_engine(state, player_id=state.current_player)
    degraded = MidGameSnapshot(k=15).apply(p_state)
    enc6 = encode_state_v6(degraded)
    assert len(enc6.values) == 1209
    assert all(0.0 <= v <= 1.0 for v in enc6.values)
