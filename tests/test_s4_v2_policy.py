import copy
import pytest


def torch():
    return pytest.importorskip("torch")


def _write_tiny_s4_v2_checkpoint(path):
    torch_module = torch()
    from dataclasses import asdict

    from learning.models.multitask_net import MultiTaskNet, MultiTaskNetConfig
    from state.action_space import action_space_size
    from state.encoder import ENCODER_V5_VERSION, encoding_size_v5

    config = MultiTaskNetConfig(
        input_size=encoding_size_v5(),
        action_size=action_space_size(),
        hidden_size=16,
        residual_blocks=1,
        dropout=0.0,
        encoder_version=ENCODER_V5_VERSION,
    )
    model = MultiTaskNet(config)
    torch_module.save(
        {
            "architecture": "multitask_s4_v2",
            "model_config": asdict(config),
            "encoder_version": ENCODER_V5_VERSION,
            "state_dict": model.state_dict(),
        },
        path,
    )
    return config


def test_s4_v2_policy_runs_legal_game_with_engine(tmp_path):
    from learning.eval.arena import run_arena_game
    from policies.s4_v2_policy import S4V2Policy

    checkpoint = tmp_path / "best_s4_v2.pt"
    config = _write_tiny_s4_v2_checkpoint(checkpoint)
    policy = S4V2Policy(checkpoint)
    assert policy.config.input_size == config.input_size
    assert policy.config.action_size == config.action_size
    assert policy.encoder_version == config.encoder_version

    result = run_arena_game([policy, copy.deepcopy(policy), copy.deepcopy(policy), copy.deepcopy(policy)], seed=5, max_steps=120)
    assert result.illegal_action is False, result.error
    assert result.error is None
    assert result.steps > 0
    assert sum(result.scores) == 0


def test_s4_v2_policy_supports_tile_centric_architecture(tmp_path):
    torch_module = torch()
    from dataclasses import asdict

    from learning.eval.arena import run_arena_game
    from learning.models.tile_centric_net import TileCentricNet, TileCentricNetConfig
    from policies.s4_v2_policy import S4V2Policy
    from state.action_space import action_space_size
    from state.encoder import ENCODER_V6_VERSION, encoding_size_v6

    config = TileCentricNetConfig(
        input_size=encoding_size_v6(),
        action_size=action_space_size(),
        d_model=24,
        conv_blocks=1,
        transformer_layers=1,
        num_heads=4,
        dropout=0.0,
        encoder_version=ENCODER_V6_VERSION,
    )
    model = TileCentricNet(config)
    checkpoint = tmp_path / "best_s4_v2.pt"
    torch_module.save(
        {
            "architecture": "tile_centric_s4_v2",
            "model_config": asdict(config),
            "encoder_version": ENCODER_V6_VERSION,
            "state_dict": model.state_dict(),
        },
        checkpoint,
    )
    policy = S4V2Policy(checkpoint)
    assert policy.architecture == "tile_centric_s4_v2"
    assert policy.config.input_size == config.input_size
    assert policy.config.action_size == config.action_size
    assert policy.encoder_version == config.encoder_version

    result = run_arena_game(
        [policy, copy.deepcopy(policy), copy.deepcopy(policy), copy.deepcopy(policy)],
        seed=7,
        max_steps=120,
    )
    assert result.illegal_action is False, result.error
    assert result.error is None
    assert result.steps > 0
    assert sum(result.scores) == 0


def test_s4_v2_policy_rejects_mismatched_architecture(tmp_path):
    torch_module = torch()
    from policies.s4_v2_policy import S4V2Policy

    bad = tmp_path / "bad.pt"
    torch_module.save({"architecture": "policy_net_v4", "model_config": {}, "state_dict": {}}, bad)
    with pytest.raises(ValueError, match="architecture"):
        S4V2Policy(bad)
