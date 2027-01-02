"""Unit tests for Gen5 Closed-Loop Flywheel:
1. Bit-for-bit Step-0 equivalence when transplanting V8 Gen4 into Gen5 (7th qidu head + Belief-Feedback).
2. Non-zero step-1 gradient flow through Flamingo `tanh(0)` belief-feedback gates & 7th qidu head.
3. Exact bit-for-bit equivalence between Python `extract_qidu_oracle_labels` and GPU `extract_oracle_targets_from_privileged`.
4. Vectorized GPU Human-Archetype opponent perturbation (`_apply_gpu_archetype_logits`) direction & legal-mask invariants.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

from assistant.recorder import PublicRecorder
from engine.game import Game
from engine.hand import Hand
from engine.tiles import Suit, parse_tile
from learning.models.tile_seq_net import (
    V7_ACTION_SIZE,
    V7_NUM_TILES,
    V8_GLOBAL_DIM,
    V8_SEQ_LEN,
    V8_SEQ_META_DIM,
    V8_TILE_DIM,
    TileSeqNet,
    TileSeqNetConfig,
    transplant_weights_into_model,
)
from policies.tile_seq_policy import encode_v8_from_game
from tools.generate_v7_sl_data import extract_oracle_labels, extract_qidu_oracle_labels
from tools.train_v7_ppo import (
    _apply_gpu_archetype_logits,
    _seat_persona_id,
    extract_oracle_targets_from_privileged,
)
from tools.train_v7_sl import _compute_aux_loss


def test_gen5_belief_feedback_step0_lossless_transplant_and_grad_flow():
    """Transplanting V8 Gen4 weights into Gen5 (`enable_belief_feedback=True, enable_qidu_aux_head=True`)
    must produce 0.000000 difference at Step 0 while flowing non-zero gradients on Step 1."""
    cfg_v8 = TileSeqNetConfig(
        global_dim=V8_GLOBAL_DIM,
        seq_len=V8_SEQ_LEN,
        seq_meta_dim=V8_SEQ_META_DIM,
        d_model=64,
        d_seq=32,
        conv_blocks=1,
        transformer_layers=1,
        seq_layers=1,
        num_heads=4,
        seq_heads=4,
        dropout=0.0,
        enable_aux_heads=True,
        enable_cross_attn=True,
        enable_gen4_aux_heads=True,
        enable_next_opp_head=True,
    )
    cfg_g5 = TileSeqNetConfig(
        **{
            **cfg_v8.to_dict(),
            "enable_qidu_aux_head": True,
            "enable_belief_feedback": True,
        }
    )
    m_v8 = TileSeqNet(cfg_v8).eval()
    m_g5 = TileSeqNet(cfg_g5).eval()
    stats = transplant_weights_into_model(m_g5, m_v8.state_dict())
    assert stats["copied"] > 0 and stats["new_keys"] > 0

    bsz = 4
    tile_obs = torch.randn(bsz, V7_NUM_TILES, V8_TILE_DIM)
    glob_obs = torch.randn(bsz, V8_GLOBAL_DIM)
    seq_tiles = torch.randint(0, 28, (bsz, V8_SEQ_LEN))
    seq_meta = torch.randn(bsz, V8_SEQ_LEN, V8_SEQ_META_DIM)
    mask = torch.ones(bsz, V7_ACTION_SIZE, dtype=torch.bool)

    with torch.no_grad():
        o8 = m_v8.forward_with_aux(tile_obs, glob_obs, seq_tiles, seq_meta, legal_mask=mask)
        o5 = m_g5.forward_with_aux(tile_obs, glob_obs, seq_tiles, seq_meta, legal_mask=mask)
        assert torch.allclose(o8.policy_logits, o5.policy_logits, atol=1e-6)
        assert torch.allclose(o8.value, o5.value, atol=1e-6)
        assert o5.opp_qidu_logits is not None and o5.opp_qidu_logits.shape == (bsz, 3)

    # Verify Step-1 gradient flows into belief_tile_gate, belief_glob_gate, and aux_opp_qidu_head
    m_g5.train()
    out = m_g5.forward_with_aux(tile_obs, glob_obs, seq_tiles, seq_meta, legal_mask=mask)
    act = torch.zeros(bsz, dtype=torch.long)
    ploss = F.cross_entropy(out.policy_logits, act)
    vloss = out.value.pow(2).mean()
    ph_t = torch.full((bsz,), 2, dtype=torch.long)
    oracle_t = (
        torch.zeros(bsz, 27),
        torch.ones(bsz, 27, 4),
        torch.zeros(bsz, 3),
        torch.zeros(bsz, 3, 3),
        torch.ones(bsz, 3),
        torch.zeros(bsz, 27),
        torch.zeros(bsz, 27),
        torch.zeros(bsz, dtype=torch.long),
        torch.tensor([[1.0, 0.0, 1.0]] * bsz),
    )
    auxloss, parts = _compute_aux_loss(
        out,
        ph_t,
        oracle_t,
        w_dealin=1.0,
        w_loc=0.6,
        w_tenpai=0.5,
        w_pure=0.5,
        w_pong_trap=0.5,
        w_big_dealin=0.8,
        w_next_opp=0.3,
        w_qidu=0.5,
    )
    assert "qidu" in parts
    (ploss + vloss + auxloss).backward()
    assert m_g5.belief_tile_gate.grad is not None and m_g5.belief_tile_gate.grad.abs().item() > 0.0
    assert m_g5.belief_glob_gate.grad is not None and m_g5.belief_glob_gate.grad.abs().item() > 0.0
    assert m_g5.aux_opp_qidu_head.weight.grad is not None and m_g5.aux_opp_qidu_head.weight.grad.abs().sum().item() > 0.0


def test_python_and_gpu_qidu_oracle_labels_match_bit_for_bit():
    """Verify `extract_qidu_oracle_labels` (SL) matches `extract_oracle_targets_from_privileged` (PPO)."""
    game = Game(seed=505)
    st = game.reset()
    st.phase = "play"
    st.current_player = 0
    st.void_suits = [Suit.WAN, Suit.WAN, Suit.TIAO, Suit.BING]
    # Seat 1 (rel 0): 0 melds, 0 void (WAN), 6 pairs -> qidu = 1!
    st.hands[1] = Hand.from_strings("1T 1T 3T 3T 7T 7T 2B 2B 5B 5B 8B 8B 9B".split())
    # Seat 2 (rel 1): 0 melds, 6 pairs BUT holds 1 void tile (1T) -> qidu = 0!
    st.hands[2] = Hand.from_strings("1W 1W 3W 3W 7W 7W 2B 2B 5B 5B 8B 8B 1T".split())
    # Seat 3 (rel 2): 0 melds, only 3 pairs -> qidu = 0!
    st.hands[3] = Hand.from_strings("1W 1W 2W 3W 4W 5W 6W 2T 2T 5T 5T 7T 8T".split())

    rec = PublicRecorder(game)
    py_qd = extract_qidu_oracle_labels(st, actor=0)
    assert list(py_qd) == [1, 0, 0]

    tile_np, glob_np, _, _, _ = encode_v8_from_game(st, rec, 0, game.legal_actions(0))
    _, o_loc, o_tp, o_pure, _ = extract_oracle_labels(st, 0)
    # Build 144-dim privileged vector matching Rust encoder_v7_privileged layout
    priv = np.zeros((1, 144), dtype=np.float32)
    for rel_idx, opp in enumerate((1, 2, 3)):
        priv[0, rel_idx * 27 : (rel_idx + 1) * 27] = np.asarray(st.hands[opp].counts, dtype=np.float32) * 0.25
        priv[0, 135 + rel_idx * 3] = float(o_tp[rel_idx])
        priv[0, 136 + rel_idx * 3] = float(o_pure[rel_idx].sum() > 0)
    priv[0, 81:108] = o_loc[:, 0].astype(np.float32) * 0.25

    _, gpu_oracle = extract_oracle_targets_from_privileged(
        torch.from_numpy(priv),
        torch.from_numpy(tile_np).unsqueeze(0),
        torch.from_numpy(glob_np).unsqueeze(0),
        include_qidu=True,
    )
    gpu_qd = gpu_oracle[8][0].numpy().astype(int).tolist()
    assert gpu_qd == [1, 0, 0]


def test_gpu_archetype_perturbation_biases_and_preserves_legal_mask():
    """Verify all 4 GPU personas perturb logits in the right tactical direction while keeping illegal actions -1e9."""
    # Determinism check for cross-rotation deal symmetry
    assert _seat_persona_id(123456, 1, 0.35) == _seat_persona_id(123456, 1, 0.35)
    assert _seat_persona_id(123456, 1, 0.0) == 0

    n = 4
    logits = torch.zeros((n, V7_ACTION_SIZE), dtype=torch.float32)
    tile_t = torch.zeros((n, V7_NUM_TILES, V8_TILE_DIM), dtype=torch.float32)
    glob_t = torch.zeros((n, V8_GLOBAL_DIM), dtype=torch.float32)
    mask_t = torch.zeros((n, V7_ACTION_SIZE), dtype=torch.bool)

    # Row 0: flush persona (1) with 9 Tiao tiles + 1 Bing off-suit tile (void=WAN)
    tile_t[0, 0:9, 26] = 1.0  # void WAN
    tile_t[0, 9:18, 4] = 0.25  # nine 1..9T tiles (1 each)
    tile_t[0, 18, 4] = 0.25    # one 1B off-suit tile
    mask_t[0, [9, 18]] = True  # legal: discard 1T (9) vs discard 1B (18)

    # Row 1: qidu persona (2) with 4 pairs + singletons (0 melds, wall=48)
    glob_t[1, 5] = 48.0 / 108.0
    for ti in (9, 11, 13, 15):
        tile_t[1, ti, 4] = 0.50  # 2 copies
        tile_t[1, ti, 1] = 1.0
    tile_t[1, 18, 4] = 0.25      # singleton 1B
    mask_t[1, [9, 18, 27 + 9]] = True  # discard pair 1T (9), discard single 1B (18), or pong 1T (36)

    # Row 2: greed persona (3) with wall=36 and both WIN(54) & PASS(57) legal
    glob_t[2, 5] = 36.0 / 108.0
    mask_t[2, [54, 57]] = True

    # Row 3: pong persona (4) with 3 pairs + legal PONG(36) vs PASS(57)
    for ti in (9, 11, 13):
        tile_t[3, ti, 4] = 0.50
    mask_t[3, [36, 57]] = True

    personas = np.array([1, 2, 3, 4], dtype=np.int64)
    out = _apply_gpu_archetype_logits(logits, tile_t, glob_t, mask_t, personas)

    # Illegal actions must stay strictly masked at -1e9
    assert torch.all(out[~mask_t] <= -1e8)
    # Row 0 (flush): prefers discarding off-suit 1B (18) over dominant Tiao 1T (9)
    assert out[0, 18] > out[0, 9] + 1.5
    # Row 1 (qidu): prefers discarding singleton 1B (18) over pair 1T (9), and suppresses pong (36)
    assert out[1, 18] > out[1, 9] + 2.0
    assert out[1, 36] < -1.5
    # Row 2 (greed): boosts PASS(57) over WIN(54)
    assert out[2, 57] > out[2, 54] + 1.5
    # Row 3 (pong): boosts PONG(36) over PASS(57)
    assert out[3, 36] > out[3, 57] + 1.2


def test_p0_1_ema_snapshot_provenance_and_elite_pool_gating(tmp_path: Path):
    """P0-1: Verify saved snapshot matches evaluated EMA tensor-for-tensor, records SHA-256 & source,
    and unevaluated snapshots are strictly barred from elite pool."""
    from tools.train_v7_ppo import _save_policy_ckpt, _should_add_snapshot_to_pool, _state_dict_sha256

    cfg = TileSeqNetConfig(
        global_dim=V8_GLOBAL_DIM,
        seq_len=V8_SEQ_LEN,
        seq_meta_dim=V8_SEQ_META_DIM,
        d_model=64,
        d_seq=32,
        conv_blocks=1,
        transformer_layers=1,
        seq_layers=1,
        num_heads=4,
        seq_heads=4,
        enable_aux_heads=True,
    )
    raw_learner = TileSeqNet(cfg).eval()
    ema_learner = TileSeqNet(cfg).eval()
    # Perturb raw_learner so raw != ema across tensors
    with torch.no_grad():
        for p in raw_learner.parameters():
            p.add_(0.123)

    ema_sha = _state_dict_sha256(ema_learner)
    raw_sha = _state_dict_sha256(raw_learner)
    assert ema_sha != raw_sha

    eval_m = {"score_vs_sl": 0.25, "ci95": 0.08, "source": "ema", "update": 50, "weights_sha256": ema_sha}
    sp = tmp_path / "v7_ppo_upd_0050.pt"
    _save_policy_ckpt(sp, ema_learner, 50, eval_m, source="ema", weights_sha256=ema_sha)

    loaded = torch.load(sp, map_location="cpu", weights_only=False)
    assert loaded["source"] == "ema"
    assert loaded["weights_sha256"] == ema_sha
    assert loaded["eval_metrics"]["weights_sha256"] == ema_sha
    for k, v in ema_learner.state_dict().items():
        assert torch.equal(v, loaded["model_state_dict"][k])

    # Unevaluated snapshot (`eval_m=None`) must NEVER enter elite pool
    assert _should_add_snapshot_to_pool(True, None, 0.25, 0.15) is False
    assert _should_add_snapshot_to_pool(True, eval_m, 0.25, 0.15) is True


def test_p0_2_registry_seed_isolation_and_overlap_rejection():
    """P0-2: Main registry includes Gen4 [3200000..3202499] and Gen5 [3300000..3302499] while keeping
    Gen3 as champion, auto-allocates [3400000..3402499] for Gen6 cleanly disjoint from [3800000+]
    side benchmarks, and rejects partial interval overlaps."""
    from tools.promote_v7_gen import DEFAULT_REGISTRY, choose_fresh_seed_start, load_registry

    reg = load_registry(DEFAULT_REGISTRY)
    assert reg["current_champion"] == "gen3_cross_attn_asym"
    gen_ids = {g["gen_id"]: g for g in reg["generations"]}
    assert "gen4_v8_multirule" in gen_ids
    assert gen_ids["gen4_v8_multirule"]["promoted"] is False
    assert gen_ids["gen4_v8_multirule"]["neural_seed_range"] == [3200000, 3202499]
    assert "gen5_closed_loop_specialist" in gen_ids
    assert gen_ids["gen5_closed_loop_specialist"]["promoted"] is False
    assert gen_ids["gen5_closed_loop_specialist"]["neural_seed_range"] == [3300000, 3302499]

    fresh_start, overlaps = choose_fresh_seed_start(
        reg,
        None,
        span=2500,
        gen_id="gen6_universal_belief",
        base=3_000_000,
        stride=100_000,
        key="neural_seed_start",
        range_key="neural_seed_range",
    )
    assert fresh_start == 3_400_000 and overlaps is False

    # Partial overlap with Gen4 [3200000..3202499] must be flagged as overlapping
    _, partial_ov = choose_fresh_seed_start(
        reg,
        3_201_000,
        span=2500,
        gen_id="gen6_universal_belief",
        key="neural_seed_start",
        range_key="neural_seed_range",
    )
    assert partial_ov is True

    # Side-benchmark range [3800000..3802499] must not overlap any registered Tier 1 interval
    _, side_ov = choose_fresh_seed_start(
        reg,
        3_800_000,
        span=2500,
        gen_id="gen6_universal_belief",
        key="neural_seed_start",
        range_key="neural_seed_range",
    )
    assert side_ov is False


def test_p0_3_single_rule_4fan_config_encoding_and_payout():
    """P0-3: Single-entry `--rule-mix '4:add_di:1.0'` must switch base `cfg.max_fan` to 4,
    encode `global_obs[48..51] == [4/6, 0, 1, 0]`, and pay 16 pts (vs 8 pts under 3-fan cap)."""
    from engine.config import RuleConfig
    from engine.fan_calc import WinContext, calculate_fan
    from tools.train_v7_ppo import _resolve_rule_setup

    base3 = RuleConfig(base_score=1, max_fan=3, self_draw_mode="add_di", ming_gang_each=1, buji_gang_each=0)
    cfg4, rm4 = _resolve_rule_setup("4:add_di:1.0", base3)
    assert cfg4.max_fan == 4 and cfg4.self_draw_mode == "add_di"
    assert rm4 is not None and len(rm4) == 1 and rm4[0][0].max_fan == 4

    # Default empty rule-mix preserves 3-fan
    cfg_def, rm_def = _resolve_rule_setup("", base3)
    assert cfg_def.max_fan == 3 and rm_def is None

    # Verify v8 global_obs[48..51] encoding under 4-fan game
    g4 = Game(seed=777, config=cfg4)
    st4 = g4.reset()
    rec4 = PublicRecorder(g4)
    _, glob4, _, _, _ = encode_v8_from_game(st4, rec4, 0, g4.legal_actions(0))
    assert np.isclose(glob4[48], 4.0 / 6.0)
    assert glob4[49] == 0.0 and glob4[50] == 1.0 and glob4[51] == 0.0

    # Same 4-fan pure-suit seven-pairs hand (pure_suit=2 + seven_pairs=2 = 4 fan):
    # pays 8 pts under 3-fan cap, 16 pts under 4-fan cap!
    h_4fan = Hand.from_strings("1W 1W 2W 2W 3W 3W 5W 5W 7W 7W 8W 8W 9W 9W".split())
    res3 = calculate_fan(h_4fan, WinContext(self_draw=False), base3)
    res4 = calculate_fan(h_4fan, WinContext(self_draw=False), cfg4)
    assert res3.fan == 3 and res3.score_per_payer == 8
    assert res4.fan == 4 and res4.score_per_payer == 16


def test_p1_weighted_override_ce_and_aux_replay_missing_mask(tmp_path: Path):
    """P1-4 & P1-5: Verify `_weighted_policy_ce` boosts override sample weight and
    `_AuxShardReplayBuffer` masks absent optional heads rather than feeding fake zero targets."""
    from tools.train_v7_ppo import _AuxShardReplayBuffer
    from tools.train_v7_sl import _weighted_policy_ce

    logits = torch.tensor([[2.0, 0.0], [0.0, 2.0]], requires_grad=True)
    targets = torch.tensor([0, 0], dtype=torch.long)  # sample 1 is wrong!
    ov = torch.tensor([False, True])
    l1 = _weighted_policy_ce(logits, targets, ov, override_weight=1.0)
    l5 = _weighted_policy_ce(logits, targets, ov, override_weight=5.0)
    assert float(l5.item()) > float(l1.item()) * 1.4

    # Create a legacy-style shard WITHOUT oracle_pong_trap / oracle_big_dealin / oracle_opp_qidu
    n = 16
    np.savez_compressed(
        tmp_path / "shard_0000.npz",
        tile_obs=np.zeros((n, 27, 42), dtype=np.float16),
        global_obs=np.zeros((n, 56), dtype=np.float16),
        seq_tiles=np.full((n, 128), 27, dtype=np.uint8),
        seq_meta=np.zeros((n, 128, 14), dtype=np.float16),
        legal_mask=np.ones((n, 637), dtype=np.bool_),
        action_idx=np.zeros((n,), dtype=np.int16),
        final_score=np.zeros((n,), dtype=np.float32),
        phase_id=np.full((n,), 2, dtype=np.uint8),
        oracle_dealin=np.zeros((n, 27), dtype=np.uint8),
        oracle_tile_loc=np.ones((n, 27, 4), dtype=np.uint8),
        oracle_opp_tenpai=np.zeros((n, 3), dtype=np.uint8),
        oracle_opp_pure=np.zeros((n, 3, 3), dtype=np.uint8),
        oracle_opp_active=np.ones((n, 3), dtype=np.uint8),
    )
    buf = _AuxShardReplayBuffer(tmp_path, seed=7)
    *_, flags = buf.sample_batch(8, torch.device("cpu"))
    assert flags == {"has_gen4": False, "has_next_opp": False, "has_qidu": False}


def test_audit_p0_strict_promotion_rule_config_validation(tmp_path: Path):
    """Audit P0-1: Formal promotion must validate ALL RuleConfig fields on BOTH Tier 1 and Tier 2.

    Covers all 7 cases:
    - normal active rule passes
    - wrong max_fan rejected
    - missing rule_config rejected
    - empty {} rule_config rejected
    - modified base_score (1->2) rejected
    - modified ming_gang_each (1->0) rejected
    - Tier 1 vs Tier 2 rule_config mismatch / missing Tier 1 rule_config rejected
    """
    import argparse
    import json
    from engine.config import active_rule_config
    from tools.promote_v7_gen import (
        ARENA_SEED_BASE,
        NEURAL_SEED_BASE,
        _cmd_arena,
        _rule_config_dict,
        file_sha256,
        load_registry,
        save_registry,
    )

    def _make_arena(deals: int, seed_start: int, cand_sha: str, champ_sha: str) -> dict:
        policies = ["v7_ppo", "v7_sl", "assistant_det", "v9_flush_push_cal_det"]
        scores_map = {"v7_ppo": 0.25, "v7_sl": 0.05, "assistant_det": 0.05, "v9_flush_push_cal_det": -0.35}
        games = []
        for d in range(deals):
            seed = seed_start + d
            dealer = seed % 4
            for rot in range(4):
                lineup = policies[-rot:] + policies[:-rot] if rot else list(policies)
                seats = []
                for p, pol in enumerate(lineup):
                    jitter = ((d % 5) - 2) * 0.05 if pol == "v7_ppo" else -((d % 5) - 2) * 0.05 if pol == "v9_flush_push_cal_det" else 0.0
                    sc = round(scores_map[pol] + jitter, 4)
                    seats.append(
                        {
                            "seat": p,
                            "policy": pol,
                            "score": sc,
                            "won": sc > 0,
                            "self_draw": False,
                            "dealt_in": 1 if sc < 0 else 0,
                            "dealt_in_to_flush": 0,
                            "kongs": 0,
                            "blowup": (d % 10 == 0 and pol in ("v7_ppo", "v7_sl")),
                            "big_win": False,
                            "unready_end": False,
                            "flush": False,
                        }
                    )
                games.append(
                    {
                        "deal_idx": d,
                        "rot": rot,
                        "seed": seed,
                        "dealer": dealer,
                        "lineup": lineup,
                        "finished": True,
                        "steps": 40,
                        "seats": seats,
                    }
                )
        return {
            "policies": policies,
            "deals": deals,
            "rotate": True,
            "seed_start": seed_start,
            "seed_min": seed_start,
            "seed_max": seed_start + deals - 1,
            "rule_config": _rule_config_dict(active_rule_config()),
            "checkpoint_sha256": {"v7_ppo": cand_sha, "v7_sl": champ_sha},
            "games": games,
        }

    cand = tmp_path / "cand.pt"
    champ = tmp_path / "champ.pt"
    cand.write_bytes(b"cand-weights")
    champ.write_bytes(b"champ-weights")
    sha_c = file_sha256(cand)
    sha_ch = file_sha256(champ)
    std_rule = _rule_config_dict(active_rule_config())

    def _run_case(name: str, *, t2_rule_mode: str, t1_rule_override="STANDARD") -> bool:
        reg_p = tmp_path / f"reg_{name}.json"
        t1_entry = {
            "gen_id": "trial",
            "checkpoint": str(cand),
            "candidate_sha256": sha_c,
            "parent_champion_id": "base",
            "champion_sha256": sha_ch,
            "neural_seed_start": NEURAL_SEED_BASE,
            "neural_seed_range": [NEURAL_SEED_BASE, NEURAL_SEED_BASE + 2499],
            "neural_gate": {"deals": 2500, "games": 10000, "score_vs_sl": 0.25, "ci95": 0.08},
            "neural_passed": True,
            "promoted": False,
        }
        if t1_rule_override == "STANDARD":
            t1_entry["rule_config"] = dict(std_rule)
        elif t1_rule_override is not None:
            t1_entry["rule_config"] = t1_rule_override
        save_registry(
            reg_p,
            {
                "schema_version": "v7_league_registry_v1",
                "current_champion": "base",
                "generations": [
                    {"gen_id": "base", "checkpoint": str(champ), "candidate_sha256": sha_ch, "promoted": True},
                    t1_entry,
                ],
            },
        )
        arena_data = _make_arena(deals=40, seed_start=ARENA_SEED_BASE, cand_sha=sha_c, champ_sha=sha_ch)
        if t2_rule_mode == "normal":
            arena_data["rule_config"] = dict(std_rule)
        elif t2_rule_mode == "wrong_max_fan":
            arena_data["rule_config"] = {**std_rule, "max_fan": std_rule["max_fan"] + 1}
        elif t2_rule_mode == "missing":
            arena_data.pop("rule_config", None)
        elif t2_rule_mode == "empty":
            arena_data["rule_config"] = {}
        elif t2_rule_mode == "base_score_2":
            arena_data["rule_config"] = {**std_rule, "base_score": 2}
        elif t2_rule_mode == "ming_gang_0":
            arena_data["rule_config"] = {**std_rule, "ming_gang_each": 0}
        arena_p = tmp_path / f"arena_{name}.json"
        arena_p.write_text(json.dumps(arena_data), encoding="utf-8")
        args = argparse.Namespace(
            arena_json=arena_p,
            candidate_ckpt=cand,
            champion_ckpt=champ,
            candidate_policy="v7_ppo",
            champion_policy="v7_sl",
            deals=40,
            min_deals=20,
            min_paired_deals=20,
            require_full_rotation=True,
            seed_start=None,
            workers=1,
            min_diff=-0.02,
            require_arena_sig=False,
            max_anchor_regression=0.10,
            max_blowup_regression=0.010,
            allow_arena_only=False,
            trust_legacy_arena=False,
            allow_reused_seeds=False,
            out=None,
            gen_id="trial",
            registry=reg_p,
        )
        _cmd_arena(args)
        return load_registry(reg_p)["current_champion"] == "trial"

    assert _run_case("normal", t2_rule_mode="normal") is True
    assert _run_case("wrong_max_fan", t2_rule_mode="wrong_max_fan") is False
    assert _run_case("missing", t2_rule_mode="missing") is False
    assert _run_case("empty", t2_rule_mode="empty") is False
    assert _run_case("base_score_2", t2_rule_mode="base_score_2") is False
    assert _run_case("ming_gang_0", t2_rule_mode="ming_gang_0") is False
    assert _run_case(
        "t1_t2_mismatch",
        t2_rule_mode="normal",
        t1_rule_override={**std_rule, "base_score": 2},
    ) is False
    assert _run_case("t1_missing", t2_rule_mode="normal", t1_rule_override=None) is False


def test_audit_p0_aux_replay_excludes_sl_validation_shards(tmp_path: Path):
    """Audit P0-2: PPO `_AuxShardReplayBuffer` must never read SL validation shards
    (auto via init ckpt `val_shards`, explicit `exclude_val_shards=2`, or auto 5% fallback)."""
    from tools.train_v7_ppo import _AuxShardReplayBuffer

    n = 12
    for s_idx in range(5):
        # Tag tile_obs[:, 0, 0] with s_idx so we can prove no val-shard row is ever sampled
        t_obs = np.full((n, 27, 42), float(s_idx), dtype=np.float16)
        np.savez_compressed(
            tmp_path / f"shard_{s_idx:04d}.npz",
            tile_obs=t_obs,
            global_obs=np.zeros((n, 56), dtype=np.float16),
            seq_tiles=np.full((n, 128), 27, dtype=np.uint8),
            seq_meta=np.zeros((n, 128, 14), dtype=np.float16),
            legal_mask=np.ones((n, 637), dtype=np.bool_),
            action_idx=np.zeros((n,), dtype=np.int16),
            deal_seed=np.full((n,), 1000 + s_idx, dtype=np.int32),
            final_score=np.zeros((n,), dtype=np.float32),
            phase_id=np.full((n,), 2, dtype=np.uint8),
            oracle_dealin=np.zeros((n, 27), dtype=np.uint8),
            oracle_tile_loc=np.ones((n, 27, 4), dtype=np.uint8),
            oracle_opp_tenpai=np.zeros((n, 3), dtype=np.uint8),
            oracle_opp_pure=np.zeros((n, 3, 3), dtype=np.uint8),
            oracle_opp_active=np.ones((n, 3), dtype=np.uint8),
        )

    # 1) Auto exclusion from SL checkpoint metadata `val_shards`
    buf_meta = _AuxShardReplayBuffer(
        tmp_path,
        seed=11,
        init_meta={"val_shards": ["shard_0003.npz", "shard_0004.npz"]},
        exclude_val_shards=-1,
    )
    assert [p.name for p in buf_meta.shards] == ["shard_0000.npz", "shard_0001.npz", "shard_0002.npz"]
    assert [p.name for p in buf_meta.excluded_shards] == ["shard_0003.npz", "shard_0004.npz"]
    for _ in range(15):
        t_b, *_ = buf_meta.sample_batch(6, torch.device("cpu"))
        vals = set(t_b[:, 0, 0].round().long().tolist())
        assert vals.issubset({0, 1, 2})

    # 2) Explicit `--aux-replay-exclude-val-shards 2`
    buf_exp = _AuxShardReplayBuffer(tmp_path, seed=11, exclude_val_shards=2)
    assert [p.name for p in buf_exp.excluded_shards] == ["shard_0003.npz", "shard_0004.npz"]

    # 3) Fail-safe default when init_meta has no `val_shards` (excludes tail >=1 shard)
    buf_auto = _AuxShardReplayBuffer(tmp_path, seed=11, init_meta={}, exclude_val_shards=-1)
    assert [p.name for p in buf_auto.excluded_shards] == ["shard_0004.npz"]


def test_audit_p1_ppo_resume_is_bit_exact_reproducible(tmp_path: Path, monkeypatch):
    """Audit P1-3: Continuous 2-update PPO vs 1-update stop + 1-update `--resume` must produce
    identical sample counts, opponent picks, LR, losses, and bit-for-bit identical weights (0 differing tensors)."""
    import json
    import sys
    from learning.models.tile_seq_net import V7_GLOBAL_DIM, V7_SEQ_LEN, V7_SEQ_META_DIM
    from tools import train_v7_ppo

    # Use V7 observation dims (supported on all local & Colab mahjong_rust builds) with full Gen5 heads & belief feedback
    cfg = TileSeqNetConfig(
        global_dim=V7_GLOBAL_DIM,
        seq_len=V7_SEQ_LEN,
        seq_meta_dim=V7_SEQ_META_DIM,
        d_model=32,
        d_seq=16,
        conv_blocks=1,
        transformer_layers=1,
        seq_layers=1,
        num_heads=4,
        seq_heads=4,
        dropout=0.0,
        enable_aux_heads=True,
        enable_cross_attn=True,
        enable_gen4_aux_heads=True,
        enable_next_opp_head=False,
        enable_qidu_aux_head=True,
        enable_belief_feedback=True,
    )
    torch.manual_seed(1234)
    init_m = TileSeqNet(cfg).eval()
    init_ckpt = tmp_path / "init_sl.pt"
    torch.save(
        {
            "architecture": "tile_seq_v7",
            "encoder_version": "rust.encoder.v7",
            "model_config": cfg.to_dict(),
            "model_state_dict": init_m.state_dict(),
            "val_shards": ["shard_0002.npz"],
        },
        init_ckpt,
    )

    # Create 3 tiny aux replay shards (2 train + 1 val)
    aux_dir = tmp_path / "aux_shards"
    aux_dir.mkdir()
    for s_idx in range(3):
        n = 24
        rng = np.random.default_rng(100 + s_idx)
        np.savez_compressed(
            aux_dir / f"shard_{s_idx:04d}.npz",
            tile_obs=rng.random((n, 27, 42)).astype(np.float16),
            global_obs=rng.random((n, V7_GLOBAL_DIM)).astype(np.float16),
            seq_tiles=np.full((n, V7_SEQ_LEN), 27, dtype=np.uint8),
            seq_meta=np.zeros((n, V7_SEQ_LEN, V7_SEQ_META_DIM), dtype=np.float16),
            legal_mask=np.ones((n, 637), dtype=np.bool_),
            action_idx=np.zeros((n,), dtype=np.int16),
            deal_seed=np.full((n,), 2000 + s_idx, dtype=np.int32),
            final_score=np.zeros((n,), dtype=np.float32),
            phase_id=np.full((n,), 2, dtype=np.uint8),
            oracle_dealin=np.zeros((n, 27), dtype=np.uint8),
            oracle_tile_loc=np.ones((n, 27, 4), dtype=np.uint8),
            oracle_opp_tenpai=np.zeros((n, 3), dtype=np.uint8),
            oracle_opp_pure=np.zeros((n, 3, 3), dtype=np.uint8),
            oracle_opp_active=np.ones((n, 3), dtype=np.uint8),
            oracle_pong_trap=np.zeros((n, 27), dtype=np.uint8),
            oracle_big_dealin=np.zeros((n, 27), dtype=np.uint8),
            oracle_opp_qidu=np.zeros((n, 3), dtype=np.uint8),
        )

    import mahjong_rust

    has_priv = hasattr(mahjong_rust.RustVecEnv(1), "encode_active_v7_privileged")

    def _base_argv(out_dir: Path) -> list[str]:
        argv = [
            "train_v7_ppo.py",
            "--init", str(init_ckpt),
            "--anchor-ckpt", str(init_ckpt),
            "--anchor-prob", "0.0",
            "--aux-replay-dir", str(aux_dir),
            "--aux-replay-coef", "0.20",
            "--aux-replay-batch", "8",
            "--archetype-prob", "0.35",
            "--ema-decay", "0.95",
            "--paired-rollout",
            "--num-envs", "2",
            "--games-per-update", "2",
            "--updates", "2",
            "--critic-warmup", "0",
            "--ppo-epochs", "1",
            "--minibatch-size", "16",
            "--lr", "1e-4",
            "--min-lr", "1e-5",
            "--eval-every", "1",
            "--eval-deals", "1",
            "--snapshot-every", "1",
            "--seed", "50000000",
            "--eval-seed-start", "2900000",
            "--device", "cpu",
            "--no-amp",
            "--out", str(out_dir),
        ]
        if has_priv:
            argv.extend(["--asymmetric-critic", "--ppo-aux-coef", "0.15"])
        return argv

    out_cont = tmp_path / "run_cont"
    out_split = tmp_path / "run_split"

    monkeypatch.setattr(sys, "argv", _base_argv(out_cont))
    train_v7_ppo.main()

    monkeypatch.setattr(sys, "argv", _base_argv(out_split) + ["--stop-at-update", "1"])
    train_v7_ppo.main()

    monkeypatch.setattr(sys, "argv", _base_argv(out_split) + ["--resume"])
    train_v7_ppo.main()

    hist_c = json.loads((out_cont / "reports" / "v7_ppo_history.json").read_text(encoding="utf-8"))
    hist_s = json.loads((out_split / "reports" / "v7_ppo_history.json").read_text(encoding="utf-8"))
    assert len(hist_c) == 2 and len(hist_s) == 2
    for u in (0, 1):
        for k in ("update", "lr", "opp", "rollout_samples", "rollout_score", "pg_loss", "vf_loss", "replay_aux_loss"):
            assert hist_c[u][k] == hist_s[u][k], f"Mismatch at upd {u+1} field {k}: {hist_c[u][k]} vs {hist_s[u][k]}"

    st_c = torch.load(out_cont / "latest_v7_ppo_trainstate.pt", map_location="cpu", weights_only=False)
    st_s = torch.load(out_split / "latest_v7_ppo_trainstate.pt", map_location="cpu", weights_only=False)
    sd_keys = ["model_state_dict", "ema_model_state_dict"] + (["priv_critic_state_dict"] if has_priv else [])
    for sd_key in sd_keys:
        diffs = [k for k in st_c[sd_key] if not torch.equal(st_c[sd_key][k], st_s[sd_key][k])]
        assert diffs == [], f"{sd_key} differed on {len(diffs)} tensors: {diffs[:5]}"


def test_audit_p1_legacy_drive_registry_sync_and_shard_resume_verification(tmp_path: Path):
    """Audit P1-4:
    (a) Existing Drive registry auto-merges missing `gen4_v8_multirule` and `seed_ledger` from repo registry.
    (b) SL shard `--resume` verifies per-shard teacher weight SHA-256, rule config, teachers, and `.npz` integrity.
    """
    import json
    import pytest
    from engine.config import active_rule_config
    from tools.generate_v7_sl_data import _base_rule_dict, _verify_resumed_shard
    from tools.promote_v7_gen import DEFAULT_REGISTRY, load_registry, save_registry, sync_registry_from_base

    # (a) Old Drive registry missing gen4_v8_multirule and seed_ledger, but having a custom local draft entry
    old_reg_path = tmp_path / "drive_registry.json"
    save_registry(
        old_reg_path,
        {
            "schema_version": "v7_league_registry_v1",
            "current_champion": "gen3_cross_attn_asym",
            "generations": [
                {"gen_id": "gen3_cross_attn_asym", "promoted": True, "neural_seed_range": [3100000, 3102499]},
                {"gen_id": "local_gen5_draft", "promoted": False, "notes": "keep-me"},
            ],
        },
    )
    info = sync_registry_from_base(old_reg_path, DEFAULT_REGISTRY)
    assert "gen4_v8_multirule" in info["added_generations"]
    merged = load_registry(old_reg_path)
    assert merged["current_champion"] == "gen3_cross_attn_asym"
    assert "seed_ledger" in merged
    gen_map = {g["gen_id"]: g for g in merged["generations"]}
    assert "gen4_v8_multirule" in gen_map
    assert gen_map["gen4_v8_multirule"]["neural_seed_range"] == [3200000, 3202499]
    assert gen_map["local_gen5_draft"]["notes"] == "keep-me"

    # (b) Per-shard provenance verification on SL `--resume`
    base_rule = _base_rule_dict(active_rule_config())
    prov = {
        "shard_idx": 0,
        "seed_start": 1100000,
        "games": 10,
        "encoder_version": "rust.encoder.v8",
        "rule_mix": "default",
        "base_rule_config": base_rule,
        "teachers": ["v7_ppo", "human_flush"],
        "record_teachers": ["v7_ppo"],
        "teacher_ckpt": "gen4.pt",
        "teacher_ckpt_sha256": "aaa111",
        "record_all_aux": True,
        "with_oracle": True,
        "with_gen4_oracle": True,
        "keep_forced": False,
    }
    sp = tmp_path / "shard_0000.npz"
    np.savez_compressed(
        sp,
        action_idx=np.zeros((8,), dtype=np.int16),
        meta_json=np.asarray(json.dumps(prov, sort_keys=True)),
    )
    entry = {"shard_idx": 0, "file": "shard_0000.npz", "samples": 8, "provenance": prov}
    common_kw = dict(
        expected_shard_idx=0,
        expected_seed_start=1100000,
        expected_games=10,
        expected_encoder_version="rust.encoder.v8",
        expected_rule_mix="default",
        expected_base_rule=base_rule,
        expected_teachers=["v7_ppo", "human_flush"],
        expected_record_teachers=["v7_ppo"],
        expected_teacher_ckpt_sha="aaa111",
        expected_record_all_aux=True,
        expected_with_oracle=True,
        expected_with_gen4_oracle=True,
        expected_keep_forced=False,
    )
    # Exact match succeeds
    _verify_resumed_shard(sp, entry, **common_kw)

    # Teacher weight SHA mismatch must fail
    with pytest.raises(ValueError, match="teacher_ckpt_sha256"):
        _verify_resumed_shard(sp, entry, **{**common_kw, "expected_teacher_ckpt_sha": "bbb222"})

    # Base rule mismatch must fail
    with pytest.raises(ValueError, match="base_rule_config"):
        _verify_resumed_shard(sp, entry, **{**common_kw, "expected_base_rule": {**base_rule, "base_score": 2}})

    # Teacher switch rejected by default, allowed ONLY with allow_teacher_switch=True (same weights!)
    with pytest.raises(ValueError, match="teachers"):
        _verify_resumed_shard(
            sp,
            entry,
            **{**common_kw, "expected_teachers": ["exact_v7_ppo", "human_flush"], "expected_record_teachers": ["exact_v7_ppo"]},
        )
    _verify_resumed_shard(
        sp,
        entry,
        **{
            **common_kw,
            "expected_teachers": ["exact_v7_ppo", "human_flush"],
            "expected_record_teachers": ["exact_v7_ppo"],
            "allow_teacher_switch": True,
        },
    )

    # Legacy shard without provenance must fail
    sp_legacy = tmp_path / "shard_0001.npz"
    np.savez_compressed(sp_legacy, action_idx=np.zeros((8,), dtype=np.int16))
    with pytest.raises(ValueError, match="lacks per-shard provenance"):
        _verify_resumed_shard(sp_legacy, {"shard_idx": 0, "file": "shard_0001.npz", "samples": 8}, **common_kw)


