"""Vectorized GPU-batched Self-Play PPO trainer for `TileSeqNet` (`encoder.v7`).

Uses `mahjong_rust.RustVecEnv` (256-512 parallel tables in Rust) + batched GPU
inference (`TileSeqNet`) for high-throughput million-game self-play RL:
- Zero Python `engine/` overhead during rollouts.
- Complete-game trajectories with exact zero-sum final scores (`score / 10.0`).
- Historical snapshot opponent pool + frozen SL anchor (at most 2 batched GPU
  forward passes per step: learner seats + opponent seats; 1 pass in pure 4-seat self-play).
- Low entropy (`0.001`) + relaxed KL penalty (`0.01`) so RL can push past teacher ceilings.
- Fast built-in 4-seat-rotated paired evaluation in `RustVecEnv` vs frozen SL anchor.

Usage:
    # Quick smoke test (CPU or GPU)
    python tools/train_v7_ppo.py --init outputs/v7_sl_smoke_run/best_v7_sl.pt --num-envs 32 --games-per-update 64 --updates 5 --eval-deals 16 --out outputs/v7_ppo_smoke

    # Production GPU self-play run (Colab L4/T4/A100: ~1M games over 2000 updates x 512 games)
    python tools/train_v7_ppo.py --init outputs/v7_sl_run1/best_v7_sl.pt --num-envs 256 --games-per-update 512 --updates 2000 --eval-every 25 --eval-deals 250 --resume --out outputs/v7_ppo_run1
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from engine.config import RuleConfig, active_rule_config
from learning.models.privileged_critic import (
    V7_PRIV_DIM,
    PrivilegedCritic,
    PrivilegedCriticConfig,
)
from learning.models.tile_seq_net import (
    V7_ACTION_SIZE,
    V7_GLOBAL_DIM,
    V7_NUM_TILES,
    V7_SEQ_LEN,
    V7_SEQ_META_DIM,
    V7_TILE_DIM,
    V8_GLOBAL_DIM,
    V8_SEQ_LEN,
    V8_SEQ_META_DIM,
    V8_TILE_DIM,
    V9_GLOBAL_DIM,
    V9_OPP_DIM,
    V9_SEQ_LEN,
    V9_SEQ_META_DIM,
    V9_TILE_DIM,
    TileSeqNet,
    TileSeqNetConfig,
)
from policies.tile_seq_policy import load_tile_seq_model
from tools.generate_v7_sl_data import _parse_rule_mix, _pick_rule_for_seed


def _select_device(device_arg: str) -> torch.device:
    if device_arg != "auto":
        return torch.device(device_arg)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _amp_settings(device: torch.device, no_amp: bool) -> tuple[bool, torch.dtype | None]:
    if no_amp or device.type != "cuda":
        return False, None
    if torch.cuda.is_bf16_supported():
        return True, torch.bfloat16
    return True, torch.float16


def _unpack_batch(
    n: int,
    tile_f,
    glob_f,
    seq_t,
    seq_m,
    mask_b,
    *,
    is_v8: bool = False,
):
    g_dim = V8_GLOBAL_DIM if is_v8 else V7_GLOBAL_DIM
    s_len = V8_SEQ_LEN if is_v8 else V7_SEQ_LEN
    s_meta = V8_SEQ_META_DIM if is_v8 else V7_SEQ_META_DIM
    t_dim = V8_TILE_DIM if is_v8 else V7_TILE_DIM
    tile_np = np.asarray(tile_f, dtype=np.float32).reshape(n, V7_NUM_TILES, t_dim)
    glob_np = np.asarray(glob_f, dtype=np.float32).reshape(n, g_dim)
    seq_t_np = np.asarray(seq_t, dtype=np.int64).reshape(n, s_len)
    seq_m_np = np.asarray(seq_m, dtype=np.float32).reshape(n, s_len, s_meta)
    mask_np = np.asarray(mask_b, dtype=np.bool_).reshape(n, V7_ACTION_SIZE)
    return tile_np, glob_np, seq_t_np, seq_m_np, mask_np


def _unpack_v7_batch(n: int, tile_f, glob_f, seq_t, seq_m, mask_b):
    return _unpack_batch(n, tile_f, glob_f, seq_t, seq_m, mask_b, is_v8=False)


def _unpack_v9_batch(n: int, tile_f, opp_f, glob_f, seq_t, seq_m, mask_b):
    tile_np = np.asarray(tile_f, dtype=np.float32).reshape(n, V7_NUM_TILES, V9_TILE_DIM)
    opp_np = np.asarray(opp_f, dtype=np.float32).reshape(n, 3, V9_OPP_DIM)
    glob_np = np.asarray(glob_f, dtype=np.float32).reshape(n, V9_GLOBAL_DIM)
    seq_t_np = np.asarray(seq_t, dtype=np.int64).reshape(n, V9_SEQ_LEN)
    seq_m_np = np.asarray(seq_m, dtype=np.float32).reshape(n, V9_SEQ_LEN, V9_SEQ_META_DIM)
    mask_np = np.asarray(mask_b, dtype=np.bool_).reshape(n, V7_ACTION_SIZE)
    return tile_np, glob_np, seq_t_np, seq_m_np, mask_np, opp_np


def _model_enc_ver(model: TileSeqNet) -> str:
    if model.config.is_v9:
        return "v9"
    if model.config.is_v8:
        return "v8"
    return "v7"


def _encode_active_pair(
    vec_env,
    learner: TileSeqNet,
    opponent: TileSeqNet | None,
    *,
    want_priv: bool = False,
):
    """Encode active tables for learner (v7/v8/v9) and optional cross-version opponent.

    Returns 6-tuples `(tile, glob, seq_t, seq_m, mask, opp_or_None)` for both learner and opponent.
    """
    l_ver = _model_enc_ver(learner)
    o_ver = _model_enc_ver(opponent) if opponent is not None else l_ver

    if l_ver == "v9":
        if want_priv:
            env_ids, actors, tf, of, gf, st, sm, mb, pf = vec_env.encode_active_v9_privileged()
        else:
            env_ids, actors, tf, of, gf, st, sm, mb = vec_env.encode_active_v9()
            pf = None
    elif l_ver == "v8":
        of = None
        if want_priv:
            env_ids, actors, tf, gf, st, sm, mb, pf = vec_env.encode_active_v8_privileged()
        else:
            env_ids, actors, tf, gf, st, sm, mb = vec_env.encode_active_v8()
            pf = None
    else:
        of = None
        if want_priv:
            env_ids, actors, tf, gf, st, sm, mb, pf = vec_env.encode_active_v7_privileged()
        else:
            env_ids, actors, tf, gf, st, sm, mb = vec_env.encode_active_v7()
            pf = None

    n_act = len(env_ids)
    if n_act == 0:
        return env_ids, actors, None, None, None
    if l_ver == "v9":
        l_pack = _unpack_v9_batch(n_act, tf, of, gf, st, sm, mb)
    else:
        l_pack = (*_unpack_batch(n_act, tf, gf, st, sm, mb, is_v8=(l_ver == "v8")), None)
    priv_np = np.asarray(pf, dtype=np.float32).reshape(n_act, V7_PRIV_DIM) if pf is not None else None

    if opponent is not None and o_ver != l_ver:
        if o_ver == "v9":
            _, _, otf, oof, ogf, ost, osm, omb = vec_env.encode_active_v9()
            o_pack = _unpack_v9_batch(n_act, otf, oof, ogf, ost, osm, omb)
        else:
            _, _, otf, ogf, ost, osm, omb = (
                vec_env.encode_active_v8() if o_ver == "v8" else vec_env.encode_active_v7()
            )
            o_pack = (*_unpack_batch(n_act, otf, ogf, ost, osm, omb, is_v8=(o_ver == "v8")), None)
    else:
        o_pack = l_pack
    return env_ids, actors, l_pack, o_pack, priv_np


def _state_dict_sha256(model: TileSeqNet) -> str:
    """Fast deterministic SHA-256 over `model.state_dict()` tensor shapes & raw bytes."""
    h = hashlib.sha256()
    sd = model.state_dict()
    for k in sorted(sd.keys()):
        t = sd[k].detach().cpu().contiguous()
        h.update(k.encode("utf-8"))
        h.update(str(tuple(t.shape)).encode("ascii"))
        h.update(str(t.dtype).encode("ascii"))
        h.update(t.numpy().tobytes())
    return h.hexdigest()


def _resolve_rule_setup(
    rule_mix_spec: str,
    base_cfg: RuleConfig,
) -> tuple[RuleConfig, list[tuple[RuleConfig, float]] | None]:
    """Resolve effective base `RuleConfig` and optional per-seed `rule_mix`.

    Fixes single-rule `--rule-mix '4:add_di:1.0'`: when `rule_mix` specifies a single rule,
    `effective_cfg` itself becomes that rule so BOTH `RustVecEnv` training tables and internal
    paired peak-selection (`_evaluate_paired_vs_anchor`) run under the requested rule!
    """
    if not rule_mix_spec or not rule_mix_spec.strip():
        return base_cfg, None
    rm = _parse_rule_mix(rule_mix_spec, base_cfg)
    if len(rm) == 1:
        return rm[0][0], rm
    return base_cfg, rm


def _apply_env_rule(vec_env, env_idx: int, rule_mix: list[tuple[RuleConfig, float]] | None, seed: int) -> None:
    if not rule_mix or not hasattr(vec_env, "set_env_rule"):
        return
    rcfg = _pick_rule_for_seed(rule_mix, seed)
    vec_env.set_env_rule(
        env_idx,
        rcfg.base_score,
        rcfg.max_fan,
        rcfg.self_draw_mode,
        rcfg.ming_gang_each,
        rcfg.buji_gang_each,
    )


def _seat_persona_id(seed: int, seat: int, archetype_prob: float) -> int:
    """Deterministic per-(deal_seed, seat) opponent persona: 0=champ, 1=flush, 2=qidu, 3=greed, 4=pong."""
    if archetype_prob <= 0.0:
        return 0
    # SplitMix64 hash on (seed, seat) for exact cross-rotation deal symmetry
    x = ((int(seed) * 0x9E3779B97F4A7C15) ^ (int(seat + 1) * 0xBF58476D1CE4E5B9)) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    x = x ^ (x >> 31)
    u = (x & 0xFFFFFFFF) / float(0x100000000)
    if u >= archetype_prob:
        return 0
    return 1 + int((x >> 32) % 4)


@torch.no_grad()
def _apply_gpu_archetype_logits(
    logits: torch.Tensor,
    tile_t: torch.Tensor,
    glob_t: torch.Tensor,
    mask_t: torch.Tensor,
    persona_np: np.ndarray,
) -> torch.Tensor:
    """Calibrated vectorized GPU opponent style perturbation (1=flush, 2=qidu, 3=greed, 4=pong).

    Aligned 1:1 in scale and triggers with `policies/human_archetypes.py` (swap_three,
    declare_void, 3-void-1 / 2-void-1 flush chase, 4+ pair qidu protection, greed pass-win,
    and aggressive pong-drive) while consuming strictly the opponent's own observation tensor.
    """
    if not np.any(persona_np > 0):
        return logits
    p_t = torch.from_numpy(persona_np).to(logits.device, dtype=torch.long)
    out = logits.clone()
    dev = logits.device

    counts = torch.round(tile_t[:, :, 4] * 4.0)             # [N, 27] own concealed counts 0..4
    own_meld_val = tile_t[:, :, 10]                         # [N, 27] >0 for pong/kong
    own_meld = (own_meld_val > 0.1).float()                 # [N, 27]
    is_void = tile_t[:, :, 26] > 0.5                        # [N, 27] own void suit mask
    n_melds = own_meld.sum(dim=-1)                          # [N]
    has_melds = n_melds > 0.5                               # [N]
    has_void_in_hand = ((counts > 0.5) & is_void).any(dim=-1)
    wall_rem = glob_t[:, 5] * 108.0                         # [N]

    is_swap = glob_t[:, 0] > 0.5
    is_decl = glob_t[:, 1] > 0.5
    is_play = ~(is_swap | is_decl)

    c_suits = counts.view(-1, 3, 9).sum(dim=-1) + 3.0 * own_meld.view(-1, 3, 9).sum(dim=-1)  # [N, 3]

    # ---------- Opening Phase (Swap Three 142..637 & Declare Void 139..142) ----------
    m_open_flush = (p_t == 1) & (is_swap | is_decl)
    if m_open_flush.any():
        out[m_open_flush] = out[m_open_flush] * (0.65 / 1.20)
        max_s = c_suits.argmax(dim=-1)
        min_s = c_suits.argmin(dim=-1)
        for s_idx in range(3):
            sw_lo, sw_hi = 142 + 165 * s_idx, 142 + 165 * (s_idx + 1)
            is_max = (max_s == s_idx) & m_open_flush & is_swap
            is_not_max = (max_s != s_idx) & m_open_flush & is_swap
            if is_max.any():
                out[is_max, sw_lo:sw_hi] -= 4.2
            if is_not_max.any():
                short_b = torch.where(c_suits[is_not_max, s_idx] <= 4.0, 2.5, 1.2).unsqueeze(1)
                out[is_not_max, sw_lo:sw_hi] += short_b
            is_min_decl = (min_s == s_idx) & m_open_flush & is_decl
            if is_min_decl.any():
                out[is_min_decl, 139 + s_idx] += 2.2

    m_open_qp = ((p_t == 2) | (p_t == 4)) & is_decl
    if m_open_qp.any():
        out[m_open_qp] = out[m_open_qp] * 0.60
        pairs_by_s = torch.div(counts.long().view(-1, 3, 9), 2, rounding_mode="floor").sum(dim=-1).float()
        out[m_open_qp, 139:142] -= 1.6 * pairs_by_s[m_open_qp]

    # ---------- Play Phase: 1 = human_flush (清一色狂魔) ----------
    m1 = (p_t == 1) & is_play
    if m1.any():
        out[m1] = out[m1] * (0.65 / 1.20)
        v_s = is_void.view(-1, 3, 9)[:, :, 0]                                   # [N, 3]
        m_s = own_meld.view(-1, 3, 9).sum(dim=-1) > 0.5                         # [N, 3]
        meld_suit_cnt = m_s.long().sum(dim=-1)                                  # [N]
        # Count active opponents void in each suit s (tile_t[:, s*9, 27..30], active = glob_t[:, 16..19] < 0.5)
        opp_active = (glob_t[:, 16:19] < 0.5).float()                           # [N, 3]
        opp_void_s = (tile_t[:, [0, 9, 18], 27:30] > 0.5).float()               # [N, 3(suit), 3(opp)]
        other_void_cnt = (opp_void_s * opp_active.unsqueeze(1)).sum(dim=-1)     # [N, 3]

        best_str = torch.zeros_like(wall_rem)
        best_suit = torch.zeros_like(p_t)
        for s_idx in range(3):
            ok_s = (~v_s[:, s_idx]) & ((meld_suit_cnt == 0) | ((meld_suit_cnt == 1) & m_s[:, s_idx]))
            cnt = c_suits[:, s_idx]
            ov = other_void_cnt[:, s_idx]
            st_s = torch.zeros_like(wall_rem)
            st_s = torch.where((cnt >= 9.0), torch.full_like(st_s, 1.00), st_s)
            st_s = torch.where((cnt >= 7.0) & (wall_rem >= 28.0), torch.maximum(st_s, torch.full_like(st_s, 0.75)), st_s)
            st_s = torch.where((cnt >= 8.0) & (wall_rem >= 12.0), torch.maximum(st_s, 0.85 + 0.15 * (cnt - 8.0).clamp(min=0.0)), st_s)
            st_s = torch.where((ov >= 2.0) & (cnt >= 5.0) & (wall_rem >= 18.0), torch.maximum(st_s, 0.90 + 0.12 * (cnt - 5.0).clamp(min=0.0)), st_s)
            st_s = torch.where((ov >= 3.0) & (cnt >= 4.0) & (wall_rem >= 18.0), torch.maximum(st_s, 1.15 + 0.12 * (cnt - 4.0).clamp(min=0.0)), st_s)
            st_s = torch.where(ok_s, st_s.clamp(max=1.60), torch.zeros_like(st_s))
            better = st_s > best_str
            best_str = torch.where(better, st_s, best_str)
            best_suit = torch.where(better, torch.full_like(best_suit, s_idx), best_suit)

        af = m1 & (best_str > 0.0)
        if af.any():
            tile_suits = (torch.arange(27, device=dev) // 9).unsqueeze(0)       # [1, 27]
            is_dom = tile_suits == best_suit.unsqueeze(1)                       # [N, 27]
            is_off_nv = (~is_dom) & (~is_void)
            has_off = (counts * is_off_nv.float()).sum(dim=-1) > 0.5            # [N]
            st_col = (best_str / 1.20).unsqueeze(1)                             # temperature-matched

            can_shed = af & (~has_void_in_hand)
            if can_shed.any():
                disc_b = torch.where(
                    is_off_nv,
                    5.2 * st_col,
                    torch.where(is_dom & has_off.unsqueeze(1), -3.5 * st_col, torch.zeros_like(st_col)),
                )
                out[:, 0:27] = out[:, 0:27] + torch.where(can_shed.unsqueeze(1), disc_b, 0.0)

            pong_b = torch.where(is_dom, 4.2 * st_col, -7.5 * st_col)
            kong_b = torch.where(is_dom, 4.0 * st_col, -7.0 * st_col)
            af_col = af.unsqueeze(1)
            out[:, 27:54] = out[:, 27:54] + torch.where(af_col, pong_b, 0.0)
            out[:, 58:85] = out[:, 58:85] + torch.where(af_col, kong_b, 0.0)
            # Pass mixed cheap win when 1-2 off-suit tiles remain early/mid game
            off_cnt = (counts * is_off_nv.float()).sum(dim=-1)
            pass_flush = af & (wall_rem >= 18.0) & (off_cnt >= 1.0) & (off_cnt <= 2.0) & mask_t[:, 54] & mask_t[:, 57]
            if pass_flush.any():
                out[pass_flush, 57] += 3.0

    # ---------- Play Phase: 2 = human_qidu (七对门清党) ----------
    m2 = (p_t == 2) & is_play & (~has_melds) & (wall_rem >= 6.0)
    if m2.any():
        nv_counts = torch.where(is_void, torch.zeros_like(counts), counts)
        pair_slots = torch.div(nv_counts.long(), 2, rounding_mode="floor").sum(dim=-1)
        aq = m2 & (pair_slots >= 4)
        if aq.any():
            out[aq] = out[aq] * (0.60 / 1.15)
            q_str = torch.where(pair_slots >= 5, 2.10 / 1.15, 1.35 / 1.15).unsqueeze(1)
            out[aq, 27:54] -= 9.5 * q_str[aq]
            out[aq, 58:139] -= 8.5 * q_str[aq]
            aq_clean = aq & (~has_void_in_hand)
            if aq_clean.any():
                mid_mask = ((torch.arange(27, device=dev) % 9) >= 2) & ((torch.arange(27, device=dev) % 9) <= 6)
                tenpai_mid = ((pair_slots >= 6).unsqueeze(1) & mid_mask.unsqueeze(0)).float() * 1.3
                q_disc = torch.where(
                    (counts == 1.0) & (~is_void),
                    6.2 * q_str + tenpai_mid,
                    torch.where(
                        (counts == 3.0) & (~is_void),
                        5.5 * q_str,
                        torch.where((counts == 2.0) | (counts == 4.0), -7.5 * q_str, torch.zeros_like(q_str)),
                    ),
                )
                out[:, 0:27] = out[:, 0:27] + torch.where(aq_clean.unsqueeze(1), q_disc, 0.0)

    # ---------- Play Phase: 3 = human_greed (贪牌赌徒) ----------
    m3 = (p_t == 3) & is_play
    if m3.any():
        out[m3] = out[m3] * (0.65 / 1.25)
        active_opps = (glob_t[:, 16:19] < 0.5).long().sum(dim=-1)
        from_prev = glob_t[:, 44] > 0.5
        # Estimate whether hand lacks big-hand structure (not pure suit & <3 melds) -> cheap 0-1 fan discard win
        v_s3 = is_void.view(-1, 3, 9)[:, :, 0]
        max_s3 = c_suits.masked_fill(v_s3, -99.0).max(dim=-1).values
        likely_cheap = (max_s3 < 13.5) & (n_melds <= 2.5)
        can_win_pass = m3 & mask_t[:, 54] & mask_t[:, 57]
        g_strong = can_win_pass & likely_cheap & (wall_rem >= 16.0) & (active_opps >= 2)
        g_mild = can_win_pass & (~g_strong) & (wall_rem >= 26.0) & (active_opps >= 2)
        if g_strong.any():
            out[g_strong, 57] += (5.0 + 1.2 * from_prev[g_strong].float())
        if g_mild.any():
            out[g_mild, 57] += 2.6
        can_kong3 = m3 & (wall_rem >= 6.0)
        if can_kong3.any():
            out[can_kong3, 58:139] += 3.0
        m3_clean = m3 & (~has_void_in_hand)
        if m3_clean.any():
            keep_pair = torch.where(counts >= 2.0, -1.0, 0.0)
            out[:, 0:27] = out[:, 0:27] + torch.where(m3_clean.unsqueeze(1), keep_pair, 0.0)

    # ---------- Play Phase: 4 = human_pong (猛攻碰碰党) ----------
    m4 = (p_t == 4) & is_play
    if m4.any():
        out[m4] = out[m4] * (0.70 / 1.15)
        pairs_or_trips = ((counts >= 2.0) & (~is_void)).long().sum(dim=-1)
        p_high = m4 & ((n_melds >= 2.0) | (pairs_or_trips >= 4))
        p_mid = m4 & (~p_high) & (((n_melds >= 1.0) & (pairs_or_trips >= 2)) | (pairs_or_trips >= 3))
        if p_high.any():
            out[p_high, 27:54] += 4.4
        if p_mid.any():
            out[p_mid, 27:54] += 2.5
        m4_kong = m4 & (wall_rem >= 6.0)
        if m4_kong.any():
            out[m4_kong, 58:139] += 2.2
        p_drive = (p_high | p_mid) & (~has_void_in_hand)
        if p_drive.any():
            hi_col = p_high.unsqueeze(1)
            s_bonus = torch.where(hi_col, 2.6, 1.6)
            p_pen = torch.where(hi_col, -2.6, -1.4)
            p_disc = torch.where((counts == 1.0) & (~is_void), s_bonus, torch.where(counts >= 2.0, p_pen, 0.0))
            out[:, 0:27] = out[:, 0:27] + torch.where(p_drive.unsqueeze(1), p_disc, 0.0)

    return out.masked_fill(~mask_t, -1e9)


@torch.no_grad()
def _batch_infer(
    model: TileSeqNet,
    tile_np: np.ndarray,
    glob_np: np.ndarray,
    seq_t_np: np.ndarray,
    seq_m_np: np.ndarray,
    mask_np: np.ndarray,
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype | None,
    greedy: bool = False,
    priv_critic: PrivilegedCritic | None = None,
    priv_np: np.ndarray | None = None,
    persona_np: np.ndarray | None = None,
    opp_np: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run one batched forward pass; returns `(actions_int, logp_f32, value_f32)` on CPU.

    When `priv_critic` and `priv_np` are provided, returns `V_priv(g_detached, priv_obs)` for
    low-variance asymmetric GAE while keeping Actor logits 100% public-only.
    """
    tile_t = torch.from_numpy(tile_np).to(device, non_blocking=True)
    glob_t = torch.from_numpy(glob_np).to(device, non_blocking=True)
    seq_tt = torch.from_numpy(seq_t_np).to(device, non_blocking=True)
    seq_mt = torch.from_numpy(seq_m_np).to(device, non_blocking=True)
    mask_t = torch.from_numpy(mask_np).to(device, non_blocking=True)
    opp_t = torch.from_numpy(opp_np).to(device, non_blocking=True) if opp_np is not None else None

    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
        if priv_critic is not None and priv_np is not None:
            out, feat_g = model.forward_with_features(
                tile_t, glob_t, seq_tt, seq_mt, legal_mask=mask_t, opp_obs=opp_t
            )
            priv_t = torch.from_numpy(priv_np).to(device, non_blocking=True)
            values = priv_critic(feat_g, priv_t).float()
        else:
            out = model(tile_t, glob_t, seq_tt, seq_mt, legal_mask=mask_t, opp_obs=opp_t)
            values = out.value.float()
    logits = out.policy_logits.float()
    if persona_np is not None:
        logits = _apply_gpu_archetype_logits(logits, tile_t, glob_t, mask_t, persona_np)

    log_probs = F.log_softmax(logits, dim=-1)
    if greedy:
        actions = logits.argmax(dim=-1)
    else:
        probs = log_probs.exp()
        actions = torch.multinomial(probs, num_samples=1).squeeze(-1)
    chosen_logp = log_probs.gather(1, actions.unsqueeze(-1)).squeeze(-1)
    return (
        actions.cpu().numpy().astype(np.int64),
        chosen_logp.cpu().numpy().astype(np.float32),
        values.cpu().numpy().astype(np.float32),
    )


def _compute_gae_for_trajectory(
    values: list[float],
    final_reward: float,
    gamma: float,
    gae_lambda: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Single-episode zero-intermediate-reward GAE with terminal reward at final step."""
    t_len = len(values)
    adv = np.zeros(t_len, dtype=np.float32)
    ret = np.zeros(t_len, dtype=np.float32)
    gae = 0.0
    for t in range(t_len - 1, -1, -1):
        r = final_reward if t == t_len - 1 else 0.0
        next_v = 0.0 if t == t_len - 1 else values[t + 1]
        delta = r + gamma * next_v - values[t]
        gae = delta + gamma * gae_lambda * gae
        adv[t] = gae
        ret[t] = gae + values[t]
    return adv, ret


def _compute_paired_gae(
    values: list[float],
    raw_score: float,
    opp_score: float,
    gamma: float,
    gae_lambda: float,
    paired_adv_weight: float = 0.45,
    paired_adv_decay: float = 0.85,
) -> tuple[np.ndarray, np.ndarray]:
    """Blend raw value-bootstrapped GAE with step-decayed counterfactual paired margin.

    - Value targets (`ret`) always stay calibrated on true raw game score (`raw_score / 10.0`).
    - Policy advantages (`adv`) blend per-step GAE with zero-deal-luck `(raw_score - opp_score) / 10.0`
      using an exponentially decaying weight `w_t = w0 * (decay ** t)`:
      * Early decisions (`t = 0..4`: swap/void/early tile shaping) share identical hands & wall with
        the mirrored table, so high `w_t` sharply cancels starting-hand luck.
      * Late decisions (`t >= 15`: defensive fold / push pivots) have diverged from the mirrored
        table, so `w_t -> 0` leaves credit assignment to per-step TD GAE.
    """
    adv_raw, ret = _compute_gae_for_trajectory(values, raw_score / 10.0, gamma, gae_lambda)
    w0 = max(0.0, min(1.0, float(paired_adv_weight)))
    if w0 <= 0.0 or len(adv_raw) == 0:
        return adv_raw, ret
    decay = max(0.0, min(1.0, float(paired_adv_decay)))
    t = np.arange(len(adv_raw), dtype=np.float32)
    w_t = (w0 * (decay ** t)).astype(np.float32)
    paired_diff = float(raw_score - opp_score) / 10.0
    adv = (1.0 - w_t) * adv_raw + w_t * paired_diff
    return adv.astype(np.float32), ret


def _should_add_snapshot_to_pool(
    elite_only: bool,
    eval_m: dict | None,
    best_eval_score: float,
    elite_margin: float,
) -> bool:
    """Gate whether a saved snapshot enters the dynamic opponent pool.

    When `elite_only=True`, unevaluated snapshots (`eval_m is None`) are NEVER added
    to the pool (preventing silent bypass when `snapshot_every` is not a multiple of `eval_every`).
    """
    if not elite_only:
        return True
    if eval_m is None or "score_vs_sl" not in eval_m:
        return False
    floor = max(0.0, best_eval_score - elite_margin) if best_eval_score > 0.0 else (best_eval_score - elite_margin)
    return float(eval_m["score_vs_sl"]) >= floor


def _scheduled_lr(
    upd: int,
    total_updates: int,
    critic_warmup: int,
    lr: float,
    min_lr: float,
    schedule: str = "cosine",
) -> float:
    """Compute update learning rate (constant during critic warmup, cosine/constant afterwards)."""
    if schedule == "constant" or min_lr >= lr or upd <= critic_warmup:
        return float(lr)
    span = max(1, total_updates - critic_warmup)
    prog = min(1.0, max(0.0, (upd - critic_warmup) / span))
    return float(min_lr + 0.5 * (lr - min_lr) * (1.0 + math.cos(math.pi * prog)))


def extract_oracle_targets_from_privileged(
    priv_t: torch.Tensor,
    tile_t: torch.Tensor,
    glob_t: torch.Tensor,
    *,
    include_qidu: bool = False,
    include_gen6_hand: bool = False,
) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
    """Reconstruct exact 4-head Oracle targets directly from GPU `(priv_t [B,144], tile_t [B,27,42], glob_t [B,48])`.

    Zero privileged leakage to Actor inputs: used strictly as training loss targets for `aux_*` heads.
    Bit-for-bit identical to `tools.generate_v7_sl_data.extract_oracle_labels`.
    """
    bsz = priv_t.shape[0]
    dev = priv_t.device
    ph_t = torch.full((bsz,), 3, dtype=torch.long, device=dev)
    ph_t = torch.where(glob_t[:, 2] > 0.5, torch.full_like(ph_t, 2), ph_t)
    ph_t = torch.where(glob_t[:, 1] > 0.5, torch.full_like(ph_t, 1), ph_t)
    ph_t = torch.where(glob_t[:, 0] > 0.5, torch.full_like(ph_t, 0), ph_t)

    o_dealin = (priv_t[:, 108:135] > 0.5).float()
    o_loc = torch.round(
        torch.stack(
            [priv_t[:, 81:108], priv_t[:, 0:27], priv_t[:, 27:54], priv_t[:, 54:81]],
            dim=-1,
        )
        * 4.0
    )
    o_tenpai = (priv_t[:, [135, 138, 141]] > 0.5).float()
    in_play = ph_t >= 2
    o_active = (in_play.unsqueeze(1) & (glob_t[:, 16:19] < 0.5)).float()

    is_pure = priv_t[:, [136, 139, 142]] > 0.5
    o_pure = torch.zeros((bsz, 3, 3), dtype=torch.float32, device=dev)
    o_qidu = torch.zeros((bsz, 3), dtype=torch.float32, device=dev)
    for rel_idx in range(3):
        hand_counts = priv_t[:, rel_idx * 27 : (rel_idx + 1) * 27]
        meld_vals = tile_t[:, :, 11 + rel_idx]
        for s_idx in range(3):
            s_lo, s_hi = s_idx * 9, (s_idx + 1) * 9
            has_suit = (hand_counts[:, s_lo:s_hi].sum(dim=-1) + meld_vals[:, s_lo:s_hi].sum(dim=-1)) > 1e-4
            o_pure[:, rel_idx, s_idx] = (is_pure[:, rel_idx] & has_suit).float()

        counts_int = torch.round(hand_counts * 4.0).long()
        has_melds = meld_vals.abs().sum(dim=-1) > 1e-4
        void_mask = (tile_t[:, :, 27 + rel_idx] > 0.5).long()
        has_void = (counts_int * void_mask).sum(dim=-1) > 0
        pair_slots = torch.div(counts_int, 2, rounding_mode="floor").sum(dim=-1)
        o_qidu[:, rel_idx] = ((o_active[:, rel_idx] > 0.5) & (~has_melds) & (~has_void) & (pair_slots >= 5)).float()

    if not include_qidu and not include_gen6_hand:
        return ph_t, (o_dealin, o_loc, o_tenpai, o_pure, o_active)
    z27 = torch.zeros((bsz, 27), dtype=torch.float32, device=dev)
    neg1 = torch.full((bsz,), -1, dtype=torch.long, device=dev)
    if not include_gen6_hand:
        return ph_t, (o_dealin, o_loc, o_tenpai, o_pure, o_active, z27, z27, neg1, o_qidu)
    o_hc = torch.round(priv_t[:, 0:81].view(bsz, 3, 27) * 4.0)
    z3x27 = torch.zeros((bsz, 3, 27), dtype=torch.float32, device=dev)
    z3_l = torch.zeros((bsz, 3), dtype=torch.long, device=dev)
    return ph_t, (o_dealin, o_loc, o_tenpai, o_pure, o_active, z27, z27, neg1, o_qidu, o_hc, z3x27, z3x27, z3_l, z3_l)


@torch.no_grad()
def _collect_paired_rollout_games(
    vec_env,
    learner: TileSeqNet,
    opponent: TileSeqNet,
    num_envs: int,
    target_games: int,
    seed_cursor: int,
    learner_seats_per_table: int,
    gamma: float,
    gae_lambda: float,
    paired_adv_weight: float,
    paired_adv_decay: float,
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype | None,
    priv_critic: PrivilegedCritic | None = None,
    collect_priv: bool = False,
    rule_mix: list[tuple[RuleConfig, float]] | None = None,
    archetype_prob: float = 0.0,
) -> tuple[dict[str, np.ndarray], dict, int]:
    """Mirrored same-deal paired rollouts in `RustVecEnv` for sharp variance-reduced PPO gradients."""
    learner.eval()
    opponent.eval()
    if priv_critic is not None:
        priv_critic.eval()
    want_priv = (priv_critic is not None) or collect_priv

    if learner_seats_per_table == 2:
        rot_patterns = ((True, False, True, False), (False, True, False, True))
    elif learner_seats_per_table == 1:
        rot_patterns = (
            (True, False, False, False),
            (False, True, False, False),
            (False, False, True, False),
            (False, False, False, True),
        )
    else:
        raise ValueError(f"--paired-rollout requires --learner-seats 1 or 2, got {learner_seats_per_table}")

    rots = len(rot_patterns)
    num_deals = max(1, target_games // rots)
    schedule: list[tuple[int, int, int, int]] = []
    for d in range(num_deals):
        seed = seed_cursor
        seed_cursor += 1
        dealer = seed % 4
        for r_idx in range(rots):
            schedule.append((d, seed, dealer, r_idx))

    total_target = len(schedule)
    active_envs = min(num_envs, total_target)
    seat_is_learner = np.zeros((num_envs, 4), dtype=np.bool_)
    env_opp_personas = np.zeros((num_envs, 4), dtype=np.int64)
    env_meta: list[tuple[int, int] | None] = [None] * num_envs

    cursor = 0
    for e in range(num_envs):
        if e < active_envs:
            d, seed, dealer, r_idx = schedule[cursor]
            cursor += 1
            _apply_env_rule(vec_env, e, rule_mix, seed)
            vec_env.reset_one(e, seed, dealer)
            env_meta[e] = (d, r_idx)
            seat_is_learner[e, :] = rot_patterns[r_idx]
            for s in range(4):
                env_opp_personas[e, s] = _seat_persona_id(seed, s, archetype_prob)
        else:
            env_meta[e] = None

    traj_tile: list[list[list[np.ndarray]]] = [[[] for _ in range(4)] for _ in range(num_envs)]
    traj_glob: list[list[list[np.ndarray]]] = [[[] for _ in range(4)] for _ in range(num_envs)]
    traj_seq_t: list[list[list[np.ndarray]]] = [[[] for _ in range(4)] for _ in range(num_envs)]
    traj_seq_m: list[list[list[np.ndarray]]] = [[[] for _ in range(4)] for _ in range(num_envs)]
    traj_mask: list[list[list[np.ndarray]]] = [[[] for _ in range(4)] for _ in range(num_envs)]
    traj_act: list[list[list[int]]] = [[[] for _ in range(4)] for _ in range(num_envs)]
    traj_logp: list[list[list[float]]] = [[[] for _ in range(4)] for _ in range(num_envs)]
    traj_val: list[list[list[float]]] = [[[] for _ in range(4)] for _ in range(num_envs)]
    traj_priv: list[list[list[np.ndarray]]] = [[[] for _ in range(4)] for _ in range(num_envs)]
    traj_opp: list[list[list[np.ndarray]]] = [[[] for _ in range(4)] for _ in range(num_envs)]

    deal_buf: list[list[tuple[int, list[float], dict[int, tuple]] | None]] = [
        [None] * rots for _ in range(num_deals)
    ]

    out_tile: list[np.ndarray] = []
    out_glob: list[np.ndarray] = []
    out_seq_t: list[np.ndarray] = []
    out_seq_m: list[np.ndarray] = []
    out_mask: list[np.ndarray] = []
    out_act: list[int] = []
    out_logp: list[float] = []
    out_adv: list[float] = []
    out_ret: list[float] = []
    out_priv: list[np.ndarray] = []
    out_opp: list[np.ndarray] = []
    has_opp_obs = bool(learner.config.is_v9)

    completed_games = 0
    learner_scores: list[float] = []
    deal_margins: list[float] = []
    total_decisions = 0

    def _flush_deal(d_idx: int) -> None:
        slots = deal_buf[d_idx]
        scores_by_rot = [slot[1] for slot in slots]  # type: ignore[index]
        per_deal_diffs: list[float] = []
        for r_idx in range(rots):
            slot = slots[r_idx]
            assert slot is not None
            _, sc_this, seat_trajs = slot
            for s, tr in seat_trajs.items():
                sc_l = sc_this[s]
                opp_scs = [scores_by_rot[o_r][s] for o_r in range(rots) if o_r != r_idx]
                sc_opp = float(np.mean(opp_scs))
                learner_scores.append(sc_l)
                per_deal_diffs.append(sc_l - sc_opp)
                t_tile, t_glob, t_st, t_sm, t_mask, t_act, t_logp, t_val, t_priv, t_opp = tr
                if t_act:
                    adv, ret = _compute_paired_gae(
                        t_val,
                        sc_l,
                        sc_opp,
                        gamma,
                        gae_lambda,
                        paired_adv_weight=paired_adv_weight,
                        paired_adv_decay=paired_adv_decay,
                    )
                    out_tile.extend(t_tile)
                    out_glob.extend(t_glob)
                    out_seq_t.extend(t_st)
                    out_seq_m.extend(t_sm)
                    out_mask.extend(t_mask)
                    out_act.extend(t_act)
                    out_logp.extend(t_logp)
                    out_adv.extend(adv.tolist())
                    out_ret.extend(ret.tolist())
                    if want_priv:
                        out_priv.extend(t_priv)
                    if has_opp_obs:
                        out_opp.extend(t_opp)
        if per_deal_diffs:
            deal_margins.append(float(np.mean(per_deal_diffs)))
        deal_buf[d_idx] = []

    while completed_games < total_target:
        env_ids, actors, l_pack, o_pack, priv_np = _encode_active_pair(
            vec_env, learner, opponent, want_priv=want_priv
        )
        n_act = len(env_ids)
        if n_act == 0 or l_pack is None or o_pack is None:
            break
        valid_pos = [i for i, e in enumerate(env_ids) if env_meta[e] is not None]
        if not valid_pos:
            break
        tile_np, glob_np, seq_t_np, seq_m_np, mask_np, opp_np = l_pack
        o_tile_np, o_glob_np, o_seq_t_np, o_seq_m_np, o_mask_np, o_opp_np = o_pack
        if len(valid_pos) < n_act:
            vp = np.asarray(valid_pos, dtype=np.int64)
            env_ids = [env_ids[i] for i in valid_pos]
            actors = [actors[i] for i in valid_pos]
            tile_np = tile_np[vp]
            glob_np = glob_np[vp]
            seq_t_np = seq_t_np[vp]
            seq_m_np = seq_m_np[vp]
            mask_np = mask_np[vp]
            if opp_np is not None:
                opp_np = opp_np[vp]
            o_tile_np = o_tile_np[vp]
            o_glob_np = o_glob_np[vp]
            o_seq_t_np = o_seq_t_np[vp]
            o_seq_m_np = o_seq_m_np[vp]
            o_mask_np = o_mask_np[vp]
            if o_opp_np is not None:
                o_opp_np = o_opp_np[vp]
            if priv_np is not None:
                priv_np = priv_np[vp]
            n_act = len(env_ids)

        is_l = np.array([seat_is_learner[e, a] for e, a in zip(env_ids, actors)], dtype=np.bool_)
        actions_all = np.zeros(n_act, dtype=np.int64)

        l_idx = np.nonzero(is_l)[0]
        if len(l_idx) > 0:
            l_act, l_logp, l_val = _batch_infer(
                learner,
                tile_np[l_idx],
                glob_np[l_idx],
                seq_t_np[l_idx],
                seq_m_np[l_idx],
                mask_np[l_idx],
                device,
                use_amp,
                amp_dtype,
                greedy=False,
                priv_critic=priv_critic,
                priv_np=priv_np[l_idx] if priv_np is not None else None,
                opp_np=opp_np[l_idx] if opp_np is not None else None,
            )
            actions_all[l_idx] = l_act
            total_decisions += len(l_idx)
            for k, pos in enumerate(l_idx):
                e = env_ids[pos]
                a = actors[pos]
                if int(mask_np[pos].sum()) > 1:
                    traj_tile[e][a].append(tile_np[pos].astype(np.float16))
                    traj_glob[e][a].append(glob_np[pos].astype(np.float16))
                    traj_seq_t[e][a].append(seq_t_np[pos].astype(np.uint8))
                    traj_seq_m[e][a].append(seq_m_np[pos].astype(np.float16))
                    traj_mask[e][a].append(mask_np[pos])
                    traj_act[e][a].append(int(l_act[k]))
                    traj_logp[e][a].append(float(l_logp[k]))
                    traj_val[e][a].append(float(l_val[k]))
                    if priv_np is not None:
                        traj_priv[e][a].append(priv_np[pos].astype(np.float16))
                    if opp_np is not None:
                        traj_opp[e][a].append(opp_np[pos].astype(np.float16))

        o_idx = np.nonzero(~is_l)[0]
        if len(o_idx) > 0:
            o_pers = (
                np.array([env_opp_personas[env_ids[pos], actors[pos]] for pos in o_idx], dtype=np.int64)
                if archetype_prob > 0.0
                else None
            )
            o_act, _, _ = _batch_infer(
                opponent,
                o_tile_np[o_idx],
                o_glob_np[o_idx],
                o_seq_t_np[o_idx],
                o_seq_m_np[o_idx],
                o_mask_np[o_idx],
                device,
                use_amp,
                amp_dtype,
                greedy=False,
                persona_np=o_pers,
                opp_np=o_opp_np[o_idx] if o_opp_np is not None else None,
            )
            actions_all[o_idx] = o_act

        vec_env.step_active(env_ids, actions_all.tolist())

        fin_flags = vec_env.finished_flags()
        if any(fin_flags):
            scores_all = vec_env.scores_all()
            for e in range(num_envs):
                if not fin_flags[e] or env_meta[e] is None:
                    continue
                d_idx, r_idx = env_meta[e]
                sc = [float(x) for x in scores_all[e]]
                seat_trajs: dict[int, tuple] = {}
                for s in range(4):
                    if seat_is_learner[e, s]:
                        seat_trajs[s] = (
                            list(traj_tile[e][s]),
                            list(traj_glob[e][s]),
                            list(traj_seq_t[e][s]),
                            list(traj_seq_m[e][s]),
                            list(traj_mask[e][s]),
                            list(traj_act[e][s]),
                            list(traj_logp[e][s]),
                            list(traj_val[e][s]),
                            list(traj_priv[e][s]),
                            list(traj_opp[e][s]),
                        )
                    traj_tile[e][s].clear()
                    traj_glob[e][s].clear()
                    traj_seq_t[e][s].clear()
                    traj_seq_m[e][s].clear()
                    traj_mask[e][s].clear()
                    traj_act[e][s].clear()
                    traj_logp[e][s].clear()
                    traj_val[e][s].clear()
                    traj_priv[e][s].clear()
                    traj_opp[e][s].clear()

                deal_buf[d_idx][r_idx] = (r_idx, sc, seat_trajs)
                if all(slot is not None for slot in deal_buf[d_idx]):
                    _flush_deal(d_idx)

                completed_games += 1
                if cursor < total_target:
                    nd, nseed, ndealer, nr_idx = schedule[cursor]
                    cursor += 1
                    _apply_env_rule(vec_env, e, rule_mix, nseed)
                    vec_env.reset_one(e, nseed, ndealer)
                    env_meta[e] = (nd, nr_idx)
                    seat_is_learner[e, :] = rot_patterns[nr_idx]
                    for s in range(4):
                        env_opp_personas[e, s] = _seat_persona_id(nseed, s, archetype_prob)
                else:
                    env_meta[e] = None

    batch = {
        "tile_obs": np.stack(out_tile, axis=0),
        "global_obs": np.stack(out_glob, axis=0),
        "seq_tiles": np.stack(out_seq_t, axis=0),
        "seq_meta": np.stack(out_seq_m, axis=0),
        "legal_mask": np.stack(out_mask, axis=0),
        "actions": np.asarray(out_act, dtype=np.int64),
        "old_logp": np.asarray(out_logp, dtype=np.float32),
        "advantages": np.asarray(out_adv, dtype=np.float32),
        "returns": np.asarray(out_ret, dtype=np.float32),
    }
    if want_priv:
        batch["priv_obs"] = np.stack(out_priv, axis=0)
    if has_opp_obs:
        batch["opp_obs"] = np.stack(out_opp, axis=0)
    p_mean = float(np.mean(deal_margins)) if deal_margins else 0.0
    p_sd = float(np.std(deal_margins, ddof=1)) if len(deal_margins) > 1 else 0.0
    p_ci95 = 1.96 * p_sd / math.sqrt(max(1, len(deal_margins)))
    stats = {
        "games": completed_games,
        "deals": num_deals,
        "samples": len(out_act),
        "decisions": total_decisions,
        "mean_score": float(np.mean(learner_scores)) if learner_scores else 0.0,
        "paired_margin": round(p_mean, 4),
        "paired_ci95": round(p_ci95, 4),
    }
    return batch, stats, seed_cursor


def _make_rust_vec_env(num_envs: int, cfg):
    import mahjong_rust

    try:
        return mahjong_rust.RustVecEnv(
            num_envs,
            base_score=cfg.base_score,
            max_fan=cfg.max_fan,
            self_draw_mode=cfg.self_draw_mode,
            ming_gang_each=cfg.ming_gang_each,
            buji_gang_each=cfg.buji_gang_each,
        )
    except TypeError:
        return mahjong_rust.RustVecEnv(
            num_envs,
            base_score=cfg.base_score,
            max_fan=cfg.max_fan,
            self_draw_mode=cfg.self_draw_mode,
        )


@torch.no_grad()
def _collect_rollout_games(
    vec_env,
    learner: TileSeqNet,
    opponent: TileSeqNet | None,
    num_envs: int,
    target_games: int,
    seed_cursor: int,
    learner_seats_per_table: int,
    gamma: float,
    gae_lambda: float,
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype | None,
    rng: random.Random,
    priv_critic: PrivilegedCritic | None = None,
    collect_priv: bool = False,
    rule_mix: list[tuple[RuleConfig, float]] | None = None,
    archetype_prob: float = 0.0,
) -> tuple[dict[str, np.ndarray], dict, int]:
    """Run vectorized Rust games until `target_games` complete; return flat PPO batch."""
    learner.eval()
    if opponent is not None:
        opponent.eval()
    if priv_critic is not None:
        priv_critic.eval()
    want_priv = (priv_critic is not None) or collect_priv

    # Assign which seats each table uses for learner vs opponent
    seat_is_learner = np.zeros((num_envs, 4), dtype=np.bool_)
    env_seeds = [0] * num_envs
    for e in range(num_envs):
        env_seeds[e] = seed_cursor
        _apply_env_rule(vec_env, e, rule_mix, seed_cursor)
        vec_env.reset_one(e, seed_cursor, seed_cursor % 4)
        seed_cursor += 1
        if opponent is None or learner_seats_per_table >= 4:
            seat_is_learner[e, :] = True
        else:
            chosen = rng.sample(range(4), learner_seats_per_table)
            seat_is_learner[e, chosen] = True

    # Per-(env, seat) trajectory buffers for active games
    traj_tile: list[list[list[np.ndarray]]] = [[[] for _ in range(4)] for _ in range(num_envs)]
    traj_glob: list[list[list[np.ndarray]]] = [[[] for _ in range(4)] for _ in range(num_envs)]
    traj_seq_t: list[list[list[np.ndarray]]] = [[[] for _ in range(4)] for _ in range(num_envs)]
    traj_seq_m: list[list[list[np.ndarray]]] = [[[] for _ in range(4)] for _ in range(num_envs)]
    traj_mask: list[list[list[np.ndarray]]] = [[[] for _ in range(4)] for _ in range(num_envs)]
    traj_act: list[list[list[int]]] = [[[] for _ in range(4)] for _ in range(num_envs)]
    traj_logp: list[list[list[float]]] = [[[] for _ in range(4)] for _ in range(num_envs)]
    traj_val: list[list[list[float]]] = [[[] for _ in range(4)] for _ in range(num_envs)]
    traj_priv: list[list[list[np.ndarray]]] = [[[] for _ in range(4)] for _ in range(num_envs)]
    traj_opp: list[list[list[np.ndarray]]] = [[[] for _ in range(4)] for _ in range(num_envs)]

    # Completed sample lists
    out_tile: list[np.ndarray] = []
    out_glob: list[np.ndarray] = []
    out_seq_t: list[np.ndarray] = []
    out_seq_m: list[np.ndarray] = []
    out_mask: list[np.ndarray] = []
    out_act: list[int] = []
    out_logp: list[float] = []
    out_adv: list[float] = []
    out_ret: list[float] = []
    out_priv: list[np.ndarray] = []
    out_opp: list[np.ndarray] = []
    has_opp_obs = bool(learner.config.is_v9)

    completed_games = 0
    learner_scores: list[float] = []
    total_decisions = 0

    while completed_games < target_games:
        env_ids, actors, l_pack, o_pack, priv_np = _encode_active_pair(
            vec_env, learner, opponent, want_priv=want_priv
        )
        n_act = len(env_ids)
        if n_act == 0 or l_pack is None or o_pack is None:
            break
        tile_np, glob_np, seq_t_np, seq_m_np, mask_np, opp_np = l_pack
        o_tile_np, o_glob_np, o_seq_t_np, o_seq_m_np, o_mask_np, o_opp_np = o_pack

        # Split active steps into learner batch and opponent batch (at most 2 GPU calls)
        is_l = np.array([seat_is_learner[e, a] for e, a in zip(env_ids, actors)], dtype=np.bool_)
        actions_all = np.zeros(n_act, dtype=np.int64)

        l_idx = np.nonzero(is_l)[0]
        if len(l_idx) > 0:
            l_act, l_logp, l_val = _batch_infer(
                learner,
                tile_np[l_idx],
                glob_np[l_idx],
                seq_t_np[l_idx],
                seq_m_np[l_idx],
                mask_np[l_idx],
                device,
                use_amp,
                amp_dtype,
                greedy=False,
                priv_critic=priv_critic,
                priv_np=priv_np[l_idx] if priv_np is not None else None,
                opp_np=opp_np[l_idx] if opp_np is not None else None,
            )
            actions_all[l_idx] = l_act
            total_decisions += len(l_idx)
            for k, pos in enumerate(l_idx):
                e = env_ids[pos]
                a = actors[pos]
                # Only train on non-trivial (>1 legal action) decisions to keep gradients sharp
                if int(mask_np[pos].sum()) > 1:
                    traj_tile[e][a].append(tile_np[pos].astype(np.float16))
                    traj_glob[e][a].append(glob_np[pos].astype(np.float16))
                    traj_seq_t[e][a].append(seq_t_np[pos].astype(np.uint8))
                    traj_seq_m[e][a].append(seq_m_np[pos].astype(np.float16))
                    traj_mask[e][a].append(mask_np[pos])
                    traj_act[e][a].append(int(l_act[k]))
                    traj_logp[e][a].append(float(l_logp[k]))
                    traj_val[e][a].append(float(l_val[k]))
                    if priv_np is not None:
                        traj_priv[e][a].append(priv_np[pos].astype(np.float16))
                    if opp_np is not None:
                        traj_opp[e][a].append(opp_np[pos].astype(np.float16))

        o_idx = np.nonzero(~is_l)[0]
        if len(o_idx) > 0:
            assert opponent is not None
            o_pers = (
                np.array(
                    [_seat_persona_id(env_seeds[env_ids[pos]], actors[pos], archetype_prob) for pos in o_idx],
                    dtype=np.int64,
                )
                if archetype_prob > 0.0
                else None
            )
            o_act, _, _ = _batch_infer(
                opponent,
                o_tile_np[o_idx],
                o_glob_np[o_idx],
                o_seq_t_np[o_idx],
                o_seq_m_np[o_idx],
                o_mask_np[o_idx],
                device,
                use_amp,
                amp_dtype,
                greedy=False,
                persona_np=o_pers,
                opp_np=o_opp_np[o_idx] if o_opp_np is not None else None,
            )
            actions_all[o_idx] = o_act

        vec_env.step_active(env_ids, actions_all.tolist())

        # Harvest finished tables and immediately reset them
        fin_flags = vec_env.finished_flags()
        if any(fin_flags):
            scores_all = vec_env.scores_all()
            for e in range(num_envs):
                if not fin_flags[e]:
                    continue
                sc = scores_all[e]
                for s in range(4):
                    if seat_is_learner[e, s]:
                        learner_scores.append(float(sc[s]))
                        if traj_act[e][s]:
                            adv, ret = _compute_gae_for_trajectory(
                                traj_val[e][s], float(sc[s]) / 10.0, gamma, gae_lambda
                            )
                            out_tile.extend(traj_tile[e][s])
                            out_glob.extend(traj_glob[e][s])
                            out_seq_t.extend(traj_seq_t[e][s])
                            out_seq_m.extend(traj_seq_m[e][s])
                            out_mask.extend(traj_mask[e][s])
                            out_act.extend(traj_act[e][s])
                            out_logp.extend(traj_logp[e][s])
                            out_adv.extend(adv.tolist())
                            out_ret.extend(ret.tolist())
                            if want_priv:
                                out_priv.extend(traj_priv[e][s])
                            if has_opp_obs:
                                out_opp.extend(traj_opp[e][s])
                    traj_tile[e][s].clear()
                    traj_glob[e][s].clear()
                    traj_seq_t[e][s].clear()
                    traj_seq_m[e][s].clear()
                    traj_mask[e][s].clear()
                    traj_act[e][s].clear()
                    traj_logp[e][s].clear()
                    traj_val[e][s].clear()
                    traj_priv[e][s].clear()
                    traj_opp[e][s].clear()

                completed_games += 1
                if completed_games < target_games:
                    env_seeds[e] = seed_cursor
                    _apply_env_rule(vec_env, e, rule_mix, seed_cursor)
                    vec_env.reset_one(e, seed_cursor, seed_cursor % 4)
                    seed_cursor += 1
                    if opponent is not None and learner_seats_per_table < 4:
                        seat_is_learner[e, :] = False
                        seat_is_learner[e, rng.sample(range(4), learner_seats_per_table)] = True

    batch = {
        "tile_obs": np.stack(out_tile, axis=0),
        "global_obs": np.stack(out_glob, axis=0),
        "seq_tiles": np.stack(out_seq_t, axis=0),
        "seq_meta": np.stack(out_seq_m, axis=0),
        "legal_mask": np.stack(out_mask, axis=0),
        "actions": np.asarray(out_act, dtype=np.int64),
        "old_logp": np.asarray(out_logp, dtype=np.float32),
        "advantages": np.asarray(out_adv, dtype=np.float32),
        "returns": np.asarray(out_ret, dtype=np.float32),
    }
    if want_priv:
        batch["priv_obs"] = np.stack(out_priv, axis=0)
    if has_opp_obs:
        batch["opp_obs"] = np.stack(out_opp, axis=0)
    stats = {
        "games": completed_games,
        "samples": len(out_act),
        "decisions": total_decisions,
        "mean_score": float(np.mean(learner_scores)) if learner_scores else 0.0,
    }
    return batch, stats, seed_cursor


@torch.no_grad()
def _evaluate_paired_vs_anchor(
    learner: TileSeqNet,
    anchor: TileSeqNet,
    num_deals: int,
    eval_envs: int,
    seed_start: int,
    cfg,
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype | None,
) -> dict:
    """Fast 4-seat-rotated paired eval (1 learner vs 3 SL-anchor seats) in `RustVecEnv`."""
    import mahjong_rust

    learner.eval()
    anchor.eval()

    # Build schedule: each deal runs 4 rotations so learner plays every seat of every deal
    schedule: list[tuple[int, int, int]] = []  # (deal_idx, seed, learner_seat)
    for d in range(num_deals):
        seed = seed_start + d
        for rot in range(4):
            schedule.append((d, seed, rot))

    n_envs = min(eval_envs, len(schedule))
    vec = _make_rust_vec_env(n_envs, cfg)
    cursor = 0
    active_meta: list[tuple[int, int, int] | None] = [None] * n_envs
    for e in range(n_envs):
        d, seed, l_seat = schedule[cursor]
        cursor += 1
        vec.reset_one(e, seed, seed % 4)
        active_meta[e] = (d, seed, l_seat)

    deal_scores: list[list[float]] = [[] for _ in range(num_deals)]
    finished_count = 0
    t0 = time.time()

    while finished_count < len(schedule):
        env_ids, actors, l_pack, o_pack, _ = _encode_active_pair(
            vec, learner, anchor, want_priv=False
        )
        n_act = len(env_ids)
        if n_act == 0 or l_pack is None or o_pack is None:
            break
        tile_np, glob_np, seq_t_np, seq_m_np, mask_np, opp_np = l_pack
        o_tile_np, o_glob_np, o_seq_t_np, o_seq_m_np, o_mask_np, o_opp_np = o_pack
        is_l = np.array(
            [active_meta[e] is not None and active_meta[e][2] == a for e, a in zip(env_ids, actors)],
            dtype=np.bool_,
        )
        actions_all = np.zeros(n_act, dtype=np.int64)
        l_idx = np.nonzero(is_l)[0]
        if len(l_idx) > 0:
            l_act, _, _ = _batch_infer(
                learner,
                tile_np[l_idx],
                glob_np[l_idx],
                seq_t_np[l_idx],
                seq_m_np[l_idx],
                mask_np[l_idx],
                device,
                use_amp,
                amp_dtype,
                greedy=True,
                opp_np=opp_np[l_idx] if opp_np is not None else None,
            )
            actions_all[l_idx] = l_act
        o_idx = np.nonzero(~is_l)[0]
        if len(o_idx) > 0:
            o_act, _, _ = _batch_infer(
                anchor,
                o_tile_np[o_idx],
                o_glob_np[o_idx],
                o_seq_t_np[o_idx],
                o_seq_m_np[o_idx],
                o_mask_np[o_idx],
                device,
                use_amp,
                amp_dtype,
                greedy=True,
                opp_np=o_opp_np[o_idx] if o_opp_np is not None else None,
            )
            actions_all[o_idx] = o_act

        vec.step_active(env_ids, actions_all.tolist())

        fin_flags = vec.finished_flags()
        if any(fin_flags):
            scores_all = vec.scores_all()
            for e in range(n_envs):
                if not fin_flags[e] or active_meta[e] is None:
                    continue
                d, _, l_seat = active_meta[e]
                deal_scores[d].append(float(scores_all[e][l_seat]))
                finished_count += 1
                if cursor < len(schedule):
                    nd, nseed, nl_seat = schedule[cursor]
                    cursor += 1
                    vec.reset_one(e, nseed, nseed % 4)
                    active_meta[e] = (nd, nseed, nl_seat)
                else:
                    active_meta[e] = None

    # Paired deal-level means (cancels deal luck across the 4 rotations)
    deal_means = [float(np.mean(sc)) for sc in deal_scores if sc]
    mean_score = float(np.mean(deal_means)) if deal_means else 0.0
    sd = float(np.std(deal_means, ddof=1)) if len(deal_means) > 1 else 0.0
    ci95 = 1.96 * sd / math.sqrt(max(1, len(deal_means)))
    return {
        "deals": num_deals,
        "games": finished_count,
        "score_vs_sl": round(mean_score, 4),
        "ci95": round(ci95, 4),
        "elapsed_sec": round(time.time() - t0, 2),
    }


def _save_policy_ckpt(
    path: Path,
    model: TileSeqNet,
    update: int,
    eval_metrics: dict | None,
    *,
    source: str = "raw",
    weights_sha256: str | None = None,
) -> None:
    tmp = path.with_suffix(".tmp.pt")
    enc_ver = "rust.encoder.v9" if model.config.is_v9 else ("rust.encoder.v8" if model.config.is_v8 else "rust.encoder.v7")
    w_sha = weights_sha256 or _state_dict_sha256(model)
    torch.save(
        {
            "architecture": "tile_seq_v7",
            "encoder_version": enc_ver,
            "model_config": model.config.to_dict(),
            "model_state_dict": model.state_dict(),
            "update": update,
            "source": source,
            "weights_sha256": w_sha,
            "eval_metrics": eval_metrics,
        },
        tmp,
    )
    os.replace(tmp, path)


def _resolve_aux_replay_shards(
    data_dir: Path,
    *,
    init_meta: dict | None = None,
    exclude_val_shards: int = -1,
    exclude_files: list[str] | None = None,
) -> tuple[list[Path], list[Path]]:
    """Resolve train-only shards for PPO auxiliary replay, strictly excluding SL validation shards.

    - `exclude_files`: explicit shard filenames to exclude.
    - `exclude_val_shards > 0`: exclude the tail `N` shards (raises if `N >= len(shards)`).
    - `exclude_val_shards == 0`: explicit opt-in to use all shards.
    - `exclude_val_shards < 0` (default `-1`, auto fail-safe):
        1. If `init_meta` contains non-empty `val_shards` matching files in `data_dir`, exclude those exact shards.
        2. Otherwise, if `len(shards) > 1`, apply SL's default tail holdout `max(1, round(len(shards) * 0.05))`.
    Also enforces strict deal-level (`deal_seed`) disjointness between replay and excluded shards.
    """
    from tools.train_v7_sl import _discover_shards

    all_shards = _discover_shards(data_dir)
    if exclude_files:
        excl_set = {Path(x).name for x in exclude_files if str(x).strip()}
        train_shards = [p for p in all_shards if p.name not in excl_set]
        excluded_shards = [p for p in all_shards if p.name in excl_set]
        if not train_shards:
            raise ValueError(f"--aux-replay-exclude-files excluded all {len(all_shards)} shards in {data_dir}")
    elif exclude_val_shards > 0:
        if exclude_val_shards >= len(all_shards):
            raise ValueError(
                f"--aux-replay-exclude-val-shards={exclude_val_shards} >= total shards ({len(all_shards)}) in {data_dir}"
            )
        train_shards = all_shards[:-exclude_val_shards]
        excluded_shards = all_shards[-exclude_val_shards:]
    elif exclude_val_shards == 0:
        train_shards = list(all_shards)
        excluded_shards = []
    else:
        meta_val = list((init_meta or {}).get("val_shards") or [])
        meta_val_set = {Path(x).name for x in meta_val if str(x).strip()}
        matched = [p for p in all_shards if p.name in meta_val_set]
        if matched and len(matched) < len(all_shards):
            train_shards = [p for p in all_shards if p.name not in meta_val_set]
            excluded_shards = matched
        elif len(all_shards) > 1:
            n_val = min(len(all_shards) - 1, max(1, int(round(len(all_shards) * 0.05))))
            train_shards = all_shards[:-n_val]
            excluded_shards = all_shards[-n_val:]
        else:
            train_shards = list(all_shards)
            excluded_shards = []

    if excluded_shards:
        tr_deals: set[int] = set()
        for sp in train_shards:
            with np.load(sp) as d:
                if "deal_seed" in d.files:
                    tr_deals.update(int(x) for x in np.unique(d["deal_seed"]))
        if tr_deals:
            for sp in excluded_shards:
                with np.load(sp) as d:
                    if "deal_seed" in d.files:
                        overlap = tr_deals.intersection(int(x) for x in np.unique(d["deal_seed"]))
                        if overlap:
                            raise ValueError(
                                f"Deal-level leakage detected between aux replay shards and excluded val shards: "
                                f"{sorted(overlap)[:5]}"
                            )
    return train_shards, excluded_shards


class _AuxShardReplayBuffer:
    """Streams play-phase samples from train-only SL `.npz` shards for exact 7-head calibration during PPO.

    Never reads held-out SL validation shards (auto-excluded by default), never treats missing
    optional labels as zero-targets, and supports exact `state_dict()` / `load_state_dict()`
    serialization for bit-exact PPO resume reproducibility.
    """

    def __init__(
        self,
        data_dir: Path,
        seed: int = 42,
        *,
        init_meta: dict | None = None,
        exclude_val_shards: int = -1,
        exclude_files: list[str] | None = None,
    ) -> None:
        from tools.train_v7_sl import _load_shard

        self._load_shard = _load_shard
        self.shards, self.excluded_shards = _resolve_aux_replay_shards(
            data_dir,
            init_meta=init_meta,
            exclude_val_shards=exclude_val_shards,
            exclude_files=exclude_files,
        )
        self.rng = np.random.default_rng(seed)
        self.shard_order = list(range(len(self.shards)))
        self.rng.shuffle(self.shard_order)
        self.shard_ptr = 0
        self.cur_shard_idx = -1
        self.cur_shard: dict[str, np.ndarray] | None = None
        self.play_indices: np.ndarray = np.zeros((0,), dtype=np.int64)
        self.row_ptr = 0
        self._advance_shard()

    def _advance_shard(self) -> None:
        for _ in range(len(self.shards)):
            s_idx = self.shard_order[self.shard_ptr]
            sp = self.shards[s_idx]
            self.shard_ptr = (self.shard_ptr + 1) % len(self.shards)
            if self.shard_ptr == 0:
                self.rng.shuffle(self.shard_order)
            sh = self._load_shard(sp)
            if "oracle_dealin" not in sh:
                continue
            play_idx = np.nonzero(sh["phase_id"] >= 2)[0]
            if len(play_idx) > 0:
                self.rng.shuffle(play_idx)
                self.cur_shard_idx = int(s_idx)
                self.cur_shard = sh
                self.play_indices = play_idx
                self.row_ptr = 0
                return
        raise ValueError("No SL train shards with play-phase Oracle labels found in --aux-replay-dir")

    def state_dict(self) -> dict:
        return {
            "shard_names": [p.name for p in self.shards],
            "excluded_shard_names": [p.name for p in self.excluded_shards],
            "rng_state": copy.deepcopy(self.rng.bit_generator.state),
            "shard_order": list(self.shard_order),
            "shard_ptr": int(self.shard_ptr),
            "cur_shard_idx": int(self.cur_shard_idx),
            "play_indices": self.play_indices.astype(np.int64).copy(),
            "row_ptr": int(self.row_ptr),
        }

    def load_state_dict(self, state: dict) -> None:
        cur_names = [p.name for p in self.shards]
        saved_names = list(state.get("shard_names") or [])
        if saved_names != cur_names:
            raise ValueError(
                f"Aux replay shard list mismatch on resume: saved={saved_names[:3]}..({len(saved_names)}) "
                f"!= current={cur_names[:3]}..({len(cur_names)})"
            )
        self.rng.bit_generator.state = copy.deepcopy(state["rng_state"])
        self.shard_order = [int(x) for x in state["shard_order"]]
        self.shard_ptr = int(state["shard_ptr"])
        self.cur_shard_idx = int(state["cur_shard_idx"])
        self.cur_shard = self._load_shard(self.shards[self.cur_shard_idx])
        self.play_indices = np.asarray(state["play_indices"], dtype=np.int64).copy()
        self.row_ptr = int(state["row_ptr"])

    def sample_batch(self, batch_size: int, device: torch.device) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        tuple[torch.Tensor, ...],
        torch.Tensor | None,
        dict[str, bool],
    ]:
        if self.cur_shard is None or self.row_ptr + batch_size > len(self.play_indices):
            self._advance_shard()
        assert self.cur_shard is not None
        sl = self.play_indices[self.row_ptr : self.row_ptr + batch_size]
        self.row_ptr += len(sl)
        sh = self.cur_shard

        has_gen4 = ("oracle_pong_trap" in sh) and ("oracle_big_dealin" in sh)
        has_next_opp = "oracle_next_opp_act" in sh
        has_qidu = "oracle_opp_qidu" in sh
        has_gen6 = all(
            k in sh
            for k in (
                "oracle_opp_hand_counts",
                "oracle_opp_dealin",
                "oracle_opp_pong_trap",
                "oracle_opp_shanten",
                "oracle_opp_fan",
            )
        )

        n = len(sl)
        z27 = np.zeros((n, 27), dtype=np.float32)
        neg1 = np.full((n,), -1, dtype=np.int64)
        z3 = np.zeros((n, 3), dtype=np.float32)
        oracle_items: list[torch.Tensor] = [
            torch.from_numpy(sh["oracle_dealin"][sl].astype(np.float32)).to(device, non_blocking=True),
            torch.from_numpy(sh["oracle_tile_loc"][sl].astype(np.float32)).to(device, non_blocking=True),
            torch.from_numpy(sh["oracle_opp_tenpai"][sl].astype(np.float32)).to(device, non_blocking=True),
            torch.from_numpy(sh["oracle_opp_pure"][sl].astype(np.float32)).to(device, non_blocking=True),
            torch.from_numpy(sh["oracle_opp_active"][sl].astype(np.float32)).to(device, non_blocking=True),
            torch.from_numpy(sh["oracle_pong_trap"][sl].astype(np.float32) if has_gen4 else z27).to(device, non_blocking=True),
            torch.from_numpy(sh["oracle_big_dealin"][sl].astype(np.float32) if has_gen4 else z27).to(device, non_blocking=True),
            torch.from_numpy(sh["oracle_next_opp_act"][sl].astype(np.int64) if has_next_opp else neg1).to(device, non_blocking=True),
            torch.from_numpy(sh["oracle_opp_qidu"][sl].astype(np.float32) if has_qidu else z3).to(device, non_blocking=True),
        ]
        if has_gen6:
            oracle_items.extend([
                torch.from_numpy(sh["oracle_opp_hand_counts"][sl].astype(np.float32)).to(device, non_blocking=True),
                torch.from_numpy(sh["oracle_opp_dealin"][sl].astype(np.float32)).to(device, non_blocking=True),
                torch.from_numpy(sh["oracle_opp_pong_trap"][sl].astype(np.float32)).to(device, non_blocking=True),
                torch.from_numpy(sh["oracle_opp_shanten"][sl].astype(np.int64)).to(device, non_blocking=True),
                torch.from_numpy(sh["oracle_opp_fan"][sl].astype(np.int64)).to(device, non_blocking=True),
            ])
            if "oracle_opp_dealin_pay" in sh:
                oracle_items.append(
                    torch.from_numpy(sh["oracle_opp_dealin_pay"][sl].astype(np.float32)).to(device, non_blocking=True)
                )
        opp_t = (
            torch.from_numpy(sh["opp_obs"][sl].astype(np.float32)).to(device, non_blocking=True)
            if "opp_obs" in sh
            else None
        )
        flags = {"has_gen4": has_gen4, "has_next_opp": has_next_opp, "has_qidu": has_qidu}
        if has_gen6:
            flags["has_gen6"] = True
        return (
            torch.from_numpy(sh["tile_obs"][sl].astype(np.float32)).to(device, non_blocking=True),
            torch.from_numpy(sh["global_obs"][sl].astype(np.float32)).to(device, non_blocking=True),
            torch.from_numpy(sh["seq_tiles"][sl].astype(np.int64)).to(device, non_blocking=True),
            torch.from_numpy(sh["seq_meta"][sl].astype(np.float32)).to(device, non_blocking=True),
            torch.from_numpy(sh["phase_id"][sl].astype(np.int64)).to(device, non_blocking=True),
            tuple(oracle_items),
            opp_t,
            flags,
        )


def _training_seed_range(args: argparse.Namespace, start_update: int, seed_cursor: int) -> tuple[int, int]:
    """Budget remaining rollouts from the actual cursor, including in-flight tables."""
    if args.paired_rollout and args.learner_seats in (1, 2):
        per_update = max(1, args.games_per_update // (4 // args.learner_seats))
    else:
        # Each update initializes every env and resets until the last completion.
        per_update = args.num_envs + args.games_per_update - 1
    remaining = max(0, args.updates - start_update + 1)
    train_lo, train_hi = seed_cursor, seed_cursor + remaining * per_update - 1
    eval_lo, eval_hi = args.eval_seed_start, args.eval_seed_start + max(1, args.eval_deals) - 1
    if remaining and train_lo <= eval_hi and eval_lo <= train_hi:
        raise ValueError(
            f"Training seed interval [{train_lo}, {train_hi}] overlaps internal eval interval "
            f"[{eval_lo}, {eval_hi}]. Pass disjoint --seed and --eval-seed-start."
        )
    return train_lo, train_hi


def main() -> None:
    parser = argparse.ArgumentParser(description="Vectorized GPU Self-Play PPO for TileSeqNet (encoder.v7).")
    parser.add_argument("--init", type=Path, required=True, help="Initial checkpoint (SL or previous generation champion)")
    parser.add_argument(
        "--anchor-ckpt",
        type=Path,
        default=None,
        help="Optional frozen KL anchor & primary eval opponent (defaults to --init for generational anchor reset)",
    )
    parser.add_argument(
        "--league-opponents",
        type=str,
        default="",
        help="Comma-separated fixed historical champion checkpoints always kept in the opponent pool",
    )
    parser.add_argument("--out", type=Path, default=Path("outputs/v7_ppo_run1"))
    parser.add_argument("--num-envs", type=int, default=256, help="Parallel Rust tables")
    parser.add_argument("--games-per-update", type=int, default=512, help="Completed games per PPO update")
    parser.add_argument("--updates", type=int, default=2000, help="Total PPO updates (sets LR schedule horizon)")
    parser.add_argument(
        "--stop-at-update",
        type=int,
        default=0,
        help="Optional early pause checkpoint (e.g. 250 for P2 short-run gate) while keeping --updates LR horizon for seamless --resume",
    )
    parser.add_argument("--ppo-epochs", type=int, default=3)
    parser.add_argument("--minibatch-size", type=int, default=2048)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--min-lr", type=float, default=None, help="Cosine decay floor LR (defaults to --lr = constant)")
    parser.add_argument("--lr-schedule", type=str, default="cosine", choices=("cosine", "constant"))
    parser.add_argument("--gamma", type=float, default=0.995)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--clip-eps", type=float, default=0.2)
    parser.add_argument("--ent-coef", type=float, default=0.001, help="Low entropy (Mortal-style)")
    parser.add_argument("--vf-coef", type=float, default=0.5)
    parser.add_argument("--ref-kl-coef", type=float, default=0.01, help="KL penalty to frozen anchor")
    parser.add_argument("--max-grad-norm", type=float, default=0.5)
    parser.add_argument("--critic-warmup", type=int, default=10, help="Initial updates training value_head only")
    parser.add_argument("--learner-seats", type=int, default=2, help="Learner seats per table (1..4; 4 = pure self-play)")
    parser.add_argument(
        "--paired-rollout",
        action="store_true",
        help="Use mirrored same-deal paired rollouts to cancel starting-hand & hidden-wall luck variance",
    )
    parser.add_argument(
        "--paired-adv-weight",
        type=float,
        default=0.45,
        help="Initial (step-0) blend weight of counterfactual paired margin in advantage (0..1, default 0.45)",
    )
    parser.add_argument(
        "--paired-adv-decay",
        type=float,
        default=0.85,
        help="Per-decision exponential decay of paired advantage weight w_t = w0 * decay^t (default 0.85; 1.0 = flat)",
    )
    parser.add_argument("--anchor-prob", type=float, default=0.2, help="Prob of playing vs frozen anchor")
    parser.add_argument(
        "--league-prob",
        type=float,
        default=0.0,
        help="Stratified prob of sampling from --league-opponents vs dynamic snapshots (0 = legacy uniform mix; e.g. 0.35)",
    )
    parser.add_argument("--snapshot-every", type=int, default=25, help="Save snapshot every N updates")
    parser.add_argument(
        "--elite-only-snapshots",
        action="store_true",
        help="Only add snapshot to dynamic opponent pool if eval vs anchor is competitive (prevents weak-pool drift)",
    )
    parser.add_argument("--elite-margin", type=float, default=0.15, help="Allowed gap below best_eval to enter elite pool")
    parser.add_argument("--pool-size", type=int, default=16, help="Max dynamic historical snapshots kept in pool")
    parser.add_argument("--eval-every", type=int, default=25)
    parser.add_argument("--eval-deals", type=int, default=250, help="Paired deals (x4 rotations = 1000 games)")
    parser.add_argument(
        "--eval-seed-start",
        type=int,
        default=2_000_000,
        help="Isolated internal eval seed block (default 2,000,000; disjoint from training >=10M & promotion 3M/4M)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=10_000_000,
        help="Training rollout seed start (default 10,000,000; disjoint from eval 2M and promotion 3M/4M)",
    )
    parser.add_argument(
        "--ppo-enable-dropout",
        action="store_true",
        help="Keep Dropout active during PPO optimization (OFF by default so rollout eval() and update logprobs match exactly)",
    )
    parser.add_argument(
        "--asymmetric-critic",
        action="store_true",
        help="Use training-only omniscient PrivilegedCritic (144-dim hands/wall/waits) for low-variance GAE; exported Actor remains 100% public-only",
    )
    parser.add_argument(
        "--priv-lr",
        type=float,
        default=None,
        help="Learning rate for PrivilegedCritic (defaults to 3x --lr)",
    )
    parser.add_argument("--priv-hidden", type=int, default=256, help="Hidden width of PrivilegedCritic MLP")
    parser.add_argument(
        "--ppo-aux-coef",
        type=float,
        default=0.0,
        help="Online 4-head Oracle belief calibration loss weight during PPO (e.g. 0.15; keeps belief heads calibrated across RL)",
    )
    parser.add_argument(
        "--rule-mix",
        type=str,
        default="",
        help="Optional mixed room rules during V8 PPO rollouts (e.g. '3:add_di:0.70,4:add_di:0.20,3:add_fan:0.10')",
    )
    parser.add_argument(
        "--archetype-prob",
        type=float,
        default=0.0,
        help="Prob (0..1) that an opponent seat plays a GPU human archetype (flush/qidu/greed/pong) to break echo chamber",
    )
    parser.add_argument(
        "--ema-decay",
        type=float,
        default=0.0,
        help="Exponential moving average shadow weight decay (e.g. 0.995; 0 disables EMA)",
    )
    parser.add_argument(
        "--eval-raw-too",
        action="store_true",
        help="When EMA is enabled, also evaluate raw learner on identical eval deals for ablation logging",
    )
    parser.add_argument(
        "--aux-replay-dir",
        type=Path,
        default=None,
        help="Optional SL shard directory to replay real 7-head (incl. pong_trap & big_dealin) auxiliary labels during PPO",
    )
    parser.add_argument(
        "--aux-replay-coef",
        type=float,
        default=0.20,
        help="Loss weight for --aux-replay-dir real 7-head calibration (default 0.20)",
    )
    parser.add_argument(
        "--aux-replay-batch",
        type=int,
        default=256,
        help="Play-phase batch size sampled per PPO minibatch from --aux-replay-dir (default 256)",
    )
    parser.add_argument(
        "--aux-replay-exclude-val-shards",
        type=int,
        default=-1,
        help="Exclude tail N SL validation shards from --aux-replay-dir (-1=auto from init ckpt val_shards or 5%% tail; 0=include all)",
    )
    parser.add_argument(
        "--aux-replay-exclude-files",
        type=str,
        default="",
        help="Optional comma-separated shard filenames to explicitly exclude from --aux-replay-dir",
    )
    parser.add_argument(
        "--belief-lr-mult",
        type=float,
        default=1.0,
        help="LR multiplier (with 0 weight decay) for Gen6 belief gates & structural risk scales during PPO (e.g. 3.0)",
    )
    parser.add_argument(
        "--stage-progressive-aux",
        action="store_true",
        help="Apply mid/late/endgame progressive wall weighting to PPO auxiliary belief losses",
    )
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    import mahjong_rust

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = _select_device(args.device)
    use_amp, amp_dtype = _amp_settings(device, args.no_amp)
    cfg, rule_mix = _resolve_rule_setup(args.rule_mix, active_rule_config())

    args.out.mkdir(parents=True, exist_ok=True)
    snap_dir = args.out / "snapshots"
    snap_dir.mkdir(parents=True, exist_ok=True)
    (args.out / "reports").mkdir(parents=True, exist_ok=True)

    best_path = args.out / "best_v7_ppo.pt"
    raw_best_path = args.out / "raw_best_v7_ppo.pt"
    ema_path = args.out / "ema_v7_ppo.pt"
    state_path = args.out / "latest_v7_ppo_trainstate.pt"
    hist_path = args.out / "reports" / "v7_ppo_history.json"

    learner, init_meta = load_tile_seq_model(args.init, device)
    anchor_path = args.anchor_ckpt or args.init
    anchor, _ = load_tile_seq_model(anchor_path, device)
    anchor.eval()
    for p in anchor.parameters():
        p.requires_grad_(False)

    fixed_league_paths: list[str] = []
    if args.league_opponents.strip():
        for raw_p in args.league_opponents.split(","):
            rp = raw_p.strip()
            if rp and Path(rp).is_file():
                fixed_league_paths.append(rp)
            elif rp:
                print(f"[WARN] league opponent not found, skipped: {rp}", flush=True)

    opp_sd_cache: dict[str, tuple[dict, dict]] = {}
    opp_gpu_models: dict[tuple, TileSeqNet] = {}

    def _get_opp_model(ckpt_path: str) -> TileSeqNet:
        entry = opp_sd_cache.get(ckpt_path)
        if entry is None:
            ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            cfg_dict = dict(ck.get("model_config") or {})
            sd = ck["model_state_dict"]
            entry = (cfg_dict, sd)
            opp_sd_cache[ckpt_path] = entry
            if len(opp_sd_cache) > args.pool_size + len(fixed_league_paths) + 4:
                oldest = next(iter(opp_sd_cache))
                if oldest != ckpt_path:
                    opp_sd_cache.pop(oldest, None)
        cfg_dict, sd = entry
        cfg_obj = TileSeqNetConfig(**cfg_dict)
        cfg_key = tuple(sorted(cfg_obj.to_dict().items()))
        model_dst = opp_gpu_models.get(cfg_key)
        if model_dst is None:
            # Isolate global Torch RNG so lazy opponent container creation never perturbs rollout/resume determinism
            fork_devs = (
                [torch.cuda.current_device() if device.index is None else device.index]
                if device.type == "cuda"
                else []
            )
            with torch.random.fork_rng(devices=fork_devs):
                model_dst = TileSeqNet(cfg_obj).to(device).eval()
            for p in model_dst.parameters():
                p.requires_grad_(False)
            opp_gpu_models[cfg_key] = model_dst
        model_dst.load_state_dict(sd, strict=True)
        model_dst.eval()
        return model_dst

    min_lr = args.lr if args.min_lr is None else float(args.min_lr)
    if args.belief_lr_mult != 1.0:
        _gate_keys = (
            "belief_v2_tile_gate",
            "belief_v2_glob_gate",
            "belief_tile_gate",
            "belief_glob_gate",
            "risk_dealin_scale",
            "risk_pong_scale",
            "tile_opp_bi.t_gate",
            "tile_opp_bi.o_gate",
        )
        _fast_params, _base_params = [], []
        for _n, _p in learner.named_parameters():
            if any(_k in _n for _k in _gate_keys):
                _fast_params.append(_p)
            else:
                _base_params.append(_p)
        _pgs = [{"params": _base_params, "lr": args.lr, "weight_decay": 1e-5, "lr_mult": 1.0}]
        if _fast_params:
            _pgs.append({
                "params": _fast_params,
                "lr": args.lr * float(args.belief_lr_mult),
                "weight_decay": 0.0,
                "lr_mult": float(args.belief_lr_mult),
            })
        optimizer = torch.optim.AdamW(_pgs)
    else:
        optimizer = torch.optim.AdamW(learner.parameters(), lr=args.lr, weight_decay=1e-5)
    scaler = torch.amp.GradScaler(device.type, enabled=(use_amp and amp_dtype == torch.float16))

    priv_critic: PrivilegedCritic | None = None
    priv_optimizer: torch.optim.Optimizer | None = None
    if args.asymmetric_critic:
        priv_cfg = PrivilegedCriticConfig(
            actor_feat_dim=learner.config.d_model * 2,
            priv_dim=V7_PRIV_DIM,
            hidden_dim=args.priv_hidden,
        )
        priv_critic = PrivilegedCritic(priv_cfg).to(device)
        priv_lr = float(args.priv_lr) if args.priv_lr is not None else float(args.lr) * 3.0
        priv_optimizer = torch.optim.AdamW(priv_critic.parameters(), lr=priv_lr, weight_decay=1e-5)

    start_update = 1
    seed_cursor = args.seed
    total_games_done = 0
    best_eval_score = -1e9
    snapshot_paths: list[str] = []
    history: list[dict] = []

    ema_learner: TileSeqNet | None = None
    if 0.0 < args.ema_decay < 1.0:
        ema_learner = copy.deepcopy(learner).to(device).eval()
        for p in ema_learner.parameters():
            p.requires_grad_(False)

    use_ppo_aux = bool(args.ppo_aux_coef > 0.0 and learner.config.enable_aux_heads)
    if args.ppo_aux_coef > 0.0 and not learner.config.enable_aux_heads:
        print("[WARN] --ppo-aux-coef > 0 ignored because learner checkpoint has enable_aux_heads=False", flush=True)
    aux_replay_buf: _AuxShardReplayBuffer | None = None
    if args.aux_replay_dir is not None and args.aux_replay_coef > 0.0 and learner.config.enable_aux_heads:
        excl_files = [x.strip() for x in args.aux_replay_exclude_files.split(",") if x.strip()]
        aux_replay_buf = _AuxShardReplayBuffer(
            args.aux_replay_dir,
            seed=args.seed + 313,
            init_meta=init_meta,
            exclude_val_shards=args.aux_replay_exclude_val_shards,
            exclude_files=excl_files or None,
        )
        print(
            f"Aux replay buffer: {len(aux_replay_buf.shards)} train shards "
            f"(excluded {len(aux_replay_buf.excluded_shards)} val shards: "
            f"{[p.name for p in aux_replay_buf.excluded_shards]})",
            flush=True,
        )
    need_priv = (priv_critic is not None) or use_ppo_aux

    vec_env = _make_rust_vec_env(args.num_envs, cfg)
    if learner.config.is_v9 and not hasattr(vec_env, "encode_active_v9"):
        raise RuntimeError(
            "V9 Gen6 checkpoint requires mahjong_rust built with encoder_v9. Rebuild with maturin build --release."
        )
    if learner.config.is_v9 and need_priv and not hasattr(vec_env, "encode_active_v9_privileged"):
        raise RuntimeError(
            "V9 Gen6 --asymmetric-critic / --ppo-aux-coef requires mahjong_rust with encode_active_v9_privileged()."
        )
    if learner.config.is_v8 and not learner.config.is_v9 and not hasattr(vec_env, "encode_active_v8"):
        raise RuntimeError(
            "V8 checkpoint requires mahjong_rust built with encoder_v8. Rebuild with maturin build --release."
        )
    if need_priv and not learner.config.is_v9 and not hasattr(vec_env, "encode_active_v7_privileged"):
        raise RuntimeError(
            "--asymmetric-critic / --ppo-aux-coef requires mahjong_rust with RustVecEnv.encode_active_v7_privileged(). "
            "Rebuild the Rust extension with: cd rust_engine && maturin develop --release"
        )
    if args.ref_kl_coef > 0.0 and _model_enc_ver(anchor) != _model_enc_ver(learner):
        raise ValueError(
            f"--anchor-ckpt encoder version ({_model_enc_ver(anchor)}) must match --init ({_model_enc_ver(learner)}) "
            "when --ref-kl-coef > 0."
        )
    rng = random.Random(args.seed + 777)

    if args.resume and state_path.is_file():
        st = torch.load(state_path, map_location=device, weights_only=False)
        learner.load_state_dict(st["model_state_dict"])
        if ema_learner is not None:
            if st.get("ema_model_state_dict") is not None:
                ema_learner.load_state_dict(st["ema_model_state_dict"])
            else:
                ema_learner.load_state_dict(st["model_state_dict"])
        optimizer.load_state_dict(st["optimizer_state_dict"])
        if priv_critic is not None and st.get("priv_critic_state_dict") is not None:
            priv_critic.load_state_dict(st["priv_critic_state_dict"])
            if priv_optimizer is not None and st.get("priv_optimizer_state_dict") is not None:
                priv_optimizer.load_state_dict(st["priv_optimizer_state_dict"])
        if st.get("scaler_state_dict") is not None:
            scaler.load_state_dict(st["scaler_state_dict"])
        start_update = int(st["update"]) + 1
        seed_cursor = int(st["seed_cursor"])
        total_games_done = int(st["total_games_done"])
        best_eval_score = float(st.get("best_eval_score", -1e9))
        snapshot_paths = [p for p in st.get("snapshot_paths", []) if Path(p).is_file()]
        history = list(st.get("history", []))
        if aux_replay_buf is not None and st.get("aux_replay_state") is not None:
            aux_replay_buf.load_state_dict(st["aux_replay_state"])
        if st.get("opp_rng_state") is not None:
            rng.setstate(st["opp_rng_state"])
        # Restore global RNG states LAST (after all model/env init) for bit-exact resume reproducibility
        if st.get("py_rng_state") is not None:
            random.setstate(st["py_rng_state"])
        if st.get("np_rng_state") is not None:
            np.random.set_state(st["np_rng_state"])
        if st.get("torch_rng_state") is not None:
            torch.set_rng_state(st["torch_rng_state"].detach().cpu().to(torch.uint8))
        if torch.cuda.is_available() and st.get("cuda_rng_state_all") is not None:
            saved_cuda = [s.detach().cpu().to(torch.uint8) for s in st["cuda_rng_state_all"]]
            if len(saved_cuda) == torch.cuda.device_count():
                torch.cuda.set_rng_state_all(saved_cuda)
        print(
            f"Resumed PPO from update {start_update - 1} | games={total_games_done:,} | "
            f"best_eval={best_eval_score:+.4f} | pool={len(snapshot_paths)}",
            flush=True,
        )

    if args.elite_only_snapshots and args.snapshot_every % args.eval_every != 0:
        print(
            f"[WARN] --elite-only-snapshots enabled with snapshot_every={args.snapshot_every} not divisible by "
            f"eval_every={args.eval_every}; unevaluated snapshots will NOT enter the opponent pool.",
            flush=True,
        )

    # Verify training seed range will not collide with internal eval seed range
    train_lo, train_hi = _training_seed_range(args, start_update, seed_cursor)
    eval_lo, eval_hi = args.eval_seed_start, args.eval_seed_start + max(1, args.eval_deals) - 1

    print(
        f"TileSeqNet PPO | device={device} amp={use_amp}({amp_dtype}) | envs={args.num_envs} | "
        f"games/upd={args.games_per_update} | updates={start_update}..{args.updates} | "
        f"lr={args.lr:.1e}->{min_lr:.1e}({args.lr_schedule}) "
        f"paired={args.paired_rollout}(w0={args.paired_adv_weight},decay={args.paired_adv_decay}) | "
        f"ppo_dropout={args.ppo_enable_dropout} asym_critic={args.asymmetric_critic} ppo_aux={args.ppo_aux_coef} "
        f"seeds=[{train_lo}..{train_hi}] eval=[{eval_lo}..{eval_hi}] | "
        f"ent={args.ent_coef} ref_kl={args.ref_kl_coef} seats={args.learner_seats} | "
        f"anchor={anchor_path.name} fixed_league={len(fixed_league_paths)}",
        flush=True,
    )

    end_update = args.updates if args.stop_at_update <= 0 else min(args.updates, args.stop_at_update)
    for upd in range(start_update, end_update + 1):
        t0 = time.time()
        lr_now = _scheduled_lr(upd, args.updates, args.critic_warmup, args.lr, min_lr, args.lr_schedule)
        for pg in optimizer.param_groups:
            pg["lr"] = lr_now * float(pg.get("lr_mult", 1.0))

        # Pick opponent for this rollout (None if pure 4-seat self-play)
        # Supports stratified sampling (--league-prob > 0): anchor_prob -> league_prob -> recent snapshots
        combined_pool = fixed_league_paths + snapshot_paths
        if args.learner_seats >= 4:
            opp = None
            opp_label = "self4"
            opp_bucket = "self4"
        elif not combined_pool or rng.random() < args.anchor_prob:
            opp = anchor
            opp_label = "anchor"
            opp_bucket = "anchor"
        elif args.league_prob > 0.0 and fixed_league_paths and (
            not snapshot_paths or rng.random() < (args.league_prob / max(1e-6, 1.0 - args.anchor_prob))
        ):
            pick = rng.choice(fixed_league_paths)
            opp = _get_opp_model(pick)
            opp_label = f"league:{Path(pick).parent.name}/{Path(pick).stem}"
            opp_bucket = "league"
        elif args.league_prob > 0.0 and snapshot_paths:
            pick = rng.choice(snapshot_paths)
            opp = _get_opp_model(pick)
            opp_label = Path(pick).stem
            opp_bucket = "snapshot"
        else:
            pick = rng.choice(combined_pool)
            opp = _get_opp_model(pick)
            opp_label = Path(pick).stem
            opp_bucket = "league" if pick in fixed_league_paths else "snapshot"

        if args.paired_rollout and opp is not None and args.learner_seats in (1, 2):
            batch, r_stats, seed_cursor = _collect_paired_rollout_games(
                vec_env=vec_env,
                learner=learner,
                opponent=opp,
                num_envs=args.num_envs,
                target_games=args.games_per_update,
                seed_cursor=seed_cursor,
                learner_seats_per_table=args.learner_seats,
                gamma=args.gamma,
                gae_lambda=args.gae_lambda,
                paired_adv_weight=args.paired_adv_weight,
                paired_adv_decay=args.paired_adv_decay,
                device=device,
                use_amp=use_amp,
                amp_dtype=amp_dtype,
                priv_critic=priv_critic,
                collect_priv=use_ppo_aux,
                rule_mix=rule_mix,
                archetype_prob=args.archetype_prob,
            )
        else:
            batch, r_stats, seed_cursor = _collect_rollout_games(
                vec_env=vec_env,
                learner=learner,
                opponent=opp,
                num_envs=args.num_envs,
                target_games=args.games_per_update,
                seed_cursor=seed_cursor,
                learner_seats_per_table=args.learner_seats,
                gamma=args.gamma,
                gae_lambda=args.gae_lambda,
                device=device,
                use_amp=use_amp,
                amp_dtype=amp_dtype,
                rng=rng,
                priv_critic=priv_critic,
                collect_priv=use_ppo_aux,
                rule_mix=rule_mix,
                archetype_prob=args.archetype_prob,
            )
        t_roll = time.time() - t0
        total_games_done += r_stats["games"]

        # Normalize advantages
        adv_np = batch["advantages"]
        adv_np = (adv_np - adv_np.mean()) / (adv_np.std() + 1e-8)

        n_samples = len(batch["actions"])
        is_warmup = upd <= args.critic_warmup

        # PPO update: keep learner in eval() mode by default so Dropout is disabled consistently
        # with rollout sampling (TileSeqNet uses LayerNorm/GroupNorm only, no BatchNorm),
        # guaranteeing exact ratio=1.0 before the first gradient step while keeping full autograd.
        t_opt0 = time.time()
        if args.ppo_enable_dropout:
            learner.train()
        else:
            learner.eval()
        if is_warmup:
            for name, p in learner.named_parameters():
                p.requires_grad_("value_head" in name)
        else:
            for p in learner.parameters():
                p.requires_grad_(True)

        idx_gen = np.random.default_rng(args.seed + upd * 997)
        pg_losses, vf_losses, priv_vf_losses, aux_losses, rep_aux_losses, ent_vals, kl_vals, ref_kl_vals = (
            [], [], [], [], [], [], [], []
        )
        if priv_critic is not None:
            priv_critic.train()
        from tools.train_v7_sl import _compute_aux_loss, _stage_weights_from_wall

        for _ in range(args.ppo_epochs):
            perm = idx_gen.permutation(n_samples)
            for start in range(0, n_samples, args.minibatch_size):
                mb = perm[start : start + args.minibatch_size]
                if len(mb) < 8:
                    continue

                tile_t = torch.from_numpy(batch["tile_obs"][mb].astype(np.float32)).to(device, non_blocking=True)
                glob_t = torch.from_numpy(batch["global_obs"][mb].astype(np.float32)).to(device, non_blocking=True)
                seq_tt = torch.from_numpy(batch["seq_tiles"][mb].astype(np.int64)).to(device, non_blocking=True)
                seq_mt = torch.from_numpy(batch["seq_meta"][mb].astype(np.float32)).to(device, non_blocking=True)
                mask_t = torch.from_numpy(batch["legal_mask"][mb]).to(device, non_blocking=True)
                opp_t = (
                    torch.from_numpy(batch["opp_obs"][mb].astype(np.float32)).to(device, non_blocking=True)
                    if "opp_obs" in batch
                    else None
                )
                act_t = torch.from_numpy(batch["actions"][mb]).to(device, non_blocking=True)
                old_logp_t = torch.from_numpy(batch["old_logp"][mb]).to(device, non_blocking=True)
                adv_t = torch.from_numpy(adv_np[mb]).to(device, non_blocking=True)
                ret_t = torch.from_numpy(batch["returns"][mb]).to(device, non_blocking=True)
                priv_t = (
                    torch.from_numpy(batch["priv_obs"][mb].astype(np.float32)).to(device, non_blocking=True)
                    if need_priv
                    else None
                )

                optimizer.zero_grad(set_to_none=True)
                if priv_optimizer is not None:
                    priv_optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    if use_ppo_aux and not is_warmup:
                        out_aux, feat_g = learner.forward_with_features_and_aux(
                            tile_t, glob_t, seq_tt, seq_mt, legal_mask=mask_t, opp_obs=opp_t
                        )
                        out = out_aux
                    elif priv_critic is not None:
                        out, feat_g = learner.forward_with_features(
                            tile_t, glob_t, seq_tt, seq_mt, legal_mask=mask_t, opp_obs=opp_t
                        )
                        out_aux = None
                    else:
                        out = learner(tile_t, glob_t, seq_tt, seq_mt, legal_mask=mask_t, opp_obs=opp_t)
                        feat_g = None
                        out_aux = None
                logits = out.policy_logits.float()
                values = out.value.float()

                vf_loss = F.smooth_l1_loss(values, ret_t)

                if is_warmup:
                    loss = vf_loss
                    pg_losses.append(0.0)
                    vf_losses.append(float(vf_loss.item()))
                    ent_vals.append(0.0)
                    kl_vals.append(0.0)
                    ref_kl_vals.append(0.0)
                else:
                    log_probs = F.log_softmax(logits, dim=-1)
                    probs = log_probs.exp()
                    new_logp = log_probs.gather(1, act_t.unsqueeze(-1)).squeeze(-1)
                    ratio = (new_logp - old_logp_t).exp()
                    surr1 = ratio * adv_t
                    surr2 = torch.clamp(ratio, 1.0 - args.clip_eps, 1.0 + args.clip_eps) * adv_t
                    pg_loss = -torch.min(surr1, surr2).mean()

                    # Exact masked entropy
                    ent = -(probs * log_probs.clamp(min=-1e4)).sum(dim=-1).mean()
                    approx_kl = (old_logp_t - new_logp).mean()

                    ref_kl = torch.tensor(0.0, device=device)
                    if args.ref_kl_coef > 0.0:
                        with torch.no_grad():
                            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                                ref_out = anchor(tile_t, glob_t, seq_tt, seq_mt, legal_mask=mask_t, opp_obs=opp_t)
                            ref_logp = F.log_softmax(ref_out.policy_logits.float(), dim=-1)
                        ref_kl = (probs * (log_probs - ref_logp).clamp(-20.0, 20.0)).sum(dim=-1).mean()

                    loss = pg_loss + args.vf_coef * vf_loss - args.ent_coef * ent + args.ref_kl_coef * ref_kl
                    if use_ppo_aux and out_aux is not None and priv_t is not None:
                        want_qd = bool(getattr(learner.config, "enable_qidu_aux_head", False))
                        want_g6_hand = bool(getattr(learner.config, "enable_gen6_belief_heads", False))
                        ph_t, oracle_t = extract_oracle_targets_from_privileged(
                            priv_t,
                            tile_t,
                            glob_t,
                            include_qidu=want_qd,
                            include_gen6_hand=want_g6_hand,
                        )
                        sw_on = _stage_weights_from_wall(glob_t) if args.stage_progressive_aux else None
                        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                            aux_loss, _ = _compute_aux_loss(
                                out_aux,
                                ph_t,
                                oracle_t,
                                w_dealin=1.0,
                                w_loc=0.6,
                                w_tenpai=0.5,
                                w_pure=0.5,
                                w_qidu=0.5 if want_qd else 0.0,
                                w_gen6_hand=1.0 if want_g6_hand else 0.0,
                                stage_weights=sw_on,
                            )
                        loss = loss + args.ppo_aux_coef * aux_loss.float()
                        aux_losses.append(float(aux_loss.item()))
                    if aux_replay_buf is not None:
                        r_tile, r_glob, r_st, r_sm, r_ph, r_oracle, r_opp, r_flags = aux_replay_buf.sample_batch(
                            args.aux_replay_batch, device
                        )
                        has_g4_head = bool(getattr(learner.config, "enable_gen4_aux_heads", False) and r_flags["has_gen4"])
                        has_no_head = bool(getattr(learner.config, "enable_next_opp_head", False) and r_flags["has_next_opp"])
                        has_qd_head = bool(getattr(learner.config, "enable_qidu_aux_head", False) and r_flags["has_qidu"])
                        has_g6_head = bool(
                            getattr(learner.config, "enable_gen6_belief_heads", False) and r_flags.get("has_gen6", False)
                        )
                        sw_rep = _stage_weights_from_wall(r_glob) if args.stage_progressive_aux else None
                        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                            r_out = learner.forward_with_aux(r_tile, r_glob, r_st, r_sm, opp_obs=r_opp)
                            r_aux_loss, _ = _compute_aux_loss(
                                r_out,
                                r_ph,
                                r_oracle,
                                w_dealin=1.0,
                                w_loc=0.6,
                                w_tenpai=0.5,
                                w_pure=0.5,
                                w_pong_trap=0.5 if has_g4_head else 0.0,
                                w_big_dealin=0.8 if has_g4_head else 0.0,
                                w_next_opp=0.25 if has_no_head else 0.0,
                                w_qidu=0.5 if has_qd_head else 0.0,
                                w_gen6_hand=1.2 if has_g6_head else 0.0,
                                w_gen6_opp_dealin=0.8 if has_g6_head else 0.0,
                                w_gen6_opp_pong=0.4 if has_g6_head else 0.0,
                                w_gen6_shanten=0.6 if has_g6_head else 0.0,
                                w_gen6_fan=0.4 if has_g6_head else 0.0,
                                w_gen6_pay=0.5 if has_g6_head else 0.0,
                                stage_weights=sw_rep,
                            )
                        loss = loss + float(args.aux_replay_coef) * r_aux_loss.float()
                        rep_aux_losses.append(float(r_aux_loss.item()))
                    pg_losses.append(float(pg_loss.item()))
                    vf_losses.append(float(vf_loss.item()))
                    ent_vals.append(float(ent.item()))
                    kl_vals.append(float(approx_kl.item()))
                    ref_kl_vals.append(float(ref_kl.item()))

                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(learner.parameters(), args.max_grad_norm)
                scaler.step(optimizer)

                # Separate PrivilegedCritic update on detached actor features (zero privileged grad into Actor!)
                if priv_critic is not None and priv_optimizer is not None and priv_t is not None and feat_g is not None:
                    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                        p_val = priv_critic(feat_g.detach(), priv_t).float()
                        p_vf_loss = F.smooth_l1_loss(p_val, ret_t)
                    scaler.scale(p_vf_loss).backward()
                    scaler.unscale_(priv_optimizer)
                    torch.nn.utils.clip_grad_norm_(priv_critic.parameters(), args.max_grad_norm)
                    scaler.step(priv_optimizer)
                    priv_vf_losses.append(float(p_vf_loss.item()))

                scaler.update()

        if ema_learner is not None and not is_warmup:
            with torch.no_grad():
                d_ema = float(args.ema_decay)
                for p_ema, p_cur in zip(ema_learner.parameters(), learner.parameters()):
                    p_ema.mul_(d_ema).add_(p_cur, alpha=1.0 - d_ema)

        t_opt = time.time() - t_opt0
        gps = r_stats["games"] / max(1e-6, t_roll)

        eval_m = None
        cand_model = ema_learner if ema_learner is not None else learner
        cand_source = "ema" if ema_learner is not None else "raw"
        cand_sha: str | None = None
        if upd % args.eval_every == 0 or upd == args.updates or upd == end_update:
            cand_sha = _state_dict_sha256(cand_model)
            eval_m = _evaluate_paired_vs_anchor(
                learner=cand_model,
                anchor=anchor,
                num_deals=args.eval_deals,
                eval_envs=args.num_envs,
                seed_start=args.eval_seed_start,
                cfg=cfg,
                device=device,
                use_amp=use_amp,
                amp_dtype=amp_dtype,
            )
            eval_m["source"] = cand_source
            eval_m["update"] = upd
            eval_m["weights_sha256"] = cand_sha
            eval_m["rule_config"] = {"max_fan": cfg.max_fan, "self_draw_mode": cfg.self_draw_mode}
            if args.eval_raw_too and ema_learner is not None:
                raw_m = _evaluate_paired_vs_anchor(
                    learner=learner,
                    anchor=anchor,
                    num_deals=args.eval_deals,
                    eval_envs=args.num_envs,
                    seed_start=args.eval_seed_start,
                    cfg=cfg,
                    device=device,
                    use_amp=use_amp,
                    amp_dtype=amp_dtype,
                )
                raw_sha = _state_dict_sha256(learner)
                eval_m["raw_score_vs_sl"] = raw_m["score_vs_sl"]
                eval_m["raw_ci95"] = raw_m["ci95"]
                eval_m["raw_weights_sha256"] = raw_sha
                raw_best_prev = max(
                    (float(h["eval"].get("raw_score_vs_sl", -1e9)) for h in history if h.get("eval")),
                    default=-1e9,
                )
                if raw_m["score_vs_sl"] > raw_best_prev:
                    raw_m["source"] = "raw"
                    raw_m["update"] = upd
                    raw_m["weights_sha256"] = raw_sha
                    _save_policy_ckpt(raw_best_path, learner, upd, raw_m, source="raw", weights_sha256=raw_sha)
            if ema_learner is not None:
                _save_policy_ckpt(ema_path, ema_learner, upd, eval_m, source="ema", weights_sha256=cand_sha)
            if eval_m["score_vs_sl"] > best_eval_score:
                best_eval_score = eval_m["score_vs_sl"]
                _save_policy_ckpt(best_path, cand_model, upd, eval_m, source=cand_source, weights_sha256=cand_sha)

        if upd % args.snapshot_every == 0:
            # P0-1 fix: always save the exact evaluated model (`cand_model` = EMA when active, else raw)
            # into `snapshots/` so every checkpoint admitted to `snapshot_paths` matches `eval_m` bit-for-bit!
            sp = snap_dir / f"v7_ppo_upd_{upd:04d}.pt"
            sp_sha = cand_sha or _state_dict_sha256(cand_model)
            _save_policy_ckpt(sp, cand_model, upd, eval_m, source=cand_source, weights_sha256=sp_sha)
            add_to_pool = _should_add_snapshot_to_pool(
                elite_only=args.elite_only_snapshots,
                eval_m=eval_m,
                best_eval_score=best_eval_score,
                elite_margin=args.elite_margin,
            )
            if add_to_pool:
                snapshot_paths.append(str(sp))
                if len(snapshot_paths) > args.pool_size:
                    snapshot_paths = snapshot_paths[-args.pool_size :]

        rec = {
            "update": upd,
            "total_games": total_games_done,
            "lr": round(lr_now, 8),
            "warmup": is_warmup,
            "opp": opp_label,
            "opp_bucket": opp_bucket,
            "rollout_games": r_stats["games"],
            "rollout_samples": n_samples,
            "rollout_score": round(r_stats["mean_score"], 4),
            "paired_margin": r_stats.get("paired_margin"),
            "paired_ci95": r_stats.get("paired_ci95"),
            "rollout_sec": round(t_roll, 2),
            "opt_sec": round(t_opt, 2),
            "games_per_sec": round(gps, 1),
            "pg_loss": round(float(np.mean(pg_losses)), 5),
            "vf_loss": round(float(np.mean(vf_losses)), 5),
            "priv_vf_loss": round(float(np.mean(priv_vf_losses)), 5) if priv_vf_losses else None,
            "aux_loss": round(float(np.mean(aux_losses)), 5) if aux_losses else None,
            "replay_aux_loss": round(float(np.mean(rep_aux_losses)), 5) if rep_aux_losses else None,
            "entropy": round(float(np.mean(ent_vals)), 5),
            "kl": round(float(np.mean(kl_vals)), 5),
            "ref_kl": round(float(np.mean(ref_kl_vals)), 5),
            "eval": eval_m,
        }
        history.append(rec)

        tmp_st = state_path.with_suffix(".tmp.pt")
        state_payload = {
            "update": upd,
            "seed_cursor": seed_cursor,
            "total_games_done": total_games_done,
            "best_eval_score": best_eval_score,
            "snapshot_paths": snapshot_paths,
            "model_config": learner.config.to_dict(),
            "model_state_dict": learner.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scaler_state_dict": scaler.state_dict() if scaler.is_enabled() else None,
            "py_rng_state": random.getstate(),
            "np_rng_state": np.random.get_state(),
            "torch_rng_state": torch.get_rng_state().detach().cpu().to(torch.uint8),
            "cuda_rng_state_all": (
                [s.detach().cpu().to(torch.uint8) for s in torch.cuda.get_rng_state_all()]
                if torch.cuda.is_available()
                else None
            ),
            "opp_rng_state": rng.getstate(),
            "aux_replay_state": aux_replay_buf.state_dict() if aux_replay_buf is not None else None,
            "history": history,
        }
        if priv_critic is not None and priv_optimizer is not None:
            state_payload["priv_critic_config"] = priv_critic.config.to_dict()
            state_payload["priv_critic_state_dict"] = priv_critic.state_dict()
            state_payload["priv_optimizer_state_dict"] = priv_optimizer.state_dict()
        if ema_learner is not None:
            state_payload["ema_model_state_dict"] = ema_learner.state_dict()
        torch.save(state_payload, tmp_st)
        os.replace(tmp_st, state_path)
        hist_path.write_text(json.dumps(history, indent=2, ensure_ascii=False), encoding="utf-8")

        eval_str = ""
        if eval_m is not None:
            eval_str = f" | EVAL vs anchor: {eval_m['score_vs_sl']:+.4f}±{eval_m['ci95']:.4f} ({eval_m['games']}g, {eval_m['elapsed_sec']}s)"
        pm_str = (
            f" pm={r_stats['paired_margin']:+.3f}±{r_stats['paired_ci95']:.3f}"
            if r_stats.get("paired_margin") is not None
            else ""
        )
        pvf_str = f" pvf={rec['priv_vf_loss']:.4f}" if rec.get("priv_vf_loss") is not None else ""
        aux_str = f" aux={rec['aux_loss']:.4f}" if rec.get("aux_loss") is not None else ""
        raux_str = f" rAux={rec['replay_aux_loss']:.4f}" if rec.get("replay_aux_loss") is not None else ""
        tag = "[WARMUP] " if is_warmup else ""
        print(
            f"{tag}[Upd {upd:04d}/{args.updates:04d}] games={total_games_done:,} ({gps:.1f} g/s) lr={lr_now:.1e} | "
            f"opp={opp_label} sc={rec['rollout_score']:+.3f}{pm_str} n={n_samples:,} | "
            f"vf={rec['vf_loss']:.4f}{pvf_str}{aux_str}{raux_str} ent={rec['entropy']:.3f} kl={rec['kl']:.4f} rKL={rec['ref_kl']:.4f} | "
            f"roll={t_roll:.1f}s opt={t_opt:.1f}s{eval_str}",
            flush=True,
        )

    print(f"\nPPO finished ({total_games_done:,} games). Best eval vs anchor={best_eval_score:+.4f} -> {best_path}", flush=True)


if __name__ == "__main__":
    main()
