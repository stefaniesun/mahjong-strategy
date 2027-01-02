"""Supervised-learning warm-start trainer for `TileSeqNet` (`encoder.v7`).

Streams compact `.npz` shards produced by `tools/generate_v7_sl_data.py`, training both:
- Policy head (Cross-Entropy on legally-masked 637-action logits)
- Value head (SmoothL1/Huber loss against normalized zero-sum final game score `score / 10.0`)

Supports CUDA mixed precision (`bf16`/`fp16`), cosine LR with warmup, per-phase
validation accuracy (`swap / void / discard / response`), and `--resume`.

Usage:
    # Smoke test on local CPU or Colab GPU
    python tools/train_v7_sl.py --data-dir outputs/v7_sl_smoke --epochs 3 --batch-size 256 --out outputs/v7_sl_smoke_run

    # Full GPU warm-start (Colab T4/L4/A100)
    python tools/train_v7_sl.py --data-dir outputs/v7_sl_data_30k --epochs 12 --batch-size 512 --lr 1e-3 --out outputs/v7_sl_run1
"""
from __future__ import annotations

import argparse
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

from learning.models.tile_seq_net import (
    TileSeqNet,
    TileSeqNetConfig,
    transplant_weights_into_model,
)

PHASE_NAMES = ("swap", "void", "discard", "response")


def _select_device(device_arg: str) -> torch.device:
    if device_arg != "auto":
        return torch.device(device_arg)
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _amp_settings(device: torch.device, no_amp: bool) -> tuple[bool, torch.dtype | None]:
    if no_amp or device.type != "cuda":
        return False, None
    if torch.cuda.is_bf16_supported():
        return True, torch.bfloat16
    return True, torch.float16


def _discover_shards(data_dir: Path) -> list[Path]:
    manifest = data_dir / "manifest.json"
    if manifest.is_file():
        meta = json.loads(manifest.read_text(encoding="utf-8"))
        paths = [data_dir / s["file"] for s in meta.get("shards", []) if (data_dir / s["file"]).is_file()]
        if paths:
            return paths
    paths = sorted(data_dir.glob("shard_*.npz"))
    if not paths:
        raise FileNotFoundError(f"No shard_*.npz files found in {data_dir}")
    return paths


def _load_shard(path: Path) -> dict[str, np.ndarray]:
    with np.load(path) as data:
        out = {
            "tile_obs": data["tile_obs"],
            "global_obs": data["global_obs"],
            "seq_tiles": data["seq_tiles"],
            "seq_meta": data["seq_meta"],
            "legal_mask": data["legal_mask"],
            "action_idx": data["action_idx"],
            "raw_action_idx": data["raw_action_idx"] if "raw_action_idx" in data.files else data["action_idx"],
            "arbiter_override": data["arbiter_override"] if "arbiter_override" in data.files else np.zeros(len(data["action_idx"]), dtype=np.uint8),
            "endgame_enum_status": data["endgame_enum_status"] if "endgame_enum_status" in data.files else np.zeros(len(data["action_idx"]), dtype=np.uint8),
            "deal_seed": data["deal_seed"] if "deal_seed" in data.files else None,
            "final_score": data["final_score"],
            "phase_id": data["phase_id"] if "phase_id" in data.files else np.full(len(data["action_idx"]), 2, dtype=np.uint8),
            "policy_mask": data["policy_mask"] if "policy_mask" in data.files else np.ones(len(data["action_idx"]), dtype=np.uint8),
        }
        if "opp_obs" in data.files:
            out["opp_obs"] = data["opp_obs"]
        if "oracle_dealin" in data.files:
            out["oracle_dealin"] = data["oracle_dealin"]
            out["oracle_tile_loc"] = data["oracle_tile_loc"]
            out["oracle_opp_tenpai"] = data["oracle_opp_tenpai"]
            out["oracle_opp_pure"] = data["oracle_opp_pure"]
            out["oracle_opp_active"] = data["oracle_opp_active"]
            if "oracle_pong_trap" in data.files and "oracle_big_dealin" in data.files:
                out["oracle_pong_trap"] = data["oracle_pong_trap"]
                out["oracle_big_dealin"] = data["oracle_big_dealin"]
            if "oracle_next_opp_act" in data.files:
                out["oracle_next_opp_act"] = data["oracle_next_opp_act"]
            if "oracle_opp_qidu" in data.files:
                out["oracle_opp_qidu"] = data["oracle_opp_qidu"]
            if "oracle_opp_hand_counts" in data.files:
                out["oracle_opp_hand_counts"] = data["oracle_opp_hand_counts"]
                out["oracle_opp_dealin"] = data["oracle_opp_dealin"]
                out["oracle_opp_pong_trap"] = data["oracle_opp_pong_trap"]
                out["oracle_opp_shanten"] = data["oracle_opp_shanten"]
                out["oracle_opp_fan"] = data["oracle_opp_fan"]
                if "oracle_opp_dealin_pay" in data.files:
                    out["oracle_opp_dealin_pay"] = data["oracle_opp_dealin_pay"]
        return out


def _shard_schema(path: Path) -> dict:
    with np.load(path) as data:
        return {
            "tile_dim": int(data["tile_obs"].shape[-1]),
            "opp_dim": int(data["opp_obs"].shape[-1]) if "opp_obs" in data.files else 0,
            "global_dim": int(data["global_obs"].shape[-1]),
            "seq_len": int(data["seq_tiles"].shape[-1]),
            "seq_meta_dim": int(data["seq_meta"].shape[-1]),
            "has_oracle": "oracle_dealin" in data.files,
            "has_gen4_oracle": "oracle_pong_trap" in data.files and "oracle_big_dealin" in data.files,
            "has_next_opp": "oracle_next_opp_act" in data.files,
            "has_qidu_oracle": "oracle_opp_qidu" in data.files,
            "has_gen6_oracle": "oracle_opp_hand_counts" in data.files and "oracle_opp_dealin" in data.files,
        }


def _shard_has_oracle(path: Path) -> bool:
    return bool(_shard_schema(path)["has_oracle"])


def _shard_has_gen4_oracle(path: Path) -> bool:
    return bool(_shard_schema(path)["has_gen4_oracle"])


def _iter_shard_batches(
    shard: dict[str, np.ndarray],
    batch_size: int,
    shuffle: bool,
    rng: np.random.Generator,
):
    n = len(shard["action_idx"])
    if n == 0:
        return
    has_oracle = "oracle_dealin" in shard
    idx = rng.permutation(n) if shuffle else np.arange(n)
    for start in range(0, n, batch_size):
        sl = idx[start : start + batch_size]
        oracle_batch = None
        if has_oracle:
            items = [
                torch.from_numpy(shard["oracle_dealin"][sl].astype(np.float32)),
                torch.from_numpy(shard["oracle_tile_loc"][sl].astype(np.float32)),
                torch.from_numpy(shard["oracle_opp_tenpai"][sl].astype(np.float32)),
                torch.from_numpy(shard["oracle_opp_pure"][sl].astype(np.float32)),
                torch.from_numpy(shard["oracle_opp_active"][sl].astype(np.float32)),
            ]
            if "oracle_pong_trap" in shard and "oracle_big_dealin" in shard:
                items.append(torch.from_numpy(shard["oracle_pong_trap"][sl].astype(np.float32)))
                items.append(torch.from_numpy(shard["oracle_big_dealin"][sl].astype(np.float32)))
            else:
                items.append(torch.zeros((len(sl), 27), dtype=torch.float32))
                items.append(torch.zeros((len(sl), 27), dtype=torch.float32))
            if "oracle_next_opp_act" in shard:
                items.append(torch.from_numpy(shard["oracle_next_opp_act"][sl].astype(np.int64)))
            else:
                items.append(torch.full((len(sl),), -1, dtype=torch.int64))
            if "oracle_opp_qidu" in shard:
                items.append(torch.from_numpy(shard["oracle_opp_qidu"][sl].astype(np.float32)))
            else:
                items.append(torch.zeros((len(sl), 3), dtype=torch.float32))
            if "oracle_opp_hand_counts" in shard:
                items.append(torch.from_numpy(shard["oracle_opp_hand_counts"][sl].astype(np.float32)))
                items.append(torch.from_numpy(shard["oracle_opp_dealin"][sl].astype(np.float32)))
                items.append(torch.from_numpy(shard["oracle_opp_pong_trap"][sl].astype(np.float32)))
                items.append(torch.from_numpy(shard["oracle_opp_shanten"][sl].astype(np.int64)))
                items.append(torch.from_numpy(shard["oracle_opp_fan"][sl].astype(np.int64)))
                if "oracle_opp_dealin_pay" in shard:
                    items.append(torch.from_numpy(shard["oracle_opp_dealin_pay"][sl].astype(np.float32)))
            oracle_batch = tuple(items)
        opp_b = torch.from_numpy(shard["opp_obs"][sl].astype(np.float32)) if "opp_obs" in shard else None
        yield (
            torch.from_numpy(shard["tile_obs"][sl].astype(np.float32)),
            torch.from_numpy(shard["global_obs"][sl].astype(np.float32)),
            torch.from_numpy(shard["seq_tiles"][sl].astype(np.int64)),
            torch.from_numpy(shard["seq_meta"][sl].astype(np.float32)),
            torch.from_numpy(shard["legal_mask"][sl].astype(np.bool_)),
            torch.from_numpy(shard["action_idx"][sl].astype(np.int64)),
            torch.from_numpy(shard["final_score"][sl].astype(np.float32) / 10.0),
            shard["phase_id"][sl],
            torch.from_numpy(shard["policy_mask"][sl].astype(np.bool_)),
            oracle_batch,
            torch.from_numpy(shard["arbiter_override"][sl].astype(np.bool_)),
            torch.from_numpy(shard["raw_action_idx"][sl].astype(np.int64)),
            shard["endgame_enum_status"][sl],
            opp_b,
        )


def _stage_weights_from_wall(glob_obs: torch.Tensor | None) -> torch.Tensor | None:
    if glob_obs is None:
        return None
    w = glob_obs[:, 5].float() * 108.0
    sw = torch.where(
        w <= 12.0,
        torch.full_like(w, 2.2),
        torch.where(
            w <= 24.0,
            torch.full_like(w, 1.6),
            torch.where(w <= 45.0, torch.ones_like(w), torch.full_like(w, 0.5)),
        ),
    )
    return sw


def _compute_aux_loss(
    out,
    ph_t: torch.Tensor,
    oracle_tensors: tuple[torch.Tensor, ...],
    *,
    w_dealin: float,
    w_loc: float,
    w_tenpai: float,
    w_pure: float,
    w_pong_trap: float = 0.0,
    w_big_dealin: float = 0.0,
    w_next_opp: float = 0.0,
    w_qidu: float = 0.0,
    w_gen6_hand: float = 0.0,
    w_gen6_opp_dealin: float = 0.0,
    w_gen6_opp_pong: float = 0.0,
    w_gen6_shanten: float = 0.0,
    w_gen6_fan: float = 0.0,
    w_gen6_pay: float = 0.0,
    stage_weights: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    o_dealin, o_loc, o_tenpai, o_pure, o_active = oracle_tensors[:5]
    has_gen4 = len(oracle_tensors) >= 7
    has_next_opp = len(oracle_tensors) >= 8
    has_qidu = len(oracle_tensors) >= 9
    has_gen6 = len(oracle_tensors) >= 14
    zero = out.policy_logits.new_zeros(())
    play_mask = ph_t >= 2
    discard_mask = ph_t == 2
    sw = stage_weights  # [B] or None

    def _wmean(per_elem: torch.Tensor, mask: torch.Tensor, elem_sw: torch.Tensor | None) -> torch.Tensor:
        if not mask.any():
            return zero
        if elem_sw is None:
            return per_elem[mask].mean()
        w_sel = elem_sw[mask]
        return (per_elem[mask] * w_sel).sum() / w_sel.sum().clamp(min=1e-6)

    # 1) Deal-in risk BCE on discard turns (calibrated probability)
    if discard_mask.any():
        bce_d = F.binary_cross_entropy_with_logits(out.dealin_logits, o_dealin, reduction="none")
        sw_d = sw.unsqueeze(-1).expand_as(bce_d) if sw is not None else None
        l_dealin = _wmean(bce_d, discard_mask.unsqueeze(-1).expand_as(bce_d), sw_d)
    else:
        l_dealin = zero

    # 2) Tile location soft cross-entropy over (wall, next, across, prev) where unseen > 0 in play
    unseen_sum = o_loc.sum(dim=-1)  # [B, 27]
    loc_mask = play_mask.unsqueeze(-1) & (unseen_sum > 0.5)
    if loc_mask.any():
        target_p = o_loc / unseen_sum.clamp(min=1e-4).unsqueeze(-1)
        log_q = F.log_softmax(out.tile_loc_logits, dim=-1)
        ce_loc = -(target_p * log_q).sum(dim=-1)
        sw_loc = sw.unsqueeze(-1).expand_as(ce_loc) if sw is not None else None
        l_loc = _wmean(ce_loc, loc_mask, sw_loc)
    else:
        l_loc = zero

    # 3) Opponent tenpai & pure-suit BCE on active non-won opponents in play
    act_mask = play_mask.unsqueeze(-1) & (o_active > 0.5)  # [B, 3]
    if act_mask.any():
        bce_tp = F.binary_cross_entropy_with_logits(out.opp_tenpai_logits, o_tenpai, reduction="none")
        sw_tp = sw.unsqueeze(-1).expand_as(bce_tp) if sw is not None else None
        l_tenpai = _wmean(bce_tp, act_mask, sw_tp)
        pure_mask = act_mask.unsqueeze(-1).expand_as(o_pure)
        bce_p = F.binary_cross_entropy_with_logits(out.opp_pure_logits, o_pure, reduction="none")
        sw_p = sw.view(-1, 1, 1).expand_as(bce_p) if sw is not None else None
        l_pure = _wmean(bce_p, pure_mask, sw_p)
    else:
        l_tenpai = zero
        l_pure = zero

    aux_total = w_dealin * l_dealin + w_loc * l_loc + w_tenpai * l_tenpai + w_pure * l_pure
    parts = {
        "dealin": float(l_dealin.item()),
        "loc": float(l_loc.item()),
        "tenpai": float(l_tenpai.item()),
        "pure": float(l_pure.item()),
    }

    # Optional Gen4 heads (pong-into-tenpai trap + high-fan >=2 dealin)
    if has_gen4 and getattr(out, "pong_trap_logits", None) is not None and w_pong_trap > 0.0:
        o_pt = oracle_tensors[5]
        l_pt = (
            F.binary_cross_entropy_with_logits(out.pong_trap_logits[discard_mask], o_pt[discard_mask])
            if discard_mask.any()
            else zero
        )
        aux_total = aux_total + w_pong_trap * l_pt
        parts["pong_trap"] = float(l_pt.item())
    if has_gen4 and getattr(out, "big_dealin_logits", None) is not None and w_big_dealin > 0.0:
        o_bd = oracle_tensors[6]
        l_bd = (
            F.binary_cross_entropy_with_logits(out.big_dealin_logits[discard_mask], o_bd[discard_mask])
            if discard_mask.any()
            else zero
        )
        aux_total = aux_total + w_big_dealin * l_bd
        parts["big_dealin"] = float(l_bd.item())
    if has_next_opp and getattr(out, "next_opp_logits", None) is not None and w_next_opp > 0.0:
        o_no = oracle_tensors[7].long()
        valid_no = play_mask & (o_no >= 0)
        l_no = (
            F.cross_entropy(out.next_opp_logits[valid_no], o_no[valid_no])
            if valid_no.any()
            else zero
        )
        aux_total = aux_total + w_next_opp * l_no
        parts["next_opp"] = float(l_no.item())
    if has_qidu and getattr(out, "opp_qidu_logits", None) is not None and w_qidu > 0.0:
        o_qd = oracle_tensors[8]
        l_qd = (
            F.binary_cross_entropy_with_logits(out.opp_qidu_logits[act_mask], o_qd[act_mask])
            if act_mask.any()
            else zero
        )
        aux_total = aux_total + w_qidu * l_qd
        parts["qidu"] = float(l_qd.item())

    # Gen6 dense per-opponent & Sinkhorn-conserved 81-cell hand supervision
    if has_gen6 and getattr(out, "opp_hand_exp", None) is not None:
        o_hc, o_od, o_opt, o_sh, o_fn = oracle_tensors[9:14]
        act_3x27 = act_mask.unsqueeze(-1).expand(-1, -1, 27)
        sw_3x27 = sw.view(-1, 1, 1).expand_as(o_hc) if sw is not None else None
        sw_3 = sw.view(-1, 1).expand_as(o_tenpai) if sw is not None else None

        if w_gen6_hand > 0.0 and act_3x27.any():
            l_hc = _wmean(
                F.smooth_l1_loss(out.opp_hand_exp.float(), o_hc.float(), reduction="none"),
                act_3x27,
                sw_3x27,
            )
            o_has = (o_hc >= 0.5).float()
            l_has = _wmean(
                F.binary_cross_entropy_with_logits(out.opp_has_tile_logits.float(), o_has, reduction="none"),
                act_3x27,
                sw_3x27,
            )
            aux_total = aux_total + w_gen6_hand * (0.6 * l_hc + 0.4 * l_has)
            parts["opp_hand"] = float(l_hc.item())
            parts["opp_has"] = float(l_has.item())

        disc_3x27 = (discard_mask.unsqueeze(-1) & (o_active > 0.5)).unsqueeze(-1).expand(-1, -1, 27)
        if w_gen6_opp_dealin > 0.0 and disc_3x27.any() and out.opp_dealin_logits is not None:
            l_od = _wmean(
                F.binary_cross_entropy_with_logits(out.opp_dealin_logits.float(), o_od.float(), reduction="none"),
                disc_3x27,
                sw_3x27,
            )
            aux_total = aux_total + w_gen6_opp_dealin * l_od
            parts["opp_dealin"] = float(l_od.item())

        if w_gen6_opp_pong > 0.0 and disc_3x27.any() and out.opp_pong_trap_logits is not None:
            l_opt = _wmean(
                F.binary_cross_entropy_with_logits(out.opp_pong_trap_logits.float(), o_opt.float(), reduction="none"),
                disc_3x27,
                sw_3x27,
            )
            aux_total = aux_total + w_gen6_opp_pong * l_opt
            parts["opp_pong_trap"] = float(l_opt.item())

        if w_gen6_shanten > 0.0 and act_mask.any() and out.opp_shanten_logits is not None:
            ce_sh = F.cross_entropy(
                out.opp_shanten_logits.reshape(-1, 4),
                o_sh.long().reshape(-1),
                reduction="none",
            ).view_as(act_mask)
            l_sh = _wmean(ce_sh, act_mask, sw_3)
            aux_total = aux_total + w_gen6_shanten * l_sh
            parts["opp_shanten"] = float(l_sh.item())

        tenpai_act = act_mask & (o_tenpai > 0.5)
        if w_gen6_fan > 0.0 and tenpai_act.any() and out.opp_fan_logits is not None:
            ce_fn = F.cross_entropy(
                out.opp_fan_logits.reshape(-1, 4),
                o_fn.long().reshape(-1),
                reduction="none",
            ).view_as(act_mask)
            l_fn = _wmean(ce_fn, tenpai_act, sw_3)
            aux_total = aux_total + w_gen6_fan * l_fn
            parts["opp_fan"] = float(l_fn.item())

        if (
            len(oracle_tensors) >= 15
            and w_gen6_pay > 0.0
            and getattr(out, "opp_dealin_pay", None) is not None
        ):
            o_pay = oracle_tensors[14].float()
            pay_mask = disc_3x27 & (o_od > 0.5) & (o_pay > 0.0)
            if pay_mask.any():
                l_pay = _wmean(
                    F.smooth_l1_loss(out.opp_dealin_pay.float(), o_pay, reduction="none"),
                    pay_mask,
                    sw_3x27,
                )
                aux_total = aux_total + w_gen6_pay * l_pay
                parts["opp_pay"] = float(l_pay.item())

    return aux_total, parts


def _weighted_policy_ce(
    logits: torch.Tensor,
    targets: torch.Tensor,
    arb_override: torch.Tensor,
    *,
    override_weight: float = 1.0,
    label_smoothing: float = 0.0,
) -> torch.Tensor:
    if logits.shape[0] == 0:
        return logits.new_zeros(())
    if abs(override_weight - 1.0) <= 1e-6 or not arb_override.any():
        return F.cross_entropy(logits, targets, label_smoothing=label_smoothing)
    per_row = F.cross_entropy(logits, targets, reduction="none", label_smoothing=label_smoothing)
    weights = torch.where(arb_override, torch.full_like(per_row, float(override_weight)), torch.ones_like(per_row))
    return (per_row * weights).sum() / weights.sum().clamp(min=1e-6)


@torch.no_grad()
def _evaluate(
    model: TileSeqNet,
    val_shards: list[Path],
    batch_size: int,
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype | None,
    value_weight: float,
    aux_weight: float = 0.0,
    w_dealin: float = 1.0,
    w_loc: float = 0.6,
    w_tenpai: float = 0.5,
    w_pure: float = 0.5,
    w_pong_trap: float = 0.0,
    w_big_dealin: float = 0.0,
    w_next_opp: float = 0.0,
    w_qidu: float = 0.0,
    w_gen6_hand: float = 0.0,
    w_gen6_opp_dealin: float = 0.0,
    w_gen6_opp_pong: float = 0.0,
    w_gen6_shanten: float = 0.0,
    w_gen6_fan: float = 0.0,
    w_gen6_pay: float = 0.0,
) -> dict:
    model.eval()
    rng = np.random.default_rng(0)
    total_n = 0
    total_loss = 0.0
    total_ploss = 0.0
    total_vloss = 0.0
    total_auxloss = 0.0
    total_vmae = 0.0
    total_correct = 0
    phase_correct = [0, 0, 0, 0]
    phase_total = [0, 0, 0, 0]
    arb_ov_total = 0
    arb_ov_reproduced = 0
    arb_keep_total = 0
    arb_false_override = 0

    # Exact Oracle calibration accumulators
    dealin_n = 0
    dealin_brier = 0.0
    dealin_ll = 0.0
    wall_n = 0
    wall_brier = 0.0
    tenpai_n = 0
    tenpai_brier = 0.0
    tenpai_correct = 0
    pure_n = 0
    pure_brier = 0.0
    pong_trap_n = 0
    pong_trap_brier = 0.0
    big_dealin_n = 0
    big_dealin_brier = 0.0
    qidu_n = 0
    qidu_brier = 0.0
    next_opp_n = 0
    next_opp_correct = 0
    g6_hand_n = 0
    g6_hand_mae = 0.0
    g6_shanten_n = 0
    g6_shanten_correct = 0
    g6_fan_n = 0
    g6_fan_mae = 0.0
    use_aux = bool(model.config.enable_aux_heads and aux_weight > 0.0)

    for sp in val_shards:
        shard = _load_shard(sp)
        for (
            tile_obs, glob_obs, seq_t, seq_m, mask, act, val_t, ph, pol_m, oracle_b, arb_ov, raw_act, enum_st, opp_b
        ) in _iter_shard_batches(
            shard, batch_size, shuffle=False, rng=rng
        ):
            tile_obs = tile_obs.to(device, non_blocking=True)
            glob_obs = glob_obs.to(device, non_blocking=True)
            seq_t = seq_t.to(device, non_blocking=True)
            seq_m = seq_m.to(device, non_blocking=True)
            mask = mask.to(device, non_blocking=True)
            act = act.to(device, non_blocking=True)
            val_t = val_t.to(device, non_blocking=True)
            pol_m = pol_m.to(device, non_blocking=True)
            arb_ov_d = arb_ov.to(device, non_blocking=True)
            raw_act_d = raw_act.to(device, non_blocking=True)
            opp_t = opp_b.to(device, non_blocking=True) if opp_b is not None else None
            ph_t = torch.from_numpy(ph.astype(np.int64)).to(device, non_blocking=True)
            oracle_t = tuple(x.to(device, non_blocking=True) for x in oracle_b) if (use_aux and oracle_b is not None) else None

            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                if use_aux and oracle_t is not None:
                    out = model.forward_with_aux(tile_obs, glob_obs, seq_t, seq_m, legal_mask=mask, opp_obs=opp_t)
                    ploss = F.cross_entropy(out.policy_logits[pol_m], act[pol_m]) if pol_m.any() else out.policy_logits.new_zeros(())
                    vloss = F.smooth_l1_loss(out.value[pol_m], val_t[pol_m]) if pol_m.any() else out.value.new_zeros(())
                    auxloss, _ = _compute_aux_loss(
                        out, ph_t, oracle_t,
                        w_dealin=w_dealin, w_loc=w_loc, w_tenpai=w_tenpai, w_pure=w_pure,
                        w_pong_trap=w_pong_trap, w_big_dealin=w_big_dealin, w_next_opp=w_next_opp,
                        w_qidu=w_qidu,
                        w_gen6_hand=w_gen6_hand, w_gen6_opp_dealin=w_gen6_opp_dealin,
                        w_gen6_opp_pong=w_gen6_opp_pong, w_gen6_shanten=w_gen6_shanten, w_gen6_fan=w_gen6_fan,
                        w_gen6_pay=w_gen6_pay,
                    )
                    loss = ploss + value_weight * vloss + aux_weight * auxloss
                else:
                    out = model(tile_obs, glob_obs, seq_t, seq_m, legal_mask=mask, opp_obs=opp_t)
                    ploss = F.cross_entropy(out.policy_logits[pol_m], act[pol_m]) if pol_m.any() else out.policy_logits.new_zeros(())
                    vloss = F.smooth_l1_loss(out.value[pol_m], val_t[pol_m]) if pol_m.any() else out.value.new_zeros(())
                    auxloss = ploss.new_zeros(())
                    loss = ploss + value_weight * vloss

            bsz = int(pol_m.sum().item())
            if bsz > 0:
                preds = out.policy_logits[pol_m].argmax(dim=-1)
                corr = (preds == act[pol_m]).cpu().numpy()
                ph_pol = ph[pol_m.cpu().numpy()]
                total_n += bsz
                total_loss += float(loss.item()) * bsz
                total_ploss += float(ploss.item()) * bsz
                total_vloss += float(vloss.item()) * bsz
                total_auxloss += float(auxloss.item()) * bsz
                total_vmae += float((out.value[pol_m] - val_t[pol_m]).abs().sum().item())
                total_correct += int(corr.sum())
                for p_id in range(4):
                    m_ph = ph_pol == p_id
                    cnt = int(m_ph.sum())
                    if cnt:
                        phase_total[p_id] += cnt
                        phase_correct[p_id] += int(corr[m_ph].sum())
                # Track exact endgame arbiter reproduction vs false-override rates
                ov_pol = arb_ov_d[pol_m]
                if ov_pol.any():
                    arb_ov_total += int(ov_pol.sum().item())
                    arb_ov_reproduced += int((preds[ov_pol] == act[pol_m][ov_pol]).sum().item())
                enum_pol = torch.from_numpy((enum_st == 1)).to(device)[pol_m] & (~ov_pol)
                if enum_pol.any():
                    arb_keep_total += int(enum_pol.sum().item())
                    arb_false_override += int((preds[enum_pol] != raw_act_d[pol_m][enum_pol]).sum().item())

            if use_aux and oracle_t is not None:
                o_dealin, o_loc, o_tenpai, o_pure, o_active = oracle_t[:5]
                play_mask = ph_t >= 2
                discard_mask = ph_t == 2
                if discard_mask.any():
                    pd = torch.sigmoid(out.dealin_logits[discard_mask].float())
                    yd = o_dealin[discard_mask].float()
                    dealin_n += int(yd.numel())
                    dealin_brier += float(((pd - yd) ** 2).sum().item())
                    dealin_ll += float(F.binary_cross_entropy(pd.clamp(1e-6, 1.0 - 1e-6), yd, reduction="sum").item())
                    if len(oracle_t) >= 7 and out.pong_trap_logits is not None:
                        ppt = torch.sigmoid(out.pong_trap_logits[discard_mask].float())
                        ypt = oracle_t[5][discard_mask].float()
                        pong_trap_n += int(ypt.numel())
                        pong_trap_brier += float(((ppt - ypt) ** 2).sum().item())
                    if len(oracle_t) >= 7 and out.big_dealin_logits is not None and w_big_dealin > 0.0:
                        pbd = torch.sigmoid(out.big_dealin_logits[discard_mask].float())
                        ybd = oracle_t[6][discard_mask].float()
                        big_dealin_n += int(ybd.numel())
                        big_dealin_brier += float(((pbd - ybd) ** 2).sum().item())
                if len(oracle_t) >= 8 and out.next_opp_logits is not None and w_next_opp > 0.0:
                    yno = oracle_t[7].long()
                    vno = play_mask & (yno >= 0)
                    if vno.any():
                        pno = out.next_opp_logits[vno].argmax(dim=-1)
                        next_opp_n += int(vno.sum().item())
                        next_opp_correct += int((pno == yno[vno]).sum().item())
                unseen_sum = o_loc.sum(dim=-1)
                loc_mask = play_mask.unsqueeze(-1) & (unseen_sum > 0.5)
                if loc_mask.any():
                    pq = torch.softmax(out.tile_loc_logits[loc_mask].float(), dim=-1)[:, 0]
                    yq = o_loc[loc_mask][:, 0].float() / unseen_sum[loc_mask].float()
                    wall_n += int(yq.numel())
                    wall_brier += float(((pq - yq) ** 2).sum().item())
                act_mask = play_mask.unsqueeze(-1) & (o_active > 0.5)
                if act_mask.any():
                    pt = torch.sigmoid(out.opp_tenpai_logits[act_mask].float())
                    yt = o_tenpai[act_mask].float()
                    tenpai_n += int(yt.numel())
                    tenpai_brier += float(((pt - yt) ** 2).sum().item())
                    tenpai_correct += int(((pt >= 0.5) == (yt >= 0.5)).sum().item())
                    pure_mask = act_mask.unsqueeze(-1).expand_as(o_pure)
                    pp = torch.sigmoid(out.opp_pure_logits[pure_mask].float())
                    yp = o_pure[pure_mask].float()
                    pure_n += int(yp.numel())
                    pure_brier += float(((pp - yp) ** 2).sum().item())
                    if len(oracle_t) >= 9 and out.opp_qidu_logits is not None and w_qidu > 0.0:
                        pqd = torch.sigmoid(out.opp_qidu_logits[act_mask].float())
                        yqd = oracle_t[8][act_mask].float()
                        qidu_n += int(yqd.numel())
                        qidu_brier += float(((pqd - yqd) ** 2).sum().item())
                    if len(oracle_t) >= 14 and getattr(out, "opp_hand_exp", None) is not None:
                        o_hc, _o_od, _o_opt, o_sh, o_fn = oracle_t[9:14]
                        act_3x27 = act_mask.unsqueeze(-1).expand(-1, -1, 27)
                        g6_hand_n += int(act_3x27.sum().item())
                        g6_hand_mae += float((out.opp_hand_exp.float()[act_3x27] - o_hc.float()[act_3x27]).abs().sum().item())
                        sh_pred = out.opp_shanten_logits[act_mask].argmax(dim=-1)
                        g6_shanten_n += int(act_mask.sum().item())
                        g6_shanten_correct += int((sh_pred == o_sh[act_mask].long()).sum().item())
                        tp_act = act_mask & (o_tenpai > 0.5)
                        if tp_act.any():
                            fan_probs = torch.softmax(out.opp_fan_logits[tp_act].float(), dim=-1)
                            fan_exp = (fan_probs * torch.arange(4, device=device, dtype=torch.float32)).sum(dim=-1)
                            g6_fan_n += int(tp_act.sum().item())
                            g6_fan_mae += float((fan_exp - o_fn[tp_act].float()).abs().sum().item())

    denom = max(1, total_n)
    phase_acc = {
        PHASE_NAMES[i]: round(phase_correct[i] / phase_total[i], 4) if phase_total[i] else None
        for i in range(4)
    }
    res = {
        "samples": total_n,
        "loss": round(total_loss / denom, 5),
        "policy_loss": round(total_ploss / denom, 5),
        "value_loss": round(total_vloss / denom, 5),
        "value_mae_pts": round((total_vmae / denom) * 10.0, 3),
        "acc": round(total_correct / denom, 5),
        "phase_acc": phase_acc,
        "arbiter_eval": {
            "override_n": arb_ov_total,
            "override_recall": round(arb_ov_reproduced / arb_ov_total, 4) if arb_ov_total else None,
            "complete_keep_n": arb_keep_total,
            "false_override_rate": round(arb_false_override / arb_keep_total, 4) if arb_keep_total else None,
        },
    }
    if use_aux:
        res["aux_loss"] = round(total_auxloss / denom, 5)
        res["oracle"] = {
            "dealin_brier": round(dealin_brier / max(1, dealin_n), 5) if dealin_n else None,
            "dealin_ll": round(dealin_ll / max(1, dealin_n), 5) if dealin_n else None,
            "wall_brier": round(wall_brier / max(1, wall_n), 5) if wall_n else None,
            "tenpai_brier": round(tenpai_brier / max(1, tenpai_n), 5) if tenpai_n else None,
            "tenpai_acc": round(tenpai_correct / max(1, tenpai_n), 4) if tenpai_n else None,
            "pure_brier": round(pure_brier / max(1, pure_n), 5) if pure_n else None,
            "pong_trap_brier": round(pong_trap_brier / max(1, pong_trap_n), 5) if pong_trap_n else None,
            "big_dealin_brier": round(big_dealin_brier / max(1, big_dealin_n), 5) if big_dealin_n else None,
            "qidu_brier": round(qidu_brier / max(1, qidu_n), 5) if qidu_n else None,
            "next_opp_acc": round(next_opp_correct / max(1, next_opp_n), 4) if next_opp_n else None,
            "opp_hand_mae": round(g6_hand_mae / max(1, g6_hand_n), 5) if g6_hand_n else None,
            "opp_shanten_acc": round(g6_shanten_correct / max(1, g6_shanten_n), 4) if g6_shanten_n else None,
            "opp_fan_mae": round(g6_fan_mae / max(1, g6_fan_n), 4) if g6_fan_n else None,
        }
    return res


def _save_model_checkpoint(path: Path, model: TileSeqNet, epoch: int, val_metrics: dict, extra: dict) -> None:
    tmp = path.with_suffix(".tmp.pt")
    enc_ver = "rust.encoder.v9" if model.config.is_v9 else ("rust.encoder.v8" if model.config.is_v8 else "rust.encoder.v7")
    torch.save(
        {
            "architecture": "tile_seq_v7",
            "encoder_version": enc_ver,
            "model_config": model.config.to_dict(),
            "model_state_dict": model.state_dict(),
            "epoch": epoch,
            "val_metrics": val_metrics,
            **extra,
        },
        tmp,
    )
    os.replace(tmp, path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train TileSeqNet (encoder.v7) via SL warm-start.")
    parser.add_argument("--data-dir", type=Path, required=True, help="Directory containing shard_*.npz files")
    parser.add_argument("--out", type=Path, default=Path("outputs/v7_sl_run1"))
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--min-lr", type=float, default=5e-5)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--value-weight", type=float, default=0.25)
    parser.add_argument("--aux-weight", type=float, default=0.40, help="Total weight for 4 Oracle belief heads (0 disables)")
    parser.add_argument("--w-dealin", type=float, default=1.0)
    parser.add_argument("--w-loc", type=float, default=0.6)
    parser.add_argument("--w-tenpai", type=float, default=0.5)
    parser.add_argument("--w-pure", type=float, default=0.5)
    parser.add_argument("--w-pong-trap", type=float, default=0.5)
    parser.add_argument("--w-big-dealin", type=float, default=0.8)
    parser.add_argument("--w-next-opp", type=float, default=0.35)
    parser.add_argument("--w-qidu", type=float, default=0.5)
    parser.add_argument(
        "--enable-gen4-aux",
        action="store_true",
        help="Enable Gen4 Oracle auxiliary heads (pong_trap + big_dealin); requires shards built with --with-gen4-oracle",
    )
    parser.add_argument(
        "--enable-next-opp",
        action="store_true",
        help="Enable V8 GPT-style next-opponent-action prediction head (55 classes); requires v8 shards",
    )
    parser.add_argument(
        "--enable-qidu-aux",
        action="store_true",
        help="Enable Gen5 7th Oracle head (opponent Seven-Pairs >=5 pairs 0-meld); requires shards with oracle_opp_qidu",
    )
    parser.add_argument(
        "--enable-belief-feedback",
        action="store_true",
        help="Enable Gen5/Gen6 explicit eye-to-hand Belief-Feedback policy loop",
    )
    parser.add_argument("--enable-relational-seq", action="store_true", help="Enable Gen6 Relational Geometry Sequence Transformer")
    parser.add_argument("--enable-opp-entity", action="store_true", help="Enable Gen6 3 Opponent Entity Tokens + Tile<->Opp bi-attention")
    parser.add_argument("--enable-gen6-beliefs", action="store_true", help="Enable Gen6 81-cell Sinkhorn conserved hand + per-opp wait/shanten/fan heads")
    parser.add_argument("--enable-structural-risk-coupling", action="store_true", help="Enable Gen6 explicit payout-weighted risk logit coupling on discards")
    parser.add_argument("--stage-progressive-aux", action="store_true", help="Weight aux loss progressively from early(0.5x)->mid(1.0x)->late(1.6x)->endgame(2.2x)")
    parser.add_argument("--belief-lr-mult", type=float, default=5.0, help="LR multiplier for belief-feedback gates & structural risk scales (fixes Gen5 gate inertia)")
    parser.add_argument("--belief-warmup-epochs", type=int, default=0, help="Initial SL epochs with direct-path dropout (0.25) forcing policy to rely on belief pathway")
    parser.add_argument("--allow-reinit-mismatched", action="store_true", help="Allow transplanting matching backbone weights while re-initializing shape-changed sequence layers")
    parser.add_argument("--w-gen6-hand", type=float, default=0.8)
    parser.add_argument("--w-gen6-opp-dealin", type=float, default=1.0)
    parser.add_argument("--w-gen6-opp-pong", type=float, default=0.5)
    parser.add_argument("--w-gen6-shanten", type=float, default=0.6)
    parser.add_argument("--w-gen6-fan", type=float, default=0.4)
    parser.add_argument("--w-gen6-pay", type=float, default=0.5)
    parser.add_argument(
        "--override-loss-weight",
        type=float,
        default=1.0,
        help="Policy CE loss multiplier on exact endgame arbiter override samples (e.g. 5.0; aux loss unchanged)",
    )
    parser.add_argument("--label-smoothing", type=float, default=0.0)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--val-shards", type=int, default=0, help="Number of tail shards for val (0 = auto 5%, min 1)")
    parser.add_argument("--d-model", type=int, default=256)
    parser.add_argument("--d-seq", type=int, default=128)
    parser.add_argument("--conv-blocks", type=int, default=3)
    parser.add_argument("--transformer-layers", type=int, default=3)
    parser.add_argument("--seq-layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.05)
    parser.add_argument(
        "--enable-cross-attn",
        action="store_true",
        help="Enable Gen3+ 27x72 Flamingo-gated Tile-to-History Cross-Attention block",
    )
    parser.add_argument(
        "--init-weights",
        type=Path,
        default=None,
        help="Optional prior TileSeqNet checkpoint to transplant matching backbone/policy weights from",
    )
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = _select_device(args.device)
    use_amp, amp_dtype = _amp_settings(device, args.no_amp)
    shards = _discover_shards(args.data_dir)
    if len(shards) == 1:
        train_shards = shards
        val_shards = shards
    else:
        n_val = args.val_shards if args.val_shards > 0 else max(1, int(round(len(shards) * 0.05)))
        n_val = min(n_val, len(shards) - 1)
        train_shards = shards[:-n_val]
        val_shards = shards[-n_val:]
        # Enforce strict deal-level isolation between train_shards and val_shards
        tr_deals: set[int] = set()
        for sp in train_shards:
            with np.load(sp) as d:
                if "deal_seed" in d.files:
                    tr_deals.update(int(x) for x in np.unique(d["deal_seed"]))
        if tr_deals:
            for sp in val_shards:
                with np.load(sp) as d:
                    if "deal_seed" in d.files:
                        overlap = tr_deals.intersection(int(x) for x in np.unique(d["deal_seed"]))
                        if overlap:
                            raise ValueError(f"Deal-level leakage detected between train and val shards: {sorted(overlap)[:5]}")

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "reports").mkdir(parents=True, exist_ok=True)
    best_path = args.out / "best_v7_sl.pt"
    state_path = args.out / "latest_v7_sl_trainstate.pt"
    hist_path = args.out / "reports" / "v7_sl_history.json"
    split_path = args.out / "reports" / "sl_split.json"
    train_shard_names = [p.name for p in train_shards]
    val_shard_names = [p.name for p in val_shards] if len(shards) > 1 else []
    split_path.write_text(
        json.dumps(
            {
                "data_dir": str(args.data_dir),
                "total_shards": len(shards),
                "n_val_shards": len(val_shard_names),
                "train_shards": train_shard_names,
                "val_shards": val_shard_names,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    schema = _shard_schema(shards[0])
    has_oracle = bool(schema["has_oracle"])
    enable_aux = bool(has_oracle and args.aux_weight > 0.0)
    enable_gen4_aux = bool(enable_aux and args.enable_gen4_aux)
    enable_next_opp = bool(enable_aux and args.enable_next_opp)
    enable_qidu_aux = bool(enable_aux and args.enable_qidu_aux)
    enable_belief_fb = bool(enable_aux and args.enable_belief_feedback)
    enable_gen6_beliefs = bool(enable_aux and args.enable_gen6_beliefs)
    enable_opp_entity = bool(args.enable_opp_entity)
    enable_rel_seq = bool(args.enable_relational_seq)
    enable_risk_coupling = bool(enable_gen6_beliefs and args.enable_structural_risk_coupling)
    if enable_gen4_aux and not schema["has_gen4_oracle"]:
        raise ValueError("--enable-gen4-aux requires shards generated with --with-gen4-oracle")
    if enable_next_opp and not schema["has_next_opp"]:
        raise ValueError("--enable-next-opp requires v8/v9 shards containing oracle_next_opp_act")
    if enable_qidu_aux and not schema["has_qidu_oracle"]:
        raise ValueError("--enable-qidu-aux requires shards containing oracle_opp_qidu")
    if enable_gen6_beliefs and not schema["has_gen6_oracle"]:
        raise ValueError("--enable-gen6-beliefs requires shards generated with --with-gen6-oracle")
    cfg = TileSeqNetConfig(
        tile_dim=schema["tile_dim"],
        opp_dim=schema["opp_dim"],
        global_dim=schema["global_dim"],
        seq_len=schema["seq_len"],
        seq_meta_dim=schema["seq_meta_dim"],
        d_model=args.d_model,
        d_seq=args.d_seq,
        conv_blocks=args.conv_blocks,
        transformer_layers=args.transformer_layers,
        seq_layers=args.seq_layers,
        dropout=args.dropout,
        enable_aux_heads=enable_aux,
        enable_cross_attn=args.enable_cross_attn,
        enable_gen4_aux_heads=enable_gen4_aux,
        enable_next_opp_head=enable_next_opp,
        enable_qidu_aux_head=enable_qidu_aux,
        enable_belief_feedback=enable_belief_fb,
        enable_relational_seq=enable_rel_seq,
        enable_opp_entity=enable_opp_entity,
        enable_gen6_belief_heads=enable_gen6_beliefs,
        enable_structural_risk_coupling=enable_risk_coupling,
    )
    model = TileSeqNet(cfg).to(device)
    if args.init_weights is not None and not (args.resume and state_path.is_file()):
        ck = torch.load(args.init_weights, map_location="cpu", weights_only=False)
        sd = ck["model_state_dict"]
        stats = transplant_weights_into_model(
            model, sd, allow_reinit_mismatched=args.allow_reinit_mismatched
        )
        exp_lbl = "expanded" if cfg.is_v9 else "expanded_v7_to_v8"
        print(
            f"Transplanted weights from {args.init_weights} "
            f"(copied={stats['copied']}, {exp_lbl}={stats['expanded']}, new={stats['new_keys']}, reinit={stats.get('reinit_keys', 0)})",
            flush=True,
        )
    gate_params = []
    base_params = []
    for n_p, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if any(k in n_p for k in ("belief_v2_", "belief_tile_gate", "belief_glob_gate", "risk_dealin_scale", "risk_pong_scale", "tile_opp_bi.t_gate", "tile_opp_bi.o_gate")):
            gate_params.append(p)
        else:
            base_params.append(p)
    param_groups = [{"params": base_params, "lr": args.lr, "weight_decay": args.weight_decay, "lr_mult": 1.0}]
    if gate_params:
        param_groups.append({"params": gate_params, "lr": args.lr * args.belief_lr_mult, "weight_decay": 0.0, "lr_mult": float(args.belief_lr_mult)})
    optimizer = torch.optim.AdamW(param_groups)
    scaler = torch.amp.GradScaler(device.type, enabled=(use_amp and amp_dtype == torch.float16))

    start_epoch = 1
    best_val_acc = -1.0
    history: list[dict] = []

    if args.resume and state_path.is_file():
        st = torch.load(state_path, map_location=device, weights_only=False)
        model.load_state_dict(st["model_state_dict"])
        optimizer.load_state_dict(st["optimizer_state_dict"])
        if st.get("scaler_state_dict") is not None:
            scaler.load_state_dict(st["scaler_state_dict"])
        start_epoch = int(st["epoch"]) + 1
        best_val_acc = float(st.get("best_val_acc", -1.0))
        history = list(st.get("history", []))
        print(f"Resumed from epoch {start_epoch - 1} (best_val_acc={best_val_acc:.4f})", flush=True)

    num_params = sum(p.numel() for p in model.parameters())
    print(
        f"TileSeqNet SL | device={device} amp={use_amp}({amp_dtype}) | params={num_params:,} | "
        f"cross_attn={args.enable_cross_attn} aux_heads={enable_aux}(w={args.aux_weight}) | "
        f"train_shards={len(train_shards)} val_shards={len(val_shards)} | epochs={start_epoch}..{args.epochs}",
        flush=True,
    )

    for epoch in range(start_epoch, args.epochs + 1):
        t0 = time.time()
        # Cosine LR schedule with 1-epoch linear warmup when epochs >= 4
        if args.epochs <= 1:
            lr_now = args.lr
        else:
            progress = (epoch - 1) / max(1, args.epochs - 1)
            lr_now = args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + math.cos(math.pi * progress))
        for pg in optimizer.param_groups:
            pg["lr"] = lr_now * float(pg.get("lr_mult", 1.0))

        model.train()
        direct_drop = 0.25 if (args.belief_warmup_epochs > 0 and epoch <= args.belief_warmup_epochs) else 0.0
        rng = np.random.default_rng(args.seed + epoch * 1009)
        order = list(train_shards)
        random.Random(args.seed + epoch * 31).shuffle(order)

        tr_n = 0
        tr_loss = 0.0
        tr_ploss = 0.0
        tr_vloss = 0.0
        tr_auxloss = 0.0
        tr_correct = 0

        for sp in order:
            shard = _load_shard(sp)
            for (
                tile_obs, glob_obs, seq_t, seq_m, mask, act, val_t, ph, pol_m, oracle_b, arb_ov, _raw_act, _enum_st, opp_b
            ) in _iter_shard_batches(
                shard, args.batch_size, shuffle=True, rng=rng
            ):
                tile_obs = tile_obs.to(device, non_blocking=True)
                glob_obs = glob_obs.to(device, non_blocking=True)
                seq_t = seq_t.to(device, non_blocking=True)
                seq_m = seq_m.to(device, non_blocking=True)
                mask = mask.to(device, non_blocking=True)
                act = act.to(device, non_blocking=True)
                val_t = val_t.to(device, non_blocking=True)
                pol_m = pol_m.to(device, non_blocking=True)
                arb_ov = arb_ov.to(device, non_blocking=True)
                opp_t = opp_b.to(device, non_blocking=True) if opp_b is not None else None
                ph_t = torch.from_numpy(ph.astype(np.int64)).to(device, non_blocking=True)
                oracle_t = (
                    tuple(x.to(device, non_blocking=True) for x in oracle_b)
                    if (enable_aux and oracle_b is not None)
                    else None
                )
                sw_t = _stage_weights_from_wall(glob_obs) if args.stage_progressive_aux else None

                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    if enable_aux and oracle_t is not None:
                        out = model.forward_with_aux(
                            tile_obs, glob_obs, seq_t, seq_m, legal_mask=mask, opp_obs=opp_t, direct_drop_prob=direct_drop
                        )
                        ploss = (
                            _weighted_policy_ce(
                                out.policy_logits[pol_m],
                                act[pol_m],
                                arb_ov[pol_m],
                                override_weight=args.override_loss_weight,
                                label_smoothing=args.label_smoothing,
                            )
                            if pol_m.any()
                            else out.policy_logits.new_zeros(())
                        )
                        vloss = (
                            F.smooth_l1_loss(out.value[pol_m], val_t[pol_m])
                            if pol_m.any()
                            else out.value.new_zeros(())
                        )
                        auxloss, _ = _compute_aux_loss(
                            out, ph_t, oracle_t,
                            w_dealin=args.w_dealin, w_loc=args.w_loc, w_tenpai=args.w_tenpai, w_pure=args.w_pure,
                            w_pong_trap=args.w_pong_trap if enable_gen4_aux else 0.0,
                            w_big_dealin=args.w_big_dealin if enable_gen4_aux else 0.0,
                            w_next_opp=args.w_next_opp if enable_next_opp else 0.0,
                            w_qidu=args.w_qidu if enable_qidu_aux else 0.0,
                            w_gen6_hand=args.w_gen6_hand if enable_gen6_beliefs else 0.0,
                            w_gen6_opp_dealin=args.w_gen6_opp_dealin if enable_gen6_beliefs else 0.0,
                            w_gen6_opp_pong=args.w_gen6_opp_pong if enable_gen6_beliefs else 0.0,
                            w_gen6_shanten=args.w_gen6_shanten if enable_gen6_beliefs else 0.0,
                            w_gen6_fan=args.w_gen6_fan if enable_gen6_beliefs else 0.0,
                            w_gen6_pay=args.w_gen6_pay if enable_gen6_beliefs else 0.0,
                            stage_weights=sw_t,
                        )
                        loss = ploss + args.value_weight * vloss + args.aux_weight * auxloss
                    else:
                        out = model(tile_obs, glob_obs, seq_t, seq_m, legal_mask=mask, opp_obs=opp_t, direct_drop_prob=direct_drop)
                        ploss = (
                            _weighted_policy_ce(
                                out.policy_logits[pol_m],
                                act[pol_m],
                                arb_ov[pol_m],
                                override_weight=args.override_loss_weight,
                                label_smoothing=args.label_smoothing,
                            )
                            if pol_m.any()
                            else out.policy_logits.new_zeros(())
                        )
                        vloss = (
                            F.smooth_l1_loss(out.value[pol_m], val_t[pol_m])
                            if pol_m.any()
                            else out.value.new_zeros(())
                        )
                        auxloss = ploss.new_zeros(())
                        loss = ploss + args.value_weight * vloss

                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                scaler.step(optimizer)
                scaler.update()

                bsz = int(pol_m.sum().item())
                if bsz > 0:
                    tr_n += bsz
                    tr_loss += float(loss.item()) * bsz
                    tr_ploss += float(ploss.item()) * bsz
                    tr_vloss += float(vloss.item()) * bsz
                    tr_auxloss += float(auxloss.item()) * bsz
                    tr_correct += int((out.policy_logits[pol_m].argmax(dim=-1) == act[pol_m]).sum().item())

        val_m = _evaluate(
            model,
            val_shards,
            args.batch_size,
            device,
            use_amp,
            amp_dtype,
            args.value_weight,
            aux_weight=args.aux_weight if enable_aux else 0.0,
            w_dealin=args.w_dealin,
            w_loc=args.w_loc,
            w_tenpai=args.w_tenpai,
            w_pure=args.w_pure,
            w_pong_trap=args.w_pong_trap if enable_gen4_aux else 0.0,
            w_big_dealin=args.w_big_dealin if enable_gen4_aux else 0.0,
            w_next_opp=args.w_next_opp if enable_next_opp else 0.0,
            w_qidu=args.w_qidu if enable_qidu_aux else 0.0,
            w_gen6_hand=args.w_gen6_hand if enable_gen6_beliefs else 0.0,
            w_gen6_opp_dealin=args.w_gen6_opp_dealin if enable_gen6_beliefs else 0.0,
            w_gen6_opp_pong=args.w_gen6_opp_pong if enable_gen6_beliefs else 0.0,
            w_gen6_shanten=args.w_gen6_shanten if enable_gen6_beliefs else 0.0,
            w_gen6_fan=args.w_gen6_fan if enable_gen6_beliefs else 0.0,
            w_gen6_pay=args.w_gen6_pay if enable_gen6_beliefs else 0.0,
        )
        elapsed = time.time() - t0
        tr_acc = tr_correct / max(1, tr_n)
        rec = {
            "epoch": epoch,
            "lr": round(lr_now, 7),
            "train_samples": tr_n,
            "train_loss": round(tr_loss / max(1, tr_n), 5),
            "train_policy_loss": round(tr_ploss / max(1, tr_n), 5),
            "train_value_loss": round(tr_vloss / max(1, tr_n), 5),
            "train_aux_loss": round(tr_auxloss / max(1, tr_n), 5) if enable_aux else None,
            "train_acc": round(tr_acc, 5),
            "val": val_m,
            "elapsed_sec": round(elapsed, 2),
        }
        history.append(rec)

        is_best = val_m["acc"] > best_val_acc
        if is_best:
            best_val_acc = val_m["acc"]
            _save_model_checkpoint(
                best_path,
                model,
                epoch,
                val_m,
                extra={
                    "data_dir": str(args.data_dir),
                    "train_samples": tr_n,
                    "train_shards": train_shard_names,
                    "val_shards": val_shard_names,
                    "n_val_shards": len(val_shard_names),
                },
            )

        tmp_st = state_path.with_suffix(".tmp.pt")
        torch.save(
            {
                "epoch": epoch,
                "best_val_acc": best_val_acc,
                "model_config": cfg.to_dict(),
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scaler_state_dict": scaler.state_dict() if scaler.is_enabled() else None,
                "train_shards": train_shard_names,
                "val_shards": val_shard_names,
                "history": history,
            },
            tmp_st,
        )
        os.replace(tmp_st, state_path)
        hist_path.write_text(json.dumps(history, indent=2, ensure_ascii=False), encoding="utf-8")

        ph = val_m["phase_acc"]
        ph_str = " ".join(f"{k}={v:.3f}" for k, v in ph.items() if v is not None)
        aux_str = ""
        if enable_aux and val_m.get("oracle"):
            om = val_m["oracle"]
            g4_str = ""
            if om.get("pong_trap_brier") is not None and om.get("big_dealin_brier") is not None:
                g4_str += f" ptBr={om['pong_trap_brier']:.4f} bdBr={om['big_dealin_brier']:.4f}"
            if om.get("qidu_brier") is not None:
                g4_str += f" qdBr={om['qidu_brier']:.4f}"
            if om.get("next_opp_acc") is not None:
                g4_str += f" noAcc={om['next_opp_acc']:.3f}"
            if om.get("opp_hand_mae") is not None:
                g4_str += f" hMAE={om['opp_hand_mae']:.3f} shAcc={om['opp_shanten_acc']:.3f}"
            if om.get("opp_fan_mae") is not None:
                g4_str += f" fMAE={om['opp_fan_mae']:.2f}"
            aux_str = (
                f" | aux(dBr={om['dealin_brier']:.4f} wBr={om['wall_brier']:.4f} "
                f"tpAcc={om['tenpai_acc']:.3f} pBr={om['pure_brier']:.4f}{g4_str})"
            )
        print(
            f"[Epoch {epoch:02d}/{args.epochs:02d}] lr={lr_now:.2e} | "
            f"tr_acc={tr_acc:.4f} tr_loss={rec['train_loss']:.4f} | "
            f"val_acc={val_m['acc']:.4f} val_ploss={val_m['policy_loss']:.4f} vMAE={val_m['value_mae_pts']:.2f}pts | "
            f"{ph_str}{aux_str} | {elapsed:.1f}s{' *BEST*' if is_best else ''}",
            flush=True,
        )

    print(f"\nSL warm-start finished. Best val_acc={best_val_acc:.4f} -> {best_path}", flush=True)


if __name__ == "__main__":
    main()
