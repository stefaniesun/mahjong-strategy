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

from learning.models.tile_seq_net import TileSeqNet, TileSeqNetConfig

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
        return {
            "tile_obs": data["tile_obs"],
            "global_obs": data["global_obs"],
            "seq_tiles": data["seq_tiles"],
            "seq_meta": data["seq_meta"],
            "legal_mask": data["legal_mask"],
            "action_idx": data["action_idx"],
            "final_score": data["final_score"],
            "phase_id": data["phase_id"] if "phase_id" in data.files else np.full(len(data["action_idx"]), 2, dtype=np.uint8),
        }


def _iter_shard_batches(
    shard: dict[str, np.ndarray],
    batch_size: int,
    shuffle: bool,
    rng: np.random.Generator,
):
    n = len(shard["action_idx"])
    if n == 0:
        return
    idx = rng.permutation(n) if shuffle else np.arange(n)
    for start in range(0, n, batch_size):
        sl = idx[start : start + batch_size]
        yield (
            torch.from_numpy(shard["tile_obs"][sl].astype(np.float32)),
            torch.from_numpy(shard["global_obs"][sl].astype(np.float32)),
            torch.from_numpy(shard["seq_tiles"][sl].astype(np.int64)),
            torch.from_numpy(shard["seq_meta"][sl].astype(np.float32)),
            torch.from_numpy(shard["legal_mask"][sl].astype(np.bool_)),
            torch.from_numpy(shard["action_idx"][sl].astype(np.int64)),
            torch.from_numpy(shard["final_score"][sl].astype(np.float32) / 10.0),
            shard["phase_id"][sl],
        )


@torch.no_grad()
def _evaluate(
    model: TileSeqNet,
    val_shards: list[Path],
    batch_size: int,
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype | None,
    value_weight: float,
) -> dict:
    model.eval()
    rng = np.random.default_rng(0)
    total_n = 0
    total_loss = 0.0
    total_ploss = 0.0
    total_vloss = 0.0
    total_vmae = 0.0
    total_correct = 0
    phase_correct = [0, 0, 0, 0]
    phase_total = [0, 0, 0, 0]

    for sp in val_shards:
        shard = _load_shard(sp)
        for tile_obs, glob_obs, seq_t, seq_m, mask, act, val_t, ph in _iter_shard_batches(
            shard, batch_size, shuffle=False, rng=rng
        ):
            tile_obs = tile_obs.to(device, non_blocking=True)
            glob_obs = glob_obs.to(device, non_blocking=True)
            seq_t = seq_t.to(device, non_blocking=True)
            seq_m = seq_m.to(device, non_blocking=True)
            mask = mask.to(device, non_blocking=True)
            act = act.to(device, non_blocking=True)
            val_t = val_t.to(device, non_blocking=True)

            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                out = model(tile_obs, glob_obs, seq_t, seq_m, legal_mask=mask)
                ploss = F.cross_entropy(out.policy_logits, act)
                vloss = F.smooth_l1_loss(out.value, val_t)
                loss = ploss + value_weight * vloss

            bsz = act.shape[0]
            preds = out.policy_logits.argmax(dim=-1)
            corr = (preds == act).cpu().numpy()
            total_n += bsz
            total_loss += float(loss.item()) * bsz
            total_ploss += float(ploss.item()) * bsz
            total_vloss += float(vloss.item()) * bsz
            total_vmae += float((out.value - val_t).abs().sum().item())
            total_correct += int(corr.sum())
            for p_id in range(4):
                m_ph = ph == p_id
                cnt = int(m_ph.sum())
                if cnt:
                    phase_total[p_id] += cnt
                    phase_correct[p_id] += int(corr[m_ph].sum())

    denom = max(1, total_n)
    phase_acc = {
        PHASE_NAMES[i]: round(phase_correct[i] / phase_total[i], 4) if phase_total[i] else None
        for i in range(4)
    }
    return {
        "samples": total_n,
        "loss": round(total_loss / denom, 5),
        "policy_loss": round(total_ploss / denom, 5),
        "value_loss": round(total_vloss / denom, 5),
        "value_mae_pts": round((total_vmae / denom) * 10.0, 3),
        "acc": round(total_correct / denom, 5),
        "phase_acc": phase_acc,
    }


def _save_model_checkpoint(path: Path, model: TileSeqNet, epoch: int, val_metrics: dict, extra: dict) -> None:
    tmp = path.with_suffix(".tmp.pt")
    torch.save(
        {
            "architecture": "tile_seq_v7",
            "encoder_version": "rust.encoder.v7",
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
    parser.add_argument("--label-smoothing", type=float, default=0.0)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--val-shards", type=int, default=0, help="Number of tail shards for val (0 = auto 5%, min 1)")
    parser.add_argument("--d-model", type=int, default=256)
    parser.add_argument("--d-seq", type=int, default=128)
    parser.add_argument("--conv-blocks", type=int, default=3)
    parser.add_argument("--transformer-layers", type=int, default=3)
    parser.add_argument("--seq-layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.05)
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

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "reports").mkdir(parents=True, exist_ok=True)
    best_path = args.out / "best_v7_sl.pt"
    state_path = args.out / "latest_v7_sl_trainstate.pt"
    hist_path = args.out / "reports" / "v7_sl_history.json"

    cfg = TileSeqNetConfig(
        d_model=args.d_model,
        d_seq=args.d_seq,
        conv_blocks=args.conv_blocks,
        transformer_layers=args.transformer_layers,
        seq_layers=args.seq_layers,
        dropout=args.dropout,
    )
    model = TileSeqNet(cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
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
            pg["lr"] = lr_now

        model.train()
        rng = np.random.default_rng(args.seed + epoch * 1009)
        order = list(train_shards)
        random.Random(args.seed + epoch * 31).shuffle(order)

        tr_n = 0
        tr_loss = 0.0
        tr_ploss = 0.0
        tr_vloss = 0.0
        tr_correct = 0

        for sp in order:
            shard = _load_shard(sp)
            for tile_obs, glob_obs, seq_t, seq_m, mask, act, val_t, _ in _iter_shard_batches(
                shard, args.batch_size, shuffle=True, rng=rng
            ):
                tile_obs = tile_obs.to(device, non_blocking=True)
                glob_obs = glob_obs.to(device, non_blocking=True)
                seq_t = seq_t.to(device, non_blocking=True)
                seq_m = seq_m.to(device, non_blocking=True)
                mask = mask.to(device, non_blocking=True)
                act = act.to(device, non_blocking=True)
                val_t = val_t.to(device, non_blocking=True)

                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    out = model(tile_obs, glob_obs, seq_t, seq_m, legal_mask=mask)
                    ploss = F.cross_entropy(out.policy_logits, act, label_smoothing=args.label_smoothing)
                    vloss = F.smooth_l1_loss(out.value, val_t)
                    loss = ploss + args.value_weight * vloss

                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                scaler.step(optimizer)
                scaler.update()

                bsz = act.shape[0]
                tr_n += bsz
                tr_loss += float(loss.item()) * bsz
                tr_ploss += float(ploss.item()) * bsz
                tr_vloss += float(vloss.item()) * bsz
                tr_correct += int((out.policy_logits.argmax(dim=-1) == act).sum().item())

        val_m = _evaluate(model, val_shards, args.batch_size, device, use_amp, amp_dtype, args.value_weight)
        elapsed = time.time() - t0
        tr_acc = tr_correct / max(1, tr_n)
        rec = {
            "epoch": epoch,
            "lr": round(lr_now, 7),
            "train_samples": tr_n,
            "train_loss": round(tr_loss / max(1, tr_n), 5),
            "train_policy_loss": round(tr_ploss / max(1, tr_n), 5),
            "train_value_loss": round(tr_vloss / max(1, tr_n), 5),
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
                extra={"data_dir": str(args.data_dir), "train_samples": tr_n},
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
                "history": history,
            },
            tmp_st,
        )
        os.replace(tmp_st, state_path)
        hist_path.write_text(json.dumps(history, indent=2, ensure_ascii=False), encoding="utf-8")

        ph = val_m["phase_acc"]
        ph_str = " ".join(f"{k}={v:.3f}" for k, v in ph.items() if v is not None)
        print(
            f"[Epoch {epoch:02d}/{args.epochs:02d}] lr={lr_now:.2e} | "
            f"tr_acc={tr_acc:.4f} tr_loss={rec['train_loss']:.4f} | "
            f"val_acc={val_m['acc']:.4f} val_ploss={val_m['policy_loss']:.4f} vMAE={val_m['value_mae_pts']:.2f}pts | "
            f"{ph_str} | {elapsed:.1f}s{' *BEST*' if is_best else ''}",
            flush=True,
        )

    print(f"\nSL warm-start finished. Best val_acc={best_val_acc:.4f} -> {best_path}", flush=True)


if __name__ == "__main__":
    main()
