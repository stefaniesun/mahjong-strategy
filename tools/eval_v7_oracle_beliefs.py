"""Head-to-head Oracle calibration benchmark: Multitask TileSeqNet vs `decision_core`.

Runs identical blind Python games (`Teacher v1` or `AssistantPolicy` rollouts) and compares
the 4 neural Oracle prediction heads (`dealin_prob`, `tile_loc_prob`, `opp_tenpai_prob`,
`opp_pure_prob`) directly against `decision_core` on exact ground truth:
  - Deal-in risk (Brier / LogLoss on discard turns)
  - Tile wall probability (Brier overall & on dead-isolated tiles)
  - Opponent tenpai (Brier / Accuracy)
  - Opponent pure suit (Brier / LogLoss)

Usage:
    python tools/eval_v7_oracle_beliefs.py --ckpt outputs/v7_sl_gen2_oracle/best_v7_sl.pt --games 200 --seed-start 860000
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from assistant.bot import AssistantPolicy
from assistant.recorder import PublicRecorder
from decision_core.build import build_decision_snapshot
from decision_core.inference.joint_inference import _is_dead_isolated_tile
from decision_core.inference.tile_location import compute_swap_floors_by_slot
from decision_core.types import PublicEvent
from engine.config import active_rule_config
from engine.game import Game
from play.session import next_actor
from policies.tile_seq_policy import encode_v7_from_game, encode_v8_from_game, load_tile_seq_model
from tools.generate_v7_sl_data import (
    extract_gen4_oracle_labels,
    extract_oracle_labels,
    extract_qidu_oracle_labels,
)


def _public_events(events: list[dict], kong_income: dict | None = None) -> list[PublicEvent]:
    out: list[PublicEvent] = []
    for seq, ev in enumerate(events):
        kind = ev["type"]
        mode = ("tsumogiri" if ev["tsumogiri"] else "tedashi") if kind == "discard" else None
        out.append(
            PublicEvent(
                kind={"self_win": "self_draw", "rob_kong_win": "rob_kong"}.get(kind, kind),
                player_id=ev["seat"],
                sequence=seq,
                mode=mode,
                from_player=ev.get("from"),
                tile=ev.get("tile"),
                kong_kind=ev.get("kong_kind"),
                kong_income=(kong_income or {}).get((ev["seat"], ev.get("tile"))) if kind == "kong" else None,
            )
        )
    return out


class _Accum:
    def __init__(self) -> None:
        self.n = 0
        self.brier = 0.0
        self.ll = 0.0
        self.acc = 0
        self.p_sum = 0.0
        self.y_sum = 0.0

    def add(self, p: float, y: float) -> None:
        pc = max(1e-6, min(1.0 - 1e-6, float(p)))
        yf = float(y)
        self.n += 1
        self.brier += (pc - yf) ** 2
        self.ll += -(yf * math.log(pc) + (1.0 - yf) * math.log(1.0 - pc))
        self.acc += int((pc >= 0.5) == (yf >= 0.5))
        self.p_sum += pc
        self.y_sum += yf

    def summary(self) -> dict:
        if self.n == 0:
            return {"n": 0}
        return {
            "n": self.n,
            "brier": round(self.brier / self.n, 5),
            "ll": round(self.ll / self.n, 5),
            "acc": round(self.acc / self.n, 4),
            "mean_p": round(self.p_sum / self.n, 4),
            "mean_y": round(self.y_sum / self.n, 4),
        }


def evaluate_beliefs(
    ckpt_path: Path,
    *,
    num_games: int = 200,
    seed_start: int = 860000,
    device_arg: str = "auto",
) -> dict:
    device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if device_arg == "auto"
        else torch.device(device_arg)
    )
    model, _ = load_tile_seq_model(ckpt_path, device)
    if not model.config.enable_aux_heads:
        raise ValueError(f"Checkpoint {ckpt_path} was trained without enable_aux_heads=True")
    model.eval()

    cfg = active_rule_config()
    bots = [AssistantPolicy(stochastic=False) for _ in range(4)]

    has_gen4 = bool(getattr(model.config, "enable_gen4_aux_heads", False))
    has_qidu = bool(getattr(model.config, "enable_qidu_aux_head", False))
    keys = (
        ("dealin", "wall_all", "wall_dead_iso", "tenpai", "pure")
        + (("pong_trap", "big_dealin") if has_gen4 else ())
        + (("qidu",) if has_qidu else ())
    )
    nn_acc = {k: _Accum() for k in keys}
    dc_acc = {k: _Accum() for k in keys}

    for g in range(num_games):
        seed = seed_start + g
        game = Game(seed=seed, dealer=seed % 4, config=cfg)
        st = game.reset()
        rec = PublicRecorder(game)
        steps = 0
        while not st.finished and steps < 900:
            steps += 1
            actor = next_actor(game)
            if actor is None:
                break
            legal = game.legal_actions(actor)
            if st.phase == "play" and actor == 0 and st.pending_discard is None and st.pending_rob_kong is None and len(legal) > 1:
                o_dealin, o_loc, o_tenpai, o_pure, o_active = extract_oracle_labels(st, actor)
                o_pt, o_bd = extract_gen4_oracle_labels(st, actor, cfg) if has_gen4 else (None, None)
                o_qd = extract_qidu_oracle_labels(st, actor) if has_qidu else None

                # 1) Neural predictions (pure public v7/v8 tensors matching checkpoint schema)
                enc_fn = encode_v8_from_game if model.config.is_v8 else encode_v7_from_game
                t_o, g_o, st_o, sm_o, _ = enc_fn(st, rec, actor, legal)
                bel = model.predict_beliefs(
                    torch.from_numpy(t_o).unsqueeze(0).to(device),
                    torch.from_numpy(g_o).unsqueeze(0).to(device),
                    torch.from_numpy(st_o).unsqueeze(0).to(device),
                    torch.from_numpy(sm_o).unsqueeze(0).to(device),
                )
                nn_dealin = bel["dealin_prob"][0].cpu().numpy()
                nn_wall = bel["tile_loc_prob"][0, :, 0].cpu().numpy()
                nn_tenpai = bel["opp_tenpai_prob"][0].cpu().numpy()
                nn_pure = bel["opp_pure_prob"][0].cpu().numpy()
                nn_pt = bel["pong_trap_prob"][0].cpu().numpy() if has_gen4 and "pong_trap_prob" in bel else None
                nn_bd = bel["big_dealin_prob"][0].cpu().numpy() if has_gen4 and "big_dealin_prob" in bel else None
                nn_qd = bel["opp_qidu_prob"][0].cpu().numpy() if has_qidu and "opp_qidu_prob" in bel else None

                # 2) decision_core predictions (exact same public snapshot)
                uniq = list(dict.fromkeys(legal))
                snap = build_decision_snapshot(
                    st, actor, legal_actions=uniq, public_events=_public_events(rec.events, rec.kong_income)
                )
                dc_locs = snap.beliefs["tile_location"]
                dc_waits = {w.relative_position: w for w in snap.beliefs["opponent_wait"]}
                dc_types = {h.relative_position: h for h in snap.beliefs["opponent_hand_type"]}
                dc_cand_risk = {
                    c.action_id: float(c.defense.multi_ron_probability or 0.0)
                    for c in snap.candidates["table"].candidates
                    if c.kind == "discard" and 0 <= c.action_id < 27
                }
                floors = compute_swap_floors_by_slot(snap.public)
                free_counts = [
                    max(0, dc_locs[ti].unresolved_count - sum(min(dc_locs[ti].unresolved_count, vec[ti]) for vec in floors.values()))
                    for ti in range(27)
                ]

                # Score deal-in risk on legal discard tiles in hand
                for ti, dc_r in dc_cand_risk.items():
                    y = float(o_dealin[ti])
                    nn_acc["dealin"].add(float(nn_dealin[ti]), y)
                    dc_acc["dealin"].add(dc_r, y)
                    if has_gen4 and nn_pt is not None and o_pt is not None:
                        nn_acc["pong_trap"].add(float(nn_pt[ti]), float(o_pt[ti]))
                        dc_acc["pong_trap"].add(0.0, float(o_pt[ti]))
                    if has_gen4 and nn_bd is not None and o_bd is not None:
                        nn_acc["big_dealin"].add(float(nn_bd[ti]), float(o_bd[ti]))
                        dc_acc["big_dealin"].add(0.0, float(o_bd[ti]))

                # Score wall probability on unseen tiles
                for ti in range(27):
                    u_true = int(o_loc[ti].sum())
                    if u_true <= 0:
                        continue
                    y_wall = float(o_loc[ti, 0]) / float(u_true)
                    nn_acc["wall_all"].add(float(nn_wall[ti]), y_wall)
                    dc_acc["wall_all"].add(float(dc_locs[ti].probabilities["wall"]), y_wall)
                    if _is_dead_isolated_tile(free_counts, ti) and not any(vec[ti] > 0 for vec in floors.values()):
                        nn_acc["wall_dead_iso"].add(float(nn_wall[ti]), y_wall)
                        dc_acc["wall_dead_iso"].add(float(dc_locs[ti].probabilities["wall"]), y_wall)

                # Score opponent tenpai & pure suit
                for rel_idx, rel_pos in enumerate((1, 2, 3)):
                    if not o_active[rel_idx]:
                        continue
                    w_b = dc_waits.get(rel_pos)
                    h_b = dc_types.get(rel_pos)
                    if w_b is not None:
                        nn_acc["tenpai"].add(float(nn_tenpai[rel_idx]), float(o_tenpai[rel_idx]))
                        dc_acc["tenpai"].add(float(w_b.tenpai_probability), float(o_tenpai[rel_idx]))
                    if h_b is not None:
                        for s_idx in range(3):
                            nn_acc["pure"].add(float(nn_pure[rel_idx, s_idx]), float(o_pure[rel_idx, s_idx]))
                            dc_acc["pure"].add(float(h_b.pure_suit[s_idx]), float(o_pure[rel_idx, s_idx]))
                        if has_qidu and nn_qd is not None and o_qd is not None:
                            nn_acc["qidu"].add(float(nn_qd[rel_idx]), float(o_qd[rel_idx]))
                            dc_acc["qidu"].add(float(h_b.seven_pairs), float(o_qd[rel_idx]))

            act = bots[actor].choose_from_game(st, rec, actor, legal)
            rec.step(actor, act)

    report = {
        "checkpoint": str(ckpt_path),
        "games": num_games,
        "seed_start": seed_start,
        "neural": {k: nn_acc[k].summary() for k in keys},
        "decision_core": {k: dc_acc[k].summary() for k in keys},
    }
    print(f"\n=== Oracle Belief Calibration ({num_games} blind games, seed={seed_start}) ===")
    for k in keys:
        ns = report["neural"][k]
        ds = report["decision_core"][k]
        if not ns.get("n"):
            continue
        delta_br = ns["brier"] - ds["brier"]
        print(
            f"  {k:14s} (n={ns['n']:6d}) | "
            f"NN Brier={ns['brier']:.5f} LL={ns['ll']:.4f} Acc={ns['acc']:.3f} | "
            f"DC Brier={ds['brier']:.5f} LL={ds['ll']:.4f} Acc={ds['acc']:.3f} | "
            f"dBrier={delta_br:+.5f}"
        )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare Multitask TileSeqNet Oracle heads vs decision_core.")
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--games", type=int, default=200)
    parser.add_argument("--seed-start", type=int, default=860000)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()

    rep = evaluate_beliefs(args.ckpt, num_games=args.games, seed_start=args.seed_start, device_arg=args.device)
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
