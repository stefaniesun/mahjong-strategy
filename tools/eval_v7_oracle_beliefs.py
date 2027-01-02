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
from policies.tile_seq_policy import (
    encode_v7_from_game,
    encode_v8_from_game,
    encode_v9_from_game,
    load_tile_seq_model,
)
from tools.generate_v7_sl_data import (
    extract_gen4_oracle_labels,
    extract_gen6_oracle_labels,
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
        self._pairs: list[tuple[float, float]] = []

    def add(self, p: float, y: float) -> None:
        pc = max(1e-6, min(1.0 - 1e-6, float(p)))
        yf = float(y)
        self.n += 1
        self.brier += (pc - yf) ** 2
        self.ll += -(yf * math.log(pc) + (1.0 - yf) * math.log(1.0 - pc))
        self.acc += int((pc >= 0.5) == (yf >= 0.5))
        self.p_sum += pc
        self.y_sum += yf
        self._pairs.append((pc, yf))

    def summary(self) -> dict:
        if self.n == 0:
            return {"n": 0}
        # Rare-event precision/recall (@0.20 and @0.50) + Top-5% high-risk bucket calibration
        tp20 = fp20 = fn20 = 0
        for pc, yf in self._pairs:
            pos = yf >= 0.5
            pred20 = pc >= 0.20
            if pred20 and pos:
                tp20 += 1
            elif pred20 and not pos:
                fp20 += 1
            elif (not pred20) and pos:
                fn20 += 1
        prec20 = round(tp20 / (tp20 + fp20), 4) if (tp20 + fp20) > 0 else None
        rec20 = round(tp20 / (tp20 + fn20), 4) if (tp20 + fn20) > 0 else None

        ranked = sorted(self._pairs, key=lambda xy: xy[0], reverse=True)
        top_k = max(1, self.n // 20)
        top_slice = ranked[:top_k]
        top5_pred = round(sum(x[0] for x in top_slice) / len(top_slice), 4)
        top5_true = round(sum(x[1] for x in top_slice) / len(top_slice), 4)
        return {
            "n": self.n,
            "brier": round(self.brier / self.n, 5),
            "ll": round(self.ll / self.n, 5),
            "acc": round(self.acc / self.n, 4),
            "mean_p": round(self.p_sum / self.n, 4),
            "mean_y": round(self.y_sum / self.n, 4),
            "prec_at_020": prec20,
            "rec_at_020": rec20,
            "top5pct_pred": top5_pred,
            "top5pct_true": top5_true,
        }


def evaluate_beliefs(
    ckpt_path: Path,
    *,
    num_games: int = 200,
    seed_start: int = 860000,
    device_arg: str = "auto",
    all_seats: bool = False,
    table_mode: str = "assistant",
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
    if table_mode == "human_league":
        from policies.human_archetypes import HumanArchetypePolicy
        from policies.tile_seq_policy import TileSeqPolicy

        base_pol = TileSeqPolicy(ckpt_path, device=str(device), stochastic=False)
        bots = [
            base_pol,
            HumanArchetypePolicy("human_flush", base_policy=base_pol, seed=101),
            HumanArchetypePolicy("human_qidu", base_policy=base_pol, seed=202),
            HumanArchetypePolicy("human_greed", base_policy=base_pol, seed=303),
        ]
    else:
        bots = [AssistantPolicy(stochastic=False) for _ in range(4)]

    has_gen4 = bool(getattr(model.config, "enable_gen4_aux_heads", False))
    has_qidu = bool(getattr(model.config, "enable_qidu_aux_head", False))
    has_next_opp = bool(getattr(model.config, "enable_next_opp_head", False))
    has_gen6 = bool(getattr(model.config, "enable_gen6_belief_heads", False))
    keys = (
        ("dealin", "wall_all", "wall_dead_iso", "tenpai", "pure")
        + (("pong_trap", "big_dealin") if has_gen4 else ())
        + (("qidu",) if has_qidu else ())
    )
    nn_acc = {k: _Accum() for k in keys}
    dc_acc = {k: _Accum() for k in keys}
    next_opp_preds: list[tuple[int, int, int]] = []
    # 4-stage progressive wall audit: early(>45), mid(25..45), late(13..24), endgame(<=12)
    stages = ("early", "mid", "late", "endgame")
    by_wall_stage: dict[str, _Accum] = {s: _Accum() for s in stages}
    g6_stage: dict[str, dict] = {
        s: {
            "opp_has": _Accum(),
            "opp_dealin": _Accum(),
            "hand_abs_sum": 0.0,
            "hand_n": 0,
            "top5_hits": 0,
            "top5_tot": 0,
            "sh_corr": 0,
            "sh_n": 0,
            "fan_abs_sum": 0.0,
            "fan_n": 0,
            "cons_max_err": 0.0,
        }
        for s in stages
    }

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
            seat_ok = True if all_seats else (actor == 0)
            if st.phase == "play" and seat_ok and st.pending_discard is None and st.pending_rob_kong is None and len(legal) > 1:
                o_dealin, o_loc, o_tenpai, o_pure, o_active = extract_oracle_labels(st, actor)
                o_pt, o_bd = extract_gen4_oracle_labels(st, actor, cfg) if has_gen4 else (None, None)
                o_qd = extract_qidu_oracle_labels(st, actor) if has_qidu else None
                o_g6 = extract_gen6_oracle_labels(st, actor, cfg) if has_gen6 else None

                # 1) Neural predictions (pure public v7/v8/v9 tensors matching checkpoint schema)
                if model.config.is_v9:
                    t_o, o_o, g_o, st_o, sm_o, _ = encode_v9_from_game(st, rec, actor, legal)
                    bel = model.predict_beliefs(
                        torch.from_numpy(t_o).unsqueeze(0).to(device),
                        torch.from_numpy(g_o).unsqueeze(0).to(device),
                        torch.from_numpy(st_o).unsqueeze(0).to(device),
                        torch.from_numpy(sm_o).unsqueeze(0).to(device),
                        opp_obs=torch.from_numpy(o_o).unsqueeze(0).to(device),
                    )
                else:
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
                if has_next_opp and "next_opp_prob" in bel:
                    pred_no = int(bel["next_opp_prob"][0].argmax().item())
                    next_opp_preds.append((actor, len(rec.action_events), pred_no))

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

                # Score deal-in risk on legal discard tiles in hand (4 progressive wall stages)
                w_rem = len(st.wall)
                w_stage = "early" if w_rem > 45 else ("mid" if w_rem > 24 else ("late" if w_rem > 12 else "endgame"))
                for ti, dc_r in dc_cand_risk.items():
                    y = float(o_dealin[ti])
                    nn_acc["dealin"].add(float(nn_dealin[ti]), y)
                    by_wall_stage[w_stage].add(float(nn_dealin[ti]), y)
                    dc_acc["dealin"].add(dc_r, y)
                    if has_gen4 and nn_pt is not None and o_pt is not None:
                        nn_acc["pong_trap"].add(float(nn_pt[ti]), float(o_pt[ti]))
                        dc_acc["pong_trap"].add(0.0, float(o_pt[ti]))
                    if has_gen4 and nn_bd is not None and o_bd is not None:
                        nn_acc["big_dealin"].add(float(nn_bd[ti]), float(o_bd[ti]))
                        dc_acc["big_dealin"].add(0.0, float(o_bd[ti]))

                # Gen6 4-stage progressive per-opponent audit (81-cell hand, per-opp waits, shanten, fan, conservation)
                if has_gen6 and o_g6 is not None and "opp_hand_exp" in bel:
                    o_hc, o_od, _o_opt, o_sh, o_fn = o_g6
                    nn_hexp = bel["opp_hand_exp"][0].cpu().numpy()        # [3, 27]
                    nn_wexp = bel["wall_exp"][0].cpu().numpy()            # [27]
                    nn_has = bel["opp_has_tile_prob"][0].cpu().numpy()    # [3, 27]
                    nn_od = bel["opp_dealin_prob"][0].cpu().numpy()       # [3, 27]
                    nn_sh = bel["opp_shanten_prob"][0].cpu().numpy()      # [3, 4]
                    nn_fn = bel["opp_fan_prob"][0].cpu().numpy()          # [3, 4]
                    gs = g6_stage[w_stage]
                    # Check column conservation error against exact public unseen count fed into Sinkhorn
                    u_true_vec = o_loc.sum(axis=-1).astype(np.float64)
                    u_pub_vec = np.round(t_o[:, 9].astype(np.float64) * 4.0)
                    pred_col_sum = nn_wexp + nn_hexp.sum(axis=0)
                    col_err = float(np.max(np.abs(pred_col_sum - u_pub_vec)))
                    if col_err > gs["cons_max_err"]:
                        gs["cons_max_err"] = col_err
                    for r in range(3):
                        if not o_active[r]:
                            continue
                        for ti in range(27):
                            if u_true_vec[ti] > 0:
                                gs["opp_has"].add(float(nn_has[r, ti]), float(o_hc[r, ti] >= 1))
                                gs["hand_abs_sum"] += abs(float(nn_hexp[r, ti]) - float(o_hc[r, ti]))
                                gs["hand_n"] += 1
                            if ti in dc_cand_risk:
                                gs["opp_dealin"].add(float(nn_od[r, ti]), float(o_od[r, ti]))
                        # Top-5 suspected concealed tile hit rate
                        top5_idx = np.argsort(-nn_has[r])[:5]
                        gs["top5_hits"] += int(sum(1 for idx_t in top5_idx if o_hc[r, idx_t] >= 1))
                        gs["top5_tot"] += 5
                        gs["sh_corr"] += int(int(np.argmax(nn_sh[r])) == int(o_sh[r]))
                        gs["sh_n"] += 1
                        if o_tenpai[r]:
                            exp_f = float(np.dot(nn_fn[r], np.arange(4, dtype=np.float64)))
                            gs["fan_abs_sum"] += abs(exp_f - float(o_fn[r]))
                            gs["fan_n"] += 1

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
        if has_next_opp and next_opp_preds:
            from tools.generate_v7_sl_data import _next_opp_event_label

            for p_actor, ev_pos, pred_c in next_opp_preds:
                true_c = _next_opp_event_label(rec.action_events, ev_pos, p_actor)
                if true_c >= 0:
                    if "_no_pairs" not in locals():
                        _no_pairs: list[tuple[int, int]] = []
                    _no_pairs.append((pred_c, true_c))
            next_opp_preds.clear()

    next_opp_summary = None
    if "_no_pairs" in locals() and _no_pairs:
        def _cat(c: int) -> str:
            return "discard" if c < 27 else ("claim" if c < 54 else "win")

        cat_tot = {"discard": 0, "claim": 0, "win": 0}
        cat_exact = {"discard": 0, "claim": 0, "win": 0}
        cat_hit = {"discard": 0, "claim": 0, "win": 0}
        for pc, tc in _no_pairs:
            ct = _cat(tc)
            cat_tot[ct] += 1
            if pc == tc:
                cat_exact[ct] += 1
            if _cat(pc) == ct:
                cat_hit[ct] += 1
        next_opp_summary = {
            "n": len(_no_pairs),
            "exact_acc": round(sum(cat_exact.values()) / len(_no_pairs), 4),
            "by_kind": {
                k: {
                    "n": cat_tot[k],
                    "exact_recall": round(cat_exact[k] / cat_tot[k], 4) if cat_tot[k] else None,
                    "kind_recall": round(cat_hit[k] / cat_tot[k], 4) if cat_tot[k] else None,
                }
                for k in ("discard", "claim", "win")
            },
        }

    gen6_progressive = None
    if has_gen6:
        gen6_progressive = {}
        for s in stages:
            gs = g6_stage[s]
            gen6_progressive[s] = {
                "opp_has_tile": gs["opp_has"].summary(),
                "opp_dealin": gs["opp_dealin"].summary(),
                "opp_hand_mae": round(gs["hand_abs_sum"] / max(1, gs["hand_n"]), 5) if gs["hand_n"] else None,
                "opp_top5_hit_rate": round(gs["top5_hits"] / max(1, gs["top5_tot"]), 4) if gs["top5_tot"] else None,
                "opp_shanten_acc": round(gs["sh_corr"] / max(1, gs["sh_n"]), 4) if gs["sh_n"] else None,
                "opp_fan_mae": round(gs["fan_abs_sum"] / max(1, gs["fan_n"]), 4) if gs["fan_n"] else None,
                "sinkhorn_col_max_err": round(gs["cons_max_err"], 6),
            }

    report = {
        "checkpoint": str(ckpt_path),
        "games": num_games,
        "seed_start": seed_start,
        "all_seats": all_seats,
        "table_mode": table_mode,
        "neural": {k: nn_acc[k].summary() for k in keys},
        "decision_core": {k: dc_acc[k].summary() for k in keys},
        "dealin_by_wall_stage": {k: v.summary() for k, v in by_wall_stage.items()},
        "gen6_progressive_by_wall_stage": gen6_progressive,
        "next_opp": next_opp_summary,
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
    if gen6_progressive is not None:
        print("\n=== Gen6 4-Stage Progressive Wall Audit (early>45 -> mid -> late -> endgame<=12) ===")
        for s in stages:
            g = gen6_progressive[s]
            oh = g["opp_has_tile"]
            od = g["opp_dealin"]
            if not oh.get("n"):
                continue
            print(
                f"  {s:8s} | HandMAE={g['opp_hand_mae']:.4f} Top5Hit={g['opp_top5_hit_rate']:.3f} "
                f"HasBr={oh['brier']:.4f} | OppDealTop5={od.get('top5pct_true')} | "
                f"ShAcc={g['opp_shanten_acc']:.3f} FanMAE={g['opp_fan_mae']} | SinkErr={g['sinkhorn_col_max_err']:.1e}"
            )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare Multitask TileSeqNet Oracle heads vs decision_core.")
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--games", type=int, default=200)
    parser.add_argument("--seed-start", type=int, default=860000)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--all-seats", action="store_true", help="Audit all 4 seats instead of seat 0 only")
    parser.add_argument(
        "--table-mode",
        type=str,
        default="assistant",
        choices=("assistant", "human_league"),
        help="Table policies: 'assistant' (comparability baseline) or 'human_league' (neural + 3 personas)",
    )
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()

    rep = evaluate_beliefs(
        args.ckpt,
        num_games=args.games,
        seed_start=args.seed_start,
        device_arg=args.device,
        all_seats=args.all_seats,
        table_mode=args.table_mode,
    )
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
