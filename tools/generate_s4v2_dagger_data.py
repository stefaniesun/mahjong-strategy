"""S4 v2 DAgger 数据生成器: S4V2 MultiTaskNet 实战跑局, 单一最强老师 (默认 v7_winchoice_det) 现场纠错标注。

核心设计:
1. 每局 1 个学生座位 (四方位轮换: seed % 4) + 3 个强对手座位 (默认 v7/v9/v11 确定性高手池);
2. 牌局轨迹完全由学生 (MultiTaskNet) 的真实选择推进, 暴露学生在分布偏移下的真实弱点局面 (点炮/重赔/误拆);
3. 在学生访问的每一个决策点, 同步查询老师 (默认 v7_winchoice_det) 给出唯一无冲突的标准动作标签,
   并记录上帝视角 Belief 标签与真实局终得分 final_scores;
4. 输出 100% 兼容 `tools/train_s4_v2.py --extra-data-dir` 的 `shards/part_*.jsonl.gz` + `manifest.json` (schema s2.v4),
   支持 `--resume` 分片级断点续跑。

用法示例:
    python tools/generate_s4v2_dagger_data.py \
      --student-ckpt cloud_outputs/s4_v2_v7v9/checkpoints/best_s4_v2.pt \
      --games 10000 \
      --shard-games 500 \
      --seed-start 900000 \
      --out-dir outputs/s4_v2_dagger_r1 \
      --resume
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import random
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch

from assistant.recorder import PublicRecorder
from assistant.zoo import clear_all_zoo_caches, load_version, parse_zoo_spec
from engine.game import Game
from engine.settlement import assert_zero_sum
from learning.datasets.dataset_builder import (
    _clean_action,
    _mask_from_actions,
    _without_beliefs,
    encode_state_for_version,
    resolve_encoder_version,
)
from learning.models.tile_centric_net import build_s4_v2_model_from_checkpoint
from play.session import next_actor
from policies.decision_boundary import choose_policy_action
from policies.rule_policy import RulePolicy
from policies.rule_policy_plus import PlusConfig, RulePlusPolicy
from selfplay.data_recorder import _action_to_dict
from state.action_space import action_to_index
from state.adapters.from_engine import from_engine
from state.tile_belief import generate_belief_labels

DEFAULT_TEACHER = "v7_winchoice_det"
DEFAULT_OPPONENTS = (
    "v7_winchoice_det",
    "v9_flush_push_cal_det",
    "v11_astra_det",
)


class _StudentMultiTaskRunner:
    """轻量加载 MultiTaskNet checkpoint (兼容 v4/v5/v6) 并执行合法掩码 argmax。"""

    def __init__(self, ckpt_path: str) -> None:
        ckpt = torch.load(ckpt_path, map_location="cpu")
        self.model = build_s4_v2_model_from_checkpoint(ckpt)
        self.encoder_version = resolve_encoder_version(
            ckpt.get("encoder_version") or getattr(self.model.config, "encoder_version", None)
        )
        self.model.eval()

    @torch.no_grad()
    def choose_action(self, protocol_state, legal_engine_actions, protocol_actions):
        if len(legal_engine_actions) == 1:
            return legal_engine_actions[0]
        clean_state = _without_beliefs(protocol_state)
        encoded = encode_state_for_version(clean_state, self.encoder_version)
        mask = _mask_from_actions(protocol_actions)
        feats = torch.tensor([encoded.values], dtype=torch.float32)
        legal_mask = torch.tensor([mask], dtype=torch.bool)
        out = self.model(feats, legal_mask=legal_mask, include_aux=False)
        best_idx = int(out.policy_logits.argmax(dim=-1).item())
        for act in legal_engine_actions:
            if action_to_index(_clean_action(_action_to_dict(act))) == best_idx:
                return act
        return legal_engine_actions[0]


_WORKER_STUDENT: _StudentMultiTaskRunner | None = None
_WORKER_TEACHER: Any = None
_WORKER_OPPONENTS: dict[str, Any] = {}
_WORKER_OPP_NAMES: tuple[str, ...] = ()
_WORKER_FOCUS_MODE: str = "all" 


def _build_policy(name: str) -> Any:
    if name == "s3_rule":
        return RulePolicy()
    if name == "s3_plus":
        return RulePlusPolicy(PlusConfig.parse("all"))
    parsed = parse_zoo_spec(name)
    if parsed is None:
        raise ValueError(f"未知策略名: {name}")
    ver, stoch = parsed
    return load_version(ver, stochastic=stoch, exact_swap_live=False)


def _worker_init(student_ckpt: str, teacher_name: str, opponent_names: list[str], focus_mode: str = "all") -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    global _WORKER_STUDENT, _WORKER_TEACHER, _WORKER_OPPONENTS, _WORKER_OPP_NAMES, _WORKER_FOCUS_MODE
    _WORKER_STUDENT = _StudentMultiTaskRunner(student_ckpt)
    _WORKER_TEACHER = _build_policy(teacher_name)
    _WORKER_OPP_NAMES = tuple(opponent_names)
    _WORKER_OPPONENTS = {name: _build_policy(name) for name in sorted(set(opponent_names))}
    _WORKER_FOCUS_MODE = focus_mode


def _release_caches() -> None:
    clear_all_zoo_caches()
    for mod_name in ("assistant.winner_inference", "assistant.swap_v2", "assistant.swap_v1"):
        mod = sys.modules.get(mod_name)
        if mod is None:
            continue
        for val in list(vars(mod).values()):
            clear = getattr(val, "cache_clear", None)
            if callable(clear):
                try:
                    clear()
                except Exception:
                    pass


def _play_one_dagger_game(seed: int, max_steps: int = 1000) -> tuple[list[dict[str, Any]], bool, bool, dict[str, int]]:
    assert _WORKER_STUDENT is not None and _WORKER_TEACHER is not None
    rng = random.Random(seed * 131 + 29)
    dealer = seed % 4
    student_seat = (seed // 4) % 4

    lineup: dict[int, str] = {}
    for s in range(4):
        if s != student_seat:
            lineup[s] = rng.choice(_WORKER_OPP_NAMES)

    for idx, name in enumerate(sorted(set(lineup.values()))):
        pol = _WORKER_OPPONENTS[name]
        if hasattr(pol, "rng"):
            pol.rng = random.Random(seed * 31 + idx * 17 + 7)

    game = Game(seed=seed, dealer=dealer)
    state = game.reset()
    rec = PublicRecorder(game)

    pending: list[dict[str, Any]] = []
    steps = 0
    while not state.finished and steps < max_steps:
        actor = next_actor(game)
        if actor is None:
            break
        legal = game.legal_actions(actor)
        if not legal:
            break
        steps += 1

        if actor == student_seat:
            protocol_state = from_engine(state, player_id=actor)
            protocol_actions = [
                {k: v for k, v in item.items() if k not in {"conditionally_legal", "depends_on"}}
                for item in (protocol_state.legal_actions.value or [])
            ]
            mask = _mask_from_actions(protocol_actions)

            # 学生推动真实牌局轨迹
            student_act = _WORKER_STUDENT.choose_action(protocol_state, legal, protocol_actions)

            # 老师现场给出唯一标准答案标签
            if hasattr(_WORKER_TEACHER, "choose_from_game"):
                teacher_act = _WORKER_TEACHER.choose_from_game(state, rec, actor, legal)
            else:
                teacher_act = choose_policy_action(state, actor, _WORKER_TEACHER).action
            teacher_act_dict = _action_to_dict(teacher_act)
            student_act_dict = _action_to_dict(student_act)
            teacher_idx = action_to_index(_clean_action(teacher_act_dict))
            student_idx = action_to_index(_clean_action(student_act_dict))
            if not mask[teacher_idx]:
                raise ValueError(f"Teacher produced action outside legal mask at seed={seed} step={steps}: {teacher_act_dict}")

            pending.append(
                {
                    "game_id": f"s4v2_dagger-{seed}",
                    "step": steps,
                    "player": actor,
                    "phase": state.phase,
                    "state": protocol_state.to_dict(),
                    "legal_actions": protocol_actions,
                    "action": teacher_act_dict,
                    "labels": generate_belief_labels(state, protocol_state),
                    "_disagree": int(student_idx != teacher_idx),
                }
            )
            rec.step(actor, student_act)
        else:
            pol = _WORKER_OPPONENTS[lineup[actor]]
            if hasattr(pol, "choose_from_game"):
                act = pol.choose_from_game(state, rec, actor, legal)
            else:
                act = choose_policy_action(state, actor, pol).action
            rec.step(actor, act)

    assert_zero_sum(state.scores)
    scores = list(state.scores)
    student_score = float(scores[student_seat])
    # GameState 无 event_history; 与 run_arena_tournament 口径一致, 用 PublicRecorder.wins
    student_dealt_in = any(not w.self_draw and w.from_seat == student_seat for w in rec.wins)
    heavy_loss = student_score <= -6.0
    is_hard_game = student_dealt_in or heavy_loss

    kept: list[dict[str, Any]] = []
    disagree_cnt = 0
    for record in pending:
        is_disagree = bool(record.pop("_disagree", 0))
        if is_disagree:
            disagree_cnt += 1
        if _WORKER_FOCUS_MODE == "defense_hard":
            if not (is_hard_game or is_disagree):
                continue
        record["final_scores"] = scores
        kept.append(record)

    finished = bool(state.finished)
    drawn = finished and not state.win_order
    extra_stats = {
        "dealin_games": int(student_dealt_in),
        "heavy_loss_games": int(heavy_loss),
        "disagree_records": disagree_cnt,
    }
    return kept, finished, drawn, extra_stats


def _generate_shard(args: tuple[int, int, str, str]) -> dict[str, Any]:
    seed_start, seed_end, out_file_str, meta_file_str = args
    out_file = Path(out_file_str)
    meta_file = Path(meta_file_str)
    records: list[dict[str, Any]] = []
    finished_games = 0
    drawn_games = 0
    dealin_games = 0
    heavy_loss_games = 0
    disagree_records = 0
    started = time.perf_counter()

    for idx, seed in enumerate(range(seed_start, seed_end), 1):
        game_records, finished, drawn, ex = _play_one_dagger_game(seed)
        records.extend(game_records)
        finished_games += int(finished)
        drawn_games += int(drawn)
        dealin_games += ex["dealin_games"]
        heavy_loss_games += ex["heavy_loss_games"]
        disagree_records += ex["disagree_records"]
        if idx % 5 == 0:
            _release_caches()
    _release_caches()

    payload = "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in records)
    data = gzip.compress(payload.encode("utf-8"), 6)
    tmp_file = out_file.with_suffix(out_file.suffix + ".tmp")
    tmp_file.write_bytes(data)
    tmp_file.replace(out_file)

    info = {
        "data_file": out_file.name,
        "seed_start": seed_start,
        "seed_end": seed_end,
        "games": seed_end - seed_start,
        "finished_games": finished_games,
        "drawn_games": drawn_games,
        "dealin_games": dealin_games,
        "heavy_loss_games": heavy_loss_games,
        "disagree_records": disagree_records,
        "focus_mode": _WORKER_FOCUS_MODE,
        "decision_records": len(records),
        "bytes": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
        "elapsed_seconds": round(time.perf_counter() - started, 3),
        "schema": "s2.v4",
        "format_version": 1,
    }
    meta_file.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    return info


def main() -> None:
    parser = argparse.ArgumentParser(description="S4 v2 DAgger data generator (MultiTaskNet student + v7 teacher).")
    parser.add_argument("--student-ckpt", type=Path, required=True, help="学生 MultiTaskNet checkpoint (best_s4_v2.pt)")
    parser.add_argument("--teacher", type=str, default=DEFAULT_TEACHER, help="单一纠错老师策略 (默认 v7_winchoice_det)")
    parser.add_argument("--opponents", type=str, default=",".join(DEFAULT_OPPONENTS), help="逗号分隔的强对手池")
    parser.add_argument("--games", type=int, default=10000)
    parser.add_argument("--seed-start", type=int, default=900_000)
    parser.add_argument("--shard-games", type=int, default=500)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    parser.add_argument(
        "--focus-mode",
        choices=("all", "defense_hard"),
        default="all",
        help="all=保留全部学生决策; defense_hard=重点保留点炮/重赔整局+师生分歧步 (防守强化)",
    )
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/s4_v2_dagger_r1"))
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    opponents = [x.strip() for x in args.opponents.split(",") if x.strip()]
    shards_dir = args.out_dir / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)

    tasks: list[tuple[int, int, str, str]] = []
    completed: list[dict[str, Any]] = []
    for offset in range(0, args.games, args.shard_games):
        s_start = args.seed_start + offset
        s_end = min(args.seed_start + args.games, s_start + args.shard_games)
        data_file = shards_dir / f"part_{s_start:06d}_{s_end:06d}.jsonl.gz"
        meta_file = shards_dir / f"part_{s_start:06d}_{s_end:06d}.meta.json"
        if args.resume and data_file.is_file() and meta_file.is_file():
            meta = json.loads(meta_file.read_text(encoding="utf-8"))
            if data_file.stat().st_size == int(meta["bytes"]):
                completed.append(meta)
                continue
        tasks.append((s_start, s_end, str(data_file), str(meta_file)))

    print(
        f"S4 v2 DAgger 启动 | student={args.student_ckpt} | teacher={args.teacher} | focus={args.focus_mode} | "
        f"opponents={','.join(opponents)} | total={args.games} | todo={len(tasks)} shards | workers={args.workers}",
        flush=True,
    )
    started = time.perf_counter()
    if tasks:
        with mp.Pool(
            processes=args.workers,
            initializer=_worker_init,
            initargs=(str(args.student_ckpt), args.teacher, opponents, args.focus_mode),
        ) as pool:
            for idx, info in enumerate(pool.imap_unordered(_generate_shard, tasks), 1):
                completed.append(info)
                elapsed = time.perf_counter() - started
                eta = (elapsed / idx) * (len(tasks) - idx) / 60.0
                print(
                    f"  [shard {idx}/{len(tasks)} | {elapsed:6.1f}s | ETA ~{eta:4.1f}m] "
                    f"{info['data_file']} games={info['games']} records={info['decision_records']}",
                    flush=True,
                )

    completed.sort(key=lambda item: int(item["seed_start"]))
    total_games = sum(int(item["games"]) for item in completed)
    total_records = sum(int(item["decision_records"]) for item in completed)
    total_bytes = sum(int(item["bytes"]) for item in completed)
    fingerprint = hashlib.sha256("|".join(item["sha256"] for item in completed).encode("utf-8")).hexdigest()

    manifest = {
        "kind": "s4_v2_dagger",
        "schema": "s2.v4",
        "student_ckpt": str(args.student_ckpt),
        "teacher": args.teacher,
        "focus_mode": args.focus_mode,
        "opponents": opponents,
        "games": total_games,
        "decision_records": total_records,
        "compressed_bytes": total_bytes,
        "dataset_fingerprint": fingerprint,
        "shards": completed,
    }
    manifest_path = args.out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"DONE: {total_games} games, {total_records} records -> {manifest_path}", flush=True)


if __name__ == "__main__":
    main()
