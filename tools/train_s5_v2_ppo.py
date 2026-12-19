"""S5 v2 PPO 强化学习训练脚本 (基于 S4 v2 TileCentricNet + encoder.v6 + 强锚点对手池)。

核心特性:
1. 无缝热启动: 直接加载 `best_s4_v2.pt` (同时复用 PolicyHead 与已预热的 ValueHead, 兼容 tile_centric / mlp);
2. 强锚点混合对手池: Tier-1 规则高手 (v7/v9/v11) + 冻结 S4 参考底座 + 历史 S5 自博弈快照;
3. 大批量稳态 PPO: 默认 128 局/update + 非强迫决策轨迹 GAE + 合法动作精确解析 KL 锚定 + Huber Value Loss;
4. 全自动断点续训与评估: 支持 `--resume` 断线续跑, 每 25 步自动存快照并跑固定种子 200 局对战选优保存 `best_s5_v2.pt`;
5. 产物完全兼容现有推理接口: 保存的每个 S5 checkpoint 沿用 `tile_centric_s4_v2` 格式, 可直接送进 `run_arena_tournament.py` 复测。

用法示例:
    python -u tools/train_s5_v2_ppo.py \
      --init-ckpt /content/drive/MyDrive/mahjong_s4_v2/run_tile_v6_dagger_15ep/checkpoints/best_s4_v2.pt \
      --output-dir /content/drive/MyDrive/mahjong_s5_v2/run_ppo_r1 \
      --updates 400 \
      --episodes-per-update 128 \
      --workers 10 \
      --device auto \
      --resume
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, replace
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import random
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torch.nn.functional as F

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
from learning.models.belief_net import set_torch_seed
from learning.models.tile_centric_net import build_s4_v2_model_from_checkpoint
from play.session import next_actor
from policies.decision_boundary import choose_policy_action
from policies.rule_policy import RulePolicy
from policies.rule_policy_plus import PlusConfig, RulePlusPolicy
from selfplay.data_recorder import _action_to_dict
from state.action_space import action_to_index
from state.adapters.from_engine import from_engine

DEFAULT_ANCHORS = (
    "v7_winchoice_det",
    "v9_flush_push_cal_det",
    "v11_astra_det",
)


@dataclass(frozen=True)
class S5V2Config:
    init_ckpt: Path
    output_dir: Path
    anchors: tuple[str, ...] = DEFAULT_ANCHORS
    updates: int = 400
    episodes_per_update: int = 128
    ppo_epochs: int = 2
    minibatch_size: int = 1024
    learning_rate: float = 3e-5
    min_learning_rate: float = 5e-6
    weight_decay: float = 1e-4
    clip_epsilon: float = 0.10
    target_kl: float = 0.012
    ref_kl_start: float = 0.04
    ref_kl_end: float = 0.01
    value_coef: float = 0.50
    entropy_coef: float = 0.005
    gamma: float = 0.99
    gae_lambda: float = 0.95
    grad_clip: float = 0.5
    score_scale: float = 10.0
    anchor_prob: float = 0.45
    ref_prob: float = 0.20
    snapshot_interval: int = 25
    max_snapshots: int = 6
    save_interval: int = 5
    eval_interval: int = 25
    eval_games: int = 200
    eval_seed_start: int = 850_000
    paired_baseline: bool = True
    critic_warmup_steps: int = 30
    seed: int = 20261218
    workers: int = 0
    device: str = "auto"
    resume: bool = False


def _resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available")
    return torch.device(name)


def _build_rule_policy(name: str) -> Any:
    if name == "s3_rule":
        return RulePolicy()
    if name == "s3_plus":
        return RulePlusPolicy(PlusConfig.parse("all"))
    parsed = parse_zoo_spec(name)
    if parsed is None:
        raise ValueError(f"未知规则策略名: {name}")
    ver, stoch = parsed
    return load_version(ver, stochastic=stoch, exact_swap_live=False)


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


class _NeuralPolicyRunner:
    """CPU 推理封装, 支持随机采样 (rollout) 或确定性 argmax (对手/评估)。"""

    def __init__(self, ckpt_path: str) -> None:
        ckpt = torch.load(ckpt_path, map_location="cpu")
        self.model = build_s4_v2_model_from_checkpoint(ckpt)
        self.encoder_version = resolve_encoder_version(
            ckpt.get("encoder_version") or getattr(self.model.config, "encoder_version", None)
        )
        self.model.eval()
        self._loaded_mtime = os.path.getmtime(ckpt_path)
        self._ckpt_path = ckpt_path

    def reload_if_changed(self, ckpt_path: str) -> None:
        mtime = os.path.getmtime(ckpt_path)
        if ckpt_path != self._ckpt_path or mtime != self._loaded_mtime:
            ckpt = torch.load(ckpt_path, map_location="cpu")
            self.model.load_state_dict(ckpt["state_dict"])
            self.model.eval()
            self._ckpt_path = ckpt_path
            self._loaded_mtime = mtime

    @torch.no_grad()
    def act(
        self,
        protocol_state,
        legal_engine_actions,
        protocol_actions,
        *,
        sample: bool,
        rng: random.Random | None = None,
    ) -> tuple[Any, dict[str, Any] | None]:
        if len(legal_engine_actions) == 1:
            return legal_engine_actions[0], None

        clean_state = _without_beliefs(protocol_state)
        encoded = encode_state_for_version(clean_state, self.encoder_version)
        mask = _mask_from_actions(protocol_actions)
        feats = torch.tensor([encoded.values], dtype=torch.float32)
        legal_mask = torch.tensor([mask], dtype=torch.bool)
        out = self.model(feats, legal_mask=legal_mask, include_aux=False)
        logits = out.policy_logits[0]
        value = float(out.value[0].item())

        log_probs = F.log_softmax(logits, dim=-1)
        if sample:
            probs = log_probs.exp().clamp_min(0.0)
            probs = probs / probs.sum().clamp_min(1e-12)
            if rng is not None:
                # 确定性按种子采样, 便于多核复现
                u = rng.random()
                cdf = 0.0
                chosen_idx = int(logits.argmax(dim=-1).item())
                probs_list = probs.tolist()
                for idx, p in enumerate(probs_list):
                    if p <= 0.0:
                        continue
                    cdf += p
                    if u <= cdf:
                        chosen_idx = idx
                        break
            else:
                chosen_idx = int(torch.multinomial(probs, num_samples=1).item())
        else:
            chosen_idx = int(logits.argmax(dim=-1).item())

        chosen_act = None
        for act in legal_engine_actions:
            if action_to_index(_clean_action(_action_to_dict(act))) == chosen_idx:
                chosen_act = act
                break
        if chosen_act is None:
            chosen_act = legal_engine_actions[0]
            chosen_idx = action_to_index(_clean_action(_action_to_dict(chosen_act)))

        transition = {
            "features": np.asarray(encoded.values, dtype=np.float32),
            "legal_mask": np.asarray(mask, dtype=np.bool_),
            "action_idx": chosen_idx,
            "old_log_prob": float(log_probs[chosen_idx].item()),
            "old_value": value,
        }
        return chosen_act, transition


# ---------------------------------------------------------------------------
# Worker 进程状态
# ---------------------------------------------------------------------------
_W_LEARNER: _NeuralPolicyRunner | None = None
_W_REF: _NeuralPolicyRunner | None = None
_W_ANCHORS: dict[str, Any] = {}
_W_ANCHOR_NAMES: tuple[str, ...] = ()
_W_SNAP_CACHE: dict[str, _NeuralPolicyRunner] = {}
_W_EVAL_REF_CACHE: dict[int, float] = {}


def _worker_init(init_ckpt: str, anchor_names: list[str]) -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    global _W_LEARNER, _W_REF, _W_ANCHORS, _W_ANCHOR_NAMES, _W_SNAP_CACHE
    _W_LEARNER = _NeuralPolicyRunner(init_ckpt)
    _W_REF = _NeuralPolicyRunner(init_ckpt)
    _W_ANCHOR_NAMES = tuple(anchor_names)
    _W_ANCHORS = {name: _build_rule_policy(name) for name in sorted(set(anchor_names))}
    _W_SNAP_CACHE = {}


def _get_snapshot_runner(path: str) -> _NeuralPolicyRunner:
    runner = _W_SNAP_CACHE.get(path)
    if runner is None:
        if len(_W_SNAP_CACHE) >= 8:
            _W_SNAP_CACHE.clear()
        runner = _NeuralPolicyRunner(path)
        _W_SNAP_CACHE[path] = runner
    return runner


def _play_single_seat_episode(
    seed: int,
    dealer: int,
    target_seat: int,
    target_runner: _NeuralPolicyRunner,
    opp_specs: dict[int, tuple[str, Any]],
    sample_target: bool,
    record_transitions: bool,
    rng: random.Random,
) -> tuple[float, bool, int, list[dict[str, Any]]]:
    for seat_idx, (kind, pol) in opp_specs.items():
        if kind == "rule" and hasattr(pol, "rng"):
            pol.rng = random.Random(seed * 31 + seat_idx * 17 + 7)
    game = Game(seed=seed, dealer=dealer)
    state = game.reset()
    rec = PublicRecorder(game)
    ep_transitions: list[dict[str, Any]] = []
    steps = 0
    while not state.finished and steps < 1000:
        actor = next_actor(game)
        if actor is None:
            break
        legal = game.legal_actions(actor)
        if not legal:
            break
        steps += 1
        if actor == target_seat:
            p_state = from_engine(state, player_id=actor)
            p_actions = [
                {k: v for k, v in item.items() if k not in {"conditionally_legal", "depends_on"}}
                for item in (p_state.legal_actions.value or [])
            ]
            act, trans = target_runner.act(p_state, legal, p_actions, sample=sample_target, rng=rng)
            if trans is not None and record_transitions:
                ep_transitions.append(trans)
            rec.step(actor, act)
        else:
            kind, pol = opp_specs[actor]
            if kind == "rule":
                if hasattr(pol, "choose_from_game"):
                    act = pol.choose_from_game(state, rec, actor, legal)
                else:
                    act = choose_policy_action(state, actor, pol).action
            else:
                p_state = from_engine(state, player_id=actor)
                p_actions = [
                    {k: v for k, v in item.items() if k not in {"conditionally_legal", "depends_on"}}
                    for item in (p_state.legal_actions.value or [])
                ]
                act, _ = pol.act(p_state, legal, p_actions, sample=False)
            rec.step(actor, act)

    assert_zero_sum(state.scores)
    final_score = float(state.scores[target_seat])
    won = target_seat in state.win_order
    # GameState 无 event_history; 与 run_arena_tournament 口径一致, 用 PublicRecorder.wins
    # 统计非自摸且放铳者为 target_seat 的胡牌次数
    dealins = sum(1 for w in rec.wins if not w.self_draw and w.from_seat == target_seat)
    return final_score, won, dealins, ep_transitions


def _rollout_chunk_worker(
    args: tuple[list[int], str, list[str], float, float, float, bool, bool]
) -> dict[str, Any]:
    """在一个 worker 里顺序跑完分配的一批局数, 支持同副牌对照降噪 (paired_baseline)。"""
    seeds, learner_ckpt, snapshot_paths, anchor_prob, ref_prob, score_scale, eval_mode, paired_baseline = args
    assert _W_LEARNER is not None and _W_REF is not None
    _W_LEARNER.reload_if_changed(learner_ckpt)

    feat_list: list[np.ndarray] = []
    mask_list: list[np.ndarray] = []
    act_list: list[int] = []
    lp_list: list[float] = []
    val_list: list[float] = []
    rew_list: list[float] = []
    done_list: list[bool] = []

    ep_scores: list[float] = []
    ep_deltas: list[float] = []
    ep_wins = 0
    ep_dealins = 0

    for idx_in_chunk, seed in enumerate(seeds, 1):
        rng = random.Random(seed * 131 + 19)
        dealer = seed % 4
        learner_seat = (seed // 4) % 4

        opp_specs: dict[int, tuple[str, Any]] = {}
        for s in range(4):
            if s == learner_seat:
                continue
            if eval_mode:
                aname = _W_ANCHOR_NAMES[(seed + s) % len(_W_ANCHOR_NAMES)]
                opp_specs[s] = ("rule", _W_ANCHORS[aname])
            else:
                u = rng.random()
                if u < anchor_prob or (not snapshot_paths and u >= anchor_prob + ref_prob):
                    aname = rng.choice(_W_ANCHOR_NAMES)
                    opp_specs[s] = ("rule", _W_ANCHORS[aname])
                elif u < anchor_prob + ref_prob:
                    opp_specs[s] = ("neural", _W_REF)
                else:
                    snap_path = rng.choice(snapshot_paths)
                    opp_specs[s] = ("neural", _get_snapshot_runner(snap_path))

        final_score, won, dealins, ep_transitions = _play_single_seat_episode(
            seed=seed,
            dealer=dealer,
            target_seat=learner_seat,
            target_runner=_W_LEARNER,
            opp_specs=opp_specs,
            sample_target=(not eval_mode),
            record_transitions=(not eval_mode),
            rng=rng,
        )
        ep_scores.append(final_score)
        ep_wins += int(won)
        ep_dealins += dealins

        if paired_baseline:
            if eval_mode and seed in _W_EVAL_REF_CACHE:
                ref_score = _W_EVAL_REF_CACHE[seed]
            else:
                ref_score, _, _, _ = _play_single_seat_episode(
                    seed=seed,
                    dealer=dealer,
                    target_seat=learner_seat,
                    target_runner=_W_REF,
                    opp_specs=opp_specs,
                    sample_target=False,
                    record_transitions=False,
                    rng=random.Random(seed * 131 + 23),
                )
                if eval_mode:
                    _W_EVAL_REF_CACHE[seed] = ref_score
            delta_score = final_score - ref_score
            ep_deltas.append(delta_score)
            reward_raw = delta_score
        else:
            reward_raw = final_score

        if ep_transitions and not eval_mode:
            scaled_reward = reward_raw / score_scale
            last_i = len(ep_transitions) - 1
            for i, tr in enumerate(ep_transitions):
                feat_list.append(tr["features"])
                mask_list.append(tr["legal_mask"])
                act_list.append(tr["action_idx"])
                lp_list.append(tr["old_log_prob"])
                val_list.append(tr["old_value"])
                rew_list.append(scaled_reward if i == last_i else 0.0)
                done_list.append(i == last_i)

        if idx_in_chunk % 8 == 0:
            _release_caches()
    _release_caches()

    out: dict[str, Any] = {
        "scores": ep_scores,
        "deltas": ep_deltas,
        "wins": ep_wins,
        "dealins": ep_dealins,
        "games": len(seeds),
    }
    if not eval_mode and feat_list:
        out["batch"] = {
            "features": np.stack(feat_list, axis=0),
            "legal_mask": np.stack(mask_list, axis=0),
            "action_idx": np.asarray(act_list, dtype=np.int64),
            "old_log_prob": np.asarray(lp_list, dtype=np.float32),
            "old_value": np.asarray(val_list, dtype=np.float32),
            "reward": np.asarray(rew_list, dtype=np.float32),
            "done": np.asarray(done_list, dtype=np.bool_),
        }
    return out


def _compute_gae(
    rewards: np.ndarray,
    values: np.ndarray,
    dones: np.ndarray,
    gamma: float,
    gae_lambda: float,
) -> tuple[np.ndarray, np.ndarray]:
    n = len(rewards)
    advantages = np.zeros(n, dtype=np.float32)
    last_gae = 0.0
    for t in range(n - 1, -1, -1):
        if dones[t]:
            next_val = 0.0
            last_gae = 0.0
        else:
            next_val = float(values[t + 1]) if t + 1 < n else 0.0
        delta = float(rewards[t]) + gamma * next_val - float(values[t])
        last_gae = delta + gamma * gae_lambda * last_gae
        advantages[t] = last_gae
    returns = advantages + values
    return advantages, returns


def _masked_kl(new_logits: torch.Tensor, ref_logits: torch.Tensor, legal_mask: torch.Tensor) -> torch.Tensor:
    """精确计算合法动作分布上的 KL(pi_new || pi_ref), 零采样方差。"""
    new_lp = F.log_softmax(new_logits, dim=-1)
    ref_lp = F.log_softmax(ref_logits, dim=-1)
    new_p = new_lp.exp()
    diff = torch.where(legal_mask, new_p * (new_lp - ref_lp), torch.zeros_like(new_p))
    return diff.sum(dim=-1).mean()


def _masked_entropy(logits: torch.Tensor, legal_mask: torch.Tensor) -> torch.Tensor:
    lp = F.log_softmax(logits, dim=-1)
    p = lp.exp()
    ent = torch.where(legal_mask, -p * lp, torch.zeros_like(p))
    return ent.sum(dim=-1).mean()


def _save_policy_checkpoint(
    path: Path,
    model: torch.nn.Module,
    init_meta: dict[str, Any],
    step: int,
    extra: dict[str, Any] | None = None,
) -> None:
    payload = {
        "architecture": init_meta["architecture"],
        "model_config": init_meta["model_config"],
        "encoder_version": init_meta["encoder_version"],
        "score_scale": init_meta.get("score_scale", 10.0),
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "s5_step": step,
    }
    if extra:
        payload.update(extra)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def _split_seeds(seeds: list[int], chunks: int) -> list[list[int]]:
    chunks = max(1, min(chunks, len(seeds)))
    return [seeds[i::chunks] for i in range(chunks)]


def run(config: S5V2Config) -> None:
    if config.workers <= 0:
        config = replace(config, workers=max(1, (os.cpu_count() or 2) - 2))
    set_torch_seed(config.seed)
    device = _resolve_device(config.device)

    ckpt_dir = config.output_dir / "checkpoints"
    report_dir = config.output_dir / "reports"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    init_ckpt = torch.load(config.init_ckpt, map_location="cpu")
    init_meta = {
        "architecture": init_ckpt["architecture"],
        "model_config": init_ckpt["model_config"],
        "encoder_version": init_ckpt.get("encoder_version"),
        "score_scale": init_ckpt.get("score_scale", config.score_scale),
    }

    model = build_s4_v2_model_from_checkpoint(init_ckpt).to(device)
    ref_model = build_s4_v2_model_from_checkpoint(init_ckpt).to(device)
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)

    start_step = 0
    best_eval_score = -1e9
    history: list[dict[str, Any]] = []
    snapshot_paths: list[str] = []

    latest_state_path = ckpt_dir / "latest_s5_v2_trainstate.pt"
    if config.resume and latest_state_path.is_file():
        st = torch.load(latest_state_path, map_location=device)
        model.load_state_dict(st["state_dict"])
        optimizer.load_state_dict(st["optimizer_state_dict"])
        start_step = int(st.get("s5_step", 0))
        best_eval_score = float(st.get("best_eval_score", -1e9))
        history = list(st.get("history", []))
        snapshot_paths = [p for p in st.get("snapshot_paths", []) if Path(p).is_file()]
        print(f"Resumed S5 v2 PPO from step {start_step} (best_eval_score={best_eval_score:+.3f})", flush=True)

    live_weights_path = ckpt_dir / "_live_rollout_weights.pt"
    _save_policy_checkpoint(live_weights_path, model, init_meta, start_step)

    print(
        f"S5 v2 PPO 启动 | arch={init_meta['architecture']} | enc={init_meta['encoder_version']} | "
        f"device={device.type} | workers={config.workers} | eps/upd={config.episodes_per_update} | "
        f"paired={config.paired_baseline} | critic_warmup={config.critic_warmup_steps} | "
        f"updates={start_step}->{config.updates} | anchors={','.join(config.anchors)}",
        flush=True,
    )

    with mp.Pool(
        processes=config.workers,
        initializer=_worker_init,
        initargs=(str(config.init_ckpt), list(config.anchors)),
    ) as pool:
        for step in range(start_step + 1, config.updates + 1):
            t0 = time.perf_counter()
            progress = min(1.0, float(step - 1) / max(1, config.updates - 1))
            lr = config.min_learning_rate + 0.5 * (config.learning_rate - config.min_learning_rate) * (
                1.0 + math.cos(math.pi * progress)
            )
            ref_kl_coef = config.ref_kl_start + (config.ref_kl_end - config.ref_kl_start) * progress
            for grp in optimizer.param_groups:
                grp["lr"] = lr

            # 1) 多核 CPU 并行 Rollout
            base_seed = config.seed + step * 1000
            seeds = [base_seed + i for i in range(config.episodes_per_update)]
            seed_chunks = _split_seeds(seeds, config.workers)
            worker_args = [
                (
                    chunk,
                    str(live_weights_path),
                    list(snapshot_paths),
                    config.anchor_prob,
                    config.ref_prob,
                    config.score_scale,
                    False,
                    config.paired_baseline,
                )
                for chunk in seed_chunks
            ]
            results = pool.map(_rollout_chunk_worker, worker_args)
            t_rollout = time.perf_counter() - t0

            all_scores = [sc for r in results for sc in r["scores"]]
            all_deltas = [d for r in results for d in r.get("deltas", [])]
            total_games = sum(r["games"] for r in results)
            total_wins = sum(r["wins"] for r in results)
            total_dealins = sum(r["dealins"] for r in results)

            batches = [r["batch"] for r in results if "batch" in r]
            if not batches:
                continue
            merged = {k: np.concatenate([b[k] for b in batches], axis=0) for k in batches[0]}
            advantages, returns = _compute_gae(
                merged["reward"], merged["old_value"], merged["done"], config.gamma, config.gae_lambda
            )
            adv_mean = float(advantages.mean())
            adv_std = float(advantages.std()) + 1e-8
            advantages = (advantages - adv_mean) / adv_std

            # 2) GPU PPO 更新
            n_samples = int(merged["features"].shape[0])
            feats_t = torch.from_numpy(merged["features"])
            masks_t = torch.from_numpy(merged["legal_mask"])
            acts_t = torch.from_numpy(merged["action_idx"])
            old_lp_t = torch.from_numpy(merged["old_log_prob"])
            adv_t = torch.from_numpy(advantages)
            ret_t = torch.from_numpy(returns)

            is_critic_warmup = step <= config.critic_warmup_steps
            for pname, param in model.named_parameters():
                param.requires_grad_(pname.startswith("value_head.") if is_critic_warmup else True)

            model.train()
            t_upd0 = time.perf_counter()
            stats = {"pg": 0.0, "vf": 0.0, "kl": 0.0, "ref_kl": 0.0, "ent": 0.0, "mb": 0}
            early_stopped = False

            for _ in range(config.ppo_epochs):
                perm = torch.randperm(n_samples)
                for start in range(0, n_samples, config.minibatch_size):
                    idx = perm[start : start + config.minibatch_size]
                    bf = feats_t[idx].to(device)
                    bm = masks_t[idx].to(device)
                    ba = acts_t[idx].to(device)
                    bold_lp = old_lp_t[idx].to(device)
                    badv = adv_t[idx].to(device)
                    bret = ret_t[idx].to(device)

                    out = model(bf, legal_mask=bm, include_aux=False)
                    vf_loss = F.huber_loss(out.value, bret, delta=1.0)

                    if is_critic_warmup:
                        loss = vf_loss
                        pg_val = 0.0
                        approx_kl = 0.0
                        ref_kl_val = 0.0
                        ent_val = 0.0
                    else:
                        with torch.no_grad():
                            ref_out = ref_model(bf, legal_mask=bm, include_aux=False)
                        new_lp_all = F.log_softmax(out.policy_logits, dim=-1)
                        new_lp = new_lp_all.gather(-1, ba.unsqueeze(-1)).squeeze(-1)
                        log_ratio = new_lp - bold_lp
                        ratio = log_ratio.exp()
                        approx_kl = float(((ratio - 1.0) - log_ratio).mean().detach().cpu())

                        surr1 = ratio * badv
                        surr2 = torch.clamp(ratio, 1.0 - config.clip_epsilon, 1.0 + config.clip_epsilon) * badv
                        pg_loss = -torch.min(surr1, surr2).mean()
                        ref_kl = _masked_kl(out.policy_logits, ref_out.policy_logits, bm)
                        ent = _masked_entropy(out.policy_logits, bm)

                        loss = pg_loss + config.value_coef * vf_loss + ref_kl_coef * ref_kl - config.entropy_coef * ent
                        pg_val = float(pg_loss.detach().cpu())
                        ref_kl_val = float(ref_kl.detach().cpu())
                        ent_val = float(ent.detach().cpu())

                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(
                        [p for p in model.parameters() if p.requires_grad], config.grad_clip
                    )
                    optimizer.step()

                    stats["pg"] += pg_val
                    stats["vf"] += float(vf_loss.detach().cpu())
                    stats["kl"] += approx_kl
                    stats["ref_kl"] += ref_kl_val
                    stats["ent"] += ent_val
                    stats["mb"] += 1

                    if not is_critic_warmup and approx_kl > config.target_kl:
                        early_stopped = True
                        break
                if early_stopped:
                    break

            t_upd = time.perf_counter() - t_upd0
            _save_policy_checkpoint(live_weights_path, model, init_meta, step)

            mb = max(1, stats["mb"])
            rec_item: dict[str, Any] = {
                "step": step,
                "games": total_games,
                "samples": n_samples,
                "critic_warmup": is_critic_warmup,
                "rollout_score": float(np.mean(all_scores)),
                "rollout_delta": float(np.mean(all_deltas)) if all_deltas else None,
                "rollout_win_rate": total_wins / max(1, total_games),
                "rollout_dealin": total_dealins / max(1, total_games),
                "pg_loss": stats["pg"] / mb,
                "vf_loss": stats["vf"] / mb,
                "approx_kl": stats["kl"] / mb,
                "ref_kl": stats["ref_kl"] / mb,
                "entropy": stats["ent"] / mb,
                "lr": lr,
                "ref_kl_coef": ref_kl_coef,
                "rollout_s": round(t_rollout, 1),
                "update_s": round(t_upd, 2),
            }

            # 3) 定期快照 + 固定种子对抗 Tier-1 规则锚点快评
            if step % config.snapshot_interval == 0:
                snap_file = ckpt_dir / f"s5_v2_step_{step:04d}.pt"
                _save_policy_checkpoint(snap_file, model, init_meta, step, {"metrics": rec_item})
                snapshot_paths.append(str(snap_file))
                if len(snapshot_paths) > config.max_snapshots:
                    snapshot_paths = snapshot_paths[-config.max_snapshots :]

            eval_str = ""
            if config.eval_interval > 0 and step % config.eval_interval == 0:
                eval_seeds = [config.eval_seed_start + i for i in range(config.eval_games)]
                eval_args = [
                    (chunk, str(live_weights_path), [], 1.0, 0.0, config.score_scale, True, config.paired_baseline)
                    for chunk in _split_seeds(eval_seeds, config.workers)
                ]
                eval_res = pool.map(_rollout_chunk_worker, eval_args)
                e_scores = [sc for r in eval_res for sc in r["scores"]]
                e_deltas = [d for r in eval_res for d in r.get("deltas", [])]
                e_games = sum(r["games"] for r in eval_res)
                e_wins = sum(r["wins"] for r in eval_res)
                e_dealins = sum(r["dealins"] for r in eval_res)
                e_avg = float(np.mean(e_scores))
                e_ci = 1.96 * float(np.std(e_scores, ddof=1)) / math.sqrt(max(1, e_games))
                rec_item["eval_score"] = e_avg
                rec_item["eval_ci95"] = e_ci
                rec_item["eval_win_rate"] = e_wins / max(1, e_games)
                rec_item["eval_dealin"] = e_dealins / max(1, e_games)
                if e_deltas:
                    d_avg = float(np.mean(e_deltas))
                    d_ci = 1.96 * float(np.std(e_deltas, ddof=1)) / math.sqrt(max(1, len(e_deltas)))
                    rec_item["eval_delta"] = d_avg
                    rec_item["eval_delta_ci95"] = d_ci
                    select_metric = d_avg
                    eval_str = (
                        f" | EVAL({e_games}g) dRef={d_avg:+.3f}±{d_ci:.3f} score={e_avg:+.3f} "
                        f"win={rec_item['eval_win_rate']:.1%} dealin={rec_item['eval_dealin']:.3f}"
                    )
                else:
                    select_metric = e_avg
                    eval_str = (
                        f" | EVAL({e_games}g) score={e_avg:+.3f}±{e_ci:.3f} "
                        f"win={rec_item['eval_win_rate']:.1%} dealin={rec_item['eval_dealin']:.3f}"
                    )
                if not is_critic_warmup and select_metric > best_eval_score:
                    best_eval_score = select_metric
                    _save_policy_checkpoint(ckpt_dir / "best_s5_v2.pt", model, init_meta, step, {"metrics": rec_item})
                    eval_str += " *NEW BEST*"

            history.append(rec_item)
            delta_txt = f" dRef={rec_item['rollout_delta']:+.3f}" if rec_item.get("rollout_delta") is not None else ""
            warm_txt = " [WARMUP]" if is_critic_warmup else ""
            print(
                f"step {step:04d}/{config.updates}{warm_txt} | "
                f"score={rec_item['rollout_score']:+.3f}{delta_txt} win={rec_item['rollout_win_rate']:.1%} "
                f"dealin={rec_item['rollout_dealin']:.3f} | "
                f"kl={rec_item['approx_kl']:.4f} rkl={rec_item['ref_kl']:.4f} vf={rec_item['vf_loss']:.4f} | "
                f"n={n_samples} ({rec_item['rollout_s']}s+{rec_item['update_s']}s){eval_str}",
                flush=True,
            )

            if step % config.save_interval == 0 or step == config.updates:
                _save_policy_checkpoint(
                    latest_state_path,
                    model,
                    init_meta,
                    step,
                    {
                        "optimizer_state_dict": optimizer.state_dict(),
                        "best_eval_score": best_eval_score,
                        "history": history,
                        "snapshot_paths": snapshot_paths,
                        "config": {k: str(v) if isinstance(v, Path) else v for k, v in asdict(config).items()},
                    },
                )
                (report_dir / "s5_v2_history.json").write_text(
                    json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8"
                )


def _parse_args() -> S5V2Config:
    parser = argparse.ArgumentParser(description="S5 v2 PPO RL training on S4 v2 TileCentricNet.")
    parser.add_argument("--init-ckpt", type=Path, required=True, help="S4 v2 最优权重路径 (best_s4_v2.pt)")
    parser.add_argument("--output-dir", type=Path, default=Path("cloud_outputs/s5_v2_ppo"))
    parser.add_argument("--anchors", type=str, default=",".join(DEFAULT_ANCHORS))
    parser.add_argument("--updates", type=int, default=400)
    parser.add_argument("--episodes-per-update", type=int, default=128)
    parser.add_argument("--ppo-epochs", type=int, default=2)
    parser.add_argument("--minibatch-size", type=int, default=1024)
    parser.add_argument("--learning-rate", type=float, default=3e-5)
    parser.add_argument("--min-learning-rate", type=float, default=5e-6)
    parser.add_argument("--clip-epsilon", type=float, default=0.10)
    parser.add_argument("--target-kl", type=float, default=0.012)
    parser.add_argument("--ref-kl-start", type=float, default=0.04)
    parser.add_argument("--ref-kl-end", type=float, default=0.01)
    parser.add_argument("--value-coef", type=float, default=0.50)
    parser.add_argument("--entropy-coef", type=float, default=0.005)
    parser.add_argument("--snapshot-interval", type=int, default=25)
    parser.add_argument("--save-interval", type=int, default=5)
    parser.add_argument("--eval-interval", type=int, default=25)
    parser.add_argument("--eval-games", type=int, default=400)
    parser.add_argument("--no-paired-baseline", dest="paired_baseline", action="store_false", help="关闭同副牌对照降噪 (默认开启)")
    parser.set_defaults(paired_baseline=True)
    parser.add_argument("--critic-warmup-steps", type=int, default=30, help="前 N 步只热身估分员 (value_head), 不动出牌策略")
    parser.add_argument("--seed", type=int, default=20261218)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--resume", action="store_true")
    args = vars(parser.parse_args())
    args["anchors"] = tuple(x.strip() for x in args["anchors"].split(",") if x.strip())
    return S5V2Config(**args)


if __name__ == "__main__":
    run(_parse_args())
