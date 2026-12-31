"""Human-Archetype Opponent Library (拟人多元风格对手库) for Sichuan Mahjong.

Solves the Self-Play Echo Chamber ("自博弈回声室") by combining our strong neural
champion backbone (`TileSeqPolicy`, auto v7/v8) with牌理-grounded human persona
logit modulation AND controlled close-margin stochasticity (近优解受控随机采样):

1. `human_flush`  (清一色狂魔): Aggressively forces pure-suit flushes, especially on
   3-void-1 / 2-void-1 tables even from mediocre starting hands.
2. `human_qidu`   (七对门清党): Protects pairs, refuses to pong/kong when >= 4 pairs
   concealed (`qidu_shanten <= 2`), actively builds Seven Pairs / Dragon Seven Pairs.
3. `human_greed`  (贪牌赌徒): Passes cheap 0-1 fan discard wins early/mid-game to chase
   self-draw / kongs / roots / higher-fan upgrades.
4. `human_pong`   (猛攻碰碰党): High-frequency pong/kong attacker chasing All-Triplets
   (`碰碰胡`) and Golden Hook (`金钩钓`).
5. `champion`     (职业冠军): Pure disciplined neural champion (optional mild close-margin
   human softness when used inside `human_league`).

100% leak-free: consumes ONLY public table state + the actor's own hand.
Zero extra model RAM: all personas share one loaded `TileSeqPolicy` instance.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import random
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from assistant.recorder import PublicRecorder
from engine.actions import Action, ActionKind
from engine.config import active_rule_config
from engine.fan_calc import WinContext, calculate_fan
from engine.gang import GangKind
from engine.hand import Hand
from engine.state import GameState
from engine.tiles import SUITS, Suit, Tile
from policies.base_policy import BasePolicy
from policies.tile_seq_policy import (
    TileSeqPolicy,
    encode_v7_from_game,
    encode_v8_from_game,
    engine_action_to_index,
)


@dataclass(frozen=True)
class PersonaConfig:
    name: str
    label: str
    base_logit_scale: float = 0.70    # softens sharp PPO logits so human biases & close choices breathe naturally
    temperature: float = 1.15
    close_logit_margin: float = 2.60  # sample among post-scale actions within this logit gap of top-1
    min_alt_prob: float = 0.08        # floor post-softmax prob to consider an alternative "close"


PERSONA_CATALOG: dict[str, PersonaConfig] = {
    "champion": PersonaConfig(
        name="champion",
        label="职业冠军",
        base_logit_scale=1.0,
        temperature=0.65,
        close_logit_margin=1.40,
        min_alt_prob=0.14,
    ),
    "human_flush": PersonaConfig(
        name="human_flush",
        label="清一色狂魔",
        base_logit_scale=0.65,
        temperature=1.20,
        close_logit_margin=2.70,
        min_alt_prob=0.08,
    ),
    "human_qidu": PersonaConfig(
        name="human_qidu",
        label="七对门清党",
        base_logit_scale=0.60,
        temperature=1.15,
        close_logit_margin=2.50,
        min_alt_prob=0.08,
    ),
    "human_greed": PersonaConfig(
        name="human_greed",
        label="贪牌赌徒",
        base_logit_scale=0.65,
        temperature=1.25,
        close_logit_margin=2.85,
        min_alt_prob=0.08,
    ),
    "human_pong": PersonaConfig(
        name="human_pong",
        label="猛攻碰碰党",
        base_logit_scale=0.70,
        temperature=1.15,
        close_logit_margin=2.50,
        min_alt_prob=0.08,
    ),
}


def _suit_totals(hand: Hand) -> list[int]:
    """Count total tiles (concealed + melds) held in each suit `[W, T, B]`."""
    totals = [
        sum(hand.counts[s * 9 : (s + 1) * 9])
        for s in range(3)
    ]
    for m in hand.melds:
        if m.tiles:
            s_idx = m.tiles[0].index // 9
            totals[s_idx] += 3  # count pong/kong as 3-tile suit commitment
    return totals


def _meld_suits(hand: Hand) -> set[int]:
    return {m.tiles[0].index // 9 for m in hand.melds if m.tiles}


def _void_index(state: GameState, seat: int) -> int | None:
    vs = state.void_suits[seat]
    return SUITS.index(vs) if vs is not None else None


def _has_void_in_hand(hand: Hand, void_idx: int | None) -> bool:
    if void_idx is None:
        return False
    return sum(hand.counts[void_idx * 9 : (void_idx + 1) * 9]) > 0


def _qidu_pair_slots(hand: Hand, void_idx: int | None) -> int:
    """Count Sichuan 7-pairs pair slots (4-of-a-kind = 2 pairs for 龙七对)."""
    slots = 0
    for ti, c in enumerate(hand.counts):
        if void_idx is not None and (ti // 9) == void_idx:
            continue
        slots += int(c) // 2
    return slots


def _qidu_shanten(hand: Hand, void_idx: int | None) -> int:
    """Exact Sichuan Seven-Pairs shanten (`0` = tenpai, `6 - pairs` when 0 melds)."""
    if hand.melds:
        return 99
    return max(0, 6 - _qidu_pair_slots(hand, void_idx))


def _flush_target_suit(state: GameState, actor: int) -> tuple[int | None, float]:
    """Return `(target_suit_idx, commitment_strength)` for `human_flush`, or `(None, 0.0)`."""
    hand = state.hands[actor]
    v_idx = _void_index(state, actor)
    msuits = _meld_suits(hand)
    if len(msuits) >= 2:
        return None, 0.0

    totals = _suit_totals(hand)
    wall = len(state.wall)
    best_s: int | None = None
    best_strength = 0.0

    for s in range(3):
        if s == v_idx:
            continue
        if msuits and s not in msuits:
            continue
        other_void_on_s = sum(
            1
            for p in range(4)
            if p != actor and not state.won[p] and _void_index(state, p) == s
        )
        cnt = totals[s]
        # Classic human 3-void-1 / 2-void-1 flush chase even from mediocre hands!
        if other_void_on_s >= 3 and cnt >= 4 and wall >= 18:
            strength = 1.15 + 0.12 * max(0, cnt - 4)
        elif other_void_on_s >= 2 and cnt >= 5 and wall >= 18:
            strength = 0.90 + 0.12 * max(0, cnt - 5)
        elif cnt >= 8 and wall >= 12:
            strength = 0.85 + 0.15 * max(0, cnt - 8)
        elif cnt >= 7 and wall >= 28:
            strength = 0.70
        elif cnt >= 9:
            strength = 1.00
        else:
            continue

        if strength > best_strength:
            best_strength = strength
            best_s = s

    return best_s, min(1.6, best_strength)


def _compute_persona_logit_bias(
    persona: str,
    state: GameState,
    actor: int,
    legal_actions: Sequence[Action],
) -> dict[int, float]:
    """Compute interpretable, leak-free logit biases for `legal_actions` under `persona`."""
    if persona == "champion" or len(legal_actions) <= 1:
        return {}

    hand = state.hands[actor]
    v_idx = _void_index(state, actor)
    has_void = _has_void_in_hand(hand, v_idx)
    wall = len(state.wall)
    biases: dict[int, float] = {}

    def add_bias(act: Action, delta: float) -> None:
        idx = engine_action_to_index(act)
        biases[idx] = biases.get(idx, 0.0) + delta

    # ---------------- Phase 1: Swap Three ----------------
    if state.phase == "swap_three":
        totals = _suit_totals(hand)
        max_suit = int(np.argmax(totals))
        for a in legal_actions:
            if not a.tiles:
                continue
            s_idx = a.tiles[0].index // 9
            if persona == "human_flush":
                if s_idx == max_suit:
                    add_bias(a, -5.0)
                else:
                    # Prefer swapping away from the shortest/second suit to concentrate max_suit
                    add_bias(a, 3.0 if totals[s_idx] <= 4 else 1.5)
            elif persona in ("human_qidu", "human_pong"):
                # Penalize breaking pairs during swap-three
                broken = 0
                counts_tmp = list(hand.counts)
                for t in a.tiles:
                    before = counts_tmp[t.index]
                    counts_tmp[t.index] -= 1
                    if before in (2, 4):
                        broken += 1
                add_bias(a, -2.6 * broken)
        return biases

    # ---------------- Phase 2: Declare Void ----------------
    if state.phase == "declare_void":
        totals = _suit_totals(hand)
        min_cnt = min(totals)
        for a in legal_actions:
            if a.suit is None:
                continue
            s_idx = SUITS.index(a.suit)
            if persona == "human_flush":
                if totals[s_idx] == min_cnt:
                    add_bias(a, 2.5)
            elif persona == "human_qidu":
                pairs_in_s = sum(hand.counts[s_idx * 9 + r] // 2 for r in range(9))
                add_bias(a, -1.8 * pairs_in_s)
        return biases

    # ---------------- Phase 3: Play ----------------
    if persona == "human_flush":
        target_s, strength = _flush_target_suit(state, actor)
        if target_s is not None and strength > 0.0:
            off_suit_cnt = sum(
                int(c)
                for ti, c in enumerate(hand.counts)
                if (ti // 9) != target_s and (v_idx is None or (ti // 9) != v_idx)
            )
            for a in legal_actions:
                if a.kind is ActionKind.PONG and a.tile is not None:
                    if (a.tile.index // 9) == target_s:
                        add_bias(a, 4.2 * strength)
                    else:
                        add_bias(a, -7.5 * strength)
                elif a.kind is ActionKind.KONG and a.tile is not None:
                    if (a.tile.index // 9) == target_s:
                        add_bias(a, 4.0 * strength)
                    else:
                        add_bias(a, -7.0 * strength)
                elif a.kind is ActionKind.DISCARD and a.tile is not None and not has_void:
                    ti_s = a.tile.index // 9
                    if ti_s != target_s:
                        # Aggressively shed off-suit tiles to force flush
                        add_bias(a, 5.2 * strength)
                    elif off_suit_cnt > 0:
                        add_bias(a, -3.5 * strength)
                elif a.kind is ActionKind.PASS and any(x.kind is ActionKind.WIN for x in legal_actions):
                    # If 1 tile away from flush early/mid-game, pass cheap 0-fan mixed win
                    if wall >= 18 and off_suit_cnt <= 2 and state.pending_discard is not None:
                        cfg = state.rule_config or active_rule_config()
                        trial = Hand(counts=list(hand.counts), melds=list(hand.melds))
                        trial.add(state.pending_discard.tile)
                        try:
                            fr = calculate_fan(trial, WinContext(self_draw=False), cfg)
                            if fr.fan == 0:
                                add_bias(a, 3.6)
                        except ValueError:
                            pass

    elif persona == "human_qidu":
        q_sh = _qidu_shanten(hand, v_idx)
        pairs = _qidu_pair_slots(hand, v_idx)
        if not hand.melds and pairs >= 4 and q_sh <= 2 and wall >= 6:
            # Strength ramps steeply when holding 4+ pairs (true human 7-pairs trigger)
            strength = 1.35 if pairs == 4 else 2.10
            for a in legal_actions:
                if a.kind is ActionKind.PONG:
                    if pairs >= 4:
                        add_bias(a, -9.5 * strength)
                    else:
                        add_bias(a, -4.5)
                elif a.kind is ActionKind.KONG:
                    if pairs >= 4:
                        add_bias(a, -8.5 * strength)
                elif a.kind is ActionKind.DISCARD and a.tile is not None and not has_void:
                    ti = a.tile.index
                    c = int(hand.counts[ti])
                    if c == 1:
                        bonus = 6.2 * strength
                        # When tenpai for 7 pairs (q_sh == 0), prefer discarding middle singletons & keeping 1/9 waits
                        if q_sh == 0:
                            rank = (ti % 9) + 1
                            if 3 <= rank <= 7:
                                bonus += 1.5
                        add_bias(a, bonus)
                    elif c == 3:
                        # Shed the 3rd copy of a triplet to keep clean pair + chase 7 pairs
                        add_bias(a, 5.5 * strength)
                    elif c in (2, 4):
                        add_bias(a, -7.5 * strength)

    elif persona == "human_greed":
        cfg = state.rule_config or active_rule_config()
        active_opps = sum(1 for p in range(4) if p != actor and not state.won[p])
        has_win = any(x.kind is ActionKind.WIN for x in legal_actions)
        for a in legal_actions:
            if a.kind is ActionKind.PASS and has_win and state.pending_discard is not None:
                trial = Hand(counts=list(hand.counts), melds=list(hand.melds))
                trial.add(state.pending_discard.tile)
                try:
                    fr = calculate_fan(trial, WinContext(self_draw=False), cfg)
                except ValueError:
                    fr = None
                if fr is not None:
                    prev_seat = (actor + 3) % 4
                    from_prev = state.pending_discard.discarder == prev_seat
                    if fr.fan == 0 and wall >= 14 and active_opps >= 2:
                        add_bias(a, 6.2 + (1.5 if from_prev else 0.0))
                    elif fr.fan == 0 and wall >= 22:
                        add_bias(a, 4.8)
                    elif fr.fan == 1 and wall >= 26 and active_opps >= 2:
                        add_bias(a, 3.2 + (1.0 if from_prev else 0.0))
            elif a.kind is ActionKind.KONG and wall >= 6:
                add_bias(a, 3.8)
            elif a.kind is ActionKind.DISCARD and a.tile is not None and not has_void:
                c = int(hand.counts[a.tile.index])
                # Slight preference for keeping roots/pairs/triplets & flush density for bigger fan
                if c >= 2:
                    add_bias(a, -1.2)
                totals = _suit_totals(hand)
                msuits = _meld_suits(hand)
                s_idx = a.tile.index // 9
                max_s = int(np.argmax(totals))
                if totals[max_s] >= 8 and (not msuits or msuits == {max_s}) and s_idx != max_s:
                    add_bias(a, 2.2)

    elif persona == "human_pong":
        pairs_or_trips = sum(
            1
            for ti, c in enumerate(hand.counts)
            if c >= 2 and (v_idx is None or (ti // 9) != v_idx)
        )
        n_melds = len(hand.melds)
        pong_drive = (n_melds >= 1 and pairs_or_trips >= 2) or pairs_or_trips >= 4
        for a in legal_actions:
            if a.kind is ActionKind.PONG:
                if n_melds >= 2 or pairs_or_trips >= 4:
                    add_bias(a, 5.0)
                elif pong_drive or pairs_or_trips >= 3:
                    add_bias(a, 2.8)
            elif a.kind is ActionKind.KONG and wall >= 6:
                add_bias(a, 2.5)
            elif a.kind is ActionKind.DISCARD and a.tile is not None and not has_void and pong_drive:
                c = int(hand.counts[a.tile.index])
                if c == 1:
                    add_bias(a, 3.0 if (n_melds >= 2 or pairs_or_trips >= 4) else 1.8)
                elif c >= 2:
                    add_bias(a, -3.0 if (n_melds >= 2 or pairs_or_trips >= 4) else -1.6)

    return biases


def sample_close_action(
    legal_actions: Sequence[Action],
    logits_1d: np.ndarray,
    *,
    temperature: float,
    close_logit_margin: float,
    min_alt_prob: float,
    rng: random.Random,
) -> tuple[Action, bool]:
    """Sample organically among close-scoring legal actions without taking wild blunders.

    Returns `(chosen_action, picked_non_top1)`.
    """
    by_idx: dict[int, Action] = {}
    for act in legal_actions:
        idx = engine_action_to_index(act)
        if idx not in by_idx:
            by_idx[idx] = act

    items = [(idx, act, float(logits_1d[idx])) for idx, act in by_idx.items()]
    items.sort(key=lambda x: x[2], reverse=True)
    if len(items) <= 1 or temperature <= 1e-6 or close_logit_margin <= 1e-6:
        return items[0][1], False

    top_logit = items[0][2]
    close_items = [it for it in items if (top_logit - it[2]) <= close_logit_margin]
    if len(close_items) <= 1:
        return items[0][1], False

    # Softmax over close candidates
    scaled = [(it[2] - top_logit) / max(1e-4, temperature) for it in close_items]
    exps = [math.exp(max(-40.0, v)) for v in scaled]
    tot = sum(exps)
    probs = [e / tot for e in exps]

    # Filter out tiny-tail alternatives below `min_alt_prob`
    kept = [(it, p) for it, p in zip(close_items, probs) if p >= min_alt_prob]
    if len(kept) <= 1:
        return items[0][1], False

    k_tot = sum(p for _, p in kept)
    r = rng.random() * k_tot
    acc = 0.0
    chosen = kept[0][0]
    for it, p in kept:
        acc += p
        if r <= acc:
            chosen = it
            break
    return chosen[1], (chosen[0] != items[0][0])


class HumanArchetypePolicy(BasePolicy):
    """Single human-archetype opponent backed by a shared `TileSeqPolicy` (`v7` or `v8`)."""

    uses_rust_v7 = False

    def __init__(
        self,
        persona: str,
        *,
        base_policy: TileSeqPolicy | None = None,
        checkpoint_path: Path | str | None = None,
        device: str = "cpu",
        temperature: float | None = None,
        close_logit_margin: float | None = None,
        seed: int = 0,
    ) -> None:
        if persona not in PERSONA_CATALOG:
            raise ValueError(f"Unknown human persona '{persona}'; choose from {sorted(PERSONA_CATALOG)}")
        self.spec = PERSONA_CATALOG[persona]
        self.persona = persona
        if base_policy is not None:
            self.base_policy = base_policy
        else:
            from play.ai import DEFAULT_V7_PPO

            ckpt = Path(checkpoint_path) if checkpoint_path is not None else DEFAULT_V7_PPO
            self.base_policy = TileSeqPolicy(ckpt, device=device, stochastic=False)
        self.temperature = self.spec.temperature if temperature is None else float(temperature)
        self.close_logit_margin = (
            self.spec.close_logit_margin if close_logit_margin is None else float(close_logit_margin)
        )
        self.min_alt_prob = self.spec.min_alt_prob
        self.rng = random.Random(seed)
        self.stats_decisions = 0
        self.stats_close_flips = 0

    def choose_action(self, protocol_state, legal_mask: Sequence[bool]):
        raise NotImplementedError("HumanArchetypePolicy requires choose_from_game(engine_state, recorder, actor, legal)")

    @torch.no_grad()
    def choose_from_game(
        self,
        engine_state: GameState,
        recorder: PublicRecorder | None,
        actor: int,
        legal_actions: Sequence[Action],
    ) -> Action:
        if len(legal_actions) == 1:
            return legal_actions[0]

        enc_fn = encode_v8_from_game if self.base_policy.is_v8 else encode_v7_from_game
        tensors = enc_fn(engine_state, recorder, actor, legal_actions)
        logits_t, _val = self.base_policy._infer_tensors(*tensors)
        logits = logits_t.float().cpu().numpy().copy() * self.spec.base_logit_scale

        # Apply human archetype logit modulation
        biases = _compute_persona_logit_bias(self.persona, engine_state, actor, legal_actions)
        for act_idx, delta in biases.items():
            logits[act_idx] += delta

        self.stats_decisions += 1
        chosen, flipped = sample_close_action(
            legal_actions,
            logits,
            temperature=self.temperature,
            close_logit_margin=self.close_logit_margin,
            min_alt_prob=self.min_alt_prob,
            rng=self.rng,
        )
        if flipped:
            self.stats_close_flips += 1
        return chosen


HUMAN_LEAGUE_ROSTER: tuple[tuple[str, str], ...] = (
    ("champion", "职业冠军"),
    ("human_flush", "清一色狂魔"),
    ("human_qidu", "七对门清党"),
    ("human_greed", "贪牌赌徒"),
    ("human_pong", "猛攻碰碰党"),
)


class HumanArchetypeLeaguePool(BasePolicy):
    """Per-hand mixed human-style table sharing a single `TileSeqPolicy` model instance.

    Assigns 3 distinct styles to AI seats 1, 2, 3 every hand (hidden during play,
    revealed after hand settlement via `seat_label()`).
    """

    uses_rust_v7 = False

    def __init__(
        self,
        checkpoint_path: Path | str | None = None,
        *,
        device: str = "cpu",
        include_champion: bool = True,
        seed: int = 0,
    ) -> None:
        from play.ai import DEFAULT_V7_PPO

        ckpt = Path(checkpoint_path) if checkpoint_path is not None else DEFAULT_V7_PPO
        self.base_policy = TileSeqPolicy(ckpt, device=device, stochastic=False)
        self._roster = list(
            HUMAN_LEAGUE_ROSTER if include_champion else HUMAN_LEAGUE_ROSTER[1:]
        )
        self._instances: dict[str, HumanArchetypePolicy] = {
            name: HumanArchetypePolicy(name, base_policy=self.base_policy, seed=seed + i * 17)
            for i, (name, _lbl) in enumerate(self._roster)
        }
        self._seat_spec: dict[int, tuple[str, str]] = {}
        self.assign_hand_seats(random.Random(seed), seed=seed)

    def assign_hand_seats(self, rng: random.Random, seed: int) -> None:
        chosen = rng.sample(self._roster, k=min(3, len(self._roster)))
        for offset, seat in enumerate((1, 2, 3)):
            spec = chosen[offset % len(chosen)]
            self._seat_spec[seat] = spec
            self._instances[spec[0]].rng = random.Random(seed * 31 + seat * 17 + offset)

    def force_seat_labels(self, labels: dict[int, str]) -> None:
        by_label = {lbl: (name, lbl) for name, lbl in self._roster}
        for seat, lbl in labels.items():
            spec = by_label.get(lbl)
            if spec is not None:
                self._seat_spec[seat] = spec

    def seat_label(self, seat: int) -> str | None:
        spec = self._seat_spec.get(seat)
        return spec[1] if spec else None

    def seat_summary(self) -> dict[int, str]:
        return {s: spec[1] for s, spec in self._seat_spec.items()}

    def choose_action(self, protocol_state, legal_mask: Sequence[bool]):
        raise NotImplementedError("HumanArchetypeLeaguePool requires choose_from_game")

    def choose_from_game(
        self,
        engine_state: GameState,
        recorder: PublicRecorder | None,
        actor: int,
        legal_actions: Sequence[Action],
    ) -> Action:
        spec = self._seat_spec.get(actor, self._roster[0])
        return self._instances[spec[0]].choose_from_game(engine_state, recorder, actor, legal_actions)
