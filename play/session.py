"""人机对局:你坐 0 号位,另外三家由 AI 打;每次轮到你做决定时附上辅助器报告。

推进顺序与 assistant/driver.py、learning/eval/arena.py 一致。发给前端的只有你这个视角能看到的信息,
牌局结束后才摊开所有人的手牌。
"""
from __future__ import annotations

import json
import random
import re
import time
from collections.abc import Sequence
from pathlib import Path
from dataclasses import asdict
from typing import Any

from engine.actions import Action, ActionKind
from engine.game import Game
from engine.gang import GangKind
from engine.meld import MeldKind
from engine.tiles import Suit, Tile, parse_tile, tile_to_str
from policies.base_policy import BasePolicy
from policies.decision_boundary import choose_policy_action

from assistant.adapters.from_engine import build_state
from assistant.analyzer import analyze
from assistant.own_hand import fast_shanten_hand, fast_useful_indices
from assistant.recorder import PublicRecorder
from assistant.tiles import label, seat_name, suit_label
from assistant.zoo import clear_all_zoo_caches
from engine.tiles import SUITS

HUMAN = 0
FEEDBACK_INBOX = Path(__file__).resolve().parents[1] / "outputs" / "play" / "feedback_inbox.jsonl"
DECISION_LOG = Path(__file__).resolve().parents[1] / "outputs" / "play" / "decisions.jsonl"
TACT_RE = re.compile(r"^(碰|明杠|暗杠|补杠)([^\[]+)\[([^\]]+)\]:?(.*)$")
KONG_NAMES = {GangKind.CONCEALED: "暗杠", GangKind.EXPOSED: "直明杠", GangKind.ADDED: "补杠"}
SUIT_BY_VALUE = {suit.value: suit for suit in Suit}


def action_to_dict(action: Action) -> dict[str, Any]:
    return {
        "kind": action.kind.value,
        "tiles": [tile_to_str(t) for t in action.tiles],
        "tile": None if action.tile is None else tile_to_str(action.tile),
        "suit": None if action.suit is None else action.suit.value,
        "kong_kind": None if action.kong_kind is None else action.kong_kind.value,
    }


def action_from_dict(data: dict[str, Any]) -> Action:
    return Action(
        ActionKind(data["kind"]),
        tiles=tuple(parse_tile(t) for t in data.get("tiles") or ()),
        tile=None if data.get("tile") is None else parse_tile(data["tile"]),
        suit=None if data.get("suit") is None else SUIT_BY_VALUE[data["suit"]],
        kong_kind=None if data.get("kong_kind") is None else GangKind(data["kong_kind"]),
    )


def button_label(action: Action, last_drawn: Tile | None = None) -> str:
    kind = action.kind
    if kind is ActionKind.PONG:
        return "碰"
    if kind is ActionKind.KONG:
        immediate = action.kong_kind is GangKind.ADDED and last_drawn == action.tile
        name = "明杠" if immediate else KONG_NAMES.get(action.kong_kind, "杠")
        return f"{name} {label(tile_to_str(action.tile))}"
    if kind is ActionKind.WIN:
        return "胡"
    if kind is ActionKind.SELF_WIN:
        return "自摸"
    if kind is ActionKind.ROB_KONG_WIN:
        return "抢杠胡"
    if kind is ActionKind.PASS:
        return "过"
    return kind.value


def next_actor(game: Game) -> int | None:
    """下一个该行动的玩家;牌局结束返回 None。"""
    state = game.state
    if state is None or state.finished:
        return None
    if state.phase == "swap_three":
        return next(p for p in range(4) if state.swap_choices[p] is None)
    if state.phase == "declare_void":
        return next(p for p in range(4) if state.void_suits[p] is None)
    if state.pending_rob_kong is not None:
        return state.pending_rob_kong.winners[0]
    if state.pending_discard is not None:
        if state.pending_winners:
            return state.pending_winners[0]
        discarder = state.pending_discard.discarder
        for offset in range(1, 4):
            player = (discarder + offset) % 4
            if not state.won[player] and player not in state.pending_passers:
                return player
        raise RuntimeError("pending discard has no responder")
    return state.current_player


class HandLog:
    """一局的完整记录:种子、庄家和按顺序的每一步,足以原样复现牌局。"""

    def __init__(self, seed: int, dealer: int) -> None:
        self.seed = seed
        self.dealer = dealer
        self.steps: list[dict[str, Any]] = []

    def to_dict(self) -> dict[str, Any]:
        return {"seed": self.seed, "dealer": self.dealer, "steps": list(self.steps)}


def replay_hand(seed: int, dealer: int, steps: Sequence[dict[str, Any]]) -> tuple[Game, PublicRecorder]:
    """按记录把牌局重放到记录末尾,用于复现标记的局面。"""
    game = Game(seed=seed, dealer=dealer)
    game.reset()
    recorder = PublicRecorder(game)
    for step in steps:
        recorder.step(step["player"], action_from_dict(step["action"]))
    return game, recorder


class GameSession:
    def __init__(
        self,
        ai: BasePolicy,
        *,
        ai_name: str,
        log_dir: Path,
        rng_seed: int | None = None,
        v7_advisor: Any | None = None,
    ) -> None:
        self.ai = ai
        self.ai_name = ai_name
        self.v7_advisor = v7_advisor
        self.rng = random.Random(rng_seed)
        self.log_dir = log_dir
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.totals = [0, 0, 0, 0]
        self.hand_no = 0
        self.dealer = 0
        self.history: list[dict[str, Any]] = []
        self.new_hand()

    # ---- 牌局推进 ----

    def new_hand(self, seed: int | None = None) -> None:
        if getattr(self, "game", None) is not None and self.game.state.next_dealer is not None:
            self.dealer = self.game.state.next_dealer
        self.hand_no += 1
        self.seed = seed if seed is not None else self.rng.randrange(1, 2**31)
        if hasattr(self.ai, "assign_hand_seats"):
            self.ai.assign_hand_seats(self.rng, self.seed)
        clear_all_zoo_caches()
        self.game = Game(seed=self.seed, dealer=self.dealer)
        self.game.reset()
        self.recorder = PublicRecorder(self.game)
        self.log = HandLog(self.seed, self.dealer)
        self.events: list[dict[str, Any]] = []
        self.settled = False
        self._report_cache: tuple[int, dict | None] | None = None

    def restore(self, payload: dict[str, Any]) -> None:
        """把会话恢复到已记录的局面:重启服务后接着打同一局。"""
        replay = payload["replay"]
        seed = int(replay["seed"])
        dealer = int(replay["dealer"])
        steps = list(replay.get("steps") or [])
        labels = {int(k): str(v) for k, v in (payload.get("seat_models") or {}).items()}
        if labels and hasattr(self.ai, "force_seat_labels"):
            self.ai.force_seat_labels(labels)
        elif hasattr(self.ai, "assign_hand_seats"):
            self.ai.assign_hand_seats(self.rng, seed)
        clear_all_zoo_caches()
        self.seed = seed
        self.dealer = dealer
        self.hand_no = int(payload.get("hand_no") or 1)
        self.totals = list(payload.get("totals") or [0, 0, 0, 0])
        self.history = list(payload.get("history") or [])
        self.game = Game(seed=seed, dealer=dealer)
        self.game.reset()
        self.recorder = PublicRecorder(self.game)
        self.log = HandLog(seed, dealer)
        for step in steps:
            player = int(step["player"])
            action = action_from_dict(step["action"])
            while (
                self.state.reconsidered_winners
                and next_actor(self.game) in self.state.reconsidered_winners
                and next_actor(self.game) != player
            ):
                rec_p = next_actor(self.game)
                assert rec_p is not None
                pass_act = Action(ActionKind.PASS)
                self.recorder.step(rec_p, pass_act)
                self.log.steps.append({"player": rec_p, "action": action_to_dict(pass_act)})
            self.recorder.step(player, action)
            self.log.steps.append({"player": player, "action": action_to_dict(action)})
        self.events = []
        self.settled = False
        self._report_cache = None
        if self.state.finished and not self.settled:
            self._settle()
            # 存档里的 totals/history 已经包含这一局的结果, _settle() 会再加一遍 -> 这里回滚,
            # 否则"打完一局再重启"会把这局的分数重复记一次(实测 8,-9,3,-2 -> 10,-13,3,0)。
            if payload.get("totals"):
                self.totals = list(payload["totals"])
            if payload.get("history"):
                self.history = list(payload["history"])

    @property
    def state(self):
        return self.game.state

    def human_legal(self) -> list[Action]:
        return self.game.legal_actions(HUMAN) if next_actor(self.game) == HUMAN else []

    def waiting_for_human(self) -> bool:
        return len(self.human_legal()) > 1

    def _step(self, player: int, action: Action) -> None:
        last_drawn = self.state.last_drawn[player]
        self.recorder.step(player, action)
        self.log.steps.append({"player": player, "action": action_to_dict(action)})
        event = self._event(player, action, last_drawn)
        if event is not None:
            self.events.append(event)
        if self.state.finished and not self.settled:
            self._settle()

    def _event(self, player: int, action: Action, last_drawn: Tile | None) -> dict[str, Any] | None:
        kind = action.kind
        name = seat_name(player, HUMAN)
        tile = None if action.tile is None else tile_to_str(action.tile)
        if kind is ActionKind.PASS:
            return None
        if kind is ActionKind.SWAP_THREE:
            text = f"{name}选好了换出的三张" if player != HUMAN else "你换出 " + "、".join(label(tile_to_str(t)) for t in action.tiles)
        elif kind is ActionKind.DECLARE_VOID:
            text = f"{name}定缺好了" if player != HUMAN else f"你定缺 {suit_label(action.suit.value)}"
        elif kind is ActionKind.DISCARD:
            text = f"{name}打出 {label(tile)}"
        elif kind is ActionKind.PONG:
            text = f"{name}碰 {label(tile)}"
        elif kind is ActionKind.KONG:
            hidden = action.kong_kind is GangKind.CONCEALED and player != HUMAN
            text = f"{name}暗杠" if hidden else name + button_label(action, last_drawn)
        elif kind in (ActionKind.WIN, ActionKind.SELF_WIN, ActionKind.ROB_KONG_WIN):
            record = self.state.win_records[player]
            tile = None if record is None or record.tile is None else tile_to_str(record.tile)
            how = {ActionKind.WIN: "胡", ActionKind.SELF_WIN: "自摸", ActionKind.ROB_KONG_WIN: "抢杠胡"}[kind]
            text = f"{name}{how}" + (f" {label(tile)}" if tile else "")
        else:
            text = f"{name} {kind.value}"
        return {"seat": player, "kind": kind.value, "tile": tile, "text": text, "n": len(self.log.steps)}

    def advance(self, max_steps: int = 400) -> list[dict[str, Any]]:
        """让 AI(以及你只有一个选项时的自动"过")往前走,直到出现一个看得见的动作、轮到你做决定或牌局结束。"""
        before = len(self.events)
        for _ in range(max_steps):
            actor = next_actor(self.game)
            if actor is None:
                break
            if actor == HUMAN:
                legal = self.game.legal_actions(HUMAN)
                if len(legal) > 1:
                    break
                self._step(HUMAN, legal[0])
            else:
                if hasattr(self.ai, "choose_from_game"):
                    action = self.ai.choose_from_game(
                        self.state, self.recorder, actor, self.game.legal_actions(actor)
                    )
                    self._step(actor, action)
                else:
                    decision = choose_policy_action(self.state, actor, self.ai)
                    self._step(actor, decision.action)
            if len(self.events) > before:
                break
        return self.events[before:]

    def act(self, payload: dict[str, Any]) -> list[dict[str, Any]]:
        legal = self.human_legal()
        if len(legal) <= 1:
            raise ValueError("现在不需要你做决定")
        action = self._match(payload, legal)
        before = len(self.events)
        self._log_decision(action)
        self._step(HUMAN, action)
        return self.events[before:]

    # ---- 人机决策分歧自动记录(每次由你亲手做的决定都会写一行) ----

    def _advice_for(self, action: Action) -> dict[str, Any]:
        """把辅助器对当前局面的建议整理成可比对的结构:弃牌给 EV 排序,碰杠给参谋判断。"""
        report = self.report()
        if not report:
            return {}
        own = report.get("own_info") or {}
        if action.kind is ActionKind.DISCARD and own.get("mode") == "discard":
            options = own.get("discard_v2_options") or own.get("candidates") or []
            if not options:
                return {}
            order = own.get("order_by_ev") or [c["tile"] for c in options]
            tile = label(tile_to_str(action.tile))
            best = options[0]
            chosen = next((o for o in options if o["tile"] == tile), None)
            advice: dict[str, Any] = {
                "type": "discard",
                "pick": own.get("discard_v2_pick") or best["tile"],
                "rank": order.index(tile) + 1 if tile in order else None,
                "candidates": len(order),
            }
            if chosen is not None:
                advice["peak_ev"] = round(float(best.get("ev_score") or 0.0), 3)
                advice["chosen_ev"] = round(float(chosen.get("ev_score") or 0.0), 3)
                advice["ev_gap"] = round(advice["peak_ev"] - advice["chosen_ev"], 3)
            advice["top"] = [
                {
                    "tile": o["tile"],
                    "ev": round(float(o.get("ev_score") or 0.0), 3),
                    "offense": round(float(o.get("ev_offense") or 0.0), 3),
                    "fan": round(float(o.get("ev_fan") or 0.0), 3),
                    "defense": round(float(o.get("ev_defense") or 0.0), 3),
                    "shanten": o.get("shanten_after"),
                    "live": o.get("live"),
                    "reason": o.get("ev_reason"),
                }
                for o in options[:4]
            ]
            return advice
        verdicts = []
        for finding in (report.get("sections") or {}).get("alerts") or ():
            m = TACT_RE.match(str(finding.get("title") or ""))
            if not m:
                continue
            verdicts.append(
                {
                    "act": m.group(1),
                    "tile": m.group(2).strip(),
                    "verdict": m.group(3),
                    "detail": m.group(4).strip(),
                }
            )
        return {"type": action.kind.value, "verdicts": verdicts} if verdicts else {}

    def _log_decision(self, action: Action) -> None:
        try:
            advice = self._advice_for(action)
        except Exception:
            return
        if not advice:
            return
        state = self.state
        void = state.void_suits[HUMAN]
        counts: dict[str, int] = {}
        for t in state.hands[HUMAN].tiles():
            tile_label = label(tile_to_str(t))
            counts[tile_label] = counts.get(tile_label, 0) + 1
        entry = {
            "time": time.strftime("%Y-%m-%d %H:%M:%S"),
            "hand_no": self.hand_no,
            "seed": self.seed,
            "step": len(self.log.steps),
            "wall": len(state.wall),
            "void": void.value if void is not None else None,
            "hand": " ".join(f"{k}×{v}" if v > 1 else k for k, v in counts.items()),
            "action": {
                "kind": action.kind.value,
                "tile": None if action.tile is None else label(tile_to_str(action.tile)),
            },
            "advice": advice,
        }
        if advice.get("type") == "discard":
            entry["agree"] = advice.get("pick") == entry["action"]["tile"]
        line = json.dumps(entry, ensure_ascii=False) + "\n"
        with (self.log_dir / "decisions.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(line)
        DECISION_LOG.parent.mkdir(parents=True, exist_ok=True)
        with DECISION_LOG.open("a", encoding="utf-8") as fh:
            fh.write(line)

    def _match(self, payload: dict[str, Any], legal: list[Action]) -> Action:
        if "index" in payload:
            index = int(payload["index"])
            if not 0 <= index < len(legal):
                raise ValueError("动作编号无效")
            return legal[index]
        kind = ActionKind(payload["kind"])
        if kind is ActionKind.SWAP_THREE:
            wanted = sorted(parse_tile(t).index for t in payload.get("tiles") or ())
            for action in legal:
                if action.kind is kind and sorted(t.index for t in action.tiles) == wanted:
                    return action
            raise ValueError("换三张必须是同一花色的三张手牌")
        candidate = action_from_dict(payload)
        if candidate not in legal:
            raise ValueError("这个动作现在不合法")
        return candidate

    def _settle(self) -> None:
        self.settled = True
        for seat in range(4):
            self.totals[seat] += self.state.scores[seat]
        path = self.log_dir / f"hand{self.hand_no:03d}_seed{self.seed}.json"
        record = self.log.to_dict() | {
            "hand_no": self.hand_no,
            "scores": list(self.state.scores),
            "ai": self.ai_name,
            "rules": asdict(self.game.config),
        }
        path.write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
        self.history.append({"hand_no": self.hand_no, "scores": list(self.state.scores)})

    # ---- 辅助器与标记 ----

    def report(self) -> dict[str, Any] | None:
        n = len(self.log.steps)
        if self._report_cache is not None and self._report_cache[0] == n:
            return self._report_cache[1]
        result = None
        if not self.state.finished:
            result = analyze(build_state(self.state, self.recorder, HUMAN)).to_dict()
            if self.v7_advisor is not None:
                legal = self.human_legal()
                if len(legal) > 1:
                    try:
                        result["v7_ai"] = self.v7_advisor.advise_from_game(
                            self.state, self.recorder, HUMAN, legal, top_k=3
                        )
                    except Exception:
                        pass
        self._report_cache = (n, result)
        return result

    def _ground_truth_snapshot(self) -> dict[str, Any]:
        """仅写入后台反馈日志(绝不发给对局前端), 便于复盘时对照真实三家暗牌与真听口诊断辅助器盲区。"""
        st = self.state
        opps = []
        for s in range(1, 4):
            h = st.hands[s]
            vs = st.void_suits[s]
            vidx = SUITS.index(vs) if vs is not None else None
            sh = fast_shanten_hand(h.counts, len(h.melds), vidx) if st.phase == "play" and not st.won[s] else None
            waits = [label(w) for w in fast_useful_indices(h.counts, len(h.melds), vidx, 0)] if sh == 0 else []
            opps.append(
                {
                    "seat": s,
                    "name": seat_name(s, HUMAN),
                    "ai_model": self.ai.seat_label(s) if hasattr(self.ai, "seat_label") else self.ai_name,
                    "void": vs.value if vs is not None else None,
                    "won": bool(st.won[s]),
                    "shanten": sh,
                    "waits": waits,
                    "hand": [tile_to_str(t) for t in sorted(h.tiles(), key=lambda x: x.index)],
                    "score": int(st.scores[s]),
                }
            )
        return {"wall_count": len(st.wall), "opponents": opps}

    def mark(self, note: str, *, tag: str = "", expected_action: str = "") -> dict[str, Any]:
        seat_models = self.ai.seat_summary() if hasattr(self.ai, "seat_summary") else {1: self.ai_name, 2: self.ai_name, 3: self.ai_name}
        entry = {
            "time": time.strftime("%Y-%m-%d %H:%M:%S"),
            "hand_no": self.hand_no,
            "seed": self.seed,
            "step": len(self.log.steps),
            "phase": self.state.phase,
            "wall": len(self.state.wall),
            "tag": tag,
            "expected_action": expected_action,
            "note": note,
            "seat_models": seat_models,
            "replay": self.log.to_dict(),
            "view": self.view(include_report=False),
            "report": self.report(),
            "ground_truth": self._ground_truth_snapshot(),
        }
        line = json.dumps(entry, ensure_ascii=False) + "\n"
        with (self.log_dir / "marks.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(line)
        FEEDBACK_INBOX.parent.mkdir(parents=True, exist_ok=True)
        with FEEDBACK_INBOX.open("a", encoding="utf-8") as fh:
            fh.write(line)
        inbox_count = sum(1 for _ in FEEDBACK_INBOX.open(encoding="utf-8"))
        return {"ok": True, "count": sum(1 for _ in (self.log_dir / "marks.jsonl").open(encoding="utf-8")), "inbox_count": inbox_count}

    # ---- 发给前端的视图(只含你能看到的信息) ----

    def view(self, include_report: bool = True) -> dict[str, Any]:
        state = self.state
        finished = state.finished
        actor = next_actor(self.game)
        legal = self.human_legal()
        report_data = self.report() if (include_report and (len(legal) > 1 or state.phase == "play")) else None
        inferred_by_seat: dict[int, list[str]] = {}
        if not finished and state.phase == "play" and report_data is not None:
            for w_item in report_data.get("winners") or ():
                s = w_item.get("seat")
                codes: list[str] = []
                for ct in w_item.get("certain_tiles") or ():
                    codes.extend([ct["code"]] * int(ct.get("count", 1)))
                if codes:
                    inferred_by_seat[s] = codes
        seats = [self._seat_view(seat, finished, inferred_by_seat.get(seat)) for seat in range(4)]

        hand = [tile_to_str(t) for t in state.hands[HUMAN].tiles()]
        drawn = None
        if (
            state.phase == "play"
            and actor == HUMAN
            and state.pending_discard is None
            and state.pending_rob_kong is None
            and self.recorder.drew_since_meld[HUMAN]
            and self.recorder.last_drawn[HUMAN] in hand
        ):
            drawn = self.recorder.last_drawn[HUMAN]
            hand.remove(drawn)

        pending = None
        if state.pending_discard is not None:
            pending = {
                "seat": state.pending_discard.discarder,
                "tile": tile_to_str(state.pending_discard.tile),
                "winners_done": list(state.pending_discard_winners_done),
                "reconsider": HUMAN in state.reconsidered_winners,
            }
        elif state.pending_rob_kong is not None:
            pending = {
                "seat": state.pending_rob_kong.kong_player,
                "tile": tile_to_str(state.pending_rob_kong.tile),
                "rob": True,
                "winners_done": list(state.pending_rob_kong.robbers),
                "reconsider": False,
            }

        decision = None
        if len(legal) > 1:
            decision = {
                "phase": state.phase,
                "discard": sorted({tile_to_str(a.tile) for a in legal if a.kind is ActionKind.DISCARD}),
                "buttons": [
                    {"index": i, "label": button_label(a, state.last_drawn[HUMAN]), "kind": a.kind.value}
                    for i, a in enumerate(legal)
                    if a.kind not in (ActionKind.DISCARD, ActionKind.SWAP_THREE, ActionKind.DECLARE_VOID)
                ],
                "swap": any(a.kind is ActionKind.SWAP_THREE for a in legal),
                "void": [a.suit.value for a in legal if a.kind is ActionKind.DECLARE_VOID],
            }

        swap_info = None
        if state.phase != "swap_three" and state.swap_choices[HUMAN] is not None:
            giver_to = (HUMAN - state.swap_direction) % 4
            received_from = next(p for p in range(4) if (p - state.swap_direction) % 4 == HUMAN)
            swap_info = {
                "given": [tile_to_str(t) for t in state.swap_choices[HUMAN]],
                "given_to": giver_to,
                "received": [tile_to_str(t) for t in state.swap_choices[received_from]],
                "received_from": received_from,
            }

        result = {
            "hand_no": self.hand_no,
            "seed": self.seed,
            "ai_name": self.ai_name,
            "rules": {"max_fan": self.game.config.max_fan, "self_draw_mode": self.game.config.self_draw_mode},
            "phase": state.phase,
            "finished": finished,
            "dealer": state.dealer,
            "wall": len(state.wall),
            "dice": list(state.dice) if state.dice else None,
            "swap_direction": state.swap_direction,
            "current": actor,
            "seats": seats,
            "hand": hand,
            "drawn": drawn,
            "pending": pending,
            "decision": decision,
            "swap_info": swap_info,
            "events": self.events[-40:],
            "totals": list(self.totals),
            "history": self.history[-20:],
        }
        if include_report:
            result["report"] = report_data
        return result

    def _seat_view(self, seat: int, finished: bool, inferred_certain: list[str] | None = None) -> dict[str, Any]:
        state = self.state
        hand = state.hands[seat]
        record = state.win_records[seat]
        reveal = finished or seat == HUMAN
        melds = []
        for meld in hand.melds:
            concealed = meld.kind is MeldKind.KONG and not meld.exposed
            melds.append({"kind": "pong" if meld.kind is MeldKind.PONG else "kong", "tile": tile_to_str(meld.tiles[0]), "concealed": concealed})
        win = None
        if state.won[seat] and record is not None:
            win = {
                "tile": None if record.tile is None else tile_to_str(record.tile),
                "how": {"discard": "胡", "self_draw": "自摸", "rob_kong": "抢杠胡"}[record.kind],
                "from": record.from_player,
                "order": state.win_order.index(seat) + 1,
            }
        known_tiles: list[str] = []
        if not finished and seat != HUMAN and state.phase != "swap_three" and state.swap_choices[HUMAN] is not None:
            giver_to = (HUMAN - state.swap_direction) % 4
            if seat == giver_to:
                # 严格扣除对方已打出、已碰/杠从手牌拿出、以及被抢杠胡的牌(与 assistant.known_holdings.swap_floors 完全一致)
                rem_known: dict[str, int] = {}
                for t in state.swap_choices[HUMAN]:
                    code = tile_to_str(t)
                    rem_known[code] = rem_known.get(code, 0) + 1
                for code in self.recorder.discards[seat]:
                    if rem_known.get(code, 0) > 0:
                        rem_known[code] -= 1
                for meld in hand.melds:
                    code = tile_to_str(meld.tiles[0])
                    if rem_known.get(code, 0) > 0:
                        used = 2 if meld.kind is MeldKind.PONG else (4 if not meld.exposed else 3)
                        rem_known[code] = max(0, rem_known[code] - used)
                for w in self.recorder.wins:
                    if w.robbing_kong and w.from_seat == seat and w.tile is not None:
                        if rem_known.get(w.tile, 0) > 0:
                            rem_known[w.tile] -= 1
                for t in state.swap_choices[HUMAN]:
                    code = tile_to_str(t)
                    if rem_known.get(code, 0) > 0:
                        known_tiles.append(code)
                        rem_known[code] -= 1
        inferred_tiles: list[str] = []
        if not finished and seat != HUMAN and inferred_certain:
            # 扣除已展示在 known_tiles(换牌已知)里的同牌，避免重复展示
            known_counts: dict[str, int] = {}
            for code in known_tiles:
                known_counts[code] = known_counts.get(code, 0) + 1
            for code in inferred_certain:
                if known_counts.get(code, 0) > 0:
                    known_counts[code] -= 1
                else:
                    inferred_tiles.append(code)
        hidden = max(0, hand.size - len(known_tiles) - len(inferred_tiles))
        if win is not None and win["tile"] is not None and record.kind == "self_draw":
            hidden = max(0, hidden - 1)  # 自摸的那张亮在外面
        void = state.void_suits[seat]
        show_void = seat == HUMAN or state.phase in ("play", "finished")
        return {
            "seat": seat,
            "name": seat_name(seat, HUMAN),
            "is_ai": seat != HUMAN,
            "ai_tag": self.ai.seat_label(seat) if (finished and seat != HUMAN and hasattr(self.ai, "seat_label")) else None,
            "void": void.value if void is not None and show_void else None,
            "hidden": hidden,
            "known_tiles": known_tiles,
            "inferred_tiles": inferred_tiles,
            "melds": melds,
            "river": [tile_to_str(t) for t in state.rivers[seat]],
            "won": state.won[seat],
            "win": win,
            "score": state.scores[seat] if finished else 0,
            "total": (self.totals[seat] + (0 if self.settled else state.scores[seat])) if finished else self.totals[seat],
            "hand": [tile_to_str(t) for t in hand.tiles()] if reveal else None,
        }
