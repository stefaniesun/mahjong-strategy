"""从 S2ProtocolState 提取算牌器推理特征(用于 s2.v4.encoder.v5)。

严格遵守 S2 铁律:
- 只使用玩家视角下的公开/已观测信息,绝不读取任何隐藏信息;
- 在观测退化(如 MidGameSnapshot / VisionNoise / 字段缺失)下保持维度恒定,
  并在无法守恒时安全降级为全 0 + unknown_flag=1.0,不抛异常。
"""
from __future__ import annotations

from dataclasses import dataclass

from assistant.counting import compute_counts, conservation_errors, run_capability
from assistant.danger import estimate_wall_expected, holding_caps, wait_shapes
from assistant.endgame_enum import enumerate_endgame_opponents
from assistant.known_holdings import swap_floors
from assistant.opponent_read import estimate_dealin_prob, read_all_opponents
from assistant.state import AssistantState, MeldView, PlayerView, SwapInfo, WinRecord
from assistant.tiles import SUIT_ORDER
from assistant.winner_inference import infer_winners
from state.protocol import ObservationStatus, ObservedValue, S2ProtocolState

_TILE_COUNT = 27

_PHASE_MAP = {
    "exchange": "swap_three",
    "dingque": "declare_void",
    "play": "play",
    "settlement": "finished",
}


_OPP_THREAT_WIDTH = 11  # per relative opponent (3 opponents -> 33 dims)


@dataclass(frozen=True)
class AssistantEncoderFeatures:
    winner_certain: tuple[float, ...]  # 27
    winner_expected: tuple[float, ...]  # 27
    wall_expected: tuple[float, ...]  # 27
    wall_certain: tuple[float, ...]  # 27
    opp_max_wait_prob: tuple[float, ...]  # 27
    run_capable: tuple[float, ...]  # 27
    swap_floor: tuple[float, ...]  # 27
    # v6 mid-game defense & opponent threat features
    tile_safe_all: tuple[float, ...]  # 27 (1.0 if 100% safe against all active opponents)
    tile_max_dealin_prob: tuple[float, ...]  # 27 (max calibrated deal-in prob across active opps)
    tile_total_dealin_prob: tuple[float, ...]  # 27 (1 - prod(1 - p_i), captures multi-ron/重赔 risk)
    opp_threats: tuple[float, ...]  # 33 (3 relative opps x 11 threat/tenpai/flush features)
    active_opp_ratio: float  # active opponents / 3.0
    available: bool
    confidence: float


def _empty_features(confidence: float = 0.0) -> AssistantEncoderFeatures:
    zeros = (0.0,) * _TILE_COUNT
    return AssistantEncoderFeatures(
        winner_certain=zeros,
        winner_expected=zeros,
        wall_expected=zeros,
        wall_certain=zeros,
        opp_max_wait_prob=zeros,
        run_capable=zeros,
        swap_floor=zeros,
        tile_safe_all=zeros,
        tile_max_dealin_prob=zeros,
        tile_total_dealin_prob=zeros,
        opp_threats=(0.0,) * (3 * _OPP_THREAT_WIDTH),
        active_opp_ratio=0.0,
        available=False,
        confidence=confidence,
    )


def _obs_val(item: object, default=None):
    if isinstance(item, ObservedValue):
        if item.status is ObservationStatus.UNKNOWN:
            return default, 0.0
        return item.value, float(item.confidence)
    return item, 1.0


def _build_assistant_state(state: S2ProtocolState) -> tuple[AssistantState | None, float]:
    if state.phase.status is ObservationStatus.UNKNOWN or state.phase.value is None:
        return None, 0.0
    phase = _PHASE_MAP.get(str(state.phase.value))
    if phase is None:
        return None, 0.0
    if state.facts.players.status is ObservationStatus.UNKNOWN or not state.facts.players.value:
        return None, 0.0
    if state.facts.wall_count.status is ObservationStatus.UNKNOWN or state.facts.wall_count.value is None:
        return None, 0.0

    persp = state.perspective_player
    min_conf = min(float(state.phase.confidence), float(state.facts.players.confidence), float(state.facts.wall_count.confidence))

    # 从 event_history 提取完整 discards / wins 信息(若可用)
    events_val, events_conf = _obs_val(state.facts.event_history, [])
    discards_by_seat: dict[int, list[str]] = {0: [], 1: [], 2: [], 3: []}
    win_events: dict[int, dict] = {}
    if isinstance(events_val, list):
        for ev in events_val:
            if not isinstance(ev, dict):
                continue
            etype = ev.get("type")
            seat = ev.get("player")
            if seat is None:
                seat = ev.get("seat")
            if seat is None or not (0 <= int(seat) < 4):
                continue
            seat = int(seat)
            if etype == "discard" and ev.get("tile"):
                discards_by_seat[seat].append(str(ev["tile"]))
            elif etype in ("win", "self_win", "rob_kong_win"):
                win_events[seat] = ev

    players_by_id: dict[int, PlayerView] = {}
    own_hand: tuple[str, ...] = ()
    for p in state.facts.players.value:
        pid = p.get("player_id")
        if pid is None or not (0 <= int(pid) < 4):
            return None, 0.0
        pid = int(pid)
        rel = p.get("relative_position")
        if rel == 0:
            persp = pid
            ch_val, ch_conf = _obs_val(p.get("concealed_hand"), None)
            if ch_val is None:
                return None, 0.0
            own_hand = tuple(str(t) for t in ch_val)
            min_conf = min(min_conf, ch_conf)

        melds_val, m_conf = _obs_val(p.get("melds"), [])
        rivers_val, r_conf = _obs_val(p.get("rivers"), [])
        void_val, v_conf = _obs_val(p.get("void_suit"), None)
        won_val, w_conf = _obs_val(p.get("won"), False)
        hc_val, h_conf = _obs_val(p.get("hand_count"), 0)
        min_conf = min(min_conf, m_conf, r_conf, v_conf, w_conf, h_conf)

        melds: list[MeldView] = []
        for m in melds_val or ():
            kind = "kong" if m.get("kind") == "kong" else "pong"
            tiles = m.get("tiles") or ()
            tile_str = str(m.get("tile") or (tiles[0] if tiles else ""))
            if not tile_str:
                return None, 0.0
            concealed = bool(kind == "kong" and not m.get("exposed", True))
            melds.append(MeldView(kind=kind, tile=tile_str, concealed=concealed, from_seat=m.get("from_player")))

        river_tup = tuple(str(t) for t in (rivers_val or ()))
        disc_tup = tuple(discards_by_seat[pid]) if discards_by_seat[pid] else river_tup
        hidden_cnt = 0 if rel == 0 else int(hc_val or 0)
        if bool(won_val) and rel != 0:
            hidden_cnt = max(0, 13 - 3 * len(melds))

        players_by_id[pid] = PlayerView(
            seat=pid,
            melds=tuple(melds),
            river=river_tup,
            discards=disc_tup,
            void_suit=str(void_val) if void_val else None,
            won=bool(won_val),
            hidden_count=hidden_cnt,
        )

    if len(players_by_id) != 4:
        return None, 0.0
    ordered_players = tuple(players_by_id[s] for s in range(4))

    # 重建 wins 记录
    rev_wins, rw_conf = _obs_val(state.facts.revealed_win_hands, {})
    wins: list[WinRecord] = []
    for s in range(4):
        if not ordered_players[s].won:
            continue
        w_ev = win_events.get(s)
        r_tiles = (rev_wins or {}).get(s) or (rev_wins or {}).get(str(s))
        tile_str = str(r_tiles[0]) if r_tiles else (str(w_ev["tile"]) if w_ev and w_ev.get("tile") else None)
        if w_ev is not None:
            etype = w_ev.get("type")
            wins.append(
                WinRecord(
                    seat=s,
                    tile=tile_str,
                    self_draw=(etype == "self_win"),
                    from_seat=w_ev.get("from_player") or w_ev.get("from"),
                    robbing_kong=(etype == "rob_kong_win"),
                )
            )
        else:
            # 无详细事件日志时, 默认按点炮处理(若不守恒会在下一步被 conservation_errors 安全拦截)
            wins.append(WinRecord(seat=s, tile=tile_str, self_draw=False))

    # 换牌记录
    swap_info = None
    swap_dir = None
    ex_val, _ = _obs_val(state.facts.exchange_tracking, None)
    if isinstance(ex_val, dict):
        swap_dir = ex_val.get("swap_direction")
        own_out = ex_val.get("own_swap_out")
        if own_out and swap_dir in (1, 2, 3):
            swap_info = SwapInfo(given=tuple(str(t) for t in own_out), given_to=(persp - int(swap_dir)) % 4)

    cur_p = state.current_player.value if state.current_player.status is not ObservationStatus.UNKNOWN and state.current_player.value is not None else persp
    ast = AssistantState(
        perspective=persp,
        phase=phase,
        own_hand=own_hand,
        players=ordered_players,
        wins=tuple(wins),
        wall_count=int(state.facts.wall_count.value),
        current_player=int(cur_p),
        swap=swap_info,
        swap_direction=int(swap_dir) if swap_dir in (1, 2, 3) else None,
    )
    return ast, min(min_conf, events_conf if isinstance(events_val, list) else 1.0)


def extract_assistant_features(state: S2ProtocolState) -> AssistantEncoderFeatures:
    """从 S2ProtocolState 提取算牌器 7 组特征; 非 play 阶段或观测不守恒时安全降级。"""
    ast, conf = _build_assistant_state(state)
    if ast is None or ast.phase != "play":
        return _empty_features(confidence=0.0)
    if conservation_errors(ast):
        return _empty_features(confidence=0.0)

    counts = compute_counts(ast)
    floors = swap_floors(ast)
    winners = infer_winners(ast, counts, floors=floors)
    opp_reads = read_all_opponents(ast, floors)
    enums = enumerate_endgame_opponents(ast, counts, winners, floors, opp_reads)
    wall_exp, winner_exp, _ = estimate_wall_expected(
        ast, counts, winners, floors, opp_reads=opp_reads, endgame_enums=enums
    )

    certain_locked = [sum(inf.certain[t] for inf in winners) for t in range(_TILE_COUNT)]
    swap_locked = [0] * _TILE_COUNT
    for fl in floors.values():
        for t, c in enumerate(fl):
            swap_locked[t] += c
    eff_row = [max(0, counts.unseen[t] - certain_locked[t] - swap_locked[t]) for t in range(_TILE_COUNT)]
    can_run = run_capability(eff_row)

    wall_certain = [0] * _TILE_COUNT
    for t in range(_TILE_COUNT):
        if eff_row[t] <= 0 or (winner_exp[t] - certain_locked[t]) > 1e-6:
            continue
        suit = SUIT_ORDER[t // 9]
        if not any(p.seat != ast.perspective and not p.won and p.void_suit != suit for p in ast.players):
            wall_certain[t] = eff_row[t]

    opp_max_wait = [0.0] * _TILE_COUNT
    for em in enums.values():
        for t in range(_TILE_COUNT):
            if em.exact_wait_prob[t] > opp_max_wait[t]:
                opp_max_wait[t] = float(em.exact_wait_prob[t])

    # v6 中盘防守与对手威胁特征 (每张牌 100% 安全 / 最大点炮率 / 联合多响风险 + 三家听牌/清一色/碰碰胡预警)
    active_opps = [p for p in ast.players if p.seat != ast.perspective and not p.won]
    caps_by_seat = {p.seat: holding_caps(ast, counts, winners, p, floors) for p in active_opps}

    tile_safe_all = [1.0] * _TILE_COUNT
    tile_max_dealin = [0.0] * _TILE_COUNT
    tile_no_dealin_prod = [1.0] * _TILE_COUNT

    for p in active_opps:
        seat = p.seat
        oread = opp_reads.get(seat)
        if oread is None or oread.holds_known_void:
            continue
        caps = caps_by_seat[seat]
        em = enums.get(seat)
        for t in range(_TILE_COUNT):
            # 100% 安全判定: 缺门 / 已知手握缺门牌 / 全部等待形状上限为 0
            if p.void_suit is not None and SUIT_ORDER[t // 9] == p.void_suit:
                continue
            possible_shape = False
            for _, req in wait_shapes(t):
                if all(caps[r] > 0 for r in req):
                    possible_shape = True
                    break
            if not possible_shape:
                continue

            # 该张牌对 seat 非 100% 安全
            tile_safe_all[t] = 0.0
            if em is not None:
                p_deal = float(em.exact_wait_prob[t])
            else:
                p_deal, _ = estimate_dealin_prob(t, oread, counts, [])
            p_deal = min(1.0, max(0.0, p_deal))
            if p_deal > tile_max_dealin[t]:
                tile_max_dealin[t] = p_deal
            tile_no_dealin_prod[t] *= (1.0 - p_deal)

    tile_total_dealin = [min(1.0, max(0.0, 1.0 - prod)) for prod in tile_no_dealin_prod]

    opp_threats: list[float] = []
    for rel in (1, 2, 3):
        seat = (ast.perspective + rel) % 4
        p = ast.players[seat]
        oread = opp_reads.get(seat)
        if p.won or oread is None:
            opp_threats.extend([0.0] * _OPP_THREAT_WIDTH)
            continue
        fl_w = (1.0 if oread.flush_level == "strong" else 0.5) if oread.flush_suit == "W" else 0.0
        fl_t = (1.0 if oread.flush_level == "strong" else 0.5) if oread.flush_suit == "T" else 0.0
        fl_b = (1.0 if oread.flush_level == "strong" else 0.5) if oread.flush_suit == "B" else 0.0
        opp_threats.extend(
            [
                1.0,
                min(1.0, max(0.0, float(oread.tenpai_prob))),
                1.0 if oread.holds_known_void else 0.0,
                fl_w,
                fl_t,
                fl_b,
                1.0 if oread.toitoi_alert else 0.0,
                1.0 if oread.early_mid_alert else 0.0,
                min(1.0, float(oread.n_melds) / 4.0),
                min(1.0, float(oread.n_kongs) / 4.0),
                min(1.0, float(oread.trailing_tsumogiri) / 6.0),
            ]
        )

    def _norm4(arr) -> tuple[float, ...]:
        return tuple(min(1.0, max(0.0, float(x) / 4.0)) for x in arr)

    return AssistantEncoderFeatures(
        winner_certain=_norm4(certain_locked),
        winner_expected=_norm4(winner_exp),
        wall_expected=_norm4(wall_exp),
        wall_certain=_norm4(wall_certain),
        opp_max_wait_prob=tuple(min(1.0, max(0.0, x)) for x in opp_max_wait),
        run_capable=tuple(1.0 if flag else 0.0 for flag in can_run),
        swap_floor=_norm4(swap_locked),
        tile_safe_all=tuple(tile_safe_all),
        tile_max_dealin_prob=tuple(tile_max_dealin),
        tile_total_dealin_prob=tuple(tile_total_dealin),
        opp_threats=tuple(opp_threats),
        active_opp_ratio=min(1.0, len(active_opps) / 3.0),
        available=True,
        confidence=max(0.0, min(1.0, conf)),
    )
