"""中盘攻防一体弃牌综合评估引擎 (discard_v2)。

融合辅助器全部底层高精度信号(均已在真实对局上校准验证):
1. 真实有效进张(已扣除已胡者必有暗牌, 防假进张/假死听);
2. 听牌期真实番数与点数期望(ron_score + 自摸期望), 解决“1番4张 vs 3番3张”的科学权衡;
3. 未听牌期大番路线潜力(清一色 / 七对 / 带根暗刻)与留牌好型质量;
4. 基于 opponent_read 校准点炮概率(ECE=0.0022)与对手大牌番数估计的期望放炮代价;
5. 残局(牌墙 <= 18 张)查叫与杠钱退税保底加权(听牌保叫 / 远向听果断弃胡止损);
6. 提供与 swap_v2 / void_v3 一致的受控 Softmax 抽样接口, 供后续 AI 陪练与强化学习数据生成使用。
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Sequence

from engine.hand import Hand
from engine.meld import Meld, MeldKind
from engine.tiles import SUITS, Suit

import assistant.counting as counting
from assistant.counting import TileCounts, p_draw_any, wait_mass, wall_backed_count
from assistant.opponent_read import OpponentRead
from assistant.own_hand import fast_shanten_hand, fast_useful_indices, my_remaining_draws
from assistant.state import AssistantState
from assistant.tiles import from_label, rank_of, suit_of, tidx
from assistant.flush_odds import p_flush_tenpai


@dataclass(frozen=True)
class DiscardV2Config:
    w_shanten: float = 2.60        # 每少 1 步向听的进攻基础价值
    w_live_log: float = 0.72       # 未听牌期有效进张对数收益 (自然递减)
    w_good_wait_1sh: float = 0.28  # 1向听摸入有效张后听牌宽度的对数期望(偏爱两面好型、避边嵌死口)
    w_good_wait_2sh: float = 0.26  # 2向听二步牌效前瞻: 摸入有效张后进入1向听的平均进张宽度(3批6400副强桌配对全正, 两批4800副OOS +46分, W:L=45:33, 爆分-6)
    w_pong_speedup: float = 0.14   # 四川血战可碰对子三家提速进张红利
    w_tenpai_ev: float = 0.85      # 听牌期 log1p(加权胡牌分期望) 收益
    w_tenpai_upgrade: float = 0.08 # 听牌期换听改良潜力(保留活单钓+暗刻/顺子换多面听)
    # 0.16 -> 0.08 (2026-11-29): 影子测(150 副, 616 次 0 向听决策)显示原权重会把"未来改良"抬到
    # 压过"当下多一张听口"(实例: 打5万听5张 vs 打2万听4张, 改良红利 0.31 > 多一张的 0.20)。
    # 下调后仅 1.3% 的听牌决策改选, 方向 7 更宽 / 0 更窄, 且不再出现窄口反超宽口。
    w_tenpai_kong: float = 0.06    # 听牌期暗刻暗杠/碰牌补杠摸杠潜力
    w_dead_wait_pen: float = 1.65  # 中盘死听惩罚(残局可被保叫红利抵消)
    w_flush_pot: float = 0.55      # 10+ 张清一色路线留同花色红利
    w_seven_pairs: float = 0.45    # <=1 向听七对路线保对子红利
    w_toitoi_pot: float = 0.30     # >=2 副露时保对子冲对对胡红利
    w_root_keep: float = 0.18      # 保住 4 张根 / 暗刻微调
    w_shape_conn: float = 0.015    # 留牌顺滑度/中张连接微调
    w_defense: float = 0.85        # 点炮期望赔付防守权重(240局配对标定甜点:中盘进攻优先+轻避炮,残局远向听强防守)
    w_endgame_chajiao: float = 0.22  # 残局保叫免查叫+防退税加权
    # ---- 方案 A: 0向听小胡 vs 1向听清一色, 改用线性期望得分判别 ----
    # 原来"博大牌"只有一个线性红利(_flush_potential_bonus), 而退向听代价是线性的、
    # 大牌收益是 log 压缩的(ln(1+2^番)), 量纲不一致 -> 公式结构上永远不许为大牌退听。
    # 这里单独开一条判别通道: E = P(做成听牌) x P(听牌后胡出) x 得分, 两边同一把尺子。
    w_flush_push: float = 1.2      # >0 启用; 1.2 = 清一色期望得分要多 20% 才博(留出模型误差余量)
    p_win_after_flush_tenpai: float = 0.55  # 清一色听牌后真正胡出的概率(含对手喂牌; 标定见 flush_odds)
    flush_push_score: int = 4      # 清一色听牌的结算分(平胡2番=4分; 带 1 根=8分)
    flush_push_max_small_fan: int = 1  # 只在当前能胡的牌 <= 此番时考虑博大(已经有 2 番的听口不折腾)
    flush_push_min_dom: int = 10   # 主花色总张数(暗牌+副露)门槛
    flush_push_ron_bonus: float = 0.25  # 小胡听口额外计入的点炮胡出比例
    # ---- v9 复盘修正 (16000 局竞技场 + 1000 手复盘) ----
    # 第一版把"不胡"当成 0 成本: 实际退听后是对手先胡, 自己还要赔。
    # 两边都补上 p x 分 + (1-p) x 对手胡走代价, 判据才变成"谁先胡"的比较。
    flush_push_opp_win_cost: float = 2.0   # 这手被别人胡走时自己的期望损失(分)
    flush_push_min_p_tenpai: float = 0.50  # 做成清一色听牌的概率地板(复盘: <0.5 的档位全是负收益)
    # ---- 实战复盘: 清一色红利必须看局势(同抢家数 + 该门存量) ----
    # 原来只看"我手里几张主花色"和墙剩多少, 不看这门有几家在抢、牌面已经现了多少。
    # 结果 13 张主花色 + 4 家同抢 + 该门已现一半, 仍按满池给满额红利。
    # 1.0 = 全额折价; 0.0 = 关闭(回退旧行为, 供 A/B 对照)。
    w_flush_situation: float = 1.0
    # ---- 未听牌阶段(sh>=1)的“缺门优势”倾斜(零中心缩放, 以 1 家缺门为 1.0 基准) ----
    # 1,000 局配对(400+600 两组独立种子)均复现正收益: +0.0375 / +0.0367 (合计 +0.0370 ±0.0611, 变盘胜负 13:8, 重赔持平)
    # 进张乘数 = max(0.50, 1 + w_void_suit_live * (n_void - 1.0))  -> 0家缺 0.85x / 1家缺 1.00x / 2家缺 1.15x / 3家缺 1.30x
    # 喂碰乘数默认关闭(消融 400 局仅触发 1 局且无增益)
    w_void_suit_live: float = 0.15
    w_void_suit_pong: float = 0.0


DEFAULT_DISCARD_V2_CONFIG = DiscardV2Config()


def _opp_expected_deal_in_payout(opp: OpponentRead | None, base: int) -> float:
    """估计一旦点炮给 opp 的期望赔付分(以 base=1 归一尺度)。"""
    if opp is None:
        return 1.5
    est_fan = 0.4  # 基础番均值(平胡/自摸/断幺/带根等)
    if opp.flush_level == "strong":
        est_fan += 2.0
    elif opp.flush_level == "watch":
        est_fan += 0.9
    if opp.n_melds >= 4:
        est_fan += 2.0
    elif opp.n_melds == 3:
        est_fan += 1.0
    elif opp.n_melds == 2:
        est_fan += 0.35
    if getattr(opp, "early_mid_alert", False) and opp.non_void_discards >= 4:
        est_fan += 0.40
    est_fan += min(2.0, 0.85 * opp.n_kongs)
    return min(8.0, float(2.0 ** min(3.0, est_fan)))


def _kong_refund_exposure(state: AssistantState) -> float:
    total = 0.0
    for m in state.me.melds:
        if m.kind == "kong" and not m.added and m.income is not None:
            total += float(m.income)
    return total


def _endgame_chajiao_state(
    state: AssistantState,
    config: DiscardV2Config,
    reads: dict[int, OpponentRead],
    base_score: int,
) -> tuple[float, float]:
    """残局(牌墙 <= 18 张)的查叫保底价值与死听罚分衰减系数。

    - 查叫价值: 听牌(含死听)在流局时免赔查叫并保住杠钱退税, 作为听牌端红利用。
    - 死听罚分衰减: 死听仍算有叫, 但中盘听死口没有胡牌率, 要扣 `w_dead_wait_pen`;
      残局剩余摸牌机会越少, "改回活听"的机会成本越低, 罚分按剩余摸牌次数线性衰减到 0。
    返回 `(endgame_chajiao_value, dead_wait_pen_scale)`。
    """
    if not (0 <= state.wall_count <= 18):
        return 0.0, 1.0
    exp_chajiao = sum(r.tenpai_prob * _opp_expected_deal_in_payout(r, base_score) for r in reads.values())
    refund = _kong_refund_exposure(state) / base_score
    value = config.w_endgame_chajiao * (exp_chajiao + refund)
    if value <= 0.0:
        # 场上没有查叫/退税风险时: 海底最后一打仍无死听惩罚, 其余残局维持中盘罚分
        return 0.0, (0.0 if state.wall_count == 0 else 1.0)
    draws = my_remaining_draws(state)
    return value, min(1.0, max(0.0, draws / 4.0))


def _centrality_penalty(tile_idx: int) -> int:
    r = rank_of(tile_idx)
    if r in (1, 9):
        return 0
    if r in (2, 8):
        return 1
    if r in (3, 7):
        return 2
    return 3  # 4, 5, 6 中心张


def _shape_quality(counts: list[int], void_idx: int | None) -> float:
    """轻量评估去弃牌后 13 张非缺门手牌的连接度与对子/刻子质量。"""
    score = 0.0
    for s in (0, 1, 2):
        if s == void_idx:
            continue
        base = s * 9
        for r in range(9):
            c = counts[base + r]
            if c == 0:
                continue
            adj = 0
            if r >= 1 and counts[base + r - 1] > 0:
                adj += 2
            if r <= 7 and counts[base + r + 1] > 0:
                adj += 2
            if r >= 2 and counts[base + r - 2] > 0:
                adj += 1
            if r <= 6 and counts[base + r + 2] > 0:
                adj += 1
            # 中张(3-7)略优于边幺(1/9)
            mid = 0.4 if 2 <= r <= 6 else 0.0
            score += c * (adj + mid)
            if c == 2:
                score += 2.0
            elif c == 3:
                score += 4.5
            elif c == 4:
                score += 7.5
    return score


def _seven_pairs_shanten_after(counts: list[int], void_idx: int | None) -> int:
    sp_pairs = 0
    sp_slots = 0
    for i, c in enumerate(counts):
        if void_idx is not None and i // 9 == void_idx:
            continue
        if c > 0:
            sp_pairs += c >> 1
            sp_slots += (c + 1) >> 1
    return 6 - sp_pairs + max(0, 7 - sp_slots)


_SUIT_CN = ("万", "条", "筒")


def _flush_situation(
    state: AssistantState,
    dom_suit: int,
    my_dom: int,
    unseen: Sequence[int] | None,
    reads: dict[int, "OpponentRead"] | None,
    config: DiscardV2Config,
) -> tuple[float, str]:
    """清一色的局势折价: **这门有几家在抢** x **这门还剩多少张可摸**。

    为什么要它
    ----------
    `_flush_potential_bonus` 原来只看"我手里有几张主花色"和牌墙剩多少,
    `p_flush_tenpai` 的标定池是"4x9 张除我手上全在池里"——等于假设这门一张没现、
    也没人跟我抢。实战里 4 家都不缺这门、牌面已经打出十几张时, 这个假设差得很远。

    两个因子
    --------
    竞争: 定缺下每家用两门。同缺这门的对手会持续打该色(喂我), 不算竞争;
          在打别的清一色的对手, 这门同样被他当废张打掉, 也不算竞争。
          真正跟我抢的只有"既没缺这门、也没在做别的清一色"的家数。
    存量: 该门剩余未现张数 / (36 - 我手上该门张数)。标定池就是这个分母,
          比值 = 真实可摸比例。牌面已现越多, 比值越低。

    返回 (折价系数, 说明文字)。系数为 1.0 表示不打折。
    """
    if config.w_flush_situation <= 0.0:
        return 1.0, ""
    code = SUITS[dom_suit].value
    reads = reads or {}
    comp = 0
    for p in state.active_opponents():
        rd = reads.get(p.seat)
        if p.void_suit == code:  # 缺这门 -> 只会打出来喂我
            continue
        if rd is not None and rd.flush_level == "strong" and rd.flush_suit and rd.flush_suit != code:
            continue  # 在打别的清一色 -> 这门也是他的废张
        comp += 1
    f_comp = (1.10, 0.95, 0.78, 0.62)[min(3, comp)]

    f_live = 1.0
    note = ""
    if unseen is not None:
        cap = max(1, 36 - my_dom)  # 标定池口径: 该门 36 张除我手上全在池里
        live = sum(int(unseen[dom_suit * 9 + r]) for r in range(9))
        ratio = min(1.0, max(0.0, live / cap))
        f_live = min(1.0, max(0.40, ratio))
        note = f"{_SUIT_CN[dom_suit]}门剩{live}/{cap}张"

    raw = min(1.0, f_comp * f_live)
    # 差几张才成型决定折价强度: 只差 1 张就听牌的, 该门再缺也还得摸那一张, 折价很轻;
    # 差 3~4 张的要连续摸进好几张, 牌面已现多少就是决定性的。
    need = max(0, 14 - my_dom)
    k = min(1.0, max(0.0, (need - 1) / 3.0))
    factor = 1.0 - config.w_flush_situation * k * (1.0 - raw)
    factor = max(0.30, factor)
    if factor >= 0.995:
        return 1.0, ""
    txt = f"清一色局势×{factor:.2f}(同抢{comp}家"
    txt += f"·{note})" if note else ")"
    return factor, txt


def _flush_potential_bonus(
    counts13: list[int],
    melds: Sequence[Meld],
    void_idx: int | None,
    sh: int,
    state: AssistantState,
    config: DiscardV2Config,
    situation: float = 1.0,
) -> float:
    """评估 10+ 张主花色手牌的清一色/清对对大番潜力(兼顾张数、同花色可碰对子、对手缺该门与剩余牌墙)。

    `situation` 是 `_flush_situation` 给出的局势折价(同抢家数 x 该门存量),
    由调用方算好传入: 一处算, 三处(线性红利/窄口让路/博大判别)用同一把尺子。
    """
    if sh > 2:
        return 0.0
    suit_totals = [sum(counts13[s * 9 : (s + 1) * 9]) for s in range(3)]
    meld_suits: set[int] = set()
    for m in melds:
        ms = SUITS.index(m.tiles[0].suit)
        suit_totals[ms] += 3
        meld_suits.add(ms)
    dom_suit = max(range(3), key=lambda s: suit_totals[s])
    n_dom = suit_totals[dom_suit]
    if n_dom < 10 or dom_suit == void_idx or (meld_suits and meld_suits != {dom_suit}):
        return 0.0

    # 基础清一色红利 + 超过10张后的递增红利(11/12/13张越来越接近清一色听牌)
    wall_scale = min(1.0, max(0.0, (state.wall_count - 16) / 24.0))
    bonus = config.w_flush_pot + wall_scale * 0.42 * (n_dom - 10)
    # 12~13张(仅剩0~1张异花色)且1向听时已几乎纯一色成型, 额外给予高确定性清一色冲刺加成
    if n_dom >= 12 and sh == 1 and wall_scale > 0.0:
        bonus += wall_scale * 0.65 * (n_dom - 11)
    # 早中盘多对子可连碰(清一色+对对胡 3番路线)与对手缺该门(稳稳喂碰/喂胡)加成
    if wall_scale > 0.0:
        base = dom_suit * 9
        flush_pairs = sum(1 for r in range(9) if counts13[base + r] >= 2)
        dom_code = SUITS[dom_suit].value
        opp_void_dom = sum(1 for p in state.active_opponents() if p.void_suit == dom_code)
        bonus += wall_scale * (
            0.16 * min(3, flush_pairs)
            + 0.16 * min(2, opp_void_dom)
            + (0.12 if len(melds) >= 1 else 0.0)
        )
    return bonus * situation


def _fast_tenpai_fan_mult(
    counts13: list[int],
    melds: Sequence[Meld],
    waits: Sequence[int],
) -> float:
    """极速估算 0 向听手牌的番数倍率 (O(27) 零拷贝, <0.01ms): 覆盖清一色/七对/龙七对/对对胡/金钩钓/根。"""
    fan = 0
    # 1) 清一色: 所有暗牌 + 所有副露 + 至少一个听口同属一门
    suits_present = 0
    for s in (0, 1, 2):
        base = s * 9
        if any(counts13[base + r] > 0 for r in range(9)):
            suits_present |= 1 << s
    for m in melds:
        suits_present |= 1 << SUITS.index(m.tiles[0].suit)
    is_flush = suits_present in (1, 2, 4)
    if is_flush:
        only_suit = 0 if suits_present == 1 else (1 if suits_present == 2 else 2)
        if any(w // 9 == only_suit for w in waits):
            fan += 2

    # 2) 七对 / 龙七对
    n_melds = len(melds)
    roots = 0
    pairs = 0
    triplets = 0
    singles = 0
    for c in counts13:
        if c == 4:
            roots += 1
            pairs += 2
        elif c == 3:
            triplets += 1
        elif c == 2:
            pairs += 1
        elif c == 1:
            singles += 1
    for m in melds:
        if m.kind is MeldKind.KONG:
            roots += 1
        elif m.kind is MeldKind.PONG and counts13[m.tiles[0].index] >= 1:
            roots += 1

    if n_melds == 0 and pairs >= 6 and singles <= 1:
        fan += 2  # 七对 (龙七对的根已在 roots 里 +1)
    elif n_melds == 4:
        fan += 2  # 金钩钓 + 对对胡
    elif singles == 0 and (triplets + pairs + n_melds) == 5 and pairs == 2:
        fan += 1  # 双碰对对胡听牌
    elif singles == 1 and pairs == 0 and (triplets + n_melds) == 4:
        fan += 1  # 单钓对对胡听牌

    fan += roots
    return float(2.0 ** min(3, fan))


def _one_shanten_good_wait_quality(
    counts13: list[int],
    fixed_melds: int,
    void_idx: int | None,
    useful: list[dict],
    unseen: tuple[int, ...],
    *,
    melds: Sequence[Meld] = (),
    state: AssistantState | None = None,
    floors: dict[int, list[int]] | None = None,
) -> float:
    """1向听两步前瞻: 综合摸入有效张后的听牌宽度、对手缺门/边幺听口质量与预计番数倍率。

    两面好型(听 6-8 张)与大番路线(清一色/七对/对对胡/带根)显著高于 0 番边嵌死口。
    """
    total_w = 0
    acc = 0.0
    for u_row in useful:
        rem = u_row["remaining"]
        if rem <= 0:
            continue
        u_idx = u_row["index"]
        counts13[u_idx] += 1
        best_wait_ev = 0.0
        # 寻找摸入 u_idx 后能立即听牌(sh==0)的最大「加权胡口 x 番数倍率」
        for d in range(27):
            if counts13[d] <= 0 or d == u_idx:
                continue
            counts13[d] -= 1
            if fast_shanten_hand(counts13, fixed_melds, void_idx) == 0:
                ws = fast_useful_indices(counts13, fixed_melds, void_idx, 0)
                if ws:
                    if state is not None:
                        w_live = sum(unseen[w] * _wait_quality_multiplier(w, state, floors) for w in ws)
                    else:
                        w_live = float(sum(unseen[w] for w in ws))
                    f_mult = _fast_tenpai_fan_mult(counts13, melds, ws) if w_live > 0 else 1.0
                    # 用 sqrt 温和压缩番数倍率, 防止 1 向听过度贪大番而放弃好型
                    cand_ev = w_live * (f_mult ** 0.55)
                    if cand_ev > best_wait_ev:
                        best_wait_ev = cand_ev
            counts13[d] += 1
        counts13[u_idx] -= 1
        total_w += rem
        acc += rem * math.log1p(best_wait_ev)
    return (acc / total_w) if total_w > 0 else 0.0


def _two_shanten_next_quality(
    counts13: list[int],
    fixed_melds: int,
    void_idx: int | None,
    useful: list[dict],
    unseen: tuple[int, ...],
    sh_cache: dict[tuple[int, ...], int],
    u1_cache: dict[tuple[int, ...], tuple[int, ...]],
) -> float:
    """2向听两步牌效前瞻: 摸入有效张并打出最优牌降为1向听后的平均进张宽度对数期望。

    对称补齐 1 向听 `_one_shanten_good_wait_quality` 的盲区, 避免 2 向听为眼前多 1~2 张烂嵌张
    而拆掉独立对子/复合好搭, 导致进 1 向听后进张大幅塌缩。
    """
    total_w = 0
    acc = 0.0
    for u_row in useful:
        rem = u_row["remaining"]
        if rem <= 0:
            continue
        u_idx = u_row["index"]
        counts13[u_idx] += 1
        best_next = 0
        for d_idx in range(27):
            if counts13[d_idx] <= 0 or d_idx == u_idx:
                continue
            counts13[d_idx] -= 1
            key = tuple(counts13)
            sh1 = sh_cache.get(key)
            if sh1 is None:
                sh1 = fast_shanten_hand(counts13, fixed_melds, void_idx)
                sh_cache[key] = sh1
            if sh1 == 1:
                u2 = u1_cache.get(key)
                if u2 is None:
                    u2 = tuple(fast_useful_indices(counts13, fixed_melds, void_idx, 1))
                    u1_cache[key] = u2
                if u2:
                    l2 = 0
                    for x in u2:
                        rx = unseen[x] - (1 if x == u_idx else 0)
                        if rx > 0:
                            l2 += rx
                    if l2 > best_next:
                        best_next = l2
            counts13[d_idx] += 1
        counts13[u_idx] -= 1
        total_w += rem
        acc += rem * math.log1p(best_next)
    return (acc / total_w) if total_w > 0 else 0.0


def _tenpai_upgrade_bonus(
    counts13: list[int],
    melds: Sequence[Meld],
    void_idx: int | None,
    cur_wait_live: int,
    cur_wait_indices: set[int],
    unseen: tuple[int, ...],
    wall_count: int,
    config: DiscardV2Config,
) -> float:
    """听牌期(0向听)未来换听改良与摸杠潜力评估(耗时 <0.15ms)。

    在牌墙仍有充足余张(wall >= 16)时:
    1. 统计能把当前听口显著拓宽(至少 +2 张活口)的未现改良张数(如 333条+456筒+单钓8条 摸 2/4条、3/6筒变多面听);
    2. 计入暗刻(待暗杠)与已碰副露(待补杠)的摸杠期望红利。
    """
    if wall_count < 16 or (config.w_tenpai_upgrade <= 0.0 and config.w_tenpai_kong <= 0.0):
        return 0.0
    wall_scale = min(1.0, (wall_count - 12) / 28.0)
    fixed_melds = len(melds)

    # 1) 摸杠潜力: 暗刻待暗杠(立收现金+1根)权重 2.5, 已碰副露待补杠(+1根+补牌)权重 1.5
    kong_outs = 0.0
    for t in range(27):
        if counts13[t] == 3 and unseen[t] > 0:
            kong_outs += 2.5 * unseen[t]
    for m in melds:
        if m.kind is MeldKind.PONG:
            m_idx = m.tiles[0].index
            if unseen[m_idx] > 0:
                kong_outs += 1.5 * unseen[m_idx]

    # 2) 换听改良张数: 仅检查与现有手牌相邻(距离 <= 2)的非缺门未现张, 避免无意义全枚举
    # 用平滑增益权重(+2张以上记满权 1.0, +1张改良如 3344筒摸5筒变3/6筒两面记 0.55), 避免窄口因门槛断崖反超宽口!
    upgrade_outs = 0.0
    if config.w_tenpai_upgrade > 0.0:
        present = [i for i in range(27) if counts13[i] > 0]
        cand_u: set[int] = set()
        for p in present:
            s_base = (p // 9) * 9
            r = p - s_base
            for dr in (-2, -1, 0, 1, 2):
                nr = r + dr
                if 0 <= nr < 9:
                    u = s_base + nr
                    if unseen[u] > 0 and u not in cur_wait_indices:
                        cand_u.add(u)
        for u in cand_u:
            if void_idx is not None and u // 9 == void_idx:
                continue
            counts13[u] += 1
            best_gain = 0
            for d in present:
                if d == u:
                    continue
                counts13[d] -= 1
                if fast_shanten_hand(counts13, fixed_melds, void_idx) == 0:
                    ws = fast_useful_indices(counts13, fixed_melds, void_idx, 0)
                    gain = sum(unseen[w] for w in ws) - cur_wait_live
                    if gain > best_gain:
                        best_gain = gain
                        if best_gain >= 2:
                            counts13[d] += 1
                            break
                counts13[d] += 1
            counts13[u] -= 1
            if best_gain >= 2:
                upgrade_outs += unseen[u]
            elif best_gain == 1:
                upgrade_outs += 0.55 * unseen[u]

    return wall_scale * (config.w_tenpai_upgrade * math.log1p(upgrade_outs) + config.w_tenpai_kong * kong_outs)


def _pong_speedup_outs(
    counts13: list[int],
    fixed_melds: int,
    void_idx: int | None,
    cur_sh: int,
    unseen: tuple[int, ...],
    *,
    suit_void_counts: tuple[float, float, float] | None = None,
    w_void_suit_pong: float = 0.0,
) -> float:
    """计算四川血战中“可由三家打出碰牌直接降向听”的有效对子外池张数(可按对手缺门数加权喂碰率)。"""
    outs = 0.0
    for t in range(27):
        if counts13[t] != 2 or unseen[t] <= 0:
            continue
        if void_idx is not None and t // 9 == void_idx:
            continue
        counts13[t] -= 2
        # 检查碰后打任意一张能否让向听严格变小
        improved = False
        for d in range(27):
            if counts13[d] <= 0:
                continue
            counts13[d] -= 1
            if fast_shanten_hand(counts13, fixed_melds + 1, void_idx) < cur_sh:
                improved = True
                counts13[d] += 1
                break
            counts13[d] += 1
        counts13[t] += 2
        if improved:
            if suit_void_counts is not None and w_void_suit_pong > 0.0:
                # 以均值 1 家缺门为中心做零偏移缩放: 0家缺降权(三家争抢难碰), 2+家缺提权(多方喂碰), 不抬高整体碰牌基线
                mult = max(0.35, 1.0 + w_void_suit_pong * (suit_void_counts[t // 9] - 1.0))
            else:
                mult = 1.0
            outs += unseen[t] * mult
    return outs


def _suit_void_counts(state: AssistantState) -> tuple[float, float, float]:
    """统计万/条/筒三门在当前在场对手中被定缺的家数。

    若某对手尚未公开定缺(void_suit is None, 例如线下辅助器刚换完牌首打前),
    但已知该对手刚把某单花色 3 张牌换给自己, 则对该门计 0.75 家先验缺门权重。
    """
    counts = [0.0, 0.0, 0.0]
    swap = state.swap
    swap_from = swap.received_from if swap is not None else None
    swap_in_idx: int | None = None
    if swap is not None and swap.received:
        rec_suits = {suit_of(tidx(t)) for t in swap.received}
        if len(rec_suits) == 1:
            swap_in_idx = SUITS.index(Suit(next(iter(rec_suits))))

    for p in state.active_opponents():
        if p.void_suit is not None:
            counts[SUITS.index(Suit(p.void_suit))] += 1.0
        elif swap_in_idx is not None and swap_from == p.seat:
            counts[swap_in_idx] += 0.75
    return (counts[0], counts[1], counts[2])


def _weighted_useful_live(
    useful: Sequence[dict] | None,
    raw_live: int,
    suit_void_counts: tuple[float, float, float],
    w_void_suit_live: float,
) -> float:
    """未听牌阶段(sh>=1)按在场对手缺门家数做零中心缩放(以 1 家缺门为 1.0 基准)。

    0 家缺门(三家争抢)温和折价, 2~3 家缺门(缺门优势)温和加权;
    均值仍保持 1.0, 避免人为抬高 sh>=1 相对 sh==0 听牌或相对防守项的尺度。
    """
    if w_void_suit_live <= 0.0 or not useful:
        return float(raw_live)
    total = 0.0
    for u in useful:
        rem = u["remaining"]
        if rem > 0:
            mult = max(0.50, 1.0 + w_void_suit_live * (suit_void_counts[u["index"] // 9] - 1.0))
            total += rem * mult
    return total


def _void_count_for(w_idx: int, state: AssistantState) -> int:
    """在场对手里, 定缺 w_idx 所在花色的家数。"""
    w_suit = suit_of(w_idx)
    return sum(1 for p in state.active_opponents() if p.void_suit == w_suit)


def _wait_quality_multiplier(
    w_idx: int,
    state: AssistantState,
    floors: dict[int, list[int]] | None,
    skip_void: bool = False,
) -> float:
    """听牌张质量加成(160局实测校准):
    1. 听对手缺门(active opp 缺该花色 -> 摸到必打送胡): 0家 1.00 / 1家 1.14 / 2家 1.24 / 3家 1.36;
    2. 已知换牌底牌(某在场对手手里确定握着该缺门牌, 1~2巡必打出): 额外 1.45x;
    3. 边幺好胡(1/9 -> 1.11, 2/8 -> 1.06, 3-7 -> 1.00)。
    """
    w_suit = suit_of(w_idx)
    n_void = _void_count_for(w_idx, state)
    forced_swap_void = False
    for p in state.active_opponents():
        if p.void_suit == w_suit:
            if floors is not None and floors.get(p.seat, [0] * 27)[w_idx] > 0:
                forced_swap_void = True
    if skip_void:
        # 缺门红利已经算进 wait_mass 的送牌率里, 这里不再重复加成
        void_mult = 1.00
    elif n_void >= 3:
        void_mult = 1.36
    elif n_void == 2:
        void_mult = 1.24
    elif n_void == 1:
        void_mult = 1.14
    else:
        void_mult = 1.00

    r = rank_of(w_idx)
    if r in (1, 9):
        rank_mult = 1.11
    elif r in (2, 8):
        rank_mult = 1.06
    else:
        rank_mult = 1.00

    mult = void_mult * rank_mult
    if forced_swap_void:
        mult *= 1.45
    return mult


def _flush_push_override(
    scored: list[dict],
    state: AssistantState,
    hand: Hand,
    config: DiscardV2Config,
    base_score: int,
    dom_suit: int,
    suit_totals: list[int],
    situation: float = 1.0,
) -> dict | None:
    """方案 A: 用线性期望得分比较"现在听小胡"与"退一步做清一色"。

    返回被提拔的候选(已加到队首); 不满足条件或算下来不划算则返回 None。

    为什么必须是**判别式**而不是给 EV 加一项:
      未听牌期 EV = -2.6 x 向听 + 0.72 ln(1+进张), 退一步固定付 2.6;
      听牌期收益 = 0.85 ln(1+得分), 3 番与 1 番的分差经过 ln 只值 +1.18。
      代价线性、收益对数 -> 任何权重都摆不平, 只能换一把尺子。
    """
    if config.w_flush_push <= 0.0 or len(scored) < 2:
        return None

    small = scored[0]
    if small.get("shanten_after") != 0 or (small.get("live") or 0) <= 0:
        return None
    small_fan = small.get("max_fan")
    if small_fan is None or small_fan > config.flush_push_max_small_fan:
        return None

    # 副露必须是清一色的一部分, 否则这条路线根本不成立
    for m in hand.melds:
        if SUITS.index(m.tiles[0].suit) != dom_suit:
            return None

    draws = my_remaining_draws(state)
    if draws < 2:
        return None

    n_dom = suit_totals[dom_suit]
    if n_dom < config.flush_push_min_dom:
        return None
    p_tenpai = p_flush_tenpai(n_dom, 1, draws) * situation
    if p_tenpai <= 0.0:
        return None

    # ---- 两边都用"分"来算 ----
    # 小胡: P(胡) x 得分。p_before_end = 剩余巡内摸到有效张的概率(自摸),
    # 再按 ron_bonus 计入对手打出来的那一部分。
    score_small = float(2 ** int(small_fan))
    waits = small.get("waits") or ()
    if waits:
        score_small = max((w.get("ron_score") or 0) for w in waits) / base_score or score_small
    p_small_raw = small.get("p_before_end")
    if p_small_raw is None:
        # 碰牌参谋那条路径不带 p_before_end: 用进张/牌墙估, 缺失时给保守下限,
        # 绝不能退化成 0 —— 那会让 e_small=0, 每次都判"博大"。
        mass = small.get("wait_mass") or 0.0
        p_small_raw = (mass / max(1, state.wall_count)) if mass > 0 else 0.30
    p_small = max(0.15, min(0.95, float(p_small_raw) * (1.0 + config.flush_push_ron_bonus)))

    # 两边都要算上"这手被别人胡走"的代价 v:
    #   E = p x (自己胡的分 + v) - v  <=>  比较 p x (分 + v)
    # 少这一项就等于假设"不胡不亏", 而实战里退一步听牌, 对手先胡是要赔的。
    v_opp = max(0.0, config.flush_push_opp_win_cost)
    e_small = p_small * (score_small + v_opp)

    # 大牌: P(做成听牌) x P(听牌后胡出) x 得分
    if p_tenpai < config.flush_push_min_p_tenpai:
        return None
    p_flush_win = p_tenpai * config.p_win_after_flush_tenpai
    e_big = p_flush_win * (config.flush_push_score + v_opp)

    if e_big <= e_small * max(1e-6, config.w_flush_push):
        return None

    # 选最像清一色的一手: 打异色牌(不动主花), 打后仍是 1 向听
    pick = None
    for c in scored:
        if c.get("shanten_after") != 1:
            continue
        if c["index"] // 9 == dom_suit:
            continue
        # 安全阀: 博大这一手如果本身就是高危弃张, 不博(模型只算了收益, 没算接下来几巡的风险)
        if (c.get("dealin_prob") or 0.0) > max(0.12, (small.get("dealin_prob") or 0.0) + 0.05):
            continue
        if pick is None or (c.get("live") or 0) > (pick.get("live") or 0):
            pick = c
    if pick is None:
        return None

    ratio = e_big / max(1e-6, e_small)
    pick = dict(pick)
    # 折算成同一把尺子的增量: 只用于排序/展示, 上限 0.80 免得把 log EV 表拉爆
    bump = min(0.80, max(0.0, math.log1p(e_big) - math.log1p(e_small)))
    pick["ev_push"] = True
    pick["ev_push_note"] = (
        f"为清一色退1向听: 主花色{n_dom}张·剩{draws}巡"
        + (f"·局势×{situation:.2f}" if situation < 0.95 else "")
        + f" -> 听牌率{p_tenpai:.0%} x "
        f"胡出{config.p_win_after_flush_tenpai:.0%} x {config.flush_push_score}分 = {e_big:.2f} 分, "
        f"小胡 {p_small:.0%} x {score_small:.0f}分 = {e_small:.2f} 分 (×{ratio:.1f})"
    )
    pick["ev_push_e_big"] = round(e_big, 3)
    pick["ev_push_e_small"] = round(e_small, 3)
    pick["ev_push_p_tenpai"] = round(p_tenpai, 3)
    pick["ev_score"] = round((small.get("ev_score") or 0.0) + bump, 4)
    pick["ev_reason"] = f"{pick.get('ev_reason', '')} · 博大:清一色{p_tenpai:.0%}听牌({e_big:.1f} vs 小胡{e_small:.1f}分)"
    pick["ev_reason"] = pick["ev_reason"].lstrip(" ·")

    rest = [c for c in scored if c["index"] != pick["index"]]
    scored[:] = [pick] + rest
    return pick


def score_discard_candidates_v2(
    state: AssistantState,
    hand: Hand,
    counts: TileCounts,
    candidates: list[dict],
    danger_rows: list[dict] | None = None,
    opp_reads: dict[int, OpponentRead] | None = None,
    config: DiscardV2Config = DEFAULT_DISCARD_V2_CONFIG,
    floors: dict[int, list[int]] | None = None,
) -> list[dict]:
    """为 own_hand.py 生成的弃牌候选列表计算 discard_v2 综合 EV 分(ev_score 越高越优)。

    返回按 ev_score 降序排列的新列表(每个元素为原 candidate 浅拷贝 + ev 明细字段)。
    """
    if not candidates:
        return []

    void_code = state.me.void_suit
    void_idx = SUITS.index(Suit(void_code)) if void_code else None
    base_score = max(1, state.rule_config.base_score)
    danger_by_tile = {r["tile"]: r for r in (danger_rows or [])}
    reads = opp_reads or {}

    # 检查手里是否还有缺门牌: 有缺门牌必须先打缺门
    has_void_tile = void_code is not None and any(suit_of(c["index"]) == void_code for c in candidates)

    best_sh = min(c["shanten_after"] for c in candidates)
    best_live_at_min_sh = max((c["live"] for c in candidates if c["shanten_after"] == best_sh), default=0)
    best_tenpai_fan = max(
        ((c.get("max_fan") or 0) for c in candidates if c["shanten_after"] == 0 and c["live"] > 0),
        default=0,
    )
    active_n = max(1, len(state.active_opponents()))

    # 动态攻防系数: 按自身进度、大番价值与残局阶段平滑缩放防守权重
    if best_sh == 0:
        # 有 0 向听选项(含只有死听可选)时统一按听牌档防守: 死听仍算有叫,
        # 不能因为"无活听口"掉进 2+ 向听残局 2.5x 的惩罚档, 否则会硬拆死听变无叫赔查叫。
        def_mult = 0.72 if state.wall_count > 16 else 0.90
        if best_live_at_min_sh > 0:
            if best_tenpai_fan >= 2:
                # 听大番(2番+): 进攻回报远大于一般点炮, 适度压低保守度
                def_mult *= 0.80
            elif best_tenpai_fan == 0 and best_live_at_min_sh <= 3:
                # 仅听 0 番窄口(<=3张): 不要为了1分平胡硬冲对手大牌炮口
                def_mult *= 1.22
    elif best_sh == 1:
        def_mult = 1.00 if state.wall_count > 18 else 1.25
    else:
        # 2+ 向听: 残局越近越应果断防守止损
        if state.wall_count <= 14:
            def_mult = 2.50
        elif state.wall_count <= 24:
            def_mult = 1.85
        else:
            def_mult = 1.20

    # 残局查叫保底价值 + 死听罚分衰减(死听仍算有叫, 没摸牌机会时保叫价值主导)
    endgame_chajiao_value, dead_wait_pen_scale = _endgame_chajiao_state(state, config, reads, base_score)

    # 预统计各门总张数(含副露)以判断清一色苗头
    suit_totals = [sum(hand.counts[s * 9 : (s + 1) * 9]) for s in range(3)]
    for m in hand.melds:
        suit_totals[SUITS.index(m.tiles[0].suit)] += 3
    dom_suit = max(range(3), key=lambda s: suit_totals[s])
    has_flush_pot = (suit_totals[dom_suit] >= 10) and (dom_suit != void_idx)
    # 清一色的局势折价(同抢家数 x 该门存量): 一处算, 下面三处共用
    flush_sit, flush_sit_note = (
        _flush_situation(state, dom_suit, suit_totals[dom_suit], counts.unseen, reads, config)
        if has_flush_pot
        else (1.0, "")
    )

    # 预计算原始 7 对向听与三门在场对手缺门家数
    init_7p = _seven_pairs_shanten_after(list(hand.counts), void_idx) if len(hand.melds) == 0 else 99
    suit_void_counts = _suit_void_counts(state)
    base_counts = list(hand.counts)

    # B29-A1: 海底最后一打(wall==0 / draw_was_last)精确规则校准(3,200局双批次配对: +23分, W:L=7:0, z=+2.02):
    # 1) 海底炮 +1 番(点炮期望赔付 2x, 封顶 8x);
    # 2) 打完此张即流局查叫(0 次后续摸牌/放炮), 听牌只看保叫价值 + 查叫收分(与听口活张宽窄无关), 未听 100% 赔查叫。
    is_last_wall = state.wall_count == 0
    haidi_mult = 2.0 if state.draw_was_last else 1.0
    exp_unready_opps = sum(1.0 - r.tenpai_prob for r in reads.values()) if is_last_wall else 0.0
    sh2_cache: dict[tuple[int, ...], int] = {}
    u1_cache: dict[tuple[int, ...], tuple[int, ...]] = {}

    scored: list[dict] = []
    for c in candidates:
        idx = c["index"]
        t_lbl = c["tile"]
        is_void_tile = void_code is not None and suit_of(idx) == void_code
        d_row = danger_by_tile.get(t_lbl)

        # 计算加权期望放炮损失
        exp_dealin_loss = 0.0
        if d_row is not None and not d_row.get("safe_all"):
            for e in d_row.get("per_opponent", ()):
                dp = e.get("dealin_prob", 0.0)
                if dp > 0.0:
                    payout = min(8.0, _opp_expected_deal_in_payout(reads.get(e["seat"]), base_score) * haidi_mult)
                    exp_dealin_loss += dp * payout

        # 情况 A: 手里还有缺门牌 -> 严格优先打缺门
        if has_void_tile:
            if not is_void_tile:
                item = dict(c)
                item.update(
                    ev_score=-100.0 - exp_dealin_loss,
                    ev_offense=-100.0,
                    ev_defense=round(-exp_dealin_loss, 3),
                    ev_fan=0.0,
                    ev_reason="手里尚有缺门牌, 必须先清缺门",
                )
                scored.append(item)
                continue
            # 缺门牌之间排序(600副普通局 + 78副单行道实测标定):
            # 1) 有明显点炮风险时安全优先;
            # 2) 低危早巡优先清生张(table_seen=0), 把牌池已现熟张留到最后兜底(避免单行道后期喂大炮);
            # 3) 同为生张时优先清中张(4/5/6 -> 3/7 -> 2/8 -> 1/9), 既降喂碰又避后期中张高危点炮;
            # 4) 自己手握缺门对子优先先出1张(外池仅剩2张0%吃明杠, 且第2张立刻变熟张底牌)。
            table_seen = max(0, 4 - counts.unseen[idx] - hand.counts[idx])
            dup = hand.counts[idx]
            cent = _centrality_penalty(idx)
            void_order_bonus = -0.10 * table_seen + (0.04 if dup >= 2 else 0.0) + 0.025 * cent
            def_pen = -config.w_defense * 1.15 * exp_dealin_loss
            ev = 10.0 + void_order_bonus + def_pen
            item = dict(c)
            item.update(
                ev_score=round(ev, 4),
                ev_offense=round(10.0 + void_order_bonus, 3),
                ev_defense=round(def_pen, 3),
                ev_fan=0.0,
                ev_reason="优先清缺门(低危早清生张中张/拆缺对)" if exp_dealin_loss < 0.05 else "优先清更安全的缺门牌",
            )
            scored.append(item)
            continue

        # 情况 B: 已清缺门 -> 攻防一体综合 EV
        sh = c["shanten_after"]
        live = c["live"]
        unready_chajiao_pen = 0.0

        # 1) 进攻分
        if sh == 0:
            waits = c.get("waits") or ()
            mass_sum = 0.0
            wall_mass = 0.0
            if is_last_wall:
                max_fan = max((w.get("fan", 0) for w in waits), default=0)
                chajiao_collect = config.w_endgame_chajiao * exp_unready_opps * float(1 << min(3, max_fan))
                offense = endgame_chajiao_value + chajiao_collect
            elif waits and live > 0:
                # 综合点炮分 + 自摸期望, 并叠加"听对手缺门/边幺好胡/已知换牌缺门必打"质量系数
                ron_w = 0.68 if active_n >= 3 else (0.62 if active_n == 2 else 0.52)
                tsumo_w = 1.0 - ron_w
                raw_win_ev = 0.0
                wall_mass = sum(wall_backed_count(w) for w in waits)
                for w in waits:
                    rem = w["remaining"]
                    if rem <= 0:
                        continue
                    w_idx = tidx(from_label(w["tile"]))
                    # 牌面剩余 ≠ 可得张数: 已证明不在墙里的张数只能算"被送出来"的那一份
                    mass = wait_mass(w, _void_count_for(w_idx, state), active_n)
                    if mass <= 0:
                        continue
                    mass_sum += mass
                    q_mult = _wait_quality_multiplier(w_idx, state, floors, skip_void=counting.WAIT_MASS_V2)
                    ron_s = w["ron_score"] / base_score
                    tsumo_s = (w["tsumo_each"] * max(1, w["tsumo_payers"])) / base_score
                    raw_win_ev += mass * q_mult * (ron_w * ron_s + tsumo_w * tsumo_s)
                offense = config.w_tenpai_ev * math.log1p(raw_win_ev) + endgame_chajiao_value
            else:
                # 死听: 中盘大扣分, 残局仍保留保叫价值(不赔查叫不退税);
                # 罚分随剩余摸牌机会衰减, 已无摸牌机会时只剩保叫正价值
                offense = -config.w_dead_wait_pen * dead_wait_pen_scale + endgame_chajiao_value
        else:
            eff_live = _weighted_useful_live(
                c.get("useful"), live, suit_void_counts, config.w_void_suit_live
            )
            offense = -config.w_shanten * sh + config.w_live_log * math.log1p(eff_live)
            # 残局未听牌 = 流局没叫, 要倒赔对手查叫(与听牌端的 +endgame_chajiao_value 对称)。
            # 按"到流局前仍听不了牌"的概率折算: 1 向听摸到任一有效进张即算有叫, 2+ 向听残局视为听不了。
            if endgame_chajiao_value > 0.0:
                if sh <= 1 and not is_last_wall:
                    p_tenpai_by_end = min(1.0, max(0.0, float(c.get("p_before_end") or 0.0)))
                else:
                    p_tenpai_by_end = 0.0
                unready_chajiao_pen = endgame_chajiao_value * (1.0 - p_tenpai_by_end)
                offense -= unready_chajiao_pen

        # 2) 大番潜力与牌形微调(含 1 向听听牌好型率、碰牌提速进张与 0 向听换听改良/摸杠潜力)
        base_counts[idx] -= 1
        fan_pot = 0.0
        good_wait_term = 0.0
        pong_term = 0.0
        if sh == 0:
            if live > 0:
                w_set = {tidx(from_label(w["tile"])) for w in (c.get("waits") or ())}
                good_wait_term = _tenpai_upgrade_bonus(
                    base_counts, hand.melds, void_idx, live, w_set, counts.unseen, state.wall_count, config
                )
            shape_term = 0.0
        elif sh >= 1:
            if has_flush_pot and (idx // 9) != dom_suit and sh <= 2:
                fan_pot += _flush_potential_bonus(
                    base_counts, hand.melds, void_idx, sh, state, config, situation=flush_sit
                )
                # 当唯一听牌选择只是 0 番窄口(<=3张)而本手已有 12+ 张主花色 1 向听冲纯清一色时, 不应被 1 分小平胡锁死
                if (
                    best_sh == 0
                    and best_tenpai_fan == 0
                    and best_live_at_min_sh <= 3
                    and sh == 1
                    and suit_totals[dom_suit] >= 12
                    and state.wall_count >= 22
                ):
                    wall_sc_fl = min(1.0, max(0.0, (state.wall_count - 16) / 24.0))
                    # 这一支不吃局势折价: 它是"0番2张窄口 vs 12张纯一色"的专项判别,
                    # 系数由 250 副模拟标定过(+3.98 vs +3.47), 用先验去覆盖标定不合适。
                    fan_pot += 0.90 * wall_sc_fl
            if init_7p <= 1 and len(hand.melds) == 0:
                after_7p = _seven_pairs_shanten_after(base_counts, void_idx)
                if after_7p <= init_7p:
                    # 无根普通 5 对子七对价值有限(单钓+不可碰), 仅在已 6 对子或带根/清一色时给全额七对红利
                    has_7p_root = any(cnt == 4 for i, cnt in enumerate(base_counts) if void_idx is None or i // 9 != void_idx)
                    fan_pot += config.w_seven_pairs if (init_7p == 0 or has_7p_root or has_flush_pot) else 0.22
            elif len(hand.melds) >= 2 and sh <= 2:
                # >=2 副露冲对对胡路线: 尽量不拆暗对/暗刻
                if hand.counts[idx] == 1:
                    pairs_kept = sum(1 for i, cnt in enumerate(base_counts) if cnt >= 2 and (void_idx is None or i // 9 != void_idx))
                    if len(hand.melds) + pairs_kept >= 4:
                        fan_pot += config.w_toitoi_pot
            # 不轻易拆 4 张根
            if hand.counts[idx] == 4:
                fan_pot -= config.w_root_keep
            # 1 向听两步听牌好型+番数期望(竞争 1 向听候选, 以及 10+ 张清一色 1 向听与 0 向听竞争时均精算)
            if (
                config.w_good_wait_1sh > 0.0
                and sh == 1
                and live > 0
                and (
                    (best_sh == 1 and live >= max(1, best_live_at_min_sh - 12))
                    or (best_sh == 0 and has_flush_pot and (idx // 9) != dom_suit)
                )
            ):
                gw = _one_shanten_good_wait_quality(
                    base_counts,
                    len(hand.melds),
                    void_idx,
                    c.get("useful") or [],
                    counts.unseen,
                    melds=hand.melds,
                    state=state,
                    floors=floors,
                )
                good_wait_term = config.w_good_wait_1sh * gw
            elif (
                config.w_good_wait_2sh > 0.0
                and best_sh == 2
                and sh == 2
                and live > 0
                and live >= max(1, best_live_at_min_sh - 8)
            ):
                q2 = _two_shanten_next_quality(
                    base_counts,
                    len(hand.melds),
                    void_idx,
                    c.get("useful") or [],
                    counts.unseen,
                    sh2_cache,
                    u1_cache,
                )
                good_wait_term = config.w_good_wait_2sh * q2
            # 1~2 向听可碰对子提速进张(非七对路线, 按对手缺门家数加权喂碰率)
            if config.w_pong_speedup > 0.0 and sh in (1, 2) and not (init_7p <= 1 and len(hand.melds) == 0):
                p_outs = _pong_speedup_outs(
                    base_counts,
                    len(hand.melds),
                    void_idx,
                    sh,
                    counts.unseen,
                    suit_void_counts=suit_void_counts,
                    w_void_suit_pong=config.w_void_suit_pong,
                )
                if p_outs > 0:
                    pong_term = config.w_pong_speedup * math.log1p(p_outs)
            shape_term = config.w_shape_conn * _shape_quality(base_counts, void_idx)
        else:
            shape_term = 0.0
        base_counts[idx] += 1

        # 3) 防守分
        def_pen = -config.w_defense * def_mult * exp_dealin_loss

        ev = offense + good_wait_term + pong_term + fan_pot + shape_term + def_pen

        # 生成简明理由标签
        reasons: list[str] = []
        if sh == 0:
            if live == 0:
                reasons.append("死听(残局可保叫)" if state.wall_count <= 18 else "死听")
            else:
                mx_fan = c.get("max_fan") or 0
                reasons.append(f"听牌{live}张(最高{mx_fan}番)")
                # 听口在墙上已无实张, 但仍排第一时, 必须说清是哪一笔分在撑着
                if wall_mass <= 0.0 and endgame_chajiao_value > 0:
                    reasons.append(f"牌全在墙外·靠残局保叫({endgame_chajiao_value:.2f})占优")
        else:
            reasons.append(f"{sh}向听·{live}进张")
            if unready_chajiao_pen >= 0.10:
                reasons.append(f"未听赔查叫(扣{unready_chajiao_pen:.2f})")
        if good_wait_term >= 0.42:
            reasons.append("好型听口")
        if fan_pot >= 0.3:
            reasons.append("保留大番路线")
            if flush_sit < 0.95 and flush_sit_note:
                reasons.append(flush_sit_note)
        if d_row and d_row.get("safe_all"):
            reasons.append("100%安全")
        elif exp_dealin_loss >= 0.25:
            reasons.append(f"防点炮(扣{abs(def_pen):.2f})")

        item = dict(c)
        item.update(
            ev_score=round(ev, 4),
            ev_offense=round(offense + good_wait_term + pong_term + shape_term, 3),
            ev_defense=round(def_pen, 3),
            ev_fan=round(fan_pot, 3),
            ev_exp_dealin_loss=round(exp_dealin_loss, 4),
            ev_reason=" · ".join(reasons),
        )
        scored.append(item)

    scored.sort(key=lambda item: (-item["ev_score"], item["shanten_after"], -item["live"], item["index"]))
    _flush_push_override(scored, state, hand, config, base_score, dom_suit, suit_totals, flush_sit)
    return scored


def evaluate_hand_ev_state(
    state: AssistantState,
    hand: Hand,
    counts: TileCounts,
    eff_unseen: tuple[int, ...],
    *,
    opp_reads: dict[int, OpponentRead] | None = None,
    floors: dict[int, list[int]] | None = None,
    config: DiscardV2Config = DEFAULT_DISCARD_V2_CONFIG,
    compute_1sh_lookahead: bool = True,
    winners: list | None = None,
) -> tuple[float, int, int, int | None]:
    """用与 discard_v2 完全一致的度量衡, 评估任意 3k+1 手牌的静态综合期望值(EV)。

    供碰牌/不碰参谋做同口径 EV 对比(彻底消灭“好牌碰烂”与“漏碰大番”)。
    返回: (ev_score, shanten, live, max_fan)
    """
    from assistant.own_hand import wait_table

    void_code = state.me.void_suit
    void_suit = Suit(void_code) if void_code else None
    void_idx = SUITS.index(void_suit) if void_suit is not None else None
    base_score = max(1, state.rule_config.base_score)
    reads = opp_reads or {}
    active_n = max(1, len(state.active_opponents()))
    fixed_melds = len(hand.melds)

    sh = fast_shanten_hand(hand.counts, fixed_melds, void_idx)
    useful_idxs = fast_useful_indices(hand.counts, fixed_melds, void_idx, sh)
    useful = [{"index": u, "remaining": eff_unseen[u]} for u in useful_idxs]
    live = sum(u["remaining"] for u in useful)

    endgame_chajiao_value, dead_wait_pen_scale = _endgame_chajiao_state(state, config, reads, base_score)

    max_fan: int | None = None
    if sh == 0:
        # 必须把 wall_expected 传下去: 少了它 wait 行没有"墙里还有几张",
        # wait_mass 会退化成按牌面剩余全额算, 碰/不碰的对比就又失真了
        from assistant.danger import estimate_wall_expected

        w_exp, win_exp, opp_exp = estimate_wall_expected(state, counts, winners or [], floors)
        waits = wait_table(hand, void_suit, counts, state, eff_unseen, w_exp, win_exp, opp_exp)
        if waits and live > 0:
            max_fan = max((w["fan"] for w in waits if w["remaining"] > 0), default=max(w["fan"] for w in waits))
            ron_w = 0.68 if active_n >= 3 else (0.62 if active_n == 2 else 0.52)
            tsumo_w = 1.0 - ron_w
            raw_win_ev = 0.0
            for w in waits:
                rem = w["remaining"]
                if rem <= 0:
                    continue
                w_idx = tidx(from_label(w["tile"]))
                # 与 score_discard 同口径: 牌面剩余 != 可得张数, 墙里没有的部分只能算"被送出来"的那一份
                mass = wait_mass(w, _void_count_for(w_idx, state), active_n)
                if mass <= 0:
                    continue
                q_mult = _wait_quality_multiplier(w_idx, state, floors, skip_void=counting.WAIT_MASS_V2)
                ron_s = w["ron_score"] / base_score
                tsumo_s = (w["tsumo_each"] * max(1, w["tsumo_payers"])) / base_score
                raw_win_ev += mass * q_mult * (ron_w * ron_s + tsumo_w * tsumo_s)
            offense = config.w_tenpai_ev * math.log1p(raw_win_ev) + endgame_chajiao_value
            w_set = {tidx(from_label(w["tile"])) for w in waits}
            offense += _tenpai_upgrade_bonus(
                list(hand.counts), hand.melds, void_idx, live, w_set, eff_unseen, state.wall_count, config
            )
        else:
            offense = -config.w_dead_wait_pen * dead_wait_pen_scale + endgame_chajiao_value
        return offense, sh, live, max_fan

    suit_void_counts = _suit_void_counts(state)
    eff_live = _weighted_useful_live(useful, live, suit_void_counts, config.w_void_suit_live)
    offense = -config.w_shanten * sh + config.w_live_log * math.log1p(eff_live)
    if endgame_chajiao_value > 0.0:
        # 与 discard 评分同口径: 残局未听牌要倒赔查叫, 按流局前仍听不了牌的概率折算
        if sh <= 1 and live > 0:
            p_tenpai_by_end = p_draw_any(float(sum(eff_unseen)), float(live), my_remaining_draws(state))
        else:
            p_tenpai_by_end = 0.0
        offense -= endgame_chajiao_value * (1.0 - p_tenpai_by_end)
    base_counts = list(hand.counts)

    # 大番潜力(清一色 / 七对 / 对对胡 / 根)
    suit_totals = [sum(base_counts[s * 9 : (s + 1) * 9]) for s in range(3)]
    for m in hand.melds:
        suit_totals[SUITS.index(m.tiles[0].suit)] += 3
    dom_suit = max(range(3), key=lambda s: suit_totals[s])
    flush_sit, _ = _flush_situation(state, dom_suit, suit_totals[dom_suit], counts.unseen, reads, config)
    fan_pot = _flush_potential_bonus(
        base_counts, hand.melds, void_idx, sh, state, config, situation=flush_sit
    )
    sp_sh = _seven_pairs_shanten_after(base_counts, void_idx) if fixed_melds == 0 else 99
    if fixed_melds == 0 and sp_sh <= 1:
        has_7p_root = any(cnt == 4 for i, cnt in enumerate(base_counts) if void_idx is None or i // 9 != void_idx)
        fan_pot += config.w_seven_pairs if (sp_sh == 0 or has_7p_root or (suit_totals[dom_suit] >= 10 and dom_suit != void_idx)) else 0.22
    elif fixed_melds >= 2 and sh <= 2:
        pairs_kept = sum(1 for i, cnt in enumerate(base_counts) if cnt >= 2 and (void_idx is None or i // 9 != void_idx))
        if fixed_melds + pairs_kept >= 4:
            fan_pot += config.w_toitoi_pot
    roots = sum(1 for cnt in base_counts if cnt == 4) + sum(1 for m in hand.melds if m.kind is MeldKind.KONG)
    fan_pot += 0.14 * roots

    good_wait_term = 0.0
    if compute_1sh_lookahead and config.w_good_wait_1sh > 0.0 and sh == 1 and live > 0:
        gw = _one_shanten_good_wait_quality(
            base_counts,
            fixed_melds,
            void_idx,
            useful,
            eff_unseen,
            melds=hand.melds,
            state=state,
            floors=floors,
        )
        good_wait_term = config.w_good_wait_1sh * gw

    pong_term = 0.0
    if config.w_pong_speedup > 0.0 and sh in (1, 2) and not (fixed_melds == 0 and sp_sh <= 1):
        p_outs = _pong_speedup_outs(
            base_counts,
            fixed_melds,
            void_idx,
            sh,
            eff_unseen,
            suit_void_counts=suit_void_counts,
            w_void_suit_pong=config.w_void_suit_pong,
        )
        if p_outs > 0:
            pong_term = config.w_pong_speedup * math.log1p(p_outs)

    shape_term = config.w_shape_conn * _shape_quality(base_counts, void_idx)
    return offense + good_wait_term + pong_term + fan_pot + shape_term, sh, live, max_fan


def discard_v2_sampling_probs(
    ranked: Sequence[dict],
    *,
    top_k: int = 3,
    max_gap: float = 0.25,
    temperature: float = 0.08,
) -> list[float]:
    """根据 score_discard_candidates_v2 的排序结果计算受控随机抽样概率。"""
    if top_k < 1:
        raise ValueError("top_k must be >= 1")
    if max_gap < 0.0:
        raise ValueError("max_gap must be >= 0.0")
    if temperature < 0.0:
        raise ValueError("temperature must be >= 0.0")
    if not ranked:
        return []

    best_ev = ranked[0]["ev_score"]
    kept = [item for item in ranked[:top_k] if (best_ev - item["ev_score"]) <= max_gap]
    if not kept:
        kept = [ranked[0]]
    if len(kept) == 1:
        return [1.0]
    if temperature == 0.0:
        tied = [1.0 if item["ev_score"] == best_ev else 0.0 for item in kept]
        s = sum(tied)
        return [w / s for w in tied]

    weights = [math.exp(-(best_ev - item["ev_score"]) / temperature) for item in kept]
    total_w = sum(weights)
    return [w / total_w for w in weights]


def sample_discard_v2_index(
    ranked: Sequence[dict],
    *,
    rng: random.Random | None = None,
    top_k: int = 3,
    max_gap: float = 0.25,
    temperature: float = 0.08,
) -> int:
    if not ranked:
        raise ValueError("no legal discard candidates")
    probs = discard_v2_sampling_probs(ranked, top_k=top_k, max_gap=max_gap, temperature=temperature)
    if len(probs) == 1:
        return ranked[0]["index"]
    drawer = rng if rng is not None else random
    chosen = drawer.choices(ranked[: len(probs)], weights=probs, k=1)[0]
    return chosen["index"]
