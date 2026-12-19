//! Win checking, ting checking, and fan calculation matching `engine/win_check.py`,
//! `engine/ting_check.py`, and `engine/fan_calc.py` 1-to-1.

use crate::types::{tile_suit, Hand, MeldKind, RuleConfig, SelfDrawMode, NUM_TILES};

#[derive(Clone, Copy, Debug, Default)]
pub struct WinContext {
    pub self_draw: bool,
    pub after_kong: bool,
    pub robbing_kong: bool,
    pub haidi: bool,
}

#[derive(Clone, Copy, Debug)]
pub struct FanResult {
    pub fan: i32,
    pub score_per_payer: i32,
}

#[inline]
pub fn has_void_suit(hand: &Hand, void_suit: Option<u8>) -> bool {
    let Some(vs) = void_suit else {
        return false;
    };
    let start = (vs as usize) * 9;
    for i in start..(start + 9) {
        if hand.counts[i] > 0 {
            return true;
        }
    }
    false
}

#[inline]
pub fn is_seven_pairs(hand: &Hand) -> bool {
    if !hand.melds.is_empty() || hand.size() != 14 {
        return false;
    }
    let mut pairs = 0usize;
    for &c in &hand.counts {
        if c == 2 {
            pairs += 1;
        } else if c == 4 {
            pairs += 2;
        } else if c != 0 {
            return false;
        }
    }
    pairs == 7
}

fn can_split_suit_melds(counts: &mut [u8; 9], start: usize) -> bool {
    let mut i = start;
    while i < 9 && counts[i] == 0 {
        i += 1;
    }
    if i == 9 {
        return true;
    }
    if counts[i] >= 3 {
        counts[i] -= 3;
        if can_split_suit_melds(counts, i) {
            counts[i] += 3;
            return true;
        }
        counts[i] += 3;
    }
    if i <= 6 && counts[i + 1] > 0 && counts[i + 2] > 0 {
        counts[i] -= 1;
        counts[i + 1] -= 1;
        counts[i + 2] -= 1;
        if can_split_suit_melds(counts, i) {
            counts[i] += 1;
            counts[i + 1] += 1;
            counts[i + 2] += 1;
            return true;
        }
        counts[i] += 1;
        counts[i + 1] += 1;
        counts[i + 2] += 1;
    }
    false
}

fn can_split_all_melds(counts: &[u8; NUM_TILES]) -> bool {
    for suit in 0..3 {
        let base = suit * 9;
        let mut s_cnt = [0u8; 9];
        let mut total = 0u8;
        for r in 0..9 {
            let c = counts[base + r];
            s_cnt[r] = c;
            total += c;
        }
        if total % 3 != 0 {
            return false;
        }
        if total > 0 && !can_split_suit_melds(&mut s_cnt, 0) {
            return false;
        }
    }
    true
}

pub fn is_standard_win(hand: &Hand) -> bool {
    let fixed_meld_count = hand
        .melds
        .iter()
        .filter(|m| matches!(m.kind, MeldKind::Chow | MeldKind::Pong | MeldKind::Kong))
        .count();
    if fixed_meld_count > 4 {
        return false;
    }
    let needed_hand_melds = 4 - fixed_meld_count;
    if hand.size() != needed_hand_melds * 3 + 2 {
        return false;
    }

    let mut work = hand.counts;
    for pair_idx in 0..NUM_TILES {
        if work[pair_idx] < 2 {
            continue;
        }
        work[pair_idx] -= 2;
        if can_split_all_melds(&work) {
            return true;
        }
        work[pair_idx] += 2;
    }
    false
}

#[inline]
pub fn can_win(hand: &Hand, void_suit: Option<u8>) -> bool {
    if has_void_suit(hand, void_suit) {
        return false;
    }
    is_seven_pairs(hand) || is_standard_win(hand)
}

fn is_pure_suit(hand: &Hand) -> bool {
    let mut suit_mask: u8 = 0;
    for (idx, &c) in hand.counts.iter().enumerate() {
        if c > 0 {
            suit_mask |= 1 << tile_suit(idx as u8);
        }
    }
    for m in &hand.melds {
        suit_mask |= 1 << tile_suit(m.tile);
    }
    suit_mask.count_ones() == 1
}

fn root_count(hand: &Hand) -> i32 {
    let mut counts = hand.counts;
    for m in &hand.melds {
        let add = match m.kind {
            MeldKind::Pong => 3,
            MeldKind::Kong => 4,
            MeldKind::Chow => 1,
        };
        if m.kind == MeldKind::Chow {
            counts[m.tile as usize] += 1;
            counts[m.tile as usize + 1] += 1;
            counts[m.tile as usize + 2] += 1;
        } else {
            counts[m.tile as usize] += add;
        }
    }
    counts.iter().filter(|&&c| c >= 4).count() as i32
}

fn is_pongs_and_pair(counts: &[u8; NUM_TILES]) -> bool {
    let mut work = *counts;
    for idx in 0..NUM_TILES {
        if work[idx] >= 2 {
            work[idx] -= 2;
            if work.iter().all(|&c| c % 3 == 0) {
                return true;
            }
            work[idx] += 2;
        }
    }
    false
}

fn is_all_pongs(hand: &Hand) -> bool {
    if !is_standard_win(hand) {
        return false;
    }
    if hand.melds.iter().any(|m| m.kind == MeldKind::Chow) {
        return false;
    }
    is_pongs_and_pair(&hand.counts)
}

fn is_jin_gou_diao(hand: &Hand) -> bool {
    let fixed_meld_count = hand
        .melds
        .iter()
        .filter(|m| matches!(m.kind, MeldKind::Pong | MeldKind::Kong))
        .count();
    fixed_meld_count == 4 && hand.size() == 2 && hand.counts.iter().any(|&c| c == 2)
}

#[inline]
fn base_pow_score(fan: i32, config: RuleConfig) -> i32 {
    config.base_score * (1i32 << (fan as u32))
}

pub fn calculate_fan(hand: &Hand, context: WinContext, config: RuleConfig) -> Result<FanResult, &'static str> {
    let mut fan = 0i32;

    if is_seven_pairs(hand) {
        fan += 2;
    } else if is_jin_gou_diao(hand) {
        fan += 2;
    } else if is_all_pongs(hand) {
        fan += 1;
    } else if is_standard_win(hand) {
        // ping_hu: +0
    } else {
        return Err("hand is not a winning hand");
    }

    if is_pure_suit(hand) {
        fan += 2;
    }

    fan += root_count(hand);

    if context.after_kong {
        fan += 1;
    }
    if context.robbing_kong {
        fan += 1;
    }
    if context.haidi {
        fan += 1;
    }

    fan = fan.min(config.max_fan);
    let mut score = base_pow_score(fan, config);

    if context.self_draw {
        if config.self_draw_mode == SelfDrawMode::AddFan && fan < config.max_fan {
            fan += 1;
            score = base_pow_score(fan, config);
        } else {
            score += config.base_score;
        }
    }

    Ok(FanResult {
        fan,
        score_per_payer: score,
    })
}

pub fn ting_tiles(hand: &Hand, void_suit: Option<u8>) -> Vec<u8> {
    if hand.size() % 3 != 1 {
        return Vec::new();
    }
    let mut result = Vec::new();
    let mut trial = hand.clone();
    for idx in 0..NUM_TILES {
        if trial.counts[idx] >= 4 {
            continue;
        }
        trial.counts[idx] += 1;
        if can_win(&trial, void_suit) {
            result.push(idx as u8);
        }
        trial.counts[idx] -= 1;
    }
    result
}

pub fn max_ting_fan(hand: &Hand, config: RuleConfig, void_suit: Option<u8>) -> Option<i32> {
    let waits = ting_tiles(hand, void_suit);
    if waits.is_empty() {
        return None;
    }
    let mut best = -1i32;
    let mut trial = hand.clone();
    for t in waits {
        trial.counts[t as usize] += 1;
        if let Ok(res) = calculate_fan(&trial, WinContext::default(), config) {
            if res.fan > best {
                best = res.fan;
            }
        }
        trial.counts[t as usize] -= 1;
    }
    if best < 0 {
        None
    } else {
        Some(best)
    }
}
