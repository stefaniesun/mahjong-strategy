//! Core types and exact 637-action space mapping matching `state/action_space.py`.

pub const NUM_TILES: usize = 27;
pub const ACTION_SPACE_SIZE: usize = 637;

pub const ACT_DISCARD_BASE: usize = 0; // 0..27
pub const ACT_PONG_BASE: usize = 27; // 27..54
pub const ACT_WIN: usize = 54;
pub const ACT_SELF_WIN: usize = 55;
pub const ACT_ROB_KONG_WIN: usize = 56;
pub const ACT_PASS: usize = 57;
pub const ACT_KONG_EXPOSED_BASE: usize = 58; // 58..85
pub const ACT_KONG_CONCEALED_BASE: usize = 85; // 85..112
pub const ACT_KONG_ADDED_BASE: usize = 112; // 112..139
pub const ACT_DECLARE_VOID_BASE: usize = 139; // 139..142
pub const ACT_SWAP_THREE_BASE: usize = 142; // 142..637 (3 * 165 = 495)

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SelfDrawMode {
    AddDi,
    AddFan,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RuleConfig {
    pub base_score: i32,
    pub ming_gang_each: i32,
    pub buji_gang_each: i32,
    pub max_fan: i32,
    pub self_draw_mode: SelfDrawMode,
}

impl Default for RuleConfig {
    fn default() -> Self {
        // Matches configs/rules.yaml default: base_score=1, max_fan=3, add_di
        Self {
            base_score: 1,
            ming_gang_each: 1,
            buji_gang_each: 0,
            max_fan: 3,
            self_draw_mode: SelfDrawMode::AddDi,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    SwapThree,
    DeclareVoid,
    Play,
    Finished,
}

impl Phase {
    pub fn as_str(self) -> &'static str {
        match self {
            Phase::SwapThree => "swap_three",
            Phase::DeclareVoid => "declare_void",
            Phase::Play => "play",
            Phase::Finished => "finished",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MeldKind {
    Chow,
    Pong,
    Kong,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Meld {
    pub kind: MeldKind,
    pub tile: u8, // Representative tile (for Pong/Kong all tiles equal `tile`)
    pub exposed: bool,
    pub from_player: Option<usize>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GangKind {
    Exposed,
    Concealed,
    Added,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GangRecord {
    pub gang_id: i32,
    pub gang_player: usize,
    pub gang_type: GangKind,
    pub payments: Vec<(usize, i32)>,
    pub transferred_to: Vec<usize>,
    pub transfer_count: i32,
    pub refunded: bool,
}

impl GangRecord {
    pub fn total_amount(&self) -> i32 {
        self.payments.iter().map(|&(_, amt)| amt).sum()
    }
}

#[derive(Clone, Debug, Default)]
pub struct Hand {
    pub counts: [u8; NUM_TILES],
    pub melds: Vec<Meld>,
}

impl Hand {
    #[inline]
    pub fn size(&self) -> usize {
        self.counts.iter().map(|&c| c as usize).sum()
    }

    #[inline]
    pub fn count(&self, tile: u8) -> u8 {
        self.counts[tile as usize]
    }

    #[inline]
    pub fn add(&mut self, tile: u8) -> Result<(), &'static str> {
        let idx = tile as usize;
        if idx >= NUM_TILES {
            return Err("tile index out of range");
        }
        if self.counts[idx] >= 4 {
            return Err("cannot hold more than four copies of a tile");
        }
        self.counts[idx] += 1;
        Ok(())
    }

    #[inline]
    pub fn remove(&mut self, tile: u8) -> Result<(), &'static str> {
        let idx = tile as usize;
        if idx >= NUM_TILES || self.counts[idx] == 0 {
            return Err("tile not in hand");
        }
        self.counts[idx] -= 1;
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Action {
    Discard(u8),
    Pong(u8),
    Win,
    SelfWin,
    RobKongWin,
    Pass,
    Kong(u8, GangKind),
    DeclareVoid(u8), // suit: 0=W, 1=T, 2=B
    SwapThree([u8; 3]),
}

#[inline]
pub fn tile_suit(tile: u8) -> u8 {
    tile / 9
}

#[inline]
pub fn swap_direction_from_dice_sum(total: u8) -> i32 {
    match total {
        2 | 6 | 10 => 1,
        3 | 5 | 7 | 9 | 11 => 2,
        4 | 8 | 12 => -1,
        _ => panic!("dice sum must be in 2..=12"),
    }
}

/// Exact mapping of sorted same-suit triple `(t0, t1, t2)` -> action index in `142..637`.
/// Matches `state/action_space.py` nested loops over `first <= second <= third`.
pub fn swap_triple_to_action_index(t0: u8, t1: u8, t2: u8) -> usize {
    let suit = t0 / 9;
    let a = (t0 % 9) as usize;
    let b = (t1 % 9) as usize;
    let c = (t2 % 9) as usize;
    // Count how many triples precede (a, b, c) within a 9-rank suit (0 <= x <= y <= z < 9).
    let mut offset = 0usize;
    for x in 0..9 {
        if x < a {
            // Number of (y, z) with x <= y <= z < 9 is (9 - x) * (10 - x) / 2
            let rem = 9 - x;
            offset += rem * (rem + 1) / 2;
        } else {
            for y in x..9 {
                if y < b {
                    offset += 9 - y;
                } else {
                    offset += c - y;
                    break;
                }
            }
            break;
        }
    }
    ACT_SWAP_THREE_BASE + (suit as usize) * 165 + offset
}

pub fn action_index_to_swap_triple(action_idx: usize) -> Option<[u8; 3]> {
    if action_idx < ACT_SWAP_THREE_BASE || action_idx >= ACTION_SPACE_SIZE {
        return None;
    }
    let rel = action_idx - ACT_SWAP_THREE_BASE;
    let suit = (rel / 165) as u8;
    let mut rem_off = rel % 165;
    let base = suit * 9;
    for a in 0..9u8 {
        let n = (9 - a) as usize;
        let block = n * (n + 1) / 2;
        if rem_off < block {
            for b in a..9u8 {
                let row = (9 - b) as usize;
                if rem_off < row {
                    let c = b + rem_off as u8;
                    return Some([base + a, base + b, base + c]);
                }
                rem_off -= row;
            }
        }
        rem_off -= block;
    }
    None
}

pub fn action_to_index(action: Action) -> usize {
    match action {
        Action::Discard(t) => ACT_DISCARD_BASE + t as usize,
        Action::Pong(t) => ACT_PONG_BASE + t as usize,
        Action::Win => ACT_WIN,
        Action::SelfWin => ACT_SELF_WIN,
        Action::RobKongWin => ACT_ROB_KONG_WIN,
        Action::Pass => ACT_PASS,
        Action::Kong(t, GangKind::Exposed) => ACT_KONG_EXPOSED_BASE + t as usize,
        Action::Kong(t, GangKind::Concealed) => ACT_KONG_CONCEALED_BASE + t as usize,
        Action::Kong(t, GangKind::Added) => ACT_KONG_ADDED_BASE + t as usize,
        Action::DeclareVoid(s) => ACT_DECLARE_VOID_BASE + s as usize,
        Action::SwapThree([t0, t1, t2]) => swap_triple_to_action_index(t0, t1, t2),
    }
}

pub fn index_to_action(idx: usize) -> Option<Action> {
    if idx < 27 {
        Some(Action::Discard(idx as u8))
    } else if idx < 54 {
        Some(Action::Pong((idx - 27) as u8))
    } else if idx == ACT_WIN {
        Some(Action::Win)
    } else if idx == ACT_SELF_WIN {
        Some(Action::SelfWin)
    } else if idx == ACT_ROB_KONG_WIN {
        Some(Action::RobKongWin)
    } else if idx == ACT_PASS {
        Some(Action::Pass)
    } else if idx < 85 {
        Some(Action::Kong((idx - 58) as u8, GangKind::Exposed))
    } else if idx < 112 {
        Some(Action::Kong((idx - 85) as u8, GangKind::Concealed))
    } else if idx < 139 {
        Some(Action::Kong((idx - 112) as u8, GangKind::Added))
    } else if idx < 142 {
        Some(Action::DeclareVoid((idx - 139) as u8))
    } else if idx < ACTION_SPACE_SIZE {
        action_index_to_swap_triple(idx).map(Action::SwapThree)
    } else {
        None
    }
}
