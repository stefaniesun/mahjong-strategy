//! Complete Sichuan Mahjong ("血战到底") game state machine matching `engine/game.py`
//! and `engine/settlement.py` 1-to-1.

use crate::types::{
    action_to_index, index_to_action, swap_direction_from_dice_sum, Action, GangKind, GangRecord,
    Hand, Meld, MeldKind, Phase, RuleConfig, ACTION_SPACE_SIZE, NUM_TILES,
};
use crate::win::{calculate_fan, can_win, has_void_suit, max_ting_fan, ting_tiles, WinContext};

/// Lightweight deterministic PRNG (SplitMix64) with zero external crate dependencies.
#[derive(Clone, Debug)]
pub struct FastRng {
    state: u64,
}

impl FastRng {
    pub fn new(seed: u64) -> Self {
        Self {
            state: seed.wrapping_add(0x9E37_79B9_7F4A_7C15),
        }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[inline]
    pub fn gen_range(&mut self, upper: usize) -> usize {
        debug_assert!(upper > 0);
        (self.next_u64() as usize) % upper
    }

    pub fn shuffle<T>(&mut self, slice: &mut [T]) {
        for i in (1..slice.len()).rev() {
            let j = self.gen_range(i + 1);
            slice.swap(i, j);
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PendingDiscard {
    pub discarder: usize,
    pub tile: u8,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PendingRobKong {
    pub kong_player: usize,
    pub tile: u8,
    pub immediate: bool,
    pub winners: Vec<usize>,
    pub robbers: Vec<usize>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WinKind {
    Discard,
    SelfDraw,
    RobKong,
}

pub const EV_DISCARD: u8 = 0;
pub const EV_PONG: u8 = 1;
pub const EV_KONG_EXPOSED: u8 = 2;
pub const EV_KONG_CONCEALED: u8 = 3;
pub const EV_KONG_ADDED: u8 = 4;
pub const EV_WIN_DISCARD_OR_ROB: u8 = 5;
pub const EV_WIN_SELF_DRAW: u8 = 6;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DiscardEvent {
    pub player: u8,
    pub tile: u8,
    pub tsumogiri: bool,
    pub after_meld: bool,
    pub turn_index: u8,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ActionEvent {
    pub player: u8,
    pub tile: u8,
    pub kind: u8,
    pub tsumogiri: bool,
    pub after_meld: bool,
    pub seq_index: u16,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WinRecord {
    pub tile: Option<u8>,
    pub kind: WinKind,
    pub from_player: Option<usize>,
}

#[derive(Clone, Debug)]
pub struct GameEngine {
    pub config: RuleConfig,
    pub hands: [Hand; 4],
    pub wall: Vec<u8>,
    pub dealer: usize,
    pub current_player: usize,
    pub phase: Phase,
    pub void_suits: [Option<u8>; 4],
    pub scores: [i32; 4],
    pub won: [bool; 4],
    pub win_order: Vec<usize>,
    pub win_records: [Option<WinRecord>; 4],
    pub last_drawn: [Option<u8>; 4],
    pub rivers: [Vec<u8>; 4],
    pub discard_events: Vec<DiscardEvent>,
    pub action_events: Vec<ActionEvent>,
    pub after_meld_turn: [bool; 4],
    pub swap_choices: [Option<[u8; 3]>; 4],
    pub swap_received: [Option<[u8; 3]>; 4],
    pub swap_direction: i32,
    pub dice: (u8, u8),
    pub pending_discard: Option<PendingDiscard>,
    pub pending_winners: Vec<usize>,
    pub pending_discard_winners_done: Vec<usize>,
    pub pending_passed_winners: Vec<(usize, bool, i32)>,
    pub pending_passers: Vec<usize>,
    pub pending_rob_kong: Option<PendingRobKong>,
    pub passed_hu_lock: [bool; 4],
    pub passed_fan: [i32; 4],
    pub gang_records: Vec<GangRecord>,
    pub next_gang_id: i32,
    pub last_transferable_gang_id: Option<i32>,
    pub after_kong_discard_player: Option<usize>,
    pub current_draw_after_kong: bool,
    pub current_draw_last_wall: bool,
    pub pending_discard_after_kong: bool,
    pub pending_discard_last_wall: bool,
    pub finished: bool,
    pub next_dealer: Option<usize>,
    pub first_win_multi_discarder: Option<usize>,
}

impl GameEngine {
    pub fn new(config: RuleConfig) -> Self {
        Self {
            config,
            hands: Default::default(),
            wall: Vec::with_capacity(108),
            dealer: 0,
            current_player: 0,
            phase: Phase::SwapThree,
            void_suits: [None; 4],
            scores: [0; 4],
            won: [false; 4],
            win_order: Vec::with_capacity(4),
            win_records: [None; 4],
            last_drawn: [None; 4],
            rivers: Default::default(),
            discard_events: Vec::with_capacity(80),
            action_events: Vec::with_capacity(140),
            after_meld_turn: [false; 4],
            swap_choices: [None; 4],
            swap_received: [None; 4],
            swap_direction: 1,
            dice: (1, 1),
            pending_discard: None,
            pending_winners: Vec::new(),
            pending_discard_winners_done: Vec::new(),
            pending_passed_winners: Vec::new(),
            pending_passers: Vec::new(),
            pending_rob_kong: None,
            passed_hu_lock: [false; 4],
            passed_fan: [0; 4],
            gang_records: Vec::new(),
            next_gang_id: 1,
            last_transferable_gang_id: None,
            after_kong_discard_player: None,
            current_draw_after_kong: false,
            current_draw_last_wall: false,
            pending_discard_after_kong: false,
            pending_discard_last_wall: false,
            finished: false,
            next_dealer: None,
            first_win_multi_discarder: None,
        }
    }

    pub fn reset(&mut self, seed: u64, dealer: usize) {
        let mut rng = FastRng::new(seed);
        let mut wall = Vec::with_capacity(108);
        for t in 0..NUM_TILES as u8 {
            for _ in 0..4 {
                wall.push(t);
            }
        }
        rng.shuffle(&mut wall);
        let d1 = (rng.gen_range(6) + 1) as u8;
        let d2 = (rng.gen_range(6) + 1) as u8;
        self.reset_from_wall(wall, dealer, (d1, d2))
            .expect("internal wall always valid");
    }

    /// Initialize from an exact 108-tile wall (popped from back, matching Python `wall.pop()`),
    /// dealer in `0..4`, and dice `(d1, d2)` in `1..=6`.
    pub fn reset_from_wall(
        &mut self,
        mut wall: Vec<u8>,
        dealer: usize,
        dice: (u8, u8),
    ) -> Result<(), &'static str> {
        if wall.len() != 108 {
            return Err("wall must contain exactly 108 tiles");
        }
        if dealer >= 4 {
            return Err("dealer must be in 0..4");
        }
        let dice_sum = dice.0 + dice.1;
        if !(2..=12).contains(&dice_sum) {
            return Err("dice sum must be in 2..=12");
        }

        let mut hands: [Hand; 4] = Default::default();
        for player in 0..4 {
            let draw_count = if player == dealer { 14 } else { 13 };
            for _ in 0..draw_count {
                let tile = wall.pop().ok_or("wall underflow")?;
                hands[player].add(tile)?;
            }
        }

        self.hands = hands;
        self.wall = wall;
        self.dealer = dealer;
        self.current_player = dealer;
        self.phase = Phase::SwapThree;
        self.void_suits = [None; 4];
        self.scores = [0; 4];
        self.won = [false; 4];
        self.win_order.clear();
        self.win_records = [None; 4];
        self.last_drawn = [None; 4];
        for r in &mut self.rivers {
            r.clear();
        }
        self.discard_events.clear();
        self.action_events.clear();
        self.after_meld_turn = [false; 4];
        self.swap_choices = [None; 4];
        self.swap_received = [None; 4];
        self.swap_direction = swap_direction_from_dice_sum(dice_sum);
        self.dice = dice;
        self.pending_discard = None;
        self.pending_winners.clear();
        self.pending_discard_winners_done.clear();
        self.pending_passed_winners.clear();
        self.pending_passers.clear();
        self.pending_rob_kong = None;
        self.passed_hu_lock = [false; 4];
        self.passed_fan = [0; 4];
        self.gang_records.clear();
        self.next_gang_id = 1;
        self.last_transferable_gang_id = None;
        self.after_kong_discard_player = None;
        self.current_draw_after_kong = false;
        self.current_draw_last_wall = false;
        self.pending_discard_after_kong = false;
        self.pending_discard_last_wall = false;
        self.finished = false;
        self.next_dealer = None;
        self.first_win_multi_discarder = None;
        Ok(())
    }

    /// Matches `play/session.py:next_actor(game)`.
    pub fn next_actor(&self) -> Option<usize> {
        if self.finished {
            return None;
        }
        match self.phase {
            Phase::SwapThree => (0..4).find(|&p| self.swap_choices[p].is_none()),
            Phase::DeclareVoid => (0..4).find(|&p| self.void_suits[p].is_none()),
            Phase::Play => {
                if let Some(ref prk) = self.pending_rob_kong {
                    return prk.winners.first().copied();
                }
                if let Some(pd) = self.pending_discard {
                    if let Some(&w) = self.pending_winners.first() {
                        return Some(w);
                    }
                    for offset in 1..4 {
                        let p = (pd.discarder + offset) % 4;
                        if !self.won[p] && !self.pending_passers.contains(&p) {
                            return Some(p);
                        }
                    }
                    return None;
                }
                Some(self.current_player)
            }
            Phase::Finished => None,
        }
    }

    pub fn legal_actions(&self, player: usize) -> Vec<Action> {
        if self.finished || player >= 4 {
            return Vec::new();
        }
        match self.phase {
            Phase::SwapThree => {
                if self.swap_choices[player].is_some() {
                    return Vec::new();
                }
                let mut actions = Vec::new();
                let counts = &self.hands[player].counts;
                for suit in 0..3u8 {
                    let base = (suit * 9) as usize;
                    for a in 0..9usize {
                        if counts[base + a] == 0 {
                            continue;
                        }
                        for b in a..9usize {
                            let need_b = if b == a { 2 } else { 1 };
                            if counts[base + b] < need_b {
                                continue;
                            }
                            for c in b..9usize {
                                let ok = if a == b && b == c {
                                    counts[base + a] >= 3
                                } else if a == b {
                                    counts[base + c] >= 1
                                } else if b == c {
                                    counts[base + b] >= 2
                                } else {
                                    counts[base + c] >= 1
                                };
                                if ok {
                                    actions.push(Action::SwapThree([
                                        (base + a) as u8,
                                        (base + b) as u8,
                                        (base + c) as u8,
                                    ]));
                                }
                            }
                        }
                    }
                }
                actions
            }
            Phase::DeclareVoid => {
                if self.void_suits[player].is_some() {
                    return Vec::new();
                }
                vec![
                    Action::DeclareVoid(0),
                    Action::DeclareVoid(1),
                    Action::DeclareVoid(2),
                ]
            }
            Phase::Play => {
                if let Some(ref prk) = self.pending_rob_kong {
                    if prk.winners.contains(&player) {
                        return vec![Action::RobKongWin, Action::Pass];
                    }
                    return Vec::new();
                }
                if let Some(pd) = self.pending_discard {
                    if !self.pending_winners.is_empty() {
                        if self.pending_winners.contains(&player) {
                            return vec![Action::Win, Action::Pass];
                        }
                        return Vec::new();
                    }
                    if player == pd.discarder
                        || self.pending_passers.contains(&player)
                        || self.won[player]
                    {
                        return Vec::new();
                    }
                    let mut actions = Vec::with_capacity(3);
                    let cnt = self.hands[player].count(pd.tile);
                    if cnt >= 2 {
                        actions.push(Action::Pong(pd.tile));
                    }
                    if self.wall.len() > 1 && cnt >= 3 {
                        actions.push(Action::Kong(pd.tile, GangKind::Exposed));
                    }
                    actions.push(Action::Pass);
                    return actions;
                }

                if player != self.current_player || self.won[player] {
                    return Vec::new();
                }
                let mut actions = Vec::with_capacity(18);
                for t in 0..NUM_TILES {
                    if self.hands[player].counts[t] > 0 {
                        actions.push(Action::Discard(t as u8));
                    }
                }
                if self.can_self_win_turn(player) && can_win(&self.hands[player], self.void_suits[player]) {
                    actions.push(Action::SelfWin);
                }
                if self.wall.len() > 1 {
                    for t in 0..NUM_TILES {
                        if self.hands[player].counts[t] == 4 {
                            actions.push(Action::Kong(t as u8, GangKind::Concealed));
                        }
                    }
                    for m in &self.hands[player].melds {
                        if m.kind == MeldKind::Pong && self.hands[player].count(m.tile) >= 1 {
                            actions.push(Action::Kong(m.tile, GangKind::Added));
                        }
                    }
                }
                actions
            }
            Phase::Finished => Vec::new(),
        }
    }

    pub fn set_config(&mut self, config: RuleConfig) {
        self.config = config;
    }

    #[inline]
    fn push_action_event(
        &mut self,
        player: usize,
        tile: u8,
        kind: u8,
        tsumogiri: bool,
        after_meld: bool,
    ) {
        let seq_index = self.action_events.len().min(u16::MAX as usize) as u16;
        self.action_events.push(ActionEvent {
            player: player as u8,
            tile,
            kind,
            tsumogiri,
            after_meld,
            seq_index,
        });
    }

    #[inline]
    fn can_self_win_turn(&self, player: usize) -> bool {
        if self.last_drawn[player].is_some() {
            return true;
        }
        // Dealer opening 14-tile Tenhou only; strictly forbids SelfWin right after Pong
        player == self.dealer
            && self.win_order.is_empty()
            && self.rivers.iter().all(|r| r.is_empty())
            && self.hands.iter().all(|h| h.melds.is_empty())
    }

    pub fn legal_action_indices(&self, player: usize) -> Vec<usize> {
        let mut indices: Vec<usize> = self
            .legal_actions(player)
            .into_iter()
            .map(action_to_index)
            .collect();
        indices.sort_unstable();
        indices.dedup();
        indices
    }

    pub fn legal_mask(&self, player: usize) -> [bool; ACTION_SPACE_SIZE] {
        let mut mask = [false; ACTION_SPACE_SIZE];
        for act in self.legal_actions(player) {
            mask[action_to_index(act)] = true;
        }
        mask
    }

    pub fn step_index(&mut self, player: usize, action_idx: usize) -> Result<(), &'static str> {
        let action = index_to_action(action_idx).ok_or("action index out of range")?;
        self.step(player, action)
    }

    pub fn step(&mut self, player: usize, action: Action) -> Result<(), &'static str> {
        if self.finished {
            return Err("game is finished");
        }
        if !self.legal_actions(player).contains(&action) {
            return Err("illegal action for player");
        }
        match self.phase {
            Phase::SwapThree => self.step_swap(player, action),
            Phase::DeclareVoid => self.step_declare_void(player, action),
            Phase::Play => {
                if self.pending_rob_kong.is_some() {
                    self.step_rob_kong_response(player, action)
                } else {
                    self.step_play(player, action)
                }
            }
            Phase::Finished => Err("game is finished"),
        }
    }

    fn step_swap(&mut self, player: usize, action: Action) -> Result<(), &'static str> {
        let Action::SwapThree(tiles) = action else {
            return Err("swap phase requires swap_three");
        };
        for &t in &tiles {
            self.hands[player].remove(t)?;
        }
        self.swap_choices[player] = Some(tiles);
        if self.swap_choices.iter().all(|c| c.is_some()) {
            let choices = self.swap_choices;
            for (giver, opt_tiles) in choices.iter().enumerate() {
                let tiles = opt_tiles.unwrap();
                let receiver = (giver as i32 - self.swap_direction).rem_euclid(4) as usize;
                self.swap_received[receiver] = Some(tiles);
                for &t in &tiles {
                    self.hands[receiver].add(t)?;
                }
            }
            self.phase = Phase::DeclareVoid;
        }
        Ok(())
    }

    fn step_declare_void(&mut self, player: usize, action: Action) -> Result<(), &'static str> {
        let Action::DeclareVoid(suit) = action else {
            return Err("declare_void phase requires declare_void");
        };
        self.void_suits[player] = Some(suit);
        if self.void_suits.iter().all(|s| s.is_some()) {
            self.phase = Phase::Play;
            self.current_player = self.dealer;
        }
        Ok(())
    }

    fn step_play(&mut self, player: usize, action: Action) -> Result<(), &'static str> {
        if self.pending_discard.is_some() {
            return self.step_response(player, action);
        }
        if player != self.current_player {
            return Err("only current player can act");
        }
        match action {
            Action::SelfWin => self.settle_self_win(player),
            Action::Kong(tile, kind) => self.step_self_kong(player, tile, kind),
            Action::Discard(tile) => {
                let tsumogiri = self.last_drawn[player] == Some(tile);
                let after_meld = self.after_meld_turn[player];
                let turn_idx = self.discard_events.len().min(255) as u8;
                self.hands[player].remove(tile)?;
                self.rivers[player].push(tile);
                self.discard_events.push(DiscardEvent {
                    player: player as u8,
                    tile,
                    tsumogiri,
                    after_meld,
                    turn_index: turn_idx,
                });
                self.push_action_event(player, tile, EV_DISCARD, tsumogiri, after_meld);
                self.after_meld_turn[player] = false;
                self.last_drawn[player] = None;
                self.pending_discard_after_kong = self.current_draw_after_kong;
                self.pending_discard_last_wall = self.current_draw_last_wall;
                self.current_draw_after_kong = false;
                self.current_draw_last_wall = false;
                let winners = self.discard_winners(player, tile);
                self.pending_discard = Some(PendingDiscard {
                    discarder: player,
                    tile,
                });
                self.pending_winners = winners;
                self.pending_discard_winners_done.clear();
                self.pending_passed_winners.clear();
                Ok(())
            }
            _ => Err("play phase requires discard, kong, or self_win"),
        }
    }

    fn step_response(&mut self, player: usize, action: Action) -> Result<(), &'static str> {
        let pending = self.pending_discard.ok_or("no pending discard")?;
        match action {
            Action::Win => {
                if !self.pending_winners.contains(&player) {
                    return Err("player cannot win this discard");
                }
                self.hands[player].add(pending.tile)?;
                let ctx = self.pending_discard_win_context();
                self.settle_win(player, Some(pending.discarder), ctx)?;
                self.apply_kong_transfer_if_needed(player);
                self.hands[player].remove(pending.tile)?;
                self.win_records[player] = Some(WinRecord {
                    tile: Some(pending.tile),
                    kind: WinKind::Discard,
                    from_player: Some(pending.discarder),
                });
                self.push_action_event(player, pending.tile, EV_WIN_DISCARD_OR_ROB, false, false);
                self.mark_winner(player);
                self.pending_discard_winners_done.push(player);
                self.pending_winners.retain(|&p| p != player);
                if self.pending_discard_winners_done.len() >= 2
                    && self.win_order.first().copied() == self.pending_discard_winners_done.first().copied()
                {
                    self.first_win_multi_discarder = Some(pending.discarder);
                }
                if !self.finished && !self.pending_passed_winners.is_empty() {
                    let to_reconsider: Vec<(usize, bool, i32)> =
                        self.pending_passed_winners.drain(..).collect();
                    for (p_seat, prev_lock, prev_fan) in to_reconsider {
                        if !self.won[p_seat] && !self.pending_winners.contains(&p_seat) {
                            self.passed_hu_lock[p_seat] = prev_lock;
                            self.passed_fan[p_seat] = prev_fan;
                            self.pending_winners.push(p_seat);
                        }
                    }
                }
                if self.finished || self.pending_winners.is_empty() {
                    let last_winner = *self.pending_discard_winners_done.last().unwrap_or(&player);
                    self.clear_pending_discard();
                    if !self.finished {
                        self.advance_after_resolved_discard(last_winner);
                    }
                }
                Ok(())
            }
            Action::Pass => {
                if self.pending_winners.contains(&player) {
                    if self.pending_discard_winners_done.is_empty() {
                        self.pending_passed_winners.push((
                            player,
                            self.passed_hu_lock[player],
                            self.passed_fan[player],
                        ));
                    }
                    self.passed_hu_lock[player] = true;
                    self.passed_fan[player] = self.discard_win_fan(player, pending.tile)?;
                    self.pending_winners.retain(|&p| p != player);
                    if self.pending_winners.is_empty() && !self.pending_discard_winners_done.is_empty() {
                        let last_winner = *self.pending_discard_winners_done.last().unwrap();
                        self.clear_pending_discard();
                        if !self.finished {
                            self.advance_after_resolved_discard(last_winner);
                        }
                    }
                } else if player != pending.discarder {
                    self.pending_passers.push(player);
                    let discarder = pending.discarder;
                    let all_passed = (0..4).all(|c| {
                        c == discarder || self.won[c] || self.pending_passers.contains(&c)
                    });
                    if all_passed {
                        self.clear_pending_discard();
                        self.advance_after_resolved_discard(discarder);
                    }
                }
                Ok(())
            }
            Action::Pong(tile) => self.step_pong(player, tile),
            Action::Kong(tile, GangKind::Exposed) => self.step_exposed_kong(player, tile),
            _ => Err("pending discard requires win, pong, kong, or pass"),
        }
    }

    fn step_pong(&mut self, player: usize, tile: u8) -> Result<(), &'static str> {
        let pending = self.pending_discard.ok_or("no pending discard to pong")?;
        if player == pending.discarder || self.hands[player].count(tile) < 2 {
            return Err("player cannot pong this discard");
        }
        self.hands[player].remove(tile)?;
        self.hands[player].remove(tile)?;
        self.hands[player].melds.push(Meld {
            kind: MeldKind::Pong,
            tile,
            exposed: true,
            from_player: Some(pending.discarder),
        });
        self.remove_last_river_tile(pending.discarder, tile)?;
        self.clear_pending_discard();
        self.push_action_event(player, tile, EV_PONG, false, false);
        self.current_player = player;
        self.after_meld_turn[player] = true;
        self.last_drawn[player] = None;
        Ok(())
    }

    fn step_exposed_kong(&mut self, player: usize, tile: u8) -> Result<(), &'static str> {
        let pending = self.pending_discard.ok_or("no pending discard to kong")?;
        if self.wall.len() <= 1 {
            return Err("cannot kong unless at least two wall tiles remain");
        }
        if player == pending.discarder || self.hands[player].count(tile) < 3 {
            return Err("player cannot kong this discard");
        }
        for _ in 0..3 {
            self.hands[player].remove(tile)?;
        }
        self.hands[player].melds.push(Meld {
            kind: MeldKind::Kong,
            tile,
            exposed: true,
            from_player: Some(pending.discarder),
        });
        self.remove_last_river_tile(pending.discarder, tile)?;
        let gang_id = self.record_kong_payment(player, GangKind::Exposed, Some(pending.discarder), false);
        self.push_action_event(player, tile, EV_KONG_EXPOSED, false, false);
        self.clear_pending_discard();
        self.current_player = player;
        self.draw_replacement_after_kong(player, Some(gang_id))
    }

    fn step_self_kong(
        &mut self,
        player: usize,
        tile: u8,
        kind: GangKind,
    ) -> Result<(), &'static str> {
        if self.wall.len() <= 1 {
            return Err("cannot kong unless at least two wall tiles remain");
        }
        match kind {
            GangKind::Concealed => {
                if self.hands[player].count(tile) != 4 {
                    return Err("player cannot concealed kong this tile");
                }
                for _ in 0..4 {
                    self.hands[player].remove(tile)?;
                }
                self.hands[player].melds.push(Meld {
                    kind: MeldKind::Kong,
                    tile,
                    exposed: false,
                    from_player: None,
                });
                let gang_id = self.record_kong_payment(player, GangKind::Concealed, None, false);
                self.push_action_event(player, tile, EV_KONG_CONCEALED, false, false);
                self.draw_replacement_after_kong(player, Some(gang_id))
            }
            GangKind::Added => {
                if self.hands[player].count(tile) < 1 {
                    return Err("player cannot added kong this tile");
                }
                self.find_pong_meld_index(player, tile)
                    .ok_or("added kong requires an existing pong meld")?;
                let immediate = self.last_drawn[player] == Some(tile);
                self.push_action_event(player, tile, EV_KONG_ADDED, false, false);
                let robbers = self.rob_kong_winners(player, tile);
                if !robbers.is_empty() {
                    self.pending_rob_kong = Some(PendingRobKong {
                        kong_player: player,
                        tile,
                        immediate,
                        winners: robbers,
                        robbers: Vec::new(),
                    });
                    return Ok(());
                }
                self.complete_added_kong(player, tile, immediate)
            }
            GangKind::Exposed => Err("unsupported self kong kind"),
        }
    }

    fn find_pong_meld_index(&self, player: usize, tile: u8) -> Option<usize> {
        self.hands[player]
            .melds
            .iter()
            .position(|m| m.kind == MeldKind::Pong && m.tile == tile)
    }

    fn rob_kong_winners(&self, kong_player: usize, tile: u8) -> Vec<usize> {
        let mut winners = Vec::new();
        let ctx = WinContext {
            robbing_kong: true,
            ..Default::default()
        };
        for p in 0..4 {
            if p == kong_player || self.won[p] || self.hands[p].count(tile) >= 4 {
                continue;
            }
            let mut trial = self.hands[p].clone();
            trial.counts[tile as usize] += 1;
            if can_win(&trial, self.void_suits[p]) && self.can_win_under_pass_lock(p, &trial, ctx) {
                winners.push(p);
            }
        }
        winners
    }

    fn step_rob_kong_response(&mut self, player: usize, action: Action) -> Result<(), &'static str> {
        let mut pending = self
            .pending_rob_kong
            .take()
            .ok_or("no pending rob kong")?;
        if !pending.winners.contains(&player) {
            self.pending_rob_kong = Some(pending);
            return Err("player cannot respond to rob kong");
        }
        match action {
            Action::RobKongWin => {
                let tile = pending.tile;
                let kong_player = pending.kong_player;
                self.hands[player].add(tile)?;
                let ctx = WinContext {
                    robbing_kong: true,
                    ..Default::default()
                };
                self.settle_win(player, Some(kong_player), ctx)?;
                self.hands[player].remove(tile)?;
                self.win_records[player] = Some(WinRecord {
                    tile: Some(tile),
                    kind: WinKind::RobKong,
                    from_player: Some(kong_player),
                });
                self.push_action_event(player, tile, EV_WIN_DISCARD_OR_ROB, false, false);
                self.mark_winner(player);
                pending.winners.retain(|&p| p != player);
                pending.robbers.push(player);
                if pending.winners.is_empty() {
                    self.resolve_rob_kong(pending)?;
                } else {
                    self.pending_rob_kong = Some(pending);
                }
                Ok(())
            }
            Action::Pass => {
                let mut trial = self.hands[player].clone();
                trial.add(pending.tile)?;
                let fan = calculate_fan(
                    &trial,
                    WinContext {
                        robbing_kong: true,
                        ..Default::default()
                    },
                    self.config,
                )?
                .fan;
                self.passed_hu_lock[player] = true;
                self.passed_fan[player] = fan;
                pending.winners.retain(|&p| p != player);
                if pending.winners.is_empty() {
                    self.resolve_rob_kong(pending)?;
                } else {
                    self.pending_rob_kong = Some(pending);
                }
                Ok(())
            }
            _ => {
                self.pending_rob_kong = Some(pending);
                Err("pending rob kong requires rob_kong_win or pass")
            }
        }
    }

    fn resolve_rob_kong(&mut self, pending: PendingRobKong) -> Result<(), &'static str> {
        if pending.robbers.is_empty() {
            return self.complete_added_kong(pending.kong_player, pending.tile, pending.immediate);
        }
        self.hands[pending.kong_player].remove(pending.tile)?;
        if !self.finished {
            self.advance_after_resolved_discard(pending.kong_player);
        }
        Ok(())
    }

    fn complete_added_kong(&mut self, player: usize, tile: u8, immediate: bool) -> Result<(), &'static str> {
        let pong_idx = self
            .find_pong_meld_index(player, tile)
            .ok_or("added kong requires an existing pong meld")?;
        self.hands[player].remove(tile)?;
        let old_from = self.hands[player].melds[pong_idx].from_player;
        self.hands[player].melds[pong_idx] = Meld {
            kind: MeldKind::Kong,
            tile,
            exposed: true,
            from_player: old_from,
        };
        let gang_id = self.record_kong_payment(player, GangKind::Added, None, immediate);
        self.draw_replacement_after_kong(player, Some(gang_id))
    }

    fn draw_replacement_after_kong(
        &mut self,
        player: usize,
        gang_id: Option<i32>,
    ) -> Result<(), &'static str> {
        if self.wall.is_empty() {
            return Err("cannot draw replacement from empty wall");
        }
        self.current_draw_after_kong = true;
        self.current_draw_last_wall = self.wall.len() == 1;
        let tile = self.wall.pop().unwrap();
        self.hands[player].add(tile)?;
        self.after_meld_turn[player] = true;
        self.last_drawn[player] = Some(tile);
        self.current_player = player;
        self.last_transferable_gang_id = gang_id;
        self.after_kong_discard_player = Some(player);
        Ok(())
    }

    fn remove_last_river_tile(&mut self, player: usize, tile: u8) -> Result<(), &'static str> {
        match self.rivers[player].last() {
            Some(&last) if last == tile => {
                self.rivers[player].pop();
                Ok(())
            }
            _ => Err("discard tile is not at the end of river"),
        }
    }

    fn settle_self_win(&mut self, player: usize) -> Result<(), &'static str> {
        let ctx = WinContext {
            self_draw: true,
            after_kong: self.current_draw_after_kong,
            robbing_kong: false,
            haidi: self.current_draw_last_wall,
        };
        self.settle_win(player, None, ctx)?;
        self.win_records[player] = Some(WinRecord {
            tile: self.last_drawn[player],
            kind: WinKind::SelfDraw,
            from_player: None,
        });
        self.push_action_event(
            player,
            self.last_drawn[player].unwrap_or(27),
            EV_WIN_SELF_DRAW,
            false,
            false,
        );
        self.mark_winner(player);
        if !self.finished {
            self.advance_after_resolved_discard(player);
        }
        Ok(())
    }

    fn settle_win(
        &mut self,
        winner: usize,
        payer: Option<usize>,
        ctx: WinContext,
    ) -> Result<i32, &'static str> {
        let res = calculate_fan(&self.hands[winner], ctx, self.config)?;
        if ctx.self_draw {
            for p in 0..4 {
                if !self.won[p] && p != winner {
                    self.transfer(p, winner, res.score_per_payer);
                }
            }
        } else {
            let py = payer.ok_or("payer is required for discard win")?;
            self.transfer(py, winner, res.score_per_payer);
        }
        debug_assert_eq!(self.scores.iter().sum::<i32>(), 0);
        Ok(res.score_per_payer)
    }

    fn record_kong_payment(
        &mut self,
        kong_player: usize,
        kind: GangKind,
        from_player: Option<usize>,
        immediate: bool,
    ) -> i32 {
        let gang_id = self.next_gang_id;
        self.next_gang_id += 1;
        let rate = match kind {
            GangKind::Added if immediate => self.config.ming_gang_each,
            GangKind::Added => self.config.buji_gang_each,
            _ => 2,
        };
        let amount = self.config.base_score * rate;
        let mut payments = Vec::new();
        match kind {
            GangKind::Exposed => {
                let fp = from_player.expect("exposed kong requires from_player");
                self.transfer(fp, kong_player, amount);
                payments.push((fp, amount));
            }
            GangKind::Concealed | GangKind::Added => {
                for p in 0..4 {
                    if amount > 0 && !self.won[p] && p != kong_player {
                        self.transfer(p, kong_player, amount);
                        payments.push((p, amount));
                    }
                }
            }
        }
        debug_assert_eq!(self.scores.iter().sum::<i32>(), 0);
        self.gang_records.push(GangRecord {
            gang_id,
            gang_player: kong_player,
            gang_type: kind,
            payments,
            transferred_to: Vec::new(),
            transfer_count: 0,
            refunded: false,
        });
        gang_id
    }

    fn apply_kong_transfer_if_needed(&mut self, winner: usize) {
        let Some(gid) = self.last_transferable_gang_id else {
            return;
        };
        if let Some(idx) = self.gang_records.iter().position(|r| r.gang_id == gid) {
            let total = self.gang_records[idx].total_amount();
            let gang_player = self.gang_records[idx].gang_player;
            if total > 0 {
                self.transfer(gang_player, winner, total);
                self.gang_records[idx].transferred_to.push(winner);
                self.gang_records[idx].transfer_count += 1;
            }
        }
    }

    fn discard_winners(&self, discarder: usize, tile: u8) -> Vec<usize> {
        let mut winners = Vec::new();
        let ctx = self.pending_discard_win_context();
        for offset in 1..4 {
            let p = (discarder + offset) % 4;
            if self.won[p] || self.hands[p].count(tile) >= 4 {
                continue;
            }
            let mut trial = self.hands[p].clone();
            trial.counts[tile as usize] += 1;
            if can_win(&trial, self.void_suits[p]) && self.can_win_under_pass_lock(p, &trial, ctx) {
                winners.push(p);
            }
        }
        winners
    }

    fn can_win_under_pass_lock(&self, player: usize, hand: &Hand, ctx: WinContext) -> bool {
        if !self.passed_hu_lock[player] {
            return true;
        }
        match calculate_fan(hand, ctx, self.config) {
            Ok(res) => res.fan > self.passed_fan[player],
            Err(_) => false,
        }
    }

    fn discard_win_fan(&self, player: usize, tile: u8) -> Result<i32, &'static str> {
        let mut trial = self.hands[player].clone();
        trial.add(tile)?;
        Ok(calculate_fan(&trial, self.pending_discard_win_context(), self.config)?.fan)
    }

    fn pending_discard_win_context(&self) -> WinContext {
        WinContext {
            self_draw: false,
            after_kong: self.pending_discard_after_kong,
            robbing_kong: false,
            haidi: self.pending_discard_last_wall,
        }
    }

    fn mark_winner(&mut self, player: usize) {
        if !self.won[player] {
            self.won[player] = true;
            self.win_order.push(player);
        }
        self.check_finished();
    }

    fn check_finished(&mut self) {
        if self.finished {
            return;
        }
        let active_count = self.won.iter().filter(|&&w| !w).count();
        if active_count <= 1 || self.wall.is_empty() {
            if self.wall.is_empty() && active_count > 1 {
                self.settle_drawn_game();
            }
            self.finished = true;
            self.phase = Phase::Finished;
            if let Some(md) = self.first_win_multi_discarder {
                self.next_dealer = Some(md);
            } else if let Some(&first_w) = self.win_order.first() {
                self.next_dealer = Some(first_w);
            } else {
                self.next_dealer = Some(self.dealer);
            }
        }
    }

    fn settle_drawn_game(&mut self) {
        let mut ting_players = Vec::new();
        let mut not_ting_players = Vec::new();
        for p in 0..4 {
            if self.won[p] {
                continue;
            }
            let is_ting = !has_void_suit(&self.hands[p], self.void_suits[p])
                && !ting_tiles(&self.hands[p], self.void_suits[p]).is_empty();
            if is_ting {
                ting_players.push(p);
            } else {
                not_ting_players.push(p);
            }
        }

        for &payer in &not_ting_players {
            for &receiver in &ting_players {
                let fan = max_ting_fan(&self.hands[receiver], self.config, self.void_suits[receiver])
                    .expect("ting player must have max_ting_fan");
                let amt = self.config.base_score * (1i32 << (fan as u32));
                self.transfer(payer, receiver, amt);
            }
        }

        for idx in 0..self.gang_records.len() {
            let gang_player = self.gang_records[idx].gang_player;
            if !not_ting_players.contains(&gang_player) {
                continue;
            }
            if self.gang_records[idx].refunded {
                continue;
            }
            let total = self.gang_records[idx].total_amount();
            if total <= 0 {
                continue;
            }
            let transferred = self.gang_records[idx].transferred_to.clone();
            let payments = self.gang_records[idx].payments.clone();
            for w in transferred {
                self.transfer(w, gang_player, total);
            }
            for (payer, amount) in payments {
                self.transfer(gang_player, payer, amount);
            }
            self.gang_records[idx].refunded = true;
        }
        debug_assert_eq!(self.scores.iter().sum::<i32>(), 0);
    }

    fn advance_after_resolved_discard(&mut self, from_player: usize) {
        self.check_finished();
        if self.finished {
            return;
        }
        let mut next_p = (from_player + 1) % 4;
        while self.won[next_p] {
            next_p = (next_p + 1) % 4;
        }
        self.current_player = next_p;
        if self.wall.is_empty() {
            self.check_finished();
            return;
        }
        self.current_draw_after_kong = false;
        self.current_draw_last_wall = self.wall.len() == 1;
        let tile = self.wall.pop().unwrap();
        self.hands[next_p].add(tile).expect("hand count <= 4");
        self.after_meld_turn[next_p] = false;
        self.last_drawn[next_p] = Some(tile);
        self.passed_hu_lock[next_p] = false;
        self.passed_fan[next_p] = 0;
    }

    fn clear_pending_discard(&mut self) {
        self.pending_discard = None;
        self.pending_winners.clear();
        self.pending_discard_winners_done.clear();
        self.pending_passed_winners.clear();
        self.pending_passers.clear();
        self.last_transferable_gang_id = None;
        self.after_kong_discard_player = None;
        self.pending_discard_after_kong = false;
        self.pending_discard_last_wall = false;
    }

    #[inline]
    fn transfer(&mut self, payer: usize, receiver: usize, amount: i32) {
        self.scores[payer] -= amount;
        self.scores[receiver] += amount;
    }
}
