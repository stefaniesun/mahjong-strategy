//! Native Rust `encoder.v9`: Universal Sequential Belief Base (Gen6).
//!
//! 100% leak-free: never reads hidden hands of other players, wall order, or mid-hand win payouts.
//! Extends `encoder.v8` losslessly (keeping v8 `tile_obs[0..42]`, `global_obs[0..56]`, and
//! `seq_meta[0..14]` bit-for-bit aligned for weight transplantation) with:
//! - `tile_obs`:   [27, 60]  (+18: passed_since_last_tedashi[3], same_turn_passed[3],
//!                            is_last_tedashi_tile[3], tedashi_recency[3], after_meld_tedashi[3],
//!                            swap_given_unseen, swap_recv_giver_nonvoid_suit, public_hard_dead)
//! - `opp_obs`:    [3, 28]   (per-opponent entity vector for relative seats 1..3: tsumogiri streak,
//!                            sudden tedashi, void clearing speed, mid-suit shedding, swap tracking,
//!                            meld summary, passed-tile count, hand size, won status)
//! - `global_obs`: [56]      (identical to `encoder.v8`)
//! - `seq_tiles`:  [128]     (identical to `encoder.v8`)
//! - `seq_meta`:   [128, 18] (+4: is_actor_void, broke_tsu_streak, discard_was_claimed, stage_prog)
//! - `legal_mask`: [637]     (identical to `encoder.v8`)

use crate::encoder_v8::{encode_v8_into, V8_GLOBAL_DIM, V8_SEQ_LEN, V8_SEQ_META_DIM, V8_TILE_DIM};
use crate::game::{GameEngine, WinKind};
use crate::types::{MeldKind, Phase, ACTION_SPACE_SIZE, NUM_TILES};

pub const V9_TILE_DIM: usize = 60;
pub const V9_OPP_DIM: usize = 28;
pub const V9_GLOBAL_DIM: usize = V8_GLOBAL_DIM; // 56
pub const V9_SEQ_LEN: usize = V8_SEQ_LEN; // 128
pub const V9_SEQ_META_DIM: usize = 18;
pub const V9_PAD_TILE: u8 = 27;

pub struct EncodedV9 {
    pub tile_obs: Vec<f32>,
    pub opp_obs: Vec<f32>,
    pub global_obs: Vec<f32>,
    pub seq_tiles: Vec<u8>,
    pub seq_meta: Vec<f32>,
    pub legal_mask: Vec<bool>,
}

pub fn encode_v9_into(
    engine: &GameEngine,
    viewer: usize,
    tile_out: &mut Vec<f32>,
    opp_out: &mut Vec<f32>,
    global_out: &mut Vec<f32>,
    seq_tiles_out: &mut Vec<u8>,
    seq_meta_out: &mut Vec<f32>,
    mask_out: &mut Vec<bool>,
) {
    let global_base = global_out.len();
    // 1. Reuse exact v8 base encoding into temporary v8 buffers, then expand losslessly into v9.
    let mut v8_tile = Vec::with_capacity(NUM_TILES * V8_TILE_DIM);
    let mut v8_seq_meta = Vec::with_capacity(V8_SEQ_LEN * V8_SEQ_META_DIM);
    encode_v8_into(
        engine,
        viewer,
        &mut v8_tile,
        global_out,
        seq_tiles_out,
        &mut v8_seq_meta,
        mask_out,
    );
    let gbuf = &mut global_out[global_base..];

    let tile_base = tile_out.len();
    tile_out.resize(tile_base + NUM_TILES * V9_TILE_DIM, 0.0);
    let tbuf = &mut tile_out[tile_base..];

    let opp_base = opp_out.len();
    opp_out.resize(opp_base + 3 * V9_OPP_DIM, 0.0);
    let obuf = &mut opp_out[opp_base..];

    let sm_base = seq_meta_out.len();
    seq_meta_out.resize(sm_base + V9_SEQ_LEN * V9_SEQ_META_DIM, 0.0);
    let smbuf = &mut seq_meta_out[sm_base..];

    // Copy v8 tile_obs[0..42] verbatim
    for t in 0..NUM_TILES {
        let src = &v8_tile[t * V8_TILE_DIM..(t + 1) * V8_TILE_DIM];
        let dst = &mut tbuf[t * V9_TILE_DIM..t * V9_TILE_DIM + V8_TILE_DIM];
        dst.copy_from_slice(src);
    }

    // Copy v8 seq_meta[0..14] verbatim
    for i in 0..V9_SEQ_LEN {
        let src = &v8_seq_meta[i * V8_SEQ_META_DIM..(i + 1) * V8_SEQ_META_DIM];
        let dst = &mut smbuf[i * V9_SEQ_META_DIM..i * V9_SEQ_META_DIM + V8_SEQ_META_DIM];
        dst.copy_from_slice(src);
    }

    // 2. Single chronological pass over public `action_events` for negative evidence, rhythm, and seq extras
    let evs = &engine.action_events;
    let n_evs = evs.len();
    let has_pending_disc = engine.pending_discard.is_some();

    let mut passed_since_ted = [[false; NUM_TILES]; 4];
    let mut same_turn_passed = [[false; NUM_TILES]; 4];
    let mut last_ted_tile: [Option<usize>; 4] = [None; 4];
    let mut last_ted_turn: [i32; 4] = [-1; 4];
    let mut last_ted_turn_of_tile = [[-1i32; NUM_TILES]; 4];
    let mut after_meld_ted = [[false; NUM_TILES]; 4];

    let mut won_so_far = [false; 4];
    let mut disc_cnt = [0i32; 4];
    let mut ted_cnt = [0i32; 4];
    let mut tsu_streak = [0i32; 4];
    let mut last_ted_was_mid = [false; 4];
    let mut last_ted_broke_tsu = [false; 4];
    let mut after_meld_nv_ted_cnt = [0i32; 4];
    let mut void_disc_cnt = [0i32; 4];
    let mut first_nv_turn = [0i32; 4];
    let mut recent3_void = [[false; 3]; 4];
    let mut late_void_ted = [false; 4];
    let mut nv_mid_ted_by_suit = [[0i32; 3]; 4];
    let mut nv_disc_by_suit = [[0i32; 3]; 4];
    let mut nv_term_cnt = [0i32; 4];

    let mut ev_broke_tsu = vec![false; n_evs];
    let mut ev_claimed = vec![false; n_evs];
    let mut ev_stage_prog = vec![1.0f32; n_evs];
    let mut total_discards_so_far = 0i32;

    for (idx, ev) in evs.iter().enumerate() {
        let p = ev.player as usize;
        let ti = ev.tile as usize;
        let kind = ev.kind;

        if kind == 0 {
            total_discards_so_far += 1;
        }
        ev_stage_prog[idx] = 1.0 - ((total_discards_so_far as f32) / 72.0).min(1.0);

        // Any action by `p` clears `p`'s same-turn passed lock
        same_turn_passed[p] = [false; NUM_TILES];

        if kind == 0 && ti < NUM_TILES {
            let suit = ti / 9;
            let rank = (ti % 9) + 1;
            let is_void = engine.void_suits[p] == Some(suit as u8);
            let cur_turn = disc_cnt[p];
            disc_cnt[p] += 1;

            // Shift last-3 discard void ring
            recent3_void[p][0] = recent3_void[p][1];
            recent3_void[p][1] = recent3_void[p][2];
            recent3_void[p][2] = is_void;

            if is_void {
                void_disc_cnt[p] += 1;
            } else {
                if first_nv_turn[p] == 0 {
                    first_nv_turn[p] = cur_turn + 1;
                }
                nv_disc_by_suit[p][suit] += 1;
                if rank == 1 || rank == 9 {
                    nv_term_cnt[p] += 1;
                }
            }

            if ev.tsumogiri {
                tsu_streak[p] += 1;
            } else {
                let broke = tsu_streak[p] >= 2;
                ev_broke_tsu[idx] = broke;
                tsu_streak[p] = 0;
                ted_cnt[p] += 1;
                last_ted_tile[p] = Some(ti);
                last_ted_turn[p] = cur_turn;
                last_ted_turn_of_tile[p][ti] = cur_turn;
                last_ted_was_mid[p] = (3..=7).contains(&rank);
                last_ted_broke_tsu[p] = broke;
                passed_since_ted[p] = [false; NUM_TILES];
                if ev.after_meld {
                    after_meld_ted[p][ti] = true;
                    if !is_void {
                        after_meld_nv_ted_cnt[p] += 1;
                    }
                }
                if is_void && cur_turn >= 6 {
                    late_void_ted[p] = true;
                }
                if !is_void && (3..=7).contains(&rank) {
                    nv_mid_ted_by_suit[p][suit] += 1;
                }
            }

            // Check if next event claims this discard (pong=1, exposed_kong=2, discard_win=5)
            let mut claimer: Option<usize> = None;
            if idx + 1 < n_evs {
                let nxt = &evs[idx + 1];
                if (nxt.kind == 1 || nxt.kind == 2 || nxt.kind == 5)
                    && nxt.tile == ev.tile
                    && nxt.player != ev.player
                {
                    ev_claimed[idx] = true;
                    claimer = Some(nxt.player as usize);
                }
            }

            // Negative evidence for active opponents (skip unresolved last pending discard)
            let is_unresolved = has_pending_disc && (idx + 1 == n_evs);
            if !is_unresolved {
                for s in 0..4 {
                    if s == p || won_so_far[s] {
                        continue;
                    }
                    if claimer == Some(s) {
                        continue;
                    }
                    passed_since_ted[s][ti] = true;
                    same_turn_passed[s][ti] = true;
                }
            }
        } else if kind == 1 || kind == 2 || kind == 3 || kind == 4 {
            passed_since_ted[p] = [false; NUM_TILES];
            tsu_streak[p] = 0;
        } else if kind == 5 || kind == 6 {
            won_so_far[p] = true;
        }
    }

    // 3. Swap-three directional tracking (100% public direction + viewer's own 3 given/received tiles)
    let swap_done = engine.phase != Phase::SwapThree;
    let swap_receiver = (viewer as i32 - engine.swap_direction).rem_euclid(4) as usize;
    let swap_giver = (viewer as i32 + engine.swap_direction).rem_euclid(4) as usize;

    let mut recv_seen = [false; NUM_TILES];
    for &rt in &engine.rivers[swap_receiver] {
        if (rt as usize) < NUM_TILES {
            recv_seen[rt as usize] = true;
        }
    }
    for m in &engine.hands[swap_receiver].melds {
        if (m.tile as usize) < NUM_TILES {
            recv_seen[m.tile as usize] = true;
        }
    }

    let mut swap_given_unseen = [0.0f32; NUM_TILES];
    let mut swap_given_unseen_cnt = 0i32;
    let mut swap_given_suit: Option<u8> = None;
    if swap_done {
        if let Some(tiles) = engine.swap_choices[viewer] {
            swap_given_suit = Some(tiles[0] / 9);
            for &t in &tiles {
                let ti = t as usize;
                if ti < NUM_TILES && !recv_seen[ti] {
                    swap_given_unseen[ti] = 1.0;
                    swap_given_unseen_cnt += 1;
                }
            }
        }
    }

    let mut swap_recv_suit: Option<u8> = None;
    if swap_done {
        if let Some(tiles) = engine.swap_received[viewer] {
            swap_recv_suit = Some(tiles[0] / 9);
        }
    }
    let giver_nonvoid_swap_suit = swap_done
        && swap_recv_suit.is_some()
        && engine.void_suits[swap_giver].is_some()
        && engine.void_suits[swap_giver] != swap_recv_suit;

    // 3b. Exact 108-tile physical conservation accounting (fixes v8 double-counting on discard/multi-ron
    //     and self-draw/rob-kong capacity mismatch without touching v8 for Gen3-5 compatibility).
    let mut pub_visible = [0u8; NUM_TILES];
    for t in 0..NUM_TILES {
        pub_visible[t] = pub_visible[t].saturating_add(engine.hands[viewer].counts[t]);
    }
    for p in 0..4 {
        for m in &engine.hands[p].melds {
            let ti = m.tile as usize;
            let cnt = match m.kind {
                MeldKind::Pong => 3u8,
                MeldKind::Kong => 4u8,
                MeldKind::Chow => 1u8,
            };
            pub_visible[ti] = pub_visible[ti].saturating_add(cnt);
        }
        for &rt in &engine.rivers[p] {
            pub_visible[rt as usize] = pub_visible[rt as usize].saturating_add(1);
        }
    }
    let mut opp_public_in_hand = [0usize; 4];
    for p in 0..4 {
        if p == viewer {
            continue;
        }
        if let Some(wr) = engine.win_records[p] {
            if wr.kind == WinKind::SelfDraw {
                if let Some(wt) = wr.tile {
                    pub_visible[wt as usize] = pub_visible[wt as usize].saturating_add(1);
                    opp_public_in_hand[p] += 1;
                }
            }
        }
    }
    let active_prk: Option<(usize, u8)> = engine
        .pending_rob_kong
        .as_ref()
        .map(|prk| (prk.kong_player, prk.tile));
    if let Some((kp, pt)) = active_prk {
        if kp != viewer {
            pub_visible[pt as usize] = pub_visible[pt as usize].saturating_add(1);
            opp_public_in_hand[kp] += 1;
        }
    }
    // Deduplicate resolved rob-kong physical tiles by (from_player, tile)
    let mut seen_rob_kongs: [(usize, u8); 4] = [(usize::MAX, u8::MAX); 4];
    let mut n_seen_rk = 0usize;
    for p in 0..4 {
        if let Some(wr) = engine.win_records[p] {
            if wr.kind == WinKind::RobKong {
                if let (Some(fp), Some(wt)) = (wr.from_player, wr.tile) {
                    if active_prk == Some((fp, wt)) {
                        continue;
                    }
                    let already = seen_rob_kongs[..n_seen_rk].iter().any(|&x| x == (fp, wt));
                    if !already {
                        seen_rob_kongs[n_seen_rk] = (fp, wt);
                        n_seen_rk += 1;
                        pub_visible[wt as usize] = pub_visible[wt as usize].saturating_add(1);
                    }
                }
            }
        }
    }

    // 4. Overwrite exact visible/unknown counts in tile_obs[5..10] and fill tile_obs[42..60]
    for t in 0..NUM_TILES {
        let row = &mut tbuf[t * V9_TILE_DIM..(t + 1) * V9_TILE_DIM];
        let vc = pub_visible[t].min(4);
        row[5] = if vc >= 1 { 1.0 } else { 0.0 };
        row[6] = if vc >= 2 { 1.0 } else { 0.0 };
        row[7] = if vc >= 3 { 1.0 } else { 0.0 };
        row[8] = if vc >= 4 { 1.0 } else { 0.0 };
        row[9] = ((4 - vc) as f32) * 0.25;

        let suit = (t / 9) as u8;
        for r in 0..3 {
            let op = (viewer + 1 + r) % 4;
            row[42 + r] = if passed_since_ted[op][t] && !engine.won[op] {
                1.0
            } else {
                0.0
            };
            row[45 + r] = if same_turn_passed[op][t] && !engine.won[op] {
                1.0
            } else {
                0.0
            };
            row[48 + r] = if last_ted_tile[op] == Some(t) { 1.0 } else { 0.0 };
            let lt = last_ted_turn_of_tile[op][t];
            if lt >= 0 && disc_cnt[op] > 0 {
                let delta = (disc_cnt[op] - 1 - lt).max(0) as f32;
                row[51 + r] = (-delta / 4.0).exp();
            }
            row[54 + r] = if after_meld_ted[op][t] { 1.0 } else { 0.0 };
        }
        row[57] = swap_given_unseen[t];
        row[58] = if giver_nonvoid_swap_suit && swap_recv_suit == Some(suit) {
            1.0
        } else {
            0.0
        };
        row[59] = row[8];
    }

    // 5. Fill opp_obs[3, 28]
    for r in 0..3 {
        let op = (viewer + 1 + r) % 4;
        let o = &mut obuf[r * V9_OPP_DIM..(r + 1) * V9_OPP_DIM];
        o[0] = ((tsu_streak[op] as f32) / 8.0).min(1.5);
        o[1] = if tsu_streak[op] >= 3 { 1.0 } else { 0.0 };
        o[2] = if tsu_streak[op] >= 5 { 1.0 } else { 0.0 };
        let turns_since_ted = if last_ted_turn[op] >= 0 {
            (disc_cnt[op] - 1 - last_ted_turn[op]).max(0) as f32
        } else {
            disc_cnt[op] as f32
        };
        o[3] = (turns_since_ted / 8.0).min(1.5);
        o[4] = if last_ted_was_mid[op] { 1.0 } else { 0.0 };
        o[5] = if last_ted_broke_tsu[op] { 1.0 } else { 0.0 };
        o[6] = (ted_cnt[op] as f32) / (disc_cnt[op].max(1) as f32);
        o[7] = ((after_meld_nv_ted_cnt[op] as f32) / 4.0).min(1.5);

        o[8] = ((void_disc_cnt[op] as f32) / 6.0).min(1.5);
        o[9] = ((first_nv_turn[op] as f32) / 12.0).min(1.5);
        o[10] = if recent3_void[op][0] || recent3_void[op][1] || recent3_void[op][2] {
            1.0
        } else {
            0.0
        };
        o[11] = if late_void_ted[op] { 1.0 } else { 0.0 };
        for s in 0..3 {
            o[12 + s] = ((nv_mid_ted_by_suit[op][s] as f32) / 4.0).min(1.5);
        }
        let nv_tot = nv_disc_by_suit[op][0] + nv_disc_by_suit[op][1] + nv_disc_by_suit[op][2];
        let nv_max = nv_disc_by_suit[op][0]
            .max(nv_disc_by_suit[op][1])
            .max(nv_disc_by_suit[op][2]);
        o[15] = if nv_tot > 0 {
            (nv_max as f32) / (nv_tot as f32)
        } else {
            0.0
        };
        let n_melds = engine.hands[op].melds.len();
        o[16] = if n_melds == 0 && nv_tot > 0 {
            (nv_term_cnt[op] as f32) / (nv_tot as f32)
        } else {
            0.0
        };

        let is_recv = swap_done && op == swap_receiver;
        let is_giver = swap_done && op == swap_giver;
        o[17] = if is_recv { 1.0 } else { 0.0 };
        o[18] = if is_recv {
            (swap_given_unseen_cnt as f32) / 3.0
        } else {
            0.0
        };
        o[19] = if is_recv && swap_given_suit.is_some() && engine.void_suits[op] == swap_given_suit
        {
            1.0
        } else {
            0.0
        };
        o[20] = if is_giver { 1.0 } else { 0.0 };
        o[21] = if is_giver && giver_nonvoid_swap_suit {
            1.0
        } else {
            0.0
        };

        let mut pong_c = 0i32;
        let mut kong_c = 0i32;
        let mut meld_suit_mask = 0u8;
        for m in &engine.hands[op].melds {
            match m.kind {
                MeldKind::Pong => pong_c += 1,
                MeldKind::Kong => kong_c += 1,
                MeldKind::Chow => {}
            }
            meld_suit_mask |= 1 << (m.tile / 9);
        }
        o[22] = (pong_c as f32) * 0.25;
        o[23] = (kong_c as f32) * 0.25;
        o[24] = if n_melds > 0 && meld_suit_mask.count_ones() == 1 {
            1.0
        } else {
            0.0
        };
        let passed_cnt = if engine.won[op] {
            0
        } else {
            passed_since_ted[op].iter().filter(|&&b| b).count()
        };
        o[25] = ((passed_cnt as f32) / 12.0).min(1.5);
        let unk_sz = engine.hands[op].size().saturating_sub(opp_public_in_hand[op]);
        let unk_sz_norm = (unk_sz as f32) / 14.0;
        gbuf[20 + r] = unk_sz_norm;
        o[26] = unk_sz_norm;
        o[27] = if engine.won[op] { 1.0 } else { 0.0 };
    }

    // 6. Fill seq_meta[14..18] for the trailing <= 128 events
    let start = n_evs.saturating_sub(V9_SEQ_LEN);
    for (i, orig_idx) in (start..n_evs).enumerate() {
        let ev = &evs[orig_idx];
        let row = &mut smbuf[i * V9_SEQ_META_DIM..(i + 1) * V9_SEQ_META_DIM];
        let is_void = ev.tile < 27 && engine.void_suits[ev.player as usize] == Some(ev.tile / 9);
        row[14] = if is_void { 1.0 } else { 0.0 };
        row[15] = if ev_broke_tsu[orig_idx] { 1.0 } else { 0.0 };
        row[16] = if ev_claimed[orig_idx] { 1.0 } else { 0.0 };
        row[17] = ev_stage_prog[orig_idx];
    }
}

pub fn encode_v9(engine: &GameEngine, viewer: usize) -> EncodedV9 {
    let mut tile_obs = Vec::with_capacity(NUM_TILES * V9_TILE_DIM);
    let mut opp_obs = Vec::with_capacity(3 * V9_OPP_DIM);
    let mut global_obs = Vec::with_capacity(V9_GLOBAL_DIM);
    let mut seq_tiles = Vec::with_capacity(V9_SEQ_LEN);
    let mut seq_meta = Vec::with_capacity(V9_SEQ_LEN * V9_SEQ_META_DIM);
    let mut legal_mask = Vec::with_capacity(ACTION_SPACE_SIZE);
    encode_v9_into(
        engine,
        viewer,
        &mut tile_obs,
        &mut opp_obs,
        &mut global_obs,
        &mut seq_tiles,
        &mut seq_meta,
        &mut legal_mask,
    );
    EncodedV9 {
        tile_obs,
        opp_obs,
        global_obs,
        seq_tiles,
        seq_meta,
        legal_mask,
    }
}
