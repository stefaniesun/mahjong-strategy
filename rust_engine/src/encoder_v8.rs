//! Native Rust `encoder.v8`: Full-Action Script + Multi-Rule Conditioning + Blind Mid-Hand Scores.
//!
//! 100% leak-free: never reads hidden tiles or hidden mid-hand win payouts of other players.
//! Output tensors per decision point:
//! - `tile_obs`:   [27, 42]   (f32, flat len 1134 — identical to `encoder.v7`)
//! - `global_obs`: [56]       (f32 — 48 leak-free v7 global features + 8 room-rule features)
//! - `seq_tiles`:  [128]      (u8, 0..26 tile id, 27 = PAD/none)
//! - `seq_meta`:   [128, 14]  (f32, flat len 1792 — 4 seat + 7 action kind + tsumo + after_meld + norm_seq)
//! - `legal_mask`: [637]      (bool)

use crate::encoder_v7::{V7_GLOBAL_DIM, V7_TILE_DIM};
use crate::game::GameEngine;
use crate::types::{MeldKind, Phase, SelfDrawMode, ACTION_SPACE_SIZE, NUM_TILES};
use crate::win::can_win;

pub const V8_TILE_DIM: usize = V7_TILE_DIM;
pub const V8_GLOBAL_DIM: usize = V7_GLOBAL_DIM + 8; // 56
pub const V8_SEQ_LEN: usize = 128;
pub const V8_SEQ_META_DIM: usize = 14;
pub const V8_PAD_TILE: u8 = 27;

pub struct EncodedV8 {
    pub tile_obs: Vec<f32>,
    pub global_obs: Vec<f32>,
    pub seq_tiles: Vec<u8>,
    pub seq_meta: Vec<f32>,
    pub legal_mask: Vec<bool>,
}

#[inline]
fn rel_seat(seat: usize, viewer: usize) -> usize {
    (seat + 4 - viewer) % 4
}

pub fn encode_v8_into(
    engine: &GameEngine,
    viewer: usize,
    tile_out: &mut Vec<f32>,
    global_out: &mut Vec<f32>,
    seq_tiles_out: &mut Vec<u8>,
    seq_meta_out: &mut Vec<f32>,
    mask_out: &mut Vec<bool>,
) {
    let tile_base = tile_out.len();
    tile_out.resize(tile_base + NUM_TILES * V8_TILE_DIM, 0.0);
    let tbuf = &mut tile_out[tile_base..];

    let global_base = global_out.len();
    global_out.resize(global_base + V8_GLOBAL_DIM, 0.0);
    let gbuf = &mut global_out[global_base..];

    let st_base = seq_tiles_out.len();
    seq_tiles_out.resize(st_base + V8_SEQ_LEN, V8_PAD_TILE);
    let stbuf = &mut seq_tiles_out[st_base..];

    let sm_base = seq_meta_out.len();
    seq_meta_out.resize(sm_base + V8_SEQ_LEN * V8_SEQ_META_DIM, 0.0);
    let smbuf = &mut seq_meta_out[sm_base..];

    let legal_arr = engine.legal_mask(viewer);
    mask_out.extend_from_slice(&legal_arr);

    // 1. Collect public visible counts
    let mut visible = [0u8; NUM_TILES];
    for t in 0..NUM_TILES {
        visible[t] = visible[t].saturating_add(engine.hands[viewer].counts[t]);
    }
    let mut meld_val = [[0.0f32; NUM_TILES]; 4];
    for p in 0..4 {
        let rs = rel_seat(p, viewer);
        for m in &engine.hands[p].melds {
            let ti = m.tile as usize;
            let (cnt, val) = match m.kind {
                MeldKind::Pong => (3u8, 0.75f32),
                MeldKind::Kong => (4u8, 1.0f32),
                MeldKind::Chow => (1u8, 0.5f32),
            };
            visible[ti] = visible[ti].saturating_add(cnt);
            if val > meld_val[rs][ti] {
                meld_val[rs][ti] = val;
            }
        }
        for &rt in &engine.rivers[p] {
            visible[rt as usize] = visible[rt as usize].saturating_add(1);
        }
    }

    let mut win_tile_flag = [0.0f32; NUM_TILES];
    for p in 0..4 {
        if let Some(wr) = engine.win_records[p] {
            if let Some(wt) = wr.tile {
                win_tile_flag[wt as usize] = 1.0;
                if p != viewer {
                    visible[wt as usize] = visible[wt as usize].saturating_add(1).min(4);
                }
            }
        }
    }

    let mut river_cnt = [[0u8; NUM_TILES]; 4];
    for p in 0..4 {
        let rs = rel_seat(p, viewer);
        for &rt in &engine.rivers[p] {
            river_cnt[rs][rt as usize] = river_cnt[rs][rt as usize].saturating_add(1);
        }
    }

    let mut tedashi_flag = [[0.0f32; NUM_TILES]; 4];
    for ev in &engine.discard_events {
        if !ev.tsumogiri {
            let rs = rel_seat(ev.player as usize, viewer);
            tedashi_flag[rs][ev.tile as usize] = 1.0;
        }
    }

    let pending_tile: Option<u8> = engine
        .pending_rob_kong
        .as_ref()
        .map(|prk| prk.tile)
        .or_else(|| engine.pending_discard.map(|pd| pd.tile));

    let mut swap_given_flag = [0.0f32; NUM_TILES];
    if let Some(tiles) = engine.swap_choices[viewer] {
        for &t in &tiles {
            swap_given_flag[t as usize] = 1.0;
        }
    }
    let mut swap_recv_flag = [0.0f32; NUM_TILES];
    if let Some(tiles) = engine.swap_received[viewer] {
        for &t in &tiles {
            swap_recv_flag[t as usize] = 1.0;
        }
    }

    // 2. Fill tile_obs [27, 42]
    for t in 0..NUM_TILES {
        let row = &mut tbuf[t * V8_TILE_DIM..(t + 1) * V8_TILE_DIM];
        let sc = engine.hands[viewer].counts[t];
        row[0] = if sc >= 1 { 1.0 } else { 0.0 };
        row[1] = if sc >= 2 { 1.0 } else { 0.0 };
        row[2] = if sc >= 3 { 1.0 } else { 0.0 };
        row[3] = if sc >= 4 { 1.0 } else { 0.0 };
        row[4] = (sc as f32) * 0.25;

        let vc = visible[t].min(4);
        row[5] = if vc >= 1 { 1.0 } else { 0.0 };
        row[6] = if vc >= 2 { 1.0 } else { 0.0 };
        row[7] = if vc >= 3 { 1.0 } else { 0.0 };
        row[8] = if vc >= 4 { 1.0 } else { 0.0 };
        row[9] = ((4u8 - vc) as f32) * 0.25;

        let suit = (t / 9) as u8;
        let rank = (t % 9) + 1;
        for rs in 0..4 {
            let abs_p = (viewer + rs) % 4;
            row[10 + rs] = meld_val[rs][t];
            row[14 + rs] = (river_cnt[rs][t] as f32) * 0.25;
            row[18 + rs] = tedashi_flag[rs][t];
            let is_void = engine.void_suits[abs_p] == Some(suit);
            row[22 + rs] = if river_cnt[rs][t] > 0 || is_void {
                1.0
            } else {
                0.0
            };
            row[26 + rs] = if is_void { 1.0 } else { 0.0 };
        }

        row[30] = if pending_tile == Some(t as u8) { 1.0 } else { 0.0 };
        row[31] = if engine.last_drawn[viewer] == Some(t as u8) {
            1.0
        } else {
            0.0
        };
        row[32] = swap_given_flag[t];
        row[33] = swap_recv_flag[t];
        row[34] = win_tile_flag[t];

        row[35 + suit as usize] = 1.0;
        row[38] = (rank as f32) / 9.0;
        row[39] = if rank == 1 || rank == 9 { 1.0 } else { 0.0 };
        row[40] = if (3..=7).contains(&rank) { 1.0 } else { 0.0 };
        row[41] = if legal_arr[t] { 1.0 } else { 0.0 };
    }

    // 3. Fill global_obs [56] (0..48 leak-free v7 + 48..56 room rule conditioning)
    match engine.phase {
        Phase::SwapThree => gbuf[0] = 1.0,
        Phase::DeclareVoid => gbuf[1] = 1.0,
        Phase::Play => {
            if engine.pending_rob_kong.is_some() {
                gbuf[4] = 1.0;
            } else if engine.pending_discard.is_some() {
                gbuf[3] = 1.0;
            } else {
                gbuf[2] = 1.0;
            }
        }
        Phase::Finished => {}
    }

    let wc = engine.wall.len() as f32;
    gbuf[5] = wc / 108.0;
    gbuf[6] = if engine.wall.len() <= 12 { 1.0 } else { 0.0 };
    gbuf[7] = if engine.wall.len() <= 4 { 1.0 } else { 0.0 };

    match engine.swap_direction {
        1 => gbuf[8] = 1.0,
        2 => gbuf[9] = 1.0,
        -1 => gbuf[10] = 1.0,
        _ => {}
    }

    // Public kong-only cash balance (strictly masks mid-hand win payouts)
    let mut pub_kong_scores = [0i32; 4];
    for gr in &engine.gang_records {
        if gr.refunded {
            continue;
        }
        let mut tot = 0i32;
        for &(payer, amt) in &gr.payments {
            pub_kong_scores[payer] -= amt;
            pub_kong_scores[gr.gang_player] += amt;
            tot += amt;
        }
        for &winner in &gr.transferred_to {
            pub_kong_scores[gr.gang_player] -= tot;
            pub_kong_scores[winner] += tot;
        }
    }

    for rs in 0..4 {
        let abs_p = (viewer + rs) % 4;
        gbuf[11 + rs] = if abs_p == engine.dealer { 1.0 } else { 0.0 };
        gbuf[15 + rs] = if engine.won[abs_p] { 1.0 } else { 0.0 };
        let pub_hand_sz = engine.hands[abs_p].size() as f32;
        gbuf[19 + rs] = pub_hand_sz / 14.0;
        gbuf[23 + rs] = (engine.hands[abs_p].melds.len() as f32) * 0.25;
        gbuf[27 + rs] = (engine.rivers[abs_p].len() as f32 / 20.0).min(1.5);
        gbuf[31 + rs] = ((pub_kong_scores[abs_p] as f32) / 20.0).clamp(-2.0, 2.0);
    }

    gbuf[35] = if engine.passed_hu_lock[viewer] { 1.0 } else { 0.0 };
    gbuf[36] = (engine.passed_fan[viewer] as f32) * 0.25;
    gbuf[37] = if engine.current_draw_after_kong { 1.0 } else { 0.0 };
    gbuf[38] = if engine.current_draw_last_wall { 1.0 } else { 0.0 };
    gbuf[39] = if engine.pending_discard_after_kong { 1.0 } else { 0.0 };
    gbuf[40] = if engine.pending_discard_last_wall { 1.0 } else { 0.0 };

    if let Some(pd) = engine.pending_discard {
        gbuf[41 + rel_seat(pd.discarder, viewer)] = 1.0;
    } else if let Some(ref prk) = engine.pending_rob_kong {
        gbuf[41 + rel_seat(prk.kong_player, viewer)] = 1.0;
    }

    gbuf[45] = (engine.win_order.len() as f32) / 3.0;
    let self_void_cnt = if let Some(vs) = engine.void_suits[viewer] {
        let base = (vs as usize) * 9;
        engine.hands[viewer].counts[base..base + 9]
            .iter()
            .map(|&c| c as usize)
            .sum::<usize>() as f32
    } else {
        0.0
    };
    gbuf[46] = self_void_cnt / 14.0;
    gbuf[47] = if can_win(&engine.hands[viewer], engine.void_suits[viewer]) {
        1.0
    } else {
        0.0
    };

    // Room rule conditioning [48..56]
    let cfg = engine.config;
    gbuf[48] = ((cfg.max_fan as f32) / 6.0).clamp(0.0, 2.0);
    gbuf[49] = if cfg.max_fan == 3 { 1.0 } else { 0.0 };
    gbuf[50] = if cfg.max_fan == 4 { 1.0 } else { 0.0 };
    gbuf[51] = if cfg.max_fan >= 5 { 1.0 } else { 0.0 };
    gbuf[52] = if cfg.self_draw_mode == SelfDrawMode::AddFan { 1.0 } else { 0.0 };
    gbuf[53] = ((cfg.ming_gang_each as f32) * 0.5).clamp(0.0, 2.0);
    gbuf[54] = ((cfg.buji_gang_each as f32) * 0.5).clamp(0.0, 2.0);
    gbuf[55] = ((cfg.base_score as f32) / 10.0).clamp(0.0, 2.0);

    // 4. Fill full-action chronological script (most recent <= 128 public table actions)
    let evs = &engine.action_events;
    let start = evs.len().saturating_sub(V8_SEQ_LEN);
    let slice = &evs[start..];
    for (i, ev) in slice.iter().enumerate() {
        stbuf[i] = ev.tile;
        let rs = rel_seat(ev.player as usize, viewer);
        let row = &mut smbuf[i * V8_SEQ_META_DIM..(i + 1) * V8_SEQ_META_DIM];
        row[rs] = 1.0;
        let kind_idx = (ev.kind as usize).min(6);
        row[4 + kind_idx] = 1.0;
        row[11] = if ev.tsumogiri { 1.0 } else { 0.0 };
        row[12] = if ev.after_meld { 1.0 } else { 0.0 };
        row[13] = ((ev.seq_index as f32) / 128.0).min(1.5);
    }
}

pub fn encode_v8(engine: &GameEngine, viewer: usize) -> EncodedV8 {
    let mut tile_obs = Vec::with_capacity(NUM_TILES * V8_TILE_DIM);
    let mut global_obs = Vec::with_capacity(V8_GLOBAL_DIM);
    let mut seq_tiles = Vec::with_capacity(V8_SEQ_LEN);
    let mut seq_meta = Vec::with_capacity(V8_SEQ_LEN * V8_SEQ_META_DIM);
    let mut legal_mask = Vec::with_capacity(ACTION_SPACE_SIZE);
    encode_v8_into(
        engine,
        viewer,
        &mut tile_obs,
        &mut global_obs,
        &mut seq_tiles,
        &mut seq_meta,
        &mut legal_mask,
    );
    EncodedV8 {
        tile_obs,
        global_obs,
        seq_tiles,
        seq_meta,
        legal_mask,
    }
}
