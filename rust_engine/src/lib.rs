//! PyO3 Python bindings for `mahjong_rust`.

mod encoder_v7;
mod encoder_v8;
mod encoder_v9;
mod game;
mod types;
mod win;

use std::time::Instant;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::encoder_v7::{
    encode_v7, encode_v7_into, encode_v7_privileged, encode_v7_privileged_into, V7_GLOBAL_DIM,
    V7_PRIV_DIM, V7_SEQ_LEN, V7_SEQ_META_DIM, V7_TILE_DIM,
};
use crate::encoder_v8::{
    encode_v8, encode_v8_into, V8_GLOBAL_DIM, V8_SEQ_LEN, V8_SEQ_META_DIM, V8_TILE_DIM,
};
use crate::encoder_v9::{
    encode_v9, encode_v9_into, V9_GLOBAL_DIM, V9_OPP_DIM, V9_SEQ_LEN, V9_SEQ_META_DIM, V9_TILE_DIM,
};
use crate::game::{FastRng, GameEngine};
use crate::types::{RuleConfig, SelfDrawMode, ACTION_SPACE_SIZE, NUM_TILES};

fn parse_rule_config(base_score: i32, max_fan: i32, self_draw_mode: &str, ming_gang_each: i32, buji_gang_each: i32) -> PyResult<RuleConfig> {
    if base_score <= 0 {
        return Err(PyValueError::new_err("base_score must be > 0"));
    }
    if ming_gang_each < 0 || buji_gang_each < 0 {
        return Err(PyValueError::new_err("added kong rates must be non-negative"));
    }
    if max_fan < 0 {
        return Err(PyValueError::new_err("max_fan must be >= 0"));
    }
    let mode = match self_draw_mode {
        "add_di" => SelfDrawMode::AddDi,
        "add_fan" => SelfDrawMode::AddFan,
        _ => return Err(PyValueError::new_err("self_draw_mode must be 'add_di' or 'add_fan'")),
    };
    Ok(RuleConfig {
        base_score,
        max_fan,
        self_draw_mode: mode,
        ming_gang_each,
        buji_gang_each,
    })
}

#[pyclass]
pub struct RustGame {
    inner: GameEngine,
}

#[pymethods]
impl RustGame {
    #[new]
    #[pyo3(signature = (base_score=1, max_fan=3, self_draw_mode="add_di", ming_gang_each=1, buji_gang_each=0))]
    fn new(base_score: i32, max_fan: i32, self_draw_mode: &str, ming_gang_each: i32, buji_gang_each: i32) -> PyResult<Self> {
        let cfg = parse_rule_config(base_score, max_fan, self_draw_mode, ming_gang_each, buji_gang_each)?;
        Ok(Self {
            inner: GameEngine::new(cfg),
        })
    }

    fn reset(&mut self, seed: u64, dealer: usize) -> PyResult<()> {
        if dealer >= 4 {
            return Err(PyValueError::new_err("dealer must be in 0..4"));
        }
        self.inner.reset(seed, dealer);
        Ok(())
    }

    fn reset_from_wall(&mut self, wall: Vec<u8>, dealer: usize, dice: (u8, u8)) -> PyResult<()> {
        self.inner
            .reset_from_wall(wall, dealer, dice)
            .map_err(PyValueError::new_err)
    }

    fn next_actor(&self) -> Option<usize> {
        self.inner.next_actor()
    }

    fn legal_action_indices(&self, player: usize) -> Vec<usize> {
        self.inner.legal_action_indices(player)
    }

    fn legal_mask(&self, player: usize) -> Vec<bool> {
        self.inner.legal_mask(player).to_vec()
    }

    fn step_index(&mut self, player: usize, action_idx: usize) -> PyResult<()> {
        self.inner
            .step_index(player, action_idx)
            .map_err(PyValueError::new_err)
    }

    /// Encode leak-free v7 observation for `viewer`:
    /// returns `(tile_obs[1134], global_obs[48], seq_tiles[72], seq_meta[504], legal_mask[637])`.
    fn encode_v7(&self, viewer: usize) -> PyResult<(Vec<f32>, Vec<f32>, Vec<u8>, Vec<f32>, Vec<bool>)> {
        if viewer >= 4 {
            return Err(PyValueError::new_err("viewer must be in 0..4"));
        }
        let enc = encode_v7(&self.inner, viewer);
        Ok((
            enc.tile_obs,
            enc.global_obs,
            enc.seq_tiles,
            enc.seq_meta,
            enc.legal_mask,
        ))
    }

    /// Encode leak-free v8 full-action + multi-rule observation for `viewer`:
    /// returns `(tile_obs[1134], global_obs[56], seq_tiles[128], seq_meta[1792], legal_mask[637])`.
    fn encode_v8(&self, viewer: usize) -> PyResult<(Vec<f32>, Vec<f32>, Vec<u8>, Vec<f32>, Vec<bool>)> {
        if viewer >= 4 {
            return Err(PyValueError::new_err("viewer must be in 0..4"));
        }
        let enc = encode_v8(&self.inner, viewer);
        Ok((
            enc.tile_obs,
            enc.global_obs,
            enc.seq_tiles,
            enc.seq_meta,
            enc.legal_mask,
        ))
    }

    /// Encode leak-free v9 Gen6 universal sequential belief observation for `viewer`:
    /// returns `(tile_obs[1620], opp_obs[84], global_obs[56], seq_tiles[128], seq_meta[2304], legal_mask[637])`.
    fn encode_v9(&self, viewer: usize) -> PyResult<(Vec<f32>, Vec<f32>, Vec<f32>, Vec<u8>, Vec<f32>, Vec<bool>)> {
        if viewer >= 4 {
            return Err(PyValueError::new_err("viewer must be in 0..4"));
        }
        let enc = encode_v9(&self.inner, viewer);
        Ok((
            enc.tile_obs,
            enc.opp_obs,
            enc.global_obs,
            enc.seq_tiles,
            enc.seq_meta,
            enc.legal_mask,
        ))
    }

    /// Encode training-only 144-dim privileged Critic vector for `viewer`.
    fn encode_v7_privileged(&self, viewer: usize) -> PyResult<Vec<f32>> {
        if viewer >= 4 {
            return Err(PyValueError::new_err("viewer must be in 0..4"));
        }
        Ok(encode_v7_privileged(&self.inner, viewer))
    }

    #[getter]
    fn phase(&self) -> &'static str {
        self.inner.phase.as_str()
    }

    #[getter]
    fn finished(&self) -> bool {
        self.inner.finished
    }

    #[getter]
    fn wall_count(&self) -> usize {
        self.inner.wall.len()
    }

    #[getter]
    fn current_player(&self) -> usize {
        self.inner.current_player
    }

    #[getter]
    fn scores(&self) -> Vec<i32> {
        self.inner.scores.to_vec()
    }

    #[getter]
    fn won(&self) -> Vec<bool> {
        self.inner.won.to_vec()
    }

    #[getter]
    fn win_order(&self) -> Vec<usize> {
        self.inner.win_order.clone()
    }

    #[getter]
    fn void_suits(&self) -> Vec<Option<u8>> {
        self.inner.void_suits.to_vec()
    }

    #[getter]
    fn next_dealer(&self) -> Option<usize> {
        self.inner.next_dealer
    }

    #[getter]
    fn swap_direction(&self) -> i32 {
        self.inner.swap_direction
    }

    #[getter]
    fn discard_event_count(&self) -> usize {
        self.inner.discard_events.len()
    }

    #[getter]
    fn action_event_count(&self) -> usize {
        self.inner.action_events.len()
    }

    fn hand_counts(&self, player: usize) -> PyResult<Vec<u8>> {
        if player >= 4 {
            return Err(PyValueError::new_err("player must be in 0..4"));
        }
        Ok(self.inner.hands[player].counts.to_vec())
    }

    fn river(&self, player: usize) -> PyResult<Vec<u8>> {
        if player >= 4 {
            return Err(PyValueError::new_err("player must be in 0..4"));
        }
        Ok(self.inner.rivers[player].clone())
    }
}

/// Vectorized N-table environment for batched GPU inference & million-game RL.
#[pyclass]
pub struct RustVecEnv {
    envs: Vec<GameEngine>,
}

#[pymethods]
impl RustVecEnv {
    #[new]
    #[pyo3(signature = (num_envs, base_score=1, max_fan=3, self_draw_mode="add_di", ming_gang_each=1, buji_gang_each=0))]
    fn new(num_envs: usize, base_score: i32, max_fan: i32, self_draw_mode: &str, ming_gang_each: i32, buji_gang_each: i32) -> PyResult<Self> {
        let cfg = parse_rule_config(base_score, max_fan, self_draw_mode, ming_gang_each, buji_gang_each)?;
        let envs = (0..num_envs).map(|_| GameEngine::new(cfg)).collect();
        Ok(Self { envs })
    }

    fn reset_all(&mut self, seed_start: u64) {
        for (i, env) in self.envs.iter_mut().enumerate() {
            let seed = seed_start.wrapping_add(i as u64);
            env.reset(seed, (seed as usize) % 4);
        }
    }

    fn reset_one(&mut self, env_idx: usize, seed: u64, dealer: usize) -> PyResult<()> {
        if env_idx >= self.envs.len() {
            return Err(PyValueError::new_err("env_idx out of range"));
        }
        if dealer >= 4 {
            return Err(PyValueError::new_err("dealer must be in 0..4"));
        }
        self.envs[env_idx].reset(seed, dealer);
        Ok(())
    }

    #[pyo3(signature = (env_idx, base_score=1, max_fan=3, self_draw_mode="add_di", ming_gang_each=1, buji_gang_each=0))]
    fn set_env_rule(
        &mut self,
        env_idx: usize,
        base_score: i32,
        max_fan: i32,
        self_draw_mode: &str,
        ming_gang_each: i32,
        buji_gang_each: i32,
    ) -> PyResult<()> {
        if env_idx >= self.envs.len() {
            return Err(PyValueError::new_err("env_idx out of range"));
        }
        let cfg = parse_rule_config(base_score, max_fan, self_draw_mode, ming_gang_each, buji_gang_each)?;
        self.envs[env_idx].set_config(cfg);
        Ok(())
    }

    fn next_actors(&self) -> Vec<Option<usize>> {
        self.envs.iter().map(|e| e.next_actor()).collect()
    }

    fn finished_flags(&self) -> Vec<bool> {
        self.envs.iter().map(|e| e.finished).collect()
    }

    fn scores_all(&self) -> Vec<Vec<i32>> {
        self.envs.iter().map(|e| e.scores.to_vec()).collect()
    }

    /// Encode all currently active (unfinished) tables into contiguous flat arrays in one call.
    /// Returns `(env_ids, actors, tile_obs_flat, global_obs_flat, seq_tiles_flat, seq_meta_flat, legal_mask_flat)`.
    fn encode_active_v7(
        &self,
        py: Python<'_>,
    ) -> (
        Vec<usize>,
        Vec<usize>,
        Vec<f32>,
        Vec<f32>,
        Vec<u8>,
        Vec<f32>,
        Vec<bool>,
    ) {
        py.allow_threads(|| {
            let n = self.envs.len();
            let mut env_ids = Vec::with_capacity(n);
            let mut actors = Vec::with_capacity(n);
            let mut tile_obs = Vec::with_capacity(n * NUM_TILES * V7_TILE_DIM);
            let mut global_obs = Vec::with_capacity(n * V7_GLOBAL_DIM);
            let mut seq_tiles = Vec::with_capacity(n * V7_SEQ_LEN);
            let mut seq_meta = Vec::with_capacity(n * V7_SEQ_LEN * V7_SEQ_META_DIM);
            let mut legal_mask = Vec::with_capacity(n * ACTION_SPACE_SIZE);

            for (i, env) in self.envs.iter().enumerate() {
                if let Some(actor) = env.next_actor() {
                    env_ids.push(i);
                    actors.push(actor);
                    encode_v7_into(
                        env,
                        actor,
                        &mut tile_obs,
                        &mut global_obs,
                        &mut seq_tiles,
                        &mut seq_meta,
                        &mut legal_mask,
                    );
                }
            }
            (
                env_ids,
                actors,
                tile_obs,
                global_obs,
                seq_tiles,
                seq_meta,
                legal_mask,
            )
        })
    }

    /// Encode all active tables with both leak-free v7 Actor tensors AND 144-dim privileged Critic vector.
    /// Returns `(env_ids, actors, tile_obs, global_obs, seq_tiles, seq_meta, legal_mask, priv_obs)`.
    fn encode_active_v7_privileged(
        &self,
        py: Python<'_>,
    ) -> (
        Vec<usize>,
        Vec<usize>,
        Vec<f32>,
        Vec<f32>,
        Vec<u8>,
        Vec<f32>,
        Vec<bool>,
        Vec<f32>,
    ) {
        py.allow_threads(|| {
            let n = self.envs.len();
            let mut env_ids = Vec::with_capacity(n);
            let mut actors = Vec::with_capacity(n);
            let mut tile_obs = Vec::with_capacity(n * NUM_TILES * V7_TILE_DIM);
            let mut global_obs = Vec::with_capacity(n * V7_GLOBAL_DIM);
            let mut seq_tiles = Vec::with_capacity(n * V7_SEQ_LEN);
            let mut seq_meta = Vec::with_capacity(n * V7_SEQ_LEN * V7_SEQ_META_DIM);
            let mut legal_mask = Vec::with_capacity(n * ACTION_SPACE_SIZE);
            let mut priv_obs = Vec::with_capacity(n * V7_PRIV_DIM);

            for (i, env) in self.envs.iter().enumerate() {
                if let Some(actor) = env.next_actor() {
                    env_ids.push(i);
                    actors.push(actor);
                    encode_v7_into(
                        env,
                        actor,
                        &mut tile_obs,
                        &mut global_obs,
                        &mut seq_tiles,
                        &mut seq_meta,
                        &mut legal_mask,
                    );
                    encode_v7_privileged_into(env, actor, &mut priv_obs);
                }
            }
            (
                env_ids,
                actors,
                tile_obs,
                global_obs,
                seq_tiles,
                seq_meta,
                legal_mask,
                priv_obs,
            )
        })
    }

    /// Encode all active tables into leak-free v8 full-action + multi-rule arrays.
    fn encode_active_v8(
        &self,
        py: Python<'_>,
    ) -> (
        Vec<usize>,
        Vec<usize>,
        Vec<f32>,
        Vec<f32>,
        Vec<u8>,
        Vec<f32>,
        Vec<bool>,
    ) {
        py.allow_threads(|| {
            let n = self.envs.len();
            let mut env_ids = Vec::with_capacity(n);
            let mut actors = Vec::with_capacity(n);
            let mut tile_obs = Vec::with_capacity(n * NUM_TILES * V8_TILE_DIM);
            let mut global_obs = Vec::with_capacity(n * V8_GLOBAL_DIM);
            let mut seq_tiles = Vec::with_capacity(n * V8_SEQ_LEN);
            let mut seq_meta = Vec::with_capacity(n * V8_SEQ_LEN * V8_SEQ_META_DIM);
            let mut legal_mask = Vec::with_capacity(n * ACTION_SPACE_SIZE);

            for (i, env) in self.envs.iter().enumerate() {
                if let Some(actor) = env.next_actor() {
                    env_ids.push(i);
                    actors.push(actor);
                    encode_v8_into(
                        env,
                        actor,
                        &mut tile_obs,
                        &mut global_obs,
                        &mut seq_tiles,
                        &mut seq_meta,
                        &mut legal_mask,
                    );
                }
            }
            (
                env_ids,
                actors,
                tile_obs,
                global_obs,
                seq_tiles,
                seq_meta,
                legal_mask,
            )
        })
    }

    /// Encode all active tables with both leak-free v8 Actor tensors AND 144-dim privileged Critic vector.
    fn encode_active_v8_privileged(
        &self,
        py: Python<'_>,
    ) -> (
        Vec<usize>,
        Vec<usize>,
        Vec<f32>,
        Vec<f32>,
        Vec<u8>,
        Vec<f32>,
        Vec<bool>,
        Vec<f32>,
    ) {
        py.allow_threads(|| {
            let n = self.envs.len();
            let mut env_ids = Vec::with_capacity(n);
            let mut actors = Vec::with_capacity(n);
            let mut tile_obs = Vec::with_capacity(n * NUM_TILES * V8_TILE_DIM);
            let mut global_obs = Vec::with_capacity(n * V8_GLOBAL_DIM);
            let mut seq_tiles = Vec::with_capacity(n * V8_SEQ_LEN);
            let mut seq_meta = Vec::with_capacity(n * V8_SEQ_LEN * V8_SEQ_META_DIM);
            let mut legal_mask = Vec::with_capacity(n * ACTION_SPACE_SIZE);
            let mut priv_obs = Vec::with_capacity(n * V7_PRIV_DIM);

            for (i, env) in self.envs.iter().enumerate() {
                if let Some(actor) = env.next_actor() {
                    env_ids.push(i);
                    actors.push(actor);
                    encode_v8_into(
                        env,
                        actor,
                        &mut tile_obs,
                        &mut global_obs,
                        &mut seq_tiles,
                        &mut seq_meta,
                        &mut legal_mask,
                    );
                    encode_v7_privileged_into(env, actor, &mut priv_obs);
                }
            }
            (
                env_ids,
                actors,
                tile_obs,
                global_obs,
                seq_tiles,
                seq_meta,
                legal_mask,
                priv_obs,
            )
        })
    }

    /// Encode all active tables into leak-free v9 (Gen6) arrays including `opp_obs [N, 3, 28]`.
    fn encode_active_v9(
        &self,
        py: Python<'_>,
    ) -> (
        Vec<usize>,
        Vec<usize>,
        Vec<f32>,
        Vec<f32>,
        Vec<f32>,
        Vec<u8>,
        Vec<f32>,
        Vec<bool>,
    ) {
        py.allow_threads(|| {
            let n = self.envs.len();
            let mut env_ids = Vec::with_capacity(n);
            let mut actors = Vec::with_capacity(n);
            let mut tile_obs = Vec::with_capacity(n * NUM_TILES * V9_TILE_DIM);
            let mut opp_obs = Vec::with_capacity(n * 3 * V9_OPP_DIM);
            let mut global_obs = Vec::with_capacity(n * V9_GLOBAL_DIM);
            let mut seq_tiles = Vec::with_capacity(n * V9_SEQ_LEN);
            let mut seq_meta = Vec::with_capacity(n * V9_SEQ_LEN * V9_SEQ_META_DIM);
            let mut legal_mask = Vec::with_capacity(n * ACTION_SPACE_SIZE);

            for (i, env) in self.envs.iter().enumerate() {
                if let Some(actor) = env.next_actor() {
                    env_ids.push(i);
                    actors.push(actor);
                    encode_v9_into(
                        env,
                        actor,
                        &mut tile_obs,
                        &mut opp_obs,
                        &mut global_obs,
                        &mut seq_tiles,
                        &mut seq_meta,
                        &mut legal_mask,
                    );
                }
            }
            (
                env_ids,
                actors,
                tile_obs,
                opp_obs,
                global_obs,
                seq_tiles,
                seq_meta,
                legal_mask,
            )
        })
    }

    /// Encode all active tables with both leak-free v9 Actor tensors AND 144-dim privileged Critic vector.
    fn encode_active_v9_privileged(
        &self,
        py: Python<'_>,
    ) -> (
        Vec<usize>,
        Vec<usize>,
        Vec<f32>,
        Vec<f32>,
        Vec<f32>,
        Vec<u8>,
        Vec<f32>,
        Vec<bool>,
        Vec<f32>,
    ) {
        py.allow_threads(|| {
            let n = self.envs.len();
            let mut env_ids = Vec::with_capacity(n);
            let mut actors = Vec::with_capacity(n);
            let mut tile_obs = Vec::with_capacity(n * NUM_TILES * V9_TILE_DIM);
            let mut opp_obs = Vec::with_capacity(n * 3 * V9_OPP_DIM);
            let mut global_obs = Vec::with_capacity(n * V9_GLOBAL_DIM);
            let mut seq_tiles = Vec::with_capacity(n * V9_SEQ_LEN);
            let mut seq_meta = Vec::with_capacity(n * V9_SEQ_LEN * V9_SEQ_META_DIM);
            let mut legal_mask = Vec::with_capacity(n * ACTION_SPACE_SIZE);
            let mut priv_obs = Vec::with_capacity(n * V7_PRIV_DIM);

            for (i, env) in self.envs.iter().enumerate() {
                if let Some(actor) = env.next_actor() {
                    env_ids.push(i);
                    actors.push(actor);
                    encode_v9_into(
                        env,
                        actor,
                        &mut tile_obs,
                        &mut opp_obs,
                        &mut global_obs,
                        &mut seq_tiles,
                        &mut seq_meta,
                        &mut legal_mask,
                    );
                    encode_v7_privileged_into(env, actor, &mut priv_obs);
                }
            }
            (
                env_ids,
                actors,
                tile_obs,
                opp_obs,
                global_obs,
                seq_tiles,
                seq_meta,
                legal_mask,
                priv_obs,
            )
        })
    }

    /// Step only the specified active `env_ids` with their chosen `action_indices`.
    fn step_active(&mut self, env_ids: Vec<usize>, action_indices: Vec<usize>) -> PyResult<()> {
        if env_ids.len() != action_indices.len() {
            return Err(PyValueError::new_err("env_ids and action_indices length mismatch"));
        }
        for (eid, act_idx) in env_ids.into_iter().zip(action_indices.into_iter()) {
            let env = self
                .envs
                .get_mut(eid)
                .ok_or_else(|| PyValueError::new_err("env_id out of range"))?;
            let actor = env
                .next_actor()
                .ok_or_else(|| PyValueError::new_err("env is already finished"))?;
            env.step_index(actor, act_idx)
                .map_err(PyValueError::new_err)?;
        }
        Ok(())
    }

    fn step_all(&mut self, action_indices: Vec<Option<usize>>) -> PyResult<()> {
        if action_indices.len() != self.envs.len() {
            return Err(PyValueError::new_err("action_indices length mismatch"));
        }
        for (env, opt_act) in self.envs.iter_mut().zip(action_indices.into_iter()) {
            if let (Some(actor), Some(act_idx)) = (env.next_actor(), opt_act) {
                env.step_index(actor, act_idx)
                    .map_err(PyValueError::new_err)?;
            }
        }
        Ok(())
    }
}

/// Pure-Rust random rollout speed benchmark (releases Python GIL).
#[pyfunction]
#[pyo3(signature = (num_games=5000, seed_start=1, base_score=1, max_fan=3, self_draw_mode="add_di", ming_gang_each=1, buji_gang_each=0))]
fn benchmark_random_games(
    py: Python<'_>,
    num_games: usize,
    seed_start: u64,
    base_score: i32,
    max_fan: i32,
    self_draw_mode: &str,
    ming_gang_each: i32,
    buji_gang_each: i32,
) -> PyResult<(usize, usize, f64, f64)> {
    let cfg = parse_rule_config(base_score, max_fan, self_draw_mode, ming_gang_each, buji_gang_each)?;
    let (total_steps, elapsed) = py.allow_threads(move || {
        let t0 = Instant::now();
        let mut engine = GameEngine::new(cfg);
        let mut rng = FastRng::new(seed_start ^ 0xA5A5_5A5A);
        let mut steps = 0usize;
        for i in 0..num_games {
            let seed = seed_start.wrapping_add(i as u64);
            engine.reset(seed, i % 4);
            while let Some(actor) = engine.next_actor() {
                let legal = engine.legal_action_indices(actor);
                if legal.is_empty() {
                    break;
                }
                let pick = legal[rng.gen_range(legal.len())];
                engine.step_index(actor, pick).expect("legal action failed");
                steps += 1;
            }
            debug_assert_eq!(engine.scores.iter().sum::<i32>(), 0);
        }
        (steps, t0.elapsed().as_secs_f64())
    });
    let gps = if elapsed > 0.0 {
        (num_games as f64) / elapsed
    } else {
        0.0
    };
    Ok((num_games, total_steps, elapsed, gps))
}

/// Pure-Rust rollout + full `encoder.v7` tensor packing speed benchmark.
#[pyfunction]
#[pyo3(signature = (num_games=2000, seed_start=1, base_score=1, max_fan=3, self_draw_mode="add_di", ming_gang_each=1, buji_gang_each=0))]
fn benchmark_v7_encode(
    py: Python<'_>,
    num_games: usize,
    seed_start: u64,
    base_score: i32,
    max_fan: i32,
    self_draw_mode: &str,
    ming_gang_each: i32,
    buji_gang_each: i32,
) -> PyResult<(usize, usize, f64, f64)> {
    let cfg = parse_rule_config(base_score, max_fan, self_draw_mode, ming_gang_each, buji_gang_each)?;
    let (total_steps, elapsed) = py.allow_threads(move || {
        let t0 = Instant::now();
        let mut engine = GameEngine::new(cfg);
        let mut rng = FastRng::new(seed_start ^ 0x5A5A_A5A5);
        let mut steps = 0usize;
        let mut tbuf = Vec::with_capacity(NUM_TILES * V7_TILE_DIM);
        let mut gbuf = Vec::with_capacity(V7_GLOBAL_DIM);
        let mut stbuf = Vec::with_capacity(V7_SEQ_LEN);
        let mut smbuf = Vec::with_capacity(V7_SEQ_LEN * V7_SEQ_META_DIM);
        let mut mbuf = Vec::with_capacity(ACTION_SPACE_SIZE);

        for i in 0..num_games {
            let seed = seed_start.wrapping_add(i as u64);
            engine.reset(seed, i % 4);
            while let Some(actor) = engine.next_actor() {
                tbuf.clear();
                gbuf.clear();
                stbuf.clear();
                smbuf.clear();
                mbuf.clear();
                encode_v7_into(
                    &engine,
                    actor,
                    &mut tbuf,
                    &mut gbuf,
                    &mut stbuf,
                    &mut smbuf,
                    &mut mbuf,
                );
                let legal = engine.legal_action_indices(actor);
                if legal.is_empty() {
                    break;
                }
                let pick = legal[rng.gen_range(legal.len())];
                engine.step_index(actor, pick).expect("legal action failed");
                steps += 1;
            }
        }
        (steps, t0.elapsed().as_secs_f64())
    });
    let gps = if elapsed > 0.0 {
        (num_games as f64) / elapsed
    } else {
        0.0
    };
    Ok((num_games, total_steps, elapsed, gps))
}

#[pyfunction]
fn action_space_size() -> usize {
    ACTION_SPACE_SIZE
}

#[pyfunction]
fn v7_dims() -> (usize, usize, usize, usize, usize, usize) {
    (
        NUM_TILES,
        V7_TILE_DIM,
        V7_GLOBAL_DIM,
        V7_SEQ_LEN,
        V7_SEQ_META_DIM,
        ACTION_SPACE_SIZE,
    )
}

#[pyfunction]
fn v8_dims() -> (usize, usize, usize, usize, usize, usize) {
    (
        NUM_TILES,
        V8_TILE_DIM,
        V8_GLOBAL_DIM,
        V8_SEQ_LEN,
        V8_SEQ_META_DIM,
        ACTION_SPACE_SIZE,
    )
}

#[pyfunction]
fn v9_dims() -> (usize, usize, usize, usize, usize, usize, usize) {
    (
        NUM_TILES,
        V9_TILE_DIM,
        V9_OPP_DIM,
        V9_GLOBAL_DIM,
        V9_SEQ_LEN,
        V9_SEQ_META_DIM,
        ACTION_SPACE_SIZE,
    )
}

#[pyfunction]
fn v7_priv_dim() -> usize {
    V7_PRIV_DIM
}

#[pymodule]
fn mahjong_rust(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<RustGame>()?;
    m.add_class::<RustVecEnv>()?;
    m.add_function(wrap_pyfunction!(benchmark_random_games, m)?)?;
    m.add_function(wrap_pyfunction!(benchmark_v7_encode, m)?)?;
    m.add_function(wrap_pyfunction!(action_space_size, m)?)?;
    m.add_function(wrap_pyfunction!(v7_dims, m)?)?;
    m.add_function(wrap_pyfunction!(v8_dims, m)?)?;
    m.add_function(wrap_pyfunction!(v9_dims, m)?)?;
    m.add_function(wrap_pyfunction!(v7_priv_dim, m)?)?;
    Ok(())
}
