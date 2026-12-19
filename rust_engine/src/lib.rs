//! PyO3 Python bindings for `mahjong_rust`.

mod game;
mod types;
mod win;

use std::time::Instant;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::game::{FastRng, GameEngine};
use crate::types::{RuleConfig, SelfDrawMode, ACTION_SPACE_SIZE};

fn parse_rule_config(base_score: i32, max_fan: i32, self_draw_mode: &str) -> PyResult<RuleConfig> {
    if base_score <= 0 {
        return Err(PyValueError::new_err("base_score must be > 0"));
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
    })
}

#[pyclass]
pub struct RustGame {
    inner: GameEngine,
}

#[pymethods]
impl RustGame {
    #[new]
    #[pyo3(signature = (base_score=1, max_fan=3, self_draw_mode="add_di"))]
    fn new(base_score: i32, max_fan: i32, self_draw_mode: &str) -> PyResult<Self> {
        let cfg = parse_rule_config(base_score, max_fan, self_draw_mode)?;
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

/// Vectorized N-table environment for future batched GPU self-play (Phase 4).
#[pyclass]
pub struct RustVecEnv {
    envs: Vec<GameEngine>,
}

#[pymethods]
impl RustVecEnv {
    #[new]
    #[pyo3(signature = (num_envs, base_score=1, max_fan=3, self_draw_mode="add_di"))]
    fn new(num_envs: usize, base_score: i32, max_fan: i32, self_draw_mode: &str) -> PyResult<Self> {
        let cfg = parse_rule_config(base_score, max_fan, self_draw_mode)?;
        let envs = (0..num_envs).map(|_| GameEngine::new(cfg)).collect();
        Ok(Self { envs })
    }

    fn reset_all(&mut self, seed_start: u64) {
        for (i, env) in self.envs.iter_mut().enumerate() {
            let seed = seed_start.wrapping_add(i as u64);
            env.reset(seed, (seed as usize) % 4);
        }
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
#[pyo3(signature = (num_games=5000, seed_start=1, base_score=1, max_fan=3, self_draw_mode="add_di"))]
fn benchmark_random_games(
    py: Python<'_>,
    num_games: usize,
    seed_start: u64,
    base_score: i32,
    max_fan: i32,
    self_draw_mode: &str,
) -> PyResult<(usize, usize, f64, f64)> {
    let cfg = parse_rule_config(base_score, max_fan, self_draw_mode)?;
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

#[pyfunction]
fn action_space_size() -> usize {
    ACTION_SPACE_SIZE
}

#[pymodule]
fn mahjong_rust(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<RustGame>()?;
    m.add_class::<RustVecEnv>()?;
    m.add_function(wrap_pyfunction!(benchmark_random_games, m)?)?;
    m.add_function(wrap_pyfunction!(action_space_size, m)?)?;
    Ok(())
}
