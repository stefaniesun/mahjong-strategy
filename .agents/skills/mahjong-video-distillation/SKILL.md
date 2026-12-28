---
name: mahjong-video-distillation
description: >-
  Critically analyze Sichuan Mahjong ("Blood Battle" / 血战到底) instructional videos
  from bloggers, filter out superstitions and offline tells, and convert valid clues
  into single-variable Oracle-verified inference upgrades (decision_core) or
  out-of-sample paired-ablation strategy upgrades (decision_strategy / assistant).
  Use whenever reviewing new Mahjong teaching videos or testing human heuristic claims
  against this codebase.
---

# Mahjong Video Distillation & Single-Variable Verification

Use this runbook to systematically extract real mathematical and tactical value from Mahjong teaching videos **without** blindly accepting blogger opinions, introducing overfitting, or polluting calibrated evaluators with unverified heuristics.

For already-settled debunks, empirical priors, and codebase gotchas from prior rounds, read [references/empirical_ledger.md](./references/empirical_ledger.md) on demand.

---

## Core Mindset (Non-Negotiable)

1. **Every blogger claim is a hypothesis, never ground truth.** Treat confident anecdotes and "pro slogans" with scientific skepticism—human memory suffers heavily from survivorship bias, clustering illusions, and offline tell conflation.
2. **Strict single-variable discipline ("一改动一验证").** Never bundle two inference or policy changes into one test. Always isolate each variable so wins and losses are unambiguously attributable.
3. **Zero information leakage.** Production code in `decision_core/` and `decision_strategy/` must ONLY read leak-free `PublicGameState`. Engine Oracle ground truth (`state.hands[opp]`, `ting_tiles`, `calculate_fan`) is strictly for offline benchmark scripts.
4. **Inference upgrades beat heuristic patches.** Empirical history in this repo shows that fixing/upgrading `decision_core` beliefs and exact endgame modeling produces large, reproducible OOS gains, while bolting extra human penalties onto already-calibrated `discard_v2` / `advise_pong` usually double-counts risk and loses EV.

---

## Step 1: Efficient Video Ingestion

When reading local `.mp4` videos via `read_file`:
- Issue **one `read_file` video call per turn** to avoid media payload omission.
- Use **3-minute windows** (`0..180000`, `180000..360000`, …) with:
  - `ContentLayers: ["frames", "audio"]`
  - `FPS: 0.1`
  - `MediaResolution: "low"`
- Only zoom in (`FPS: 0.2`, `MediaResolution: "medium"`) on a short 30–60s clip if reading exact tile ranks on screen is essential.

---

## Step 2: 4-Bucket Critical Triage

After watching an episode, inspect the relevant codebase modules first, then sort EVERY distinct claim into exactly one bucket:

1. **Reject Immediately (伪规律 / 线下私有信号 / 规则不适用)**
   - Mathematical fallacies (e.g., "uniform shuffle means my pairs imply opponent pairs", "luck streaks / gender magnetism / table seating fengshui").
   - Offline-only private tells unavailable in `PublicGameState` (hesitation timing, facial expressions, hand placement after swap).
   - Rules absent from `engine/fan_calc.py` or `engine/game.py` (e.g., 带幺九, sequential non-simultaneous void declaration, ponging a tile after passing a win).
2. **Already Covered / Outperformed by Code**
   - Cite exact file + line range proving our engine (`swap_v2`, `void_v3`, `discard_v2`, `wait_belief`, `endgame.py`, etc.) already handles or outperforms the slogan. Do not duplicate.
3. **Foundation / Inference Clue (`decision_core` or `decision_strategy/endgame.py`) — Highest Priority**
   - Candidate bugs, sign inversions, missing leak-free public signals, or uncalibrated beliefs (e.g., `suit_pressure`, `wait_belief`, `tenpai_probability`, `hand_structure`, `joint_inference`, `behavioral_likelihood`, `endgame`).
   - Route to **Track A (Oracle Verification)**.
4. **Policy / Decision Clue (`decision_strategy` or `assistant`) — High-Skepticism Zone**
   - Concrete discard/pong/kong/pass-hu heuristics not yet modeled.
   - Route to **Track B (Frequency Check + Paired Strong-Table Ablation)**.

Ask the user which candidate hypothesis to run first (or whether to skip to the next video) before editing code.

---

## Step 3: Strict Single-Variable Verification

Put all one-off benchmark and ablation scripts in the conversation artifact `scratch/` folder—**never** commit temporary scripts to the repository.

### Track A: Foundation / Inference Verification (Oracle Benchmark)

1. **Attach real public `event_log`!** Always populate `state.event_log` from `PublicRecorder.events` before calling `from_engine(...)`. Without sequenced events, `mode` (`tedashi`/`tsumogiri`), `prior_visible_count`, and `passed_since_tedashi` silently fall back to empty/default values.
2. **Guard river-only fallback.** Any feature relying on `prior_visible_count` or `mode` MUST be gated by `sequence is not None` so plain-river snapshots without an event log never misread every tile as live.
3. **Strict train/OOS split (zero tuning on OOS):**
   - Diagnose/fit ONLY on in-sample seeds (e.g., `400000..400199`, 200+ strong-table games of 4× `AssistantPolicy(stochastic=False)`).
   - Freeze all weights/parameters and evaluate on untouched OOS seeds (e.g., `410000..410199` or fresh `950000+`).
4. **Acceptance bar:** Must improve primary Oracle metrics (`ROC-AUC`, `PR-AUC`, `Brier`/`ECE`, `Top-3`, or diagnostic slice monotonicity) on **both** in-sample AND untouched OOS without degrading other slices.

### Track B: Policy / Decision Verification (Paired Strong-Table Ablation)

1. **Frequency pre-check first (for narrow/rare tactics):** Scan 1,000–2,000 games (4,000–8,000 player-hands) first. If a situation occurs `< 0.1%` per hand, reject cleanly—do not add dead branches.
2. **Paired strong-table setup:**
   - Identical deal seeds, rotated hero seat (`hero_seat = seed % 4`), opposing 3× `AssistantPolicy(stochastic=False)`.
   - Attach full public `event_log` on every turn.
   - Use `multiprocessing.Pool` (e.g., 12 workers on 16-core machines) with `flush=True`.
   - **Mandatory sanity check:** Print `flips` / `changed_deals` and confirm `> 0`. Watch out for `assistant/driver.py` fallback and lazy imports when monkeypatching (see [references/empirical_ledger.md](./references/empirical_ledger.md)).
3. **Report complete paired metrics:**
   - Total delta, per-deal `mean ± 1.96*SE` (`95% CI`) and `z-score`,
   - Deal-level `W:L` on score-changed deals,
   - Secondary health metrics: `wins`, `deal-ins`, `blowups (score <= -8)`.
4. **Acceptance bar (strict):**
   - Batch 1 (`≥ 1,200` deals): clearly positive EV without worsening deal-ins/blowups.
   - Batch 2 (**completely untouched OOS**, `≥ 1,200–2,000` deals): must **replicate positive direction** (combined `z >= 1.96` or clear positive win across both batches with healthier deal-in/blowup profile).
   - If flat, noisy, or negative on OOS: **reject cleanly with zero production code changes.**

---

## Step 4: Landing & Regression Gate

When an upgrade passes Track A or Track B:
1. Keep the production edit minimal, readable, and well-commented with the exact verified empirical rationale.
2. Add at least one deterministic unit/regression test in `tests/test_decision_*.py` locking in the new behavior (and edge cases like fallback or reset).
3. Run the core regression suite (Windows PowerShell):
   ```powershell
   $files = Get-ChildItem tests -Filter "test_decision*.py" | Where-Object { $_.Name -ne "test_decision_review.py" } | ForEach-Object { $_.FullName }
   .venv\Scripts\python.exe -m pytest -q $files tests\test_play_session.py
   ```
   Confirm 100% pass before moving to the next variable or video.
4. For major milestones, run a **clean head-to-head acceptance test** extracting the baseline commit from `.git` into `scratch/baseline_head/` so baseline and current run in isolated subprocesses on brand-new seeds.
