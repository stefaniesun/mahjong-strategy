# Strategy Decision Core Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a clean, versioned decision core that models public facts, deterministic statistics, opponent beliefs, table strategy, and action consequences for every policy and training path.

**Architecture:** `decision_core` becomes the new source of truth for decision data. It consumes a leak-free public projection of `engine.GameState`, computes structured inference results and action-conditioned candidates, then exposes model-specific projections for rule policies, S4, v7/Rust, and RL. Existing `state/`, `assistant/`, and legacy encoders remain compatibility adapters until the new core has parity and replay coverage.

**Tech Stack:** Python dataclasses and standard library, existing `engine` primitives, NumPy/PyTorch projections, Rust/PyO3 parity encoder, pytest.

---

## Task 1: Freeze the contract and package boundary

**Files:**
- Create: `docs/decision_feature_contract.md`
- Create: `decision_core/__init__.py`
- Create: `decision_core/contract.py`
- Test: `tests/test_decision_core_contract.py`

- [ ] **Step 1: Write contract tests**

Define tests that require a `DecisionContract` with version, tile order, relative-seat order, action-space version, rules version, and a registry of feature specifications. Require duplicate names, invalid ranges, invalid visibility values, and unknown action groups to raise `ValueError`.

- [ ] **Step 2: Run the focused test**

Run `python -m pytest -q tests/test_decision_core_contract.py` with `PYTHONPATH` set to the repository root. It must fail because the package does not exist.

- [ ] **Step 3: Implement the contract types**

Implement immutable `FeatureSpec`, `FeatureRegistry`, and `DecisionContract` dataclasses. Fix the tile order to the existing 27-tile order, relative seats to `self,next,across,previous`, and action space to the existing 637-action catalog. Provide `decision_contract_v1()` and a stable SHA-256 schema digest.

- [ ] **Step 4: Document the first contract**

Document visibility, provenance, value status, tile location beliefs, hand structure, wait beliefs, hand-type threats, suit pressure, strategy context, candidate actions, and versioning. State that model-specific projections may have different tensor shapes while consuming the same semantic contract.

- [ ] **Step 5: Run the focused test**

Run `python -m pytest -q tests/test_decision_core_contract.py`. It must pass.

## Task 2: Create the leak-free public decision snapshot

**Files:**
- Create: `decision_core/types.py`
- Create: `decision_core/public_state.py`
- Create: `decision_core/adapters/__init__.py`
- Create: `decision_core/adapters/from_engine.py`
- Test: `tests/test_decision_core_public_state.py`
- Test: `tests/test_decision_core_no_leak.py`

- [ ] **Step 1: Write public snapshot tests**

Build a seeded game and require `from_engine()` to return a snapshot containing perspective, phase, public player views, own concealed hand, rivers, melds, void suits, scores, wall count, pending actions, and an event timeline. Copy the game and mutate only hidden wall order and opponents’ concealed counts. Assert the public snapshot is unchanged.

- [ ] **Step 2: Implement immutable public types**

Add `ObservationValue`, `PublicPlayerState`, `PublicEvent`, `PublicGameState`, and `DecisionSnapshot` dataclasses. Each uncertain field carries `status`, `confidence`, and `source`. Keep hidden hands out of opponent views.

- [ ] **Step 3: Implement the engine adapter**

Project `GameState` through the existing visibility rules. Preserve relative seats, public meld details, river chronology, swap tracking, win records, pass locks, score state, rule configuration, and pending discard or rob-kong state. Do not call strategy or assistant code from this adapter.

- [ ] **Step 4: Run the leak and replay tests**

Run `python -m pytest -q tests/test_decision_core_public_state.py tests/test_decision_core_no_leak.py`. Both must pass.

## Task 3: Implement tile-location and suit-pressure inference

**Files:**
- Create: `decision_core/inference/__init__.py`
- Create: `decision_core/inference/tile_location.py`
- Create: `decision_core/inference/suit_pressure.py`
- Test: `tests/test_decision_core_tile_location.py`
- Test: `tests/test_decision_core_suit_pressure.py`

- [ ] **Step 1: Write conservation tests**

Require each tile’s known, hidden, and wall allocations to remain within four copies. Require inferred location probabilities to sum to one whenever a tile is unresolved. Add tests for concentrated dingque patterns and a player retaining one suit through the opening river.

- [ ] **Step 2: Implement location beliefs**

Represent per-tile probabilities for wall, next, across, previous, and known locations. Start with a deterministic public prior using visible counts, void constraints, hand counts, rivers, melds, win records, and known swap transfers. Keep the result as a structured map, not a flat vector.

- [ ] **Step 3: Implement suit pressure**

For each suit and active player calculate own strength, active non-void count, void count, visible release rate, retention rate, remaining supply, flush pressure, attack value, and defense value. Do not emit a hard flush verdict. Emit probabilities and evidence summaries.

- [ ] **Step 4: Run inference tests**

Run the focused tile and suit tests. Confirm conservation, deterministic replay, and dingque-sensitive pressure.

## Task 4: Implement opponent evidence, hand structure, waits, and big-hand beliefs

**Files:**
- Create: `decision_core/inference/opponent_evidence.py`
- Create: `decision_core/inference/hand_structure.py`
- Create: `decision_core/inference/wait_belief.py`
- Create: `decision_core/inference/hand_type_belief.py`
- Test: `tests/test_decision_core_opponent_evidence.py`
- Test: `tests/test_decision_core_wait_belief.py`
- Test: `tests/test_decision_core_hand_type_belief.py`

- [ ] **Step 1: Write evidence tests**

Cover early suit retention, a discarded tile as probabilistic evidence, tsumogiri versus tedashi, repeated suit release, and a public river pattern consistent with a wait change. Assert evidence updates beliefs without treating any single discard as certain.

- [ ] **Step 2: Implement river evidence**

Normalize every opponent discard into an event with turn, tile, discard mode, prior visible count, suit context, and evidence weight. Build time-bucketed and change-point features from the event stream.

- [ ] **Step 3: Implement hand-structure beliefs**

Represent candidate suit counts, pairs, triplets, sequences, isolated tiles, exposed melds, and structural paths. Use visible facts, tile-location priors, dingque constraints, and discard likelihoods. Keep candidate states bounded and deterministic for the same snapshot.

- [ ] **Step 4: Implement wait beliefs**

Produce tenpai probability, candidate wait sets, tile-level win probability, changed-wait probability, and evidence references. Use constrained enumeration when the candidate set is small and a bounded prior when it is large.

- [ ] **Step 5: Implement big-hand beliefs**

Produce separate probabilities for pure suit, seven pairs, all triplets, and other high-fan paths. Include probability of completion before wall exhaustion, expected fan, and expected score range. Do not collapse these into one strength score.

- [ ] **Step 6: Run focused inference tests**

Run the three opponent inference test modules and verify that each belief has source, confidence, and evidence.

## Task 5: Implement action candidates and consequences

**Files:**
- Create: `decision_core/candidates.py`
- Create: `decision_core/candidate_features.py`
- Test: `tests/test_decision_core_candidates.py`

- [ ] **Step 1: Write action alignment tests**

Require every legal engine action to map to one candidate with a stable action ID. Require the candidate table to preserve the existing 637-action mapping and legal mask. Require illegal actions to have no candidate consequence record.

- [ ] **Step 2: Implement structured candidate types**

Add `ActionCandidate`, `HandShapeDelta`, `DefenseEffect`, `ScoreEffect`, and `FutureEffect`. Keep component values separate. Do not create a single opaque heuristic score.

- [ ] **Step 3: Implement discard candidates first**

For each legal discard calculate post-discard shanten, useful live count, wait count, tile availability, suit and pattern preservation, opponent danger, multi-ron risk, wall draw probability, expected fan range, and immediate score effect.

- [ ] **Step 4: Implement response candidates**

Add consequence features for pass, pong, exposed kong, concealed kong, added kong, win, self-win, and rob-kong win. Include pass-lock effects, active-player changes, kong payment, replacement draw, and after-kong context.

- [ ] **Step 5: Run candidate tests**

Run `python -m pytest -q tests/test_decision_core_candidates.py` and compare candidate IDs against `state.action_space`.

## Task 6: Add table strategy and critical-decision context

**Files:**
- Create: `decision_core/strategy_context.py`
- Create: `decision_core/decision_importance.py`
- Test: `tests/test_decision_core_strategy_context.py`
- Test: `tests/test_decision_core_decision_importance.py`

- [ ] **Step 1: Write strategy tests**

Cover attack, balanced, and defense situations using own win probability, expected fan, opponent threat, score pressure, wall horizon, active-player count, and deal-in loss. Require the context to expose components and a mode confidence.

- [ ] **Step 2: Implement strategy context**

Compute own attack value, opponent threat, score pressure, endgame pressure, and recommended mode. Keep the recommended mode as a derived view. Policies consume the components as well.

- [ ] **Step 3: Implement decision importance**

Mark decisions as critical when legal actions have materially different consequences, change tenpai, change hand type, change strategy mode, or present close risk-reward tradeoffs. Store the reason and value spread.

- [ ] **Step 4: Run focused tests**

Run both test modules and verify that ordinary forced actions are low importance while midgame switch decisions are high importance.

## Task 7: Build projections for existing policy and model paths

**Files:**
- Create: `decision_core/projections/structured.py`
- Create: `decision_core/projections/tensor.py`
- Modify: `policies/decision_boundary.py`
- Modify: `state/adapters/from_engine.py`
- Test: `tests/test_decision_core_projections.py`

- [ ] **Step 1: Write projection tests**

Require rule policies, assistant policies, S4 policies, and v7 policies to receive the same `DecisionSnapshot` for a fixed engine state. Require each projection to declare its contract version and feature digest.

- [ ] **Step 2: Implement structured projection**

Expose the full snapshot to explainers and rule policies without flattening it.

- [ ] **Step 3: Implement tensor projection**

Create a stable projection for S4 that contains global, per-tile, per-opponent, and per-action sections. Preserve unknown flags and confidence channels.

- [ ] **Step 4: Add legacy adapters**

Keep the current S2 protocol and old encoder paths functional through a compatibility adapter. New code must not silently load old checkpoints with new features.

## Task 8: Add Rust parity and v8 encoding

**Files:**
- Create: `decision_core/projections/rust_v8_spec.md`
- Modify: `rust_engine/src/encoder_v7.rs` or add `rust_engine/src/encoder_v8.rs`
- Modify: `policies/tile_seq_policy.py`
- Test: `tests/test_decision_core_rust_parity.py`

- [ ] **Step 1: Write parity fixtures**

Create fixed public snapshots covering opening, midgame, opponent threat, wait change, kong response, and endgame. Store expected structured fields, not only final tensors.

- [ ] **Step 2: Implement the Rust projection**

Mirror the contract field by field. Keep the existing v7 encoder for historical checkpoints. New checkpoints use the new versioned projection.

- [ ] **Step 3: Verify parity and no leakage**

Run Python/Rust parity tests and hidden-state mutation tests.

## Task 9: Rebuild records, datasets, and RL inputs

**Files:**
- Modify: `selfplay/data_recorder.py`
- Modify: `learning/datasets/dataset_builder.py`
- Modify: `rl/types.py`
- Modify: `rl/rollout.py`
- Test: `tests/test_decision_core_training_records.py`

- [ ] **Step 1: Add feature metadata to records**

Every decision record stores contract version, rule version, feature digest, legal action IDs, decision importance, inference budget, and selected action. Do not store hidden state in learner records.

- [ ] **Step 2: Add structured auxiliary targets**

Generate targets for tile locations, opponent tenpai, wait distribution, hand type, defense risk, and candidate action consequences from the engine oracle only during dataset construction.

- [ ] **Step 3: Update rollout boundaries**

Learners receive a `DecisionSnapshot` projection that contains public facts, beliefs, candidates, and quality metadata. Opponents and environment retain full engine state.

- [ ] **Step 4: Add critical-decision sampling**

Oversample or weight midgame high-importance decisions. Keep early forced actions and late deterministic responses in the dataset without allowing them to dominate the loss.

## Task 10: Verification and migration

**Files:**
- Create: `docs/decision_core_migration.md`
- Create: `tests/test_decision_core_replay_regression.py`
- Modify: `README.md`
- Modify: `docs/concepts.md`

- [ ] **Step 1: Run focused decision-core tests**

Run all `tests/test_decision_core_*.py` tests with the repository root in `PYTHONPATH`.

- [ ] **Step 2: Run replay regression**

Replay fixed hands and require stable public snapshots, candidate IDs, beliefs, and zero-sum engine results.

- [ ] **Step 3: Run ablations**

Compare current legacy features, structured decision features, and structured features without each major group. Track human-reviewed anomaly rate, non-forced action quality, point-deal rate, score, and calibration.

- [ ] **Step 4: Switch new training only after parity**

Train new S4 and RL checkpoints only with the new contract. Keep old checkpoints on the legacy adapter. Fail fast on contract or schema mismatches.

- [ ] **Step 5: Deprecate duplicated feature logic**

After parity, make `decision_core` the only new feature source. Leave old modules as compatibility wrappers and remove duplicate calculations in later cleanup commits.
