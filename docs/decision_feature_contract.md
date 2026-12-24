# Decision Core Contract v1

## Purpose

`decision_core` is the shared semantic layer for rule policies, the assistant, supervised models, Rust inference, and reinforcement learning.

The contract defines the meaning and visibility of decision data. It does not force every consumer to use one tensor layout. A consumer may project the structured snapshot into a fixed vector, per-tile channels, an action matrix, or a rule-policy view.

## Boundary

```text
engine.GameState
  -> public projection for one perspective
  -> deterministic derived statistics
  -> opponent and tile beliefs
  -> action-conditioned candidates
  -> policy-specific projection
```

The policy boundary never receives another player's concealed hand, the hidden wall order, or a full engine object.

A declared concealed kong is visible to all four seats. The meld flag
`exposed=False` distinguishes its type. Its four copies count as visible in
the meld, and the corresponding event adds no further copies. A concealed
quad still in a player's hand remains private until the kong is declared.

The game context carries the public swap direction, after-kong and last-wall
discard flags. The perspective player's `own_turn` contains only that
player's last draw, replacement and last-wall draw flags, pass lock and fan.
Recorded kong events may include the settled income. Other players' pass
locks and the engine's eligible winner lists are unavailable to the policy.

`decision_strategy.recommend` consumes this snapshot. Its versioned output
is stored separately from the input snapshot so that a reviewer can compare
the old rules, the simplified route suggestion and the final action without
feeding policy choices back into the public facts.

`policies.decision_boundary.build_policy_decision_context` is the migration
entry point. The existing `choose_policy_action` path remains available for
legacy policies and does not force them to build the richer snapshot.

## Stable orders

- Tiles use `1W..9W, 1T..9T, 1B..9B`.
- Relative seats use `self,next,across,previous`.
- The current action catalog is `engine.action_space.v1` with 637 stable action IDs.
- A rules change is recorded with the rules version and cannot silently reuse a checkpoint trained under another rules contract.

## Feature groups

| Group | Meaning | Source |
|---|---|---|
| `public.game_context` | phase, wall, active players, scores, pending actions and rules | observed facts |
| `public.tile_visibility` | visible counts and public location evidence | observed facts |
| `derived.own_hand_structure` | own shape, shanten, waits and pattern paths | deterministic calculation |
| `derived.own_hand_type` | own pure-suit, seven-pairs, triplet and fast-win probabilities | deterministic calculation |
| `derived.suit_pressure` | dingque-aware table pressure for each suit | deterministic calculation |
| `derived.opponent_discard_evidence` | discard sequence, tile release, tedashi, tsumogiri and change-point evidence | derived calculation |
| `belief.tile_location` | unresolved tile location posterior | prior or learned belief |
| `belief.opponent_hand_structure` | opponent suit, pair, block and pattern candidates | belief inference |
| `belief.opponent_wait` | tenpai, wait and wait-change distributions | belief inference |
| `belief.opponent_hand_type` | big-hand types, completion and expected score | belief inference |
| `belief.opponent_hand_candidates` | bounded hidden-hand hypotheses with probabilities | constrained inference |
| `belief.inference_provenance` | method, depth, evidence, confidence and budget | inference metadata |
| `derived.strategy_context` | attack, defense, score and endgame components | derived calculation |
| `derived.endgame_analysis` | wall horizon, tile risk, multi-ron risk and deep trigger | endgame calculation |
| `derived.big_hand_assist` | big-hand route comparison and transparent action suggestions | strategy calculation |
| `action.candidate_consequences` | hand, defense, score and future effects per legal action | action calculation |
| `action.decision_importance` | criticality and inference budget | derived calculation |

## Extension rules

1. Add a new feature group with a stable name and a `FeatureSpec`.
2. Keep the old field meaning unchanged.
3. List dependencies explicitly.
4. State visibility, source, range, and missing-value policy.
5. Add a focused contract test and a no-leak test.
6. Add the group to each consumer projection deliberately. New fields do not automatically appear in old model tensors.
7. Bump the contract version when field meaning, ordering, or action semantics change. Additive groups may use a compatible registry extension only when old consumers remain semantically correct.

## Beliefs and evidence

Beliefs are always probabilities with confidence and evidence references. A discard event is evidence, not a hard statement that a player cannot hold that tile. Joint tile conservation is maintained when beliefs are updated. When the event timeline provides discard mode, the evidence layer also records tedashi, tsumogiri, specific tile release counts, and possible wait-change signals.

The inference layer can use exact enumeration, constrained search, or bounded sampling. The output records the method and inference budget so that an endgame deep analysis is distinguishable from an opening prior.

## Action candidates

Candidate features are components rather than one opaque heuristic score. A discard candidate may include post-discard shanten, useful live tiles, wait count, tile availability, pattern preservation, deal-in probabilities, multi-ron risk, wall draw probability, and score effects.

All candidates map to the existing stable action ID. Illegal actions have no consequence record.

Action-specific effects are kept under `ActionCandidate.extensions`. This is
where kong replacement draws, kong income, rob-kong response windows, pass-hu
locks, phase transitions, and future rule-specific consequences are recorded.

The current tensor adapter is `decision_core.projections.project_tensor` and
the lossless adapter is `project_structured`. A model may choose either or
provide another projection without changing the semantic snapshot.

## Version metadata

Every training record and checkpoint using the new core should record:

- `decision_feature_version`
- `decision_schema_digest`
- `rules_version`
- `action_space_version`
- `encoder_version`

New self-play records also carry `decision_features`, a structured snapshot
with the same contract metadata, plus `candidate_summary` and
`inference_trace`. The first inference implementation is explicitly labelled
`structured_prior.v1` with depth and confidence. It is a replaceable prior,
not a claim of exact opponent hidden-hand enumeration.

The bounded joint pass is labelled `joint_conservation.v1`. It propagates
discard, dingque, wait, wall, and concealed-slot evidence for zero, one, or two
deterministic chain steps according to the inference budget. Each step records
its maximum posterior change and evidence references. A future exact enumerator
can implement the same result boundary and report a larger depth or sample
count.

Dataset samples retain the same provenance fields even when they still use a
legacy S2 tensor. This allows old checkpoints to remain isolated while the
training pipeline can filter or weight records by decision importance and
inference budget.

If the endgame analysis finds a credible multi-opponent wait risk, the builder
can upgrade the pass to the `deep` budget before producing final candidates and
strategy context.

Loading a checkpoint with incompatible metadata must fail explicitly.
