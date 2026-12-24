# Decision Core Migration

## Current boundary

The engine remains the source of truth. `decision_core` consumes one public
perspective and emits a versioned `DecisionSnapshot`. Legacy S2 policies keep
their existing input path. New callers use
`policies.decision_boundary.build_policy_decision_context`.

## Migration order

### Phase 1 — data and replay

- Keep recording the legacy S2 state for old consumers.
- Store `decision_features` beside it for new analysis.
- Verify no opponent concealed hand, hidden wall order, or rob-kong winner list
  appears in learner records.
- Compare deterministic snapshots across repeated replay.

### Phase 2 — shadow policy evaluation

- Build a decision snapshot at every policy decision.
- Keep the selected action from the legacy policy.
- Log candidate consequences, strategy mode, decision importance, and endgame
  risk without changing the action.
- Review high-importance midgame decisions first.

### Phase 3 — model projection

- Add one explicit projection per model family.
- Store contract version, schema digest, rules version, action-space version,
  and projection version in every checkpoint.
- Keep historical S2, S4, and v7 checkpoints on their original encoders.
- Reject incompatible metadata at load time.

### Phase 4 — learning targets

- Train tile-location, tenpai, wait, hand-type, and defense heads from engine
  oracle labels during dataset construction.
- Weight high-importance midgame decisions without dropping forced opening or
  deterministic endgame decisions.
- Keep belief targets separate from policy action targets.

### Phase 5 — deep endgame inference

- Use `standard` propagation in ordinary states.
- Upgrade to `deep` when wall horizon and multi-opponent wait risk justify it.
- Replace bounded candidate enumeration with exact or sampled joint search when
  parity fixtures and runtime budgets are available.
- Record enumeration count, chain depth, method, and confidence.

## Acceptance gates

1. Public snapshots are unchanged by hidden wall order or opponent hand
   mutation.
2. Python and Rust projections agree on fixed public fixtures.
3. Candidate action IDs match the fixed action catalog.
4. Old checkpoints cannot silently consume a new projection.
5. Midgame review shows measurable improvement in switch-listen, speed-versus-
   score, and attack-versus-defense decisions before broad RL training.
