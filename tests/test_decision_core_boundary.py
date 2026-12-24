from __future__ import annotations

from decision_core import TensorLayout, project_structured, project_tensor
from engine.game import Game
from policies.decision_boundary import build_policy_decision_context


def test_policy_boundary_and_projections_share_contract_metadata() -> None:
    game = Game(seed=19)
    state = game.reset()
    snapshot = build_policy_decision_context(
        state,
        0,
        legal_actions=game.legal_actions(0),
    )

    tensor = project_tensor(snapshot)
    structured = project_structured(snapshot)

    assert tensor.contract_version == snapshot.contract.version
    assert tensor.contract_digest == snapshot.contract.schema_digest
    assert len(tensor.values) == len(tensor.feature_names)
    assert len(tensor.legal_mask) == snapshot.contract.action_space_size
    assert structured["contract_digest"] == snapshot.contract.schema_digest
    assert "beliefs" in structured

    extended = project_tensor(
        snapshot,
        layout=TensorLayout(
            version="tensor.v2",
            candidate_fields=("present", "extension.active_players_before"),
        ),
    )
    assert extended.layout_version == "tensor.v2"
    assert len(extended.values) == 4 + 2 + 2 + 27 + 3 * 4 + 27 * 4 + 637 * 2


def test_candidate_extensions_cover_non_discard_routes() -> None:
    game = Game(seed=23)
    state = game.reset()
    snapshot = build_policy_decision_context(
        state,
        0,
        legal_actions=game.legal_actions(0),
    )
    candidates = snapshot.candidates["table"].candidates

    assert candidates
    assert all("action_kind" in candidate.extensions for candidate in candidates)
    assert any(candidate.kind == "swap_three" for candidate in candidates)
