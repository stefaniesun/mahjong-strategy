from __future__ import annotations

from learning.datasets.dataset_builder import build_policy_sample
from selfplay.data_recorder import run_recorded_selfplay_game


def test_dataset_samples_retain_decision_core_provenance() -> None:
    _, records = run_recorded_selfplay_game("metadata", seed=131, max_steps=20)
    record = records[0]
    sample = build_policy_sample(record)

    assert sample.decision_feature_version == record.decision_feature_version
    assert sample.decision_schema_digest == record.decision_schema_digest
    assert sample.rules_version == record.rules_version
    assert sample.action_space_version == record.action_space_version
    assert sample.inference_budget in {"fast", "standard", "deep"}
    assert sample.decision_importance == record.decision_importance


def test_dataset_builder_rejects_tampered_structured_contract_metadata() -> None:
    _, records = run_recorded_selfplay_game("tampered", seed=137, max_steps=20)
    record = records[0]
    payload = record.to_dict()
    payload["decision_features"]["contract_digest"] = "tampered"

    from selfplay.data_recorder import DecisionRecord

    tampered = DecisionRecord.from_dict(payload)
    try:
        build_policy_sample(tampered)
    except ValueError as exc:
        assert "schema digest" in str(exc)
    else:
        raise AssertionError("tampered decision-core metadata was accepted")
