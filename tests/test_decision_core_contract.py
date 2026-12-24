from __future__ import annotations

import pytest

from decision_core.contract import (
    DecisionContract,
    FeatureRegistry,
    FeatureSpec,
    decision_contract_v1,
)


def test_decision_contract_v1_has_stable_domain_orders_and_digest() -> None:
    contract = decision_contract_v1()

    assert contract.version == "decision.v1"
    assert contract.tile_order[:3] == ("1W", "2W", "3W")
    assert contract.tile_order[-1] == "9B"
    assert contract.relative_seat_order == ("self", "next", "across", "previous")
    assert contract.action_space_size == 637
    assert contract.schema_digest == decision_contract_v1().schema_digest
    assert contract.registry.get("belief.opponent_wait").source == "belief"


def test_feature_registry_rejects_duplicate_names() -> None:
    spec = FeatureSpec(
        name="duplicate",
        dtype="float32",
        shape=(1,),
        source="derived",
        visibility="public",
        missing_policy="unknown_flag",
    )

    with pytest.raises(ValueError, match="duplicate feature name"):
        FeatureRegistry((spec, spec))


def test_feature_spec_rejects_invalid_range_and_visibility() -> None:
    with pytest.raises(ValueError, match="minimum must not exceed maximum"):
        FeatureSpec(
            name="bad.range",
            dtype="float32",
            shape=(1,),
            source="derived",
            visibility="public",
            missing_policy="unknown_flag",
            minimum=1.0,
            maximum=0.0,
        )

    with pytest.raises(ValueError, match="unsupported visibility"):
        FeatureSpec(
            name="bad.visibility",
            dtype="float32",
            shape=(1,),
            source="derived",
            visibility="secret",
            missing_policy="unknown_flag",
        )


def test_contract_from_mapping_round_trips() -> None:
    contract = decision_contract_v1()
    restored = DecisionContract.from_dict(contract.to_dict())

    assert restored == contract
    assert restored.schema_digest == contract.schema_digest


def test_contract_supports_additive_versioned_extensions() -> None:
    base = decision_contract_v1()
    extra = FeatureSpec(
        name="belief.opponent_chain_summary",
        dtype="structured",
        shape=None,
        source="belief",
        visibility="estimated",
        missing_policy="unknown_flag",
        dependencies=("belief.opponent_wait",),
    )

    extended = base.extend(version="decision.v1.1", specs=(extra,))

    assert extended.version == "decision.v1.1"
    assert extended.registry.get(extra.name) == extra
    assert extended.registry.get("belief.opponent_wait") == base.registry.get("belief.opponent_wait")
    assert extended.schema_digest != base.schema_digest
    assert base.is_compatible_with(extended)
    assert not extended.is_compatible_with(base)
