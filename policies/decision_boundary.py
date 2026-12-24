from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Mapping, Sequence
from typing import Any

from decision_core.build import build_decision_snapshot
from decision_core.contract import DecisionContract
from decision_core.types import DecisionSnapshot
from engine.actions import Action
from engine.state import GameState
from policies.base_policy import BasePolicy
from policies.protocol_actions import action_to_protocol, actions_from_mask, validate_policy_action
from state.action_space import legal_mask
from state.adapters.from_engine import from_engine
from state.protocol import S2ProtocolState


@dataclass(frozen=True)
class PolicyDecision:
    protocol_state: S2ProtocolState
    legal_mask: list[bool]
    legal_actions: list[Action]
    action: Action
    decision_context: DecisionSnapshot | None = None


def choose_policy_action(
    engine_state: GameState,
    player: int,
    policy: BasePolicy,
    *,
    include_decision_context: bool = False,
    contract: DecisionContract | None = None,
) -> PolicyDecision:
    protocol_state = from_engine(engine_state, player_id=player)
    mask = legal_mask(protocol_state)
    actions = actions_from_mask(mask)
    action = validate_policy_action(policy.choose_action(protocol_state, mask), mask)
    context = (
        build_policy_decision_context(
            engine_state,
            player,
            legal_actions=actions,
            contract=contract,
        )
        if include_decision_context
        else None
    )
    return PolicyDecision(
        protocol_state=protocol_state,
        legal_mask=mask,
        legal_actions=actions,
        action=action,
        decision_context=context,
    )


def build_policy_decision_context(
    engine_state: GameState,
    player: int,
    *,
    legal_actions: Sequence[Action | Mapping[str, Any]] | None = None,
    contract: DecisionContract | None = None,
) -> DecisionSnapshot:
    """Build the shared structured context at a policy decision boundary.

    This API is intentionally separate from :func:`choose_policy_action`.
    Existing policies keep their inexpensive S2 protocol path while migrated
    policies, evaluators, and recorders can opt into the richer decision core.
    The action list is canonicalized through the existing fixed action space so
    action ids stay aligned with legacy masks and model heads.
    """

    if legal_actions is None:
        protocol_state = from_engine(engine_state, player_id=player)
        mask = legal_mask(protocol_state)
        actions: Sequence[Action | Mapping[str, Any]] = actions_from_mask(mask)
    else:
        actions = legal_actions
    action_dicts = tuple(
        _action_to_protocol_or_mapping(action)
        for action in actions
    )
    return build_decision_snapshot(
        engine_state,
        player,
        legal_actions=action_dicts,
        contract=contract,
    )


def _action_to_protocol_or_mapping(action: Action | Mapping[str, Any]) -> dict[str, Any]:
    if isinstance(action, Mapping):
        return {
            key: value
            for key, value in action.items()
            if key not in {"conditionally_legal", "depends_on"}
        }
    return action_to_protocol(action)
