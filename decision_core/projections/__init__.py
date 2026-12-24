"""Model-facing projections of the shared decision contract.

The semantic snapshot is the stable interchange format. Projections are
deliberately replaceable adapters for a particular model family.
"""

from decision_core.projections.structured import project_structured
from decision_core.projections.tensor import (
    DEFAULT_CANDIDATE_FIELDS,
    TensorLayout,
    TensorProjection,
    project_tensor,
)

__all__ = [
    "DEFAULT_CANDIDATE_FIELDS",
    "TensorLayout",
    "TensorProjection",
    "project_structured",
    "project_tensor",
]
