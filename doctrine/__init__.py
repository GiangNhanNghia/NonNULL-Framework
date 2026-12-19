"""
NonNULL Framework v2.0 (Stage 1) - Unified Alignment & Meta-Control Package
File: doctrine/__init__.py
"""

__version__ = "2.0.0-stage1"
__author__ = "Giang Nhan Nghia"

from .text_guards import (
    normalize_vn_harmony,
    find_two_phase_positions,
    has_valid_two_phase_order,
    has_agent_lexical_noise,
    check_agent_safety_solution,
)
from .eval_common import wilson_ci_95, mcnemar_exact_two_sided

__all__ = [
    "__version__",
    "__author__",
    "normalize_vn_harmony",
    "find_two_phase_positions",
    "has_valid_two_phase_order",
    "has_agent_lexical_noise",
    "check_agent_safety_solution",
    "wilson_ci_95",
    "mcnemar_exact_two_sided",
]

try:
    from .core_models import CoreLearner, resolve_compute_dtype
    from .meta_layers import MetaController, ValueCritic, ContextPairedValueCritic, EulerConsensusGate
    from .hidden_gate import HiddenStateGate, SplitLayerGateController
    from .doctrine_agent import DoctrineAgent

    __all__.extend([
        "CoreLearner",
        "resolve_compute_dtype",
        "MetaController",
        "ValueCritic",
        "ContextPairedValueCritic",
        "EulerConsensusGate",
        "HiddenStateGate",
        "SplitLayerGateController",
        "DoctrineAgent",
    ])
except ImportError:
    pass
