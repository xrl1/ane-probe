"""ANE Probe — discover ANE support for Core ML MIL operations.

Public API:
    check_op     - Check a single op for ANE support
    scan_all_ops - Scan all registered ops
    OpResult     - Result dataclass
"""

from .models import OpResult, PlanEntry
from .scanner import check_op, scan_all_ops

__all__ = ["check_op", "scan_all_ops", "OpResult", "PlanEntry"]
