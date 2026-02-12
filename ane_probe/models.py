"""Data models for ANE scanner results."""

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class PlanEntry:
    """A single operation entry from the MLComputePlan."""
    op_name_in_plan: str
    op_full_name_in_plan: str
    preferred: str
    supported: list[str] = field(default_factory=list)
    cost: Optional[float] = None


@dataclass
class OpResult:
    """Result of testing a single op for ANE support."""
    op_name: str
    status: str
    reason: str = ""
    preferred: str = ""
    supported: str = ""
    op_in_plan: str = ""
    cost: object = ""  # float or empty string
    shape: str = ""
    dtype: str = ""

    @staticmethod
    def skipped(op_name, reason):
        return OpResult(op_name=op_name, status="skipped", reason=reason)

    @staticmethod
    def error(op_name, error_msg, shape="", dtype=""):
        return OpResult(
            op_name=op_name, status="error", reason=error_msg,
            shape=shape, dtype=dtype,
        )

    @staticmethod
    def no_plan(op_name, reason, shape="", dtype=""):
        return OpResult(
            op_name=op_name, status="no_plan", reason=reason,
            shape=shape, dtype=dtype,
        )

    @staticmethod
    def ok(op_name, primary, shape="", dtype=""):
        supported_str = ",".join(primary.supported)
        return OpResult(
            op_name=op_name,
            status="ok",
            preferred=primary.preferred,
            supported=supported_str,
            op_in_plan=primary.op_full_name_in_plan,
            cost=primary.cost if primary.cost is not None else "",
            shape=shape,
            dtype=dtype,
        )

    def to_csv_dict(self):
        return {
            "op_name": self.op_name,
            "status": self.status,
            "preferred": self.preferred,
            "supported": self.supported,
            "op_in_plan": self.op_in_plan,
            "cost": self.cost,
            "shape": self.shape,
            "dtype": self.dtype,
            "reason": self.reason,
        }
