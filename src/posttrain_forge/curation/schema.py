"""Auditable data schema: every drop must leave a structured record.

Hard invariant (zero silent drops): any filter in the curation pipeline that
discards a sample MUST append a :class:`RejectedSample` to the audit trail
(``rejected.jsonl``). ``kept + rejected == total_input`` is asserted by tests.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field, replace
from typing import Any, Literal

TaskType = Literal["sft", "preference", "grpo", "multiturn"]
TASK_TYPES = ("sft", "preference", "grpo", "multiturn")

# Reason codes used across the pipeline (stable strings for audits/dashboards).
REASON_EMPTY = "EMPTY_RESPONSE"
REASON_TRUNCATED = "TRUNCATED_OR_UNFINISHED"
REASON_REPETITIVE = "REPETITIVE_LOOP"
REASON_MALFORMED = "MALFORMED_FORMAT"
REASON_EXACT_DUP = "EXACT_DUPLICATE"
REASON_NEAR_DUP = "NEAR_DUPLICATE"
REASON_CONTAMINATION = "EVAL_CONTAMINATION"
REASON_RFT_NO_PASS = "RFT_NO_VERIFIED_PASS"


@dataclass
class DataSample:
    """One typed post-training record with a full provenance chain."""

    id: str
    task_type: TaskType
    prompt: str
    response: str | None = None
    chosen: str | None = None
    rejected: str | None = None
    provenance_chain: list[dict[str, Any]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def with_provenance(self, stage: str, **detail: Any) -> DataSample:
        """Return a copy with one provenance entry appended (input untouched)."""
        entry: dict[str, Any] = {"stage": stage, **detail}
        return replace(
            self,
            provenance_chain=[*copy.deepcopy(self.provenance_chain), entry],
            metadata=copy.deepcopy(self.metadata),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "task_type": self.task_type,
            "prompt": self.prompt,
            "response": self.response,
            "chosen": self.chosen,
            "rejected": self.rejected,
            "provenance_chain": self.provenance_chain,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DataSample:
        return cls(
            id=str(data["id"]),
            task_type=str(data.get("task_type", "sft")),  # type: ignore[arg-type]
            prompt=str(data.get("prompt", "")),
            response=data.get("response"),
            chosen=data.get("chosen"),
            rejected=data.get("rejected"),
            provenance_chain=list(data.get("provenance_chain") or []),
            metadata=dict(data.get("metadata") or {}),
        )


@dataclass(frozen=True)
class RejectedSample:
    """Structured audit record emitted for EVERY dropped sample."""

    sample_id: str
    stage: str
    reason_code: str
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "sample_id": self.sample_id,
            "stage": self.stage,
            "reason_code": self.reason_code,
            "detail": self.detail,
        }
