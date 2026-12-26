import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from telluris.agent import AgentError

TOOL_NAMES = (
    "THRESHOLD_SENSITIVITY",
    "CLASSIFICATION_AGREEMENT",
    "HYDROLOGY",
)

InvestigationStatus = Literal[
    "completed",
    "incomplete",
    "stopped",
    "budget_exhausted",
]


class InvestigationDecision(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
    )

    choice: Literal[
        "THRESHOLD_SENSITIVITY",
        "CLASSIFICATION_AGREEMENT",
        "HYDROLOGY",
        "STOP",
    ]

    reason: str = Field(
        min_length=1,
        max_length=500,
    )


InvestigationTool = Callable[[], dict[str, object]]

InvestigationPlanner = Callable[
    [dict[str, object]],
    InvestigationDecision,
]


@dataclass(frozen=True, slots=True)
class InvestigationStep:
    decision: InvestigationDecision
    outcome: Literal["succeeded", "failed", "stopped"]
    error: str | None = None


@dataclass(frozen=True, slots=True)
class InvestigationResult:
    status: InvestigationStatus
    baseline: dict[str, object]
    evidence: dict[str, dict[str, object]]
    failures: dict[str, str]
    trace: tuple[InvestigationStep, ...]


def _snapshot(value: dict[str, object]) -> dict[str, object]:
    """Validate and copy JSON-compatible scientific summaries."""

    if not isinstance(value, dict):
        raise TypeError("Evidence must be a dictionary")

    return json.loads(
        json.dumps(
            value,
            allow_nan=False,
        )
    )


def run_investigation(
    *,
    objective: str,
    baseline: dict[str, object],
    planner: InvestigationPlanner,
    tools: Mapping[str, InvestigationTool],
    max_steps: int = 3,
) -> InvestigationResult:
    """Execute a bounded scientific investigation."""

    if not objective.strip():
        raise ValueError("Objective cannot be empty")

    if not 1 <= max_steps <= len(TOOL_NAMES):
        raise ValueError("Invalid investigation budget")

    if set(tools) != set(TOOL_NAMES):
        raise ValueError("Incorrect investigation tool registry")

    baseline = _snapshot(baseline)
    registry = dict(tools)

    evidence: dict[str, dict[str, object]] = {}
    failures: dict[str, str] = {}
    attempted: set[str] = set()
    trace: list[InvestigationStep] = []

    status: InvestigationStatus = "budget_exhausted"

    for index in range(max_steps):
        available_choices = [
            "STOP",
            *[name for name in TOOL_NAMES if name not in attempted],
        ]

        context = _snapshot(
            {
                "objective": objective,
                "baseline": baseline,
                "evidence": evidence,
                "failures": failures,
                "remaining_steps": max_steps - index,
                "available_choices": available_choices,
            }
        )

        decision = planner(context)

        if not isinstance(
            decision,
            InvestigationDecision,
        ):
            raise AgentError("Invalid investigation decision")

        if decision.choice not in available_choices:
            raise AgentError(f"Unavailable investigation choice: {decision.choice}")

        if decision.choice == "STOP":
            trace.append(
                InvestigationStep(
                    decision=decision,
                    outcome="stopped",
                )
            )

            status = "stopped"
            break

        tool_name = decision.choice
        attempted.add(tool_name)

        try:
            result = registry[tool_name]()
            evidence[tool_name] = _snapshot(result)

        # Isolate failures at the registered tool execution boundary.
        except Exception as exc:  # noqa: BLE001
            error = type(exc).__name__
            failures[tool_name] = error

            trace.append(
                InvestigationStep(
                    decision=decision,
                    outcome="failed",
                    error=error,
                )
            )

        else:
            trace.append(
                InvestigationStep(
                    decision=decision,
                    outcome="succeeded",
                )
            )

        if len(attempted) == len(TOOL_NAMES):
            status = "incomplete" if failures else "completed"
            break

    return InvestigationResult(
        status=status,
        baseline=baseline,
        evidence=evidence,
        failures=failures,
        trace=tuple(trace),
    )
