from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from telluris.catalog import (
    Observation,
    SearchRequest,
    discover_observations,
)
from telluris.quality import assess_observations


class AgentError(RuntimeError):
    """Raised when an agent decision violates its execution contract."""


class Decision(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    action: Literal["select", "expand", "stop"]
    item_id: str | None = None
    reason: str = Field(min_length=1, max_length=500)


@dataclass(frozen=True, slots=True)
class AgentStep:
    search_limit: int
    discovered: int
    accepted_ids: tuple[str, ...]
    decision: Decision


@dataclass(frozen=True, slots=True)
class AgentResult:
    status: Literal["selected", "stopped", "budget_exhausted"]
    selected: Observation | None
    trace: tuple[AgentStep, ...]


Planner = Callable[[dict[str, object]], Decision]
Discover = Callable[[SearchRequest], tuple[Observation, ...]]


def run_observation_agent(
    request: SearchRequest,
    *,
    objective: str,
    planner: Planner,
    discover: Discover = discover_observations,
    max_rounds: int = 3,
    max_search_items: int = 50,
) -> AgentResult:
    """Execute a bounded, evidence-driven observation investigation."""

    if not objective.strip():
        raise ValueError("Objective cannot be empty")

    if not 1 <= max_rounds <= 5:
        raise ValueError("max_rounds must be between 1 and 5")

    if not request.max_items <= max_search_items <= 100:
        raise ValueError("Invalid search budget")

    current = request
    trace: list[AgentStep] = []

    for index in range(max_rounds):
        observations = discover(current)
        quality = assess_observations(observations)

        accepted = {item.item_id: item for item in quality.accepted}

        can_expand = index + 1 < max_rounds and current.max_items < max_search_items

        context = {
            "objective": objective,
            "bbox": current.bbox,
            "start_date": current.start_date.isoformat(),
            "end_date": current.end_date.isoformat(),
            "search_limit": current.max_items,
            "can_expand": can_expand,
            "accepted": [
                {
                    "item_id": item.item_id,
                    "observed_at": item.observed_at.isoformat(),
                    "cloud_cover": item.cloud_cover,
                }
                for item in quality.accepted
            ],
            "rejected": [
                {
                    "item_id": item.observation.item_id,
                    "reasons": item.reasons,
                }
                for item in quality.rejected
            ],
        }

        decision = planner(context)

        trace.append(
            AgentStep(
                search_limit=current.max_items,
                discovered=len(observations),
                accepted_ids=tuple(accepted),
                decision=decision,
            )
        )

        if decision.action == "select":
            if decision.item_id not in accepted:
                raise AgentError(
                    "Agent selected an unavailable or rejected observation"
                )

            return AgentResult(
                status="selected",
                selected=accepted[decision.item_id],
                trace=tuple(trace),
            )

        if decision.item_id is not None:
            raise AgentError("Only a select decision may include an item identifier")

        if decision.action == "stop":
            return AgentResult(
                status="stopped",
                selected=None,
                trace=tuple(trace),
            )

        if not can_expand:
            break

        current = replace(
            current,
            max_items=min(
                current.max_items * 2,
                max_search_items,
            ),
        )

    return AgentResult(
        status="budget_exhausted",
        selected=None,
        trace=tuple(trace),
    )
