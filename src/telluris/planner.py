import json

from ollama import Client
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from telluris.agent import AgentError, Decision

SYSTEM_PROMPT = """
You are the observation planning agent for Telluris.

Choose exactly one value from available_choices.

SELECT_N:
    Select the accepted observation associated with that choice.

EXPAND:
    Request more observations within the existing search region.

STOP:
    End the investigation if evidence is insufficient.

Prefer lower cloud coverage when other relevant conditions
are comparable.

Never invent a choice or observation.

A selected observation is only a candidate for scientific
analysis. Scene-level cloud coverage does not independently
establish scientific validity.

Return the choice and a concise reason.
"""


class PlannerChoice(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    choice: str = Field(min_length=1, max_length=32)
    reason: str = Field(min_length=1, max_length=500)


class OllamaPlanner:
    def __init__(
        self,
        model: str = "qwen3:4b",
        host: str | None = None,
    ) -> None:
        self.model = model
        self.client = Client(host=host, timeout=120)

    def __call__(
        self,
        context: dict[str, object],
    ) -> Decision:
        accepted = context.get("accepted", [])

        if not isinstance(accepted, list):
            raise AgentError("Invalid observation context")

        candidates = []
        selection_map: dict[str, str] = {}

        available_choices = ["STOP"]

        if context.get("can_expand") is True:
            available_choices.append("EXPAND")

        for index, item in enumerate(accepted, start=1):
            if not isinstance(item, dict):
                raise AgentError("Invalid candidate metadata")

            item_id = item.get("item_id")

            if not isinstance(item_id, str):
                raise AgentError("Candidate has no valid identifier")

            choice = f"SELECT_{index}"

            selection_map[choice] = item_id
            available_choices.append(choice)

            candidates.append(
                {
                    **item,
                    "choice": choice,
                }
            )

        model_context = {
            **context,
            "accepted": candidates,
            "available_choices": available_choices,
        }

        schema = PlannerChoice.model_json_schema()
        schema["properties"]["choice"]["enum"] = available_choices

        response = self.client.chat(
            model=self.model,
            messages=[
                {
                    "role": "system",
                    "content": SYSTEM_PROMPT,
                },
                {
                    "role": "user",
                    "content": json.dumps(model_context),
                },
            ],
            format=schema,
            think=False,
            stream=False,
            options={"temperature": 0},
        )

        content = response.message.content

        if not content:
            raise AgentError("Planner returned an empty response")

        try:
            decision = PlannerChoice.model_validate_json(content)

        except ValidationError as exc:
            raise AgentError("Planner returned an invalid choice") from exc

        if decision.choice not in available_choices:
            raise AgentError(f"Unavailable planner choice: {decision.choice}")

        if decision.choice == "STOP":
            return Decision(
                action="stop",
                reason=decision.reason,
            )

        if decision.choice == "EXPAND":
            return Decision(
                action="expand",
                reason=decision.reason,
            )

        return Decision(
            action="select",
            item_id=selection_map[decision.choice],
            reason=decision.reason,
        )
