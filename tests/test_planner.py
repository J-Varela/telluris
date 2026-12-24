from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from telluris.agent import AgentError
from telluris.planner import OllamaPlanner


def make_planner(content: str) -> OllamaPlanner:
    planner = OllamaPlanner()
    planner.client = Mock()

    planner.client.chat.return_value = SimpleNamespace(
        message=SimpleNamespace(content=content)
    )

    return planner


def test_planner_resolves_observation_identifier():
    planner = make_planner('{"choice":"SELECT_1","reason":"Low cloud coverage"}')

    decision = planner(
        {
            "accepted": [
                {
                    "item_id": "S2A_15SYC_20240527_0_L2A",
                    "cloud_cover": 1.39,
                }
            ],
            "can_expand": False,
        }
    )

    assert decision.action == "select"
    assert decision.item_id == "S2A_15SYC_20240527_0_L2A"

    schema = planner.client.chat.call_args.kwargs["format"]

    assert schema["properties"]["choice"]["enum"] == [
        "STOP",
        "SELECT_1",
    ]


def test_planner_rejects_invented_choice():
    planner = make_planner('{"choice":"SELECT_99","reason":"Selected candidate"}')

    with pytest.raises(AgentError, match="Unavailable planner choice"):
        planner(
            {
                "accepted": [{"item_id": "scene-001"}],
                "can_expand": False,
            }
        )


def test_planner_respects_expansion_budget():
    planner = make_planner('{"choice":"EXPAND","reason":"Need more candidates"}')

    with pytest.raises(AgentError, match="Unavailable planner choice"):
        planner(
            {
                "accepted": [],
                "can_expand": False,
            }
        )


def test_planner_can_expand():
    planner = make_planner('{"choice":"EXPAND","reason":"Need more candidates"}')

    decision = planner(
        {
            "accepted": [],
            "can_expand": True,
        }
    )

    assert decision.action == "expand"
    assert decision.item_id is None
