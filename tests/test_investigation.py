import pytest

from telluris.agent import AgentError
from telluris.investigation import (
    InvestigationDecision,
    run_investigation,
)


def make_tools():
    return {
        "THRESHOLD_SENSITIVITY": lambda: {
            "positive_thresholds": 2,
            "total_thresholds": 5,
        },
        "CLASSIFICATION_AGREEMENT": lambda: {
            "water_iou": 0.2229,
        },
        "HYDROLOGY": lambda: {
            "gage_height_change_ft": -2.76,
        },
    }


def make_planner(*choices: str):
    sequence = iter(choices)

    def planner(context):
        return InvestigationDecision.model_validate(
            {
                "choice": next(sequence),
                "reason": "Test investigation decision",
            }
        )

    return planner


def test_complete_investigation():
    result = run_investigation(
        objective="Investigate water change",
        baseline={"net_change_km2": 0.6819},
        planner=make_planner(
            "THRESHOLD_SENSITIVITY",
            "CLASSIFICATION_AGREEMENT",
            "HYDROLOGY",
        ),
        tools=make_tools(),
    )

    assert result.status == "completed"
    assert len(result.trace) == 3
    assert len(result.evidence) == 3
    assert result.failures == {}


def test_early_stop():
    result = run_investigation(
        objective="Investigate water change",
        baseline={},
        planner=make_planner(
            "THRESHOLD_SENSITIVITY",
            "STOP",
        ),
        tools=make_tools(),
    )

    assert result.status == "stopped"
    assert len(result.evidence) == 1
    assert result.trace[-1].outcome == "stopped"


def test_budget_exhaustion():
    result = run_investigation(
        objective="Investigate water change",
        baseline={},
        planner=make_planner("HYDROLOGY"),
        tools=make_tools(),
        max_steps=1,
    )

    assert result.status == "budget_exhausted"
    assert len(result.trace) == 1


def test_repeated_tool_is_rejected():
    with pytest.raises(AgentError):
        run_investigation(
            objective="Investigate water change",
            baseline={},
            planner=make_planner(
                "HYDROLOGY",
                "HYDROLOGY",
            ),
            tools=make_tools(),
        )


def test_tool_failure_is_recorded():
    def failing_tool():
        raise RuntimeError("Observation unavailable")

    tools = make_tools()
    tools["HYDROLOGY"] = failing_tool

    result = run_investigation(
        objective="Investigate water change",
        baseline={},
        planner=make_planner(
            "HYDROLOGY",
            "CLASSIFICATION_AGREEMENT",
            "THRESHOLD_SENSITIVITY",
        ),
        tools=tools,
    )

    assert result.status == "incomplete"
    assert result.failures == {"HYDROLOGY": "RuntimeError"}
    assert len(result.evidence) == 2
    assert result.trace[0].outcome == "failed"


def test_invalid_tool_registry():
    with pytest.raises(ValueError):
        run_investigation(
            objective="Investigate water change",
            baseline={},
            planner=make_planner("STOP"),
            tools={},
        )


@pytest.mark.parametrize("budget", [0, 4])
def test_invalid_budget(budget):
    with pytest.raises(ValueError):
        run_investigation(
            objective="Investigate water change",
            baseline={},
            planner=make_planner("STOP"),
            tools=make_tools(),
            max_steps=budget,
        )


def test_nonfinite_evidence_is_rejected():
    tools = make_tools()

    tools["HYDROLOGY"] = lambda: {"gage_height": float("nan")}

    result = run_investigation(
        objective="Investigate water change",
        baseline={},
        planner=make_planner(
            "HYDROLOGY",
            "STOP",
        ),
        tools=tools,
    )

    assert "HYDROLOGY" not in result.evidence
    assert result.failures["HYDROLOGY"] == "ValueError"


def test_planner_cannot_mutate_baseline():
    def planner(context):
        context["baseline"]["net_change_km2"] = 999

        return InvestigationDecision(
            choice="STOP",
            reason="Test isolation",
        )

    result = run_investigation(
        objective="Investigate water change",
        baseline={"net_change_km2": 0.6819},
        planner=planner,
        tools=make_tools(),
    )

    assert result.baseline["net_change_km2"] == 0.6819
