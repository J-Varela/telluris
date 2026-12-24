from datetime import UTC, date, datetime
from unittest.mock import Mock

import pytest

from telluris.agent import (
    AgentError,
    Decision,
    run_observation_agent,
)
from telluris.catalog import Observation, SearchRequest


@pytest.fixture
def search_request():
    return SearchRequest(
        bbox=(-90.3, 38.5, -89.8, 38.9),
        start_date=date(2024, 5, 1),
        end_date=date(2024, 5, 31),
        max_items=5,
    )


@pytest.fixture
def observation():
    return Observation(
        item_id="scene-001",
        collection="sentinel-2-l2a",
        observed_at=datetime(2024, 5, 27, tzinfo=UTC),
        cloud_cover=2.0,
        asset_keys=("green", "nir", "scl"),
    )


def test_agent_selects_observation(search_request, observation):
    discover = Mock(return_value=(observation,))

    planner = Mock(
        return_value=Decision(
            action="select",
            item_id="scene-001",
            reason="Low cloud coverage",
        )
    )

    result = run_observation_agent(
        search_request,
        objective="Find a clear observation",
        planner=planner,
        discover=discover,
    )

    assert result.status == "selected"
    assert result.selected == observation
    assert len(result.trace) == 1


def test_agent_expands_search(search_request, observation):
    discover = Mock(side_effect=[(), (observation,)])

    planner = Mock(
        side_effect=[
            Decision(
                action="expand",
                reason="No initial observations",
            ),
            Decision(
                action="select",
                item_id="scene-001",
                reason="Suitable candidate found",
            ),
        ]
    )

    result = run_observation_agent(
        search_request,
        objective="Find a suitable observation",
        planner=planner,
        discover=discover,
    )

    assert result.status == "selected"
    assert len(result.trace) == 2
    assert result.trace[1].search_limit == 10


def test_agent_rejects_invented_item(search_request, observation):
    planner = Mock(
        return_value=Decision(
            action="select",
            item_id="invented-scene",
            reason="Selected candidate",
        )
    )

    with pytest.raises(AgentError):
        run_observation_agent(
            search_request,
            objective="Find an observation",
            planner=planner,
            discover=Mock(return_value=(observation,)),
        )


def test_agent_stops_when_evidence_is_missing(search_request):
    result = run_observation_agent(
        search_request,
        objective="Find an observation",
        planner=Mock(
            return_value=Decision(
                action="stop",
                reason="No suitable observations",
            )
        ),
        discover=Mock(return_value=()),
    )

    assert result.status == "stopped"
    assert result.selected is None


def test_agent_respects_execution_budget(search_request):
    result = run_observation_agent(
        search_request,
        objective="Find an observation",
        planner=Mock(
            return_value=Decision(
                action="expand",
                reason="Need more candidates",
            )
        ),
        discover=Mock(return_value=()),
        max_rounds=1,
    )

    assert result.status == "budget_exhausted"
    assert len(result.trace) == 1
