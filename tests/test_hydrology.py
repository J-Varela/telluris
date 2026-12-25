from datetime import UTC, datetime, timedelta
from urllib.parse import parse_qs, urlsplit

import pytest

from telluris.hydrology import (
    HydrologyError,
    fetch_nearest,
    select_nearest_measurement,
)

STATION_ID = "USGS-07010000"
SERIES_ID = "synthetic-series"

ACQUIRED_AT = datetime(2024, 5, 12, 17, 3, tzinfo=UTC)


def make_feature(
    offset_seconds: int,
    value: str | None = "27.47",
    *,
    series_id: str = SERIES_ID,
) -> dict:
    observed_at = ACQUIRED_AT + timedelta(seconds=offset_seconds)

    return {
        "properties": {
            "monitoring_location_id": STATION_ID,
            "time_series_id": series_id,
            "time": observed_at.isoformat(),
            "value": value,
            "unit_of_measure": "ft",
            "approval_status": "Approved",
            "qualifier": None,
        }
    }


def select(payload: dict):
    return select_nearest_measurement(
        payload,
        station_id=STATION_ID,
        series_id=SERIES_ID,
        acquired_at=ACQUIRED_AT,
    )


def test_select_nearest_measurement():
    result = select(
        {
            "features": [
                make_feature(-180, "27.47"),
                make_feature(40, "27.48"),
            ]
        }
    )

    assert result["value"] == 27.48
    assert result["time_difference_seconds"] == 40
    assert result["approval_status"] == "Approved"


def test_equal_distance_prefers_earlier_measurement():
    result = select(
        {
            "features": [
                make_feature(180, "27.48"),
                make_feature(-180, "27.47"),
            ]
        }
    )

    assert result["value"] == 27.47


def test_missing_and_nonfinite_values_are_excluded():
    result = select(
        {
            "features": [
                make_feature(0, None),
                make_feature(10, "nan"),
                make_feature(180, "27.47"),
            ]
        }
    )

    assert result["value"] == 27.47


def test_reject_measurement_outside_tolerance():
    with pytest.raises(HydrologyError):
        select({"features": [make_feature(901)]})


def test_accept_measurement_at_tolerance_boundary():
    result = select({"features": [make_feature(900)]})

    assert result["time_difference_seconds"] == 900


def test_reject_unexpected_series():
    with pytest.raises(HydrologyError):
        select(
            {
                "features": [
                    make_feature(
                        0,
                        series_id="unexpected",
                    )
                ]
            }
        )


def test_empty_response():
    with pytest.raises(HydrologyError):
        select({"features": []})


def test_paginated_response():
    with pytest.raises(HydrologyError):
        select(
            {
                "features": [make_feature(0)],
                "links": [{"rel": "next"}],
            }
        )


def test_fetch_nearest_with_injected_transport():
    def fake_fetch(url: str) -> dict:
        query = parse_qs(urlsplit(url).query)

        assert query["monitoring_location_id"] == [STATION_ID]

        assert query["time_series_id"] == [SERIES_ID]

        return {"features": [make_feature(-180)]}

    result = fetch_nearest(
        SERIES_ID,
        ACQUIRED_AT,
        station_id=STATION_ID,
        fetch_json=fake_fetch,
    )

    assert result["value"] == 27.47
    assert result["time_difference_seconds"] == 180


def test_invalid_search_bounds():
    with pytest.raises(ValueError):
        fetch_nearest(
            SERIES_ID,
            ACQUIRED_AT,
            station_id=STATION_ID,
            search_window=timedelta(minutes=5),
        )
