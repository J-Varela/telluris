import json
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from math import isfinite
from typing import TypedDict
from urllib.parse import urlencode
from urllib.request import urlopen

USGS_URL = "https://api.waterdata.usgs.gov/ogcapi/v1/collections/continuous/items"

SEARCH_WINDOW = timedelta(minutes=30)
MAX_TIME_DIFFERENCE = timedelta(minutes=15)


class HydrologyError(RuntimeError):
    pass


class HydrologyMeasurement(TypedDict):
    time_series_id: str
    observed_at: str
    value: float
    unit: str
    approval_status: str | None
    qualifier: str | None
    time_difference_seconds: float
    source_url: str


def _utc(value: datetime) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("Timezone-aware datetime required")

    return value.astimezone(UTC)


def select_nearest_measurement(
    payload: dict,
    *,
    station_id: str,
    series_id: str,
    acquired_at: datetime,
    max_time_difference: timedelta = MAX_TIME_DIFFERENCE,
    source_url: str = "",
) -> HydrologyMeasurement:
    acquired_at = _utc(acquired_at)

    if max_time_difference < timedelta(0):
        raise ValueError("Time tolerance cannot be negative")

    if any(link.get("rel") == "next" for link in payload.get("links", [])):
        raise HydrologyError("USGS response requires pagination")

    candidates: list[HydrologyMeasurement] = []

    for feature in payload["features"]:
        properties = feature["properties"]

        if (
            properties["time_series_id"] != series_id
            or properties["monitoring_location_id"] != station_id
        ):
            raise HydrologyError("Unexpected station or time series")

        if properties["value"] is None:
            continue

        value = float(properties["value"])

        if not isfinite(value):
            continue

        observed_at = _utc(datetime.fromisoformat(properties["time"]))

        difference = abs(observed_at - acquired_at)

        if difference > max_time_difference:
            continue

        unit = properties["unit_of_measure"]

        if not isinstance(unit, str) or not unit.strip():
            raise HydrologyError("Missing measurement unit")

        candidates.append(
            {
                "time_series_id": series_id,
                "observed_at": observed_at.isoformat(),
                "value": value,
                "unit": unit,
                "approval_status": properties.get("approval_status"),
                "qualifier": properties.get("qualifier"),
                "time_difference_seconds": (difference.total_seconds()),
                "source_url": source_url,
            }
        )

    if not candidates:
        raise HydrologyError("No valid measurement within time tolerance")

    return min(
        candidates,
        key=lambda candidate: (
            candidate["time_difference_seconds"],
            candidate["observed_at"],
        ),
    )


def _fetch_json(url: str) -> dict:
    with urlopen(url, timeout=30) as response:
        return json.loads(response.read())


def fetch_nearest(
    series_id: str,
    acquired_at: datetime,
    *,
    station_id: str,
    search_window: timedelta = SEARCH_WINDOW,
    max_time_difference: timedelta = MAX_TIME_DIFFERENCE,
    fetch_json: Callable[[str], dict] = _fetch_json,
) -> HydrologyMeasurement:
    acquired_at = _utc(acquired_at)

    if (
        search_window <= timedelta(0)
        or max_time_difference < timedelta(0)
        or max_time_difference > search_window
    ):
        raise ValueError("Invalid temporal search bounds")

    start = acquired_at - search_window
    end = acquired_at + search_window

    query = urlencode(
        {
            "monitoring_location_id": station_id,
            "time_series_id": series_id,
            "time": f"{start.isoformat()}/{end.isoformat()}",
            "limit": 100,
            "f": "json",
        }
    )

    url = f"{USGS_URL}?{query}"

    payload = fetch_json(url)

    return select_nearest_measurement(
        payload,
        station_id=station_id,
        series_id=series_id,
        acquired_at=acquired_at,
        max_time_difference=max_time_difference,
        source_url=url,
    )
