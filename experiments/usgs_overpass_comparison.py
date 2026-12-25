import json
from datetime import UTC, date, datetime, timedelta
from math import isfinite
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

from temporal_water_change import AFTER_ID, BBOX, BEFORE_ID

from telluris.catalog import SearchRequest, discover_observations

USGS_URL = "https://api.waterdata.usgs.gov/ogcapi/v1/collections/continuous/items"

STATION_ID = "USGS-07010000"

SERIES = {
    "gage_height": "7528efb8588d40199723d81b3a2867b5",
    "discharge": "50bec7c48f97417c8b5d749777329d7f",
}

SEARCH_WINDOW = timedelta(minutes=30)
MAX_TIME_DIFFERENCE = timedelta(minutes=15)


def fetch_nearest(
    series_id: str,
    acquired_at: datetime,
) -> dict:
    start = acquired_at - SEARCH_WINDOW
    end = acquired_at + SEARCH_WINDOW

    query = urlencode(
        {
            "monitoring_location_id": STATION_ID,
            "time_series_id": series_id,
            "time": f"{start.isoformat()}/{end.isoformat()}",
            "limit": 100,
            "f": "json",
        }
    )

    url = f"{USGS_URL}?{query}"

    with urlopen(url, timeout=30) as response:
        payload = json.loads(response.read())

    if any(link.get("rel") == "next" for link in payload.get("links", [])):
        raise RuntimeError("USGS response requires pagination")

    candidates = []

    for feature in payload["features"]:
        properties = feature["properties"]

        if (
            properties["time_series_id"] != series_id
            or properties["monitoring_location_id"] != STATION_ID
        ):
            raise RuntimeError("Unexpected USGS time series")

        if properties["value"] is None:
            continue

        value = float(properties["value"])

        if not isfinite(value):
            continue

        observed_at = datetime.fromisoformat(properties["time"])

        if observed_at.tzinfo is None:
            raise RuntimeError("USGS timestamp has no time zone")

        observed_at = observed_at.astimezone(UTC)

        difference = abs(observed_at - acquired_at)

        if difference > MAX_TIME_DIFFERENCE:
            continue

        candidates.append(
            {
                "time_series_id": series_id,
                "observed_at": observed_at.isoformat(),
                "value": value,
                "unit": properties["unit_of_measure"],
                "approval_status": properties.get("approval_status"),
                "qualifier": properties.get("qualifier"),
                "time_difference_seconds": (difference.total_seconds()),
                "source_url": url,
            }
        )

    if not candidates:
        raise RuntimeError(f"No valid nearby measurements for {series_id}")

    return min(
        candidates,
        key=lambda candidate: (
            candidate["time_difference_seconds"],
            candidate["observed_at"],
        ),
    )


def main() -> None:
    observations = discover_observations(
        SearchRequest(
            bbox=BBOX,
            start_date=date(2024, 5, 1),
            end_date=date(2024, 5, 31),
            max_items=100,
        )
    )

    by_id = {observation.item_id: observation for observation in observations}

    results = []

    for item_id in (BEFORE_ID, AFTER_ID):
        if item_id not in by_id:
            raise RuntimeError(f"Observation not found: {item_id}")

        observation = by_id[item_id]

        if observation.observed_at.tzinfo is None:
            raise RuntimeError("Satellite timestamp has no time zone")

        acquired_at = observation.observed_at.astimezone(UTC)

        print(f"\nOBSERVATION: {item_id}")
        print(f"Satellite time: {acquired_at}")

        measurements = {}

        for name, series_id in SERIES.items():
            measurement = fetch_nearest(
                series_id,
                acquired_at,
            )

            measurements[name] = measurement

            print()
            print(f"Measurement: {name}")
            print(f"Value: {measurement['value']} {measurement['unit']}")
            print(f"Sensor time: {measurement['observed_at']}")
            print(f"Time difference: {measurement['time_difference_seconds']:.1f}s")
            print(f"Status: {measurement['approval_status']}")
            print(f"Qualifier: {measurement['qualifier']}")

        results.append(
            {
                "observation_id": item_id,
                "acquired_at": acquired_at.isoformat(),
                "measurements": measurements,
            }
        )

    before, after = results

    changes = {}

    print("\nHYDROLOGICAL CHANGE")

    for name in SERIES:
        initial = before["measurements"][name]
        later = after["measurements"][name]

        if initial["unit"] != later["unit"]:
            raise RuntimeError("Measurement units differ")

        difference = later["value"] - initial["value"]

        changes[name] = {
            "before": initial["value"],
            "after": later["value"],
            "change": difference,
            "unit": initial["unit"],
        }

        print(f"{name}: {difference:+.3f} {initial['unit']}")

    report = {
        "station_id": STATION_ID,
        "max_time_difference_seconds": (MAX_TIME_DIFFERENCE.total_seconds()),
        "observations": results,
        "changes": changes,
    }

    output = Path("outputs/usgs_overpass_comparison.json")

    output.parent.mkdir(exist_ok=True)

    output.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print(f"\nReport: {output}")


if __name__ == "__main__":
    main()
