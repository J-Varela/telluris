import json
from dataclasses import asdict
from datetime import date
from pathlib import Path
from time import perf_counter

from telluris.catalog import SearchRequest
from telluris.mission import run_water_mission
from telluris.planner import OllamaPlanner
from telluris.water import BandCalibration


def main() -> None:
    start = perf_counter()

    objective = (
        "Select a suitable observation and perform preliminary "
        "Mississippi River surface water analysis."
    )

    request = SearchRequest(
        bbox=(-90.20, 38.60, -90.16, 38.64),
        start_date=date(2024, 5, 1),
        end_date=date(2024, 5, 31),
        max_items=5,
    )

    result = run_water_mission(
        request,
        objective=objective,
        planner=OllamaPlanner(model="qwen3:4b"),
        calibrations=(
            BandCalibration(0.0001, 0.0),
            BandCalibration(0.0001, -0.1),
        ),
    )

    report = {
        "objective": objective,
        "bbox": request.bbox,
        "start_date": request.start_date.isoformat(),
        "end_date": request.end_date.isoformat(),
        "model": "qwen3:4b",
        "status": result.selection.status,
        "selected_observation": (
            result.selection.selected.item_id
            if result.selection.selected
            else None
        ),
        "calibration_status": "unverified",
        "ndwi_threshold": 0.0,
        "crs": result.crs,
        "shape": result.shape,
        "sources": result.sources,
        "stac_metadata": result.stac_metadata,
        "analyses": [
            asdict(summary)
            for summary in result.summaries
        ],
        "decision_trace": [
            {
                "search_limit": step.search_limit,
                "discovered": step.discovered,
                "accepted_ids": step.accepted_ids,
                "decision": step.decision.model_dump(),
            }
            for step in result.selection.trace
        ],
        "execution_seconds": round(
            perf_counter() - start,
            2,
        ),
    }

    output = Path("outputs/autonomous_water_mission.json")
    output.parent.mkdir(exist_ok=True)

    output.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print(json.dumps(report, indent=2))
    print(f"\nReport saved to {output}")


if __name__ == "__main__":
    main()