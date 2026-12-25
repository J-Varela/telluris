import json
from dataclasses import asdict
from datetime import date
from pathlib import Path

import matplotlib.pyplot as plt
from temporal_water_change import (
    AFTER_ID,
    BBOX,
    BEFORE_ID,
    calibration_signature,
)

from telluris.catalog import SearchRequest, discover_observations
from telluris.mission import load_scene_bands
from telluris.quality import assess_observations
from telluris.sensitivity import evaluate_thresholds
from telluris.water import BandCalibration, compute_ndwi


def main() -> None:
    observations = discover_observations(
        SearchRequest(
            bbox=BBOX,
            start_date=date(2024, 5, 1),
            end_date=date(2024, 5, 31),
            max_items=100,
        )
    )

    accepted = {
        observation.item_id: observation
        for observation in assess_observations(observations).accepted
    }

    if BEFORE_ID not in accepted or AFTER_ID not in accepted:
        raise RuntimeError("Required observations did not pass quality checks")

    print("Acquiring baseline observation...")
    before = load_scene_bands(accepted[BEFORE_ID], BBOX)

    print("Acquiring later observation...")
    after = load_scene_bands(accepted[AFTER_ID], BBOX)

    expected_signature = (
        "05.10",
        True,
        (0.0001, -0.1),
        (0.0001, -0.1),
    )

    if (
        calibration_signature(before) != expected_signature
        or calibration_signature(after) != expected_signature
    ):
        raise RuntimeError("Unexpected calibration metadata")

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(12, 8),
        sharex=True,
        sharey="col",
        layout="constrained",
    )

    analyses = []

    for row, offset in enumerate((0.0, -0.1)):
        calibration = BandCalibration(
            scale=0.0001,
            offset=offset,
        )

        before_water = compute_ndwi(
            before.green,
            before.nir,
            before.scl,
            green_calibration=calibration,
            nir_calibration=calibration,
        )

        after_water = compute_ndwi(
            after.green,
            after.nir,
            after.scl,
            green_calibration=calibration,
            nir_calibration=calibration,
        )

        evaluations = evaluate_thresholds(
            before_water,
            after_water,
            before_grid=before.green,
            after_grid=after.green,
        )

        support_counts = {
            evaluation.change.common_valid_pixels for evaluation in evaluations
        }

        if len(support_counts) != 1:
            raise RuntimeError("Common valid support changed across thresholds")

        support_fraction = evaluations[0].change.common_valid_fraction

        print(f"\nCALIBRATION OFFSET: {offset}")
        print(f"Common support: {support_fraction:.2%}")

        print(f"{'Threshold':>10} {'Gained':>10} {'Lost':>10} {'Net':>10} {'IoU':>10}")

        results = []

        for evaluation in evaluations:
            change = evaluation.change

            iou = (
                f"{evaluation.water_iou:.4f}"
                if evaluation.water_iou is not None
                else "N/A"
            )

            print(
                f"{evaluation.threshold:>10.2f} "
                f"{change.gained_area_km2:>10.4f} "
                f"{change.lost_area_km2:>10.4f} "
                f"{change.net_change_km2:>+10.4f} "
                f"{iou:>10}"
            )

            results.append(
                {
                    "threshold": evaluation.threshold,
                    "change": asdict(change),
                    "common_valid_fraction": (change.common_valid_fraction),
                    "gained_area_km2": (change.gained_area_km2),
                    "lost_area_km2": (change.lost_area_km2),
                    "net_change_km2": (change.net_change_km2),
                    "water_iou": evaluation.water_iou,
                }
            )

        analyses.append(
            {
                "calibration": asdict(calibration),
                "evaluations": results,
            }
        )

        thresholds = [evaluation.threshold for evaluation in evaluations]

        gained = [evaluation.change.gained_area_km2 for evaluation in evaluations]

        lost = [evaluation.change.lost_area_km2 for evaluation in evaluations]

        net = [evaluation.change.net_change_km2 for evaluation in evaluations]

        iou_values = [
            evaluation.water_iou if evaluation.water_iou is not None else float("nan")
            for evaluation in evaluations
        ]

        area_axis = axes[row, 0]
        iou_axis = axes[row, 1]

        area_axis.plot(
            thresholds,
            gained,
            marker="o",
            color="#36b37e",
            label="Gained water",
        )

        area_axis.plot(
            thresholds,
            lost,
            marker="o",
            color="#e89138",
            label="Lost water",
        )

        area_axis.plot(
            thresholds,
            net,
            marker="o",
            color="#1687c4",
            label="Net change",
        )

        area_axis.axhline(
            0,
            color="black",
            linewidth=0.8,
        )

        area_axis.axvline(
            0,
            color="gray",
            linestyle="--",
            alpha=0.5,
        )

        area_axis.set_title(f"Offset {offset} | Support {support_fraction:.1%}")

        area_axis.set_ylabel("Projected area (km²)")
        area_axis.grid(alpha=0.2)
        area_axis.legend()

        iou_axis.plot(
            thresholds,
            iou_values,
            marker="o",
            color="#805ad5",
        )

        iou_axis.set_title(f"Water mask IoU | Offset {offset}")

        iou_axis.set_ylabel("Intersection over union")
        iou_axis.set_ylim(0, 1)
        iou_axis.grid(alpha=0.2)

    axes[1, 0].set_xlabel("NDWI threshold")
    axes[1, 1].set_xlabel("NDWI threshold")

    fig.suptitle(
        "TELLURIS | NDWI Threshold Sensitivity\n"
        "Mississippi River · May 12–27, 2024\n"
        "Preliminary classification · Calibration unverified",
        fontweight="bold",
    )

    output_dir = Path("outputs")
    output_dir.mkdir(exist_ok=True)

    figure_path = output_dir / "ndwi_threshold_sensitivity.png"

    report_path = output_dir / "ndwi_threshold_sensitivity.json"

    fig.savefig(
        figure_path,
        dpi=180,
        bbox_inches="tight",
    )

    plt.close(fig)

    report = {
        "before_id": BEFORE_ID,
        "after_id": AFTER_ID,
        "bbox": BBOX,
        "calibration_status": "unverified",
        "before_metadata": before.stac_metadata,
        "after_metadata": after.stac_metadata,
        "analyses": analyses,
    }

    report_path.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print(f"\nFigure: {figure_path}")
    print(f"Report: {report_path}")


if __name__ == "__main__":
    main()
