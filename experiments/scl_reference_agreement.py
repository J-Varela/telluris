import json
from dataclasses import asdict
from datetime import date
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from temporal_water_change import (
    AFTER_ID,
    BBOX,
    BEFORE_ID,
    calibration_signature,
)

from telluris.agreement import (
    MaskAgreement,
    compare_masks,
    scl_water_mask,
)
from telluris.catalog import SearchRequest, discover_observations
from telluris.mission import SceneBands, load_scene_bands
from telluris.quality import assess_observations
from telluris.sensitivity import DEFAULT_THRESHOLDS
from telluris.water import BandCalibration, WaterResult, compute_ndwi


def analyze(
    scene: SceneBands,
    calibration: BandCalibration,
) -> WaterResult:
    return compute_ndwi(
        scene.green,
        scene.nir,
        scene.scl,
        green_calibration=calibration,
        nir_calibration=calibration,
    )


def restrict(
    values: np.ma.MaskedArray,
    support: np.ndarray,
) -> np.ma.MaskedArray:
    return np.ma.array(
        np.ma.getdata(values),
        mask=~support | np.ma.getmaskarray(values),
    )


def intersection_support(
    *arrays: np.ma.MaskedArray,
) -> np.ndarray:
    return np.logical_and.reduce([~np.ma.getmaskarray(array) for array in arrays])


def summarize(result: MaskAgreement) -> dict:
    return {
        **asdict(result),
        "common_valid_fraction": result.common_valid_fraction,
        "agreement_fraction": result.agreement_fraction,
        "water_iou": result.water_iou,
        "candidate_water_pixels": result.candidate_water_pixels,
        "reference_water_pixels": result.reference_water_pixels,
    }


def net_area(
    result: MaskAgreement,
    pixel_area_km2: float,
) -> float:
    return (result.candidate_only - result.reference_only) * pixel_area_km2


def plot_value(value: float | None) -> float:
    return value if value is not None else float("nan")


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

    if (
        before.green.crs != after.green.crs
        or before.green.transform != after.green.transform
        or before.green.values.shape != after.green.values.shape
    ):
        raise RuntimeError("Observation grids do not match")

    if not before.green.crs.is_projected:
        raise RuntimeError("Projected CRS required")

    transform = before.green.transform
    unit_factor = before.green.crs.linear_units_factor[1]

    pixel_area_km2 = (
        abs(transform.a * transform.e - transform.b * transform.d)
        * unit_factor**2
        / 1_000_000
    )

    before_scl = scl_water_mask(
        before.scl,
        before.green,
    )

    after_scl = scl_water_mask(
        after.scl,
        after.green,
    )

    scl_only = compare_masks(
        after_scl,
        before_scl,
    )

    scl_only_net = net_area(
        scl_only,
        pixel_area_km2,
    )

    print("\nSCL-ONLY TEMPORAL COMPARISON")
    print(f"Common support: {scl_only.common_valid_fraction:.2%}")
    print(f"Water IoU: {scl_only.water_iou}")
    print(f"Net change: {scl_only_net:+.4f} km²")

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(12, 8),
        sharex=True,
        layout="constrained",
    )

    analyses = []

    for row, offset in enumerate((0.0, -0.1)):
        calibration = BandCalibration(
            scale=0.0001,
            offset=offset,
        )

        before_water = analyze(before, calibration)
        after_water = analyze(after, calibration)

        support = intersection_support(
            before_water.ndwi,
            after_water.ndwi,
            before_scl,
            after_scl,
        )

        before_reference = restrict(
            before_scl,
            support,
        )

        after_reference = restrict(
            after_scl,
            support,
        )

        scl_temporal = compare_masks(
            after_reference,
            before_reference,
        )

        scl_net = net_area(
            scl_temporal,
            pixel_area_km2,
        )

        print(f"\nCALIBRATION OFFSET: {offset}")
        print(f"Common support: {scl_temporal.common_valid_fraction:.2%}")
        print(f"SCL net change: {scl_net:+.4f} km²")

        print(
            f"{'Threshold':>10} {'May 12 IoU':>12} {'May 27 IoU':>12} {'NDWI net':>12}"
        )

        evaluations = []
        before_ious = []
        after_ious = []
        ndwi_changes = []

        for threshold in DEFAULT_THRESHOLDS:
            before_candidate = restrict(
                before_water.ndwi > threshold,
                support,
            )

            after_candidate = restrict(
                after_water.ndwi > threshold,
                support,
            )

            before_agreement = compare_masks(
                before_candidate,
                before_reference,
            )

            after_agreement = compare_masks(
                after_candidate,
                after_reference,
            )

            ndwi_temporal = compare_masks(
                after_candidate,
                before_candidate,
            )

            ndwi_net = net_area(
                ndwi_temporal,
                pixel_area_km2,
            )

            before_iou = plot_value(before_agreement.water_iou)

            after_iou = plot_value(after_agreement.water_iou)

            print(
                f"{threshold:>10.2f} "
                f"{before_iou:>12.4f} "
                f"{after_iou:>12.4f} "
                f"{ndwi_net:>+12.4f}"
            )

            before_ious.append(before_iou)
            after_ious.append(after_iou)
            ndwi_changes.append(ndwi_net)

            evaluations.append(
                {
                    "threshold": threshold,
                    "before_agreement": summarize(before_agreement),
                    "after_agreement": summarize(after_agreement),
                    "ndwi_temporal": summarize(ndwi_temporal),
                    "ndwi_net_change_km2": ndwi_net,
                }
            )

        analyses.append(
            {
                "calibration": asdict(calibration),
                "scl_temporal": summarize(scl_temporal),
                "scl_net_change_km2": scl_net,
                "evaluations": evaluations,
            }
        )

        agreement_axis = axes[row, 0]
        change_axis = axes[row, 1]

        agreement_axis.plot(
            DEFAULT_THRESHOLDS,
            before_ious,
            marker="o",
            label="May 12",
            color="#1687c4",
        )

        agreement_axis.plot(
            DEFAULT_THRESHOLDS,
            after_ious,
            marker="o",
            label="May 27",
            color="#805ad5",
        )

        agreement_axis.set_title(f"NDWI–SCL agreement | Offset {offset}")
        agreement_axis.set_ylim(0, 1)
        agreement_axis.set_ylabel("Water IoU")
        agreement_axis.legend()
        agreement_axis.grid(alpha=0.2)

        change_axis.plot(
            DEFAULT_THRESHOLDS,
            ndwi_changes,
            marker="o",
            label="NDWI",
            color="#1687c4",
        )

        change_axis.axhline(
            scl_net,
            color="#36b37e",
            linestyle="--",
            label="SCL",
        )

        change_axis.axhline(
            0,
            color="gray",
            linewidth=0.7,
        )

        change_axis.set_title(
            f"Temporal change | Support {scl_temporal.common_valid_fraction:.1%}"
        )

        change_axis.set_ylabel("Net area change (km²)")
        change_axis.legend()
        change_axis.grid(alpha=0.2)

    axes[1, 0].set_xlabel("NDWI threshold")
    axes[1, 1].set_xlabel("NDWI threshold")

    fig.suptitle(
        "TELLURIS | Classification Agreement Study\n"
        "Mississippi River · May 12–27, 2024\n"
        "SCL comparison · Not independent ground truth",
        fontweight="bold",
    )

    output_dir = Path("outputs")
    output_dir.mkdir(exist_ok=True)

    figure_path = output_dir / "scl_reference_agreement.png"

    report_path = output_dir / "scl_reference_agreement.json"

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
        "reference": "Sentinel-2 SCL class 6",
        "independent_ground_truth": False,
        "pixel_area_km2": pixel_area_km2,
        "before_metadata": before.stac_metadata,
        "after_metadata": after.stac_metadata,
        "scl_only_temporal": summarize(scl_only),
        "scl_only_net_change_km2": scl_only_net,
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
