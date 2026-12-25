import json
from dataclasses import asdict
from datetime import date
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch

from telluris.catalog import SearchRequest, discover_observations
from telluris.change import compare_water
from telluris.mission import SceneBands, load_scene_bands
from telluris.quality import assess_observations
from telluris.water import BandCalibration, compute_ndwi

BEFORE_ID = "S2B_15SYC_20240512_0_L2A"
AFTER_ID = "S2A_15SYC_20240527_0_L2A"

BBOX = (-90.20, 38.60, -90.16, 38.64)
OUTPUT_DIR = Path("outputs")

COLORS = [
    "#444444",  # Excluded
    "#d9d4c7",  # Persistent non-water
    "#1687c4",  # Persistent water
    "#36b37e",  # Gained water
    "#e89138",  # Lost water
]


def calibration_signature(bands: SceneBands) -> tuple:
    """Describe the relevant source calibration metadata."""

    metadata = bands.stac_metadata or {}

    spectral = []

    for key in ("green", "nir"):
        entries = metadata.get(key)

        if not isinstance(entries, list) or not entries:
            raise RuntimeError(f"Missing calibration metadata: {key}")

        spectral.append(
            (
                entries[0].get("scale"),
                entries[0].get("offset"),
            )
        )

    return (
        metadata.get("processing_baseline"),
        metadata.get("boa_offset_applied"),
        *spectral,
    )


def main() -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)

    request = SearchRequest(
        bbox=BBOX,
        start_date=date(2024, 5, 1),
        end_date=date(2024, 5, 31),
        max_items=100,
    )

    observations = discover_observations(request)
    quality = assess_observations(observations)

    accepted = {observation.item_id: observation for observation in quality.accepted}

    if BEFORE_ID not in accepted or AFTER_ID not in accepted:
        raise RuntimeError("Required observations are unavailable")

    before_observation = accepted[BEFORE_ID]
    after_observation = accepted[AFTER_ID]

    print("Acquiring baseline observation...")

    before = load_scene_bands(
        before_observation,
        BBOX,
    )

    print("Acquiring later observation...")

    after = load_scene_bands(
        after_observation,
        BBOX,
    )

    before_signature = calibration_signature(before)
    after_signature = calibration_signature(after)

    print("Baseline calibration:", before_signature)
    print("Later calibration:", after_signature)

    if before_signature != after_signature:
        raise RuntimeError("Observations have different calibration metadata")

    if (
        before_signature[0] is None
        or before_signature[1] is not True
        or before_signature[2:]
        != (
            (0.0001, -0.1),
            (0.0001, -0.1),
        )
    ):
        raise RuntimeError("Unexpected calibration metadata; inspect before analysis")

    cmap = ListedColormap(COLORS)

    norm = BoundaryNorm(
        np.arange(-0.5, 5.5, 1),
        cmap.N,
    )

    fig, axes = plt.subplots(
        2,
        3,
        figsize=(13, 10),
    )

    summaries = []

    for row, offset in enumerate((0.0, -0.1)):
        calibration = BandCalibration(
            scale=0.0001,
            offset=offset,
        )

        before_result = compute_ndwi(
            before.green,
            before.nir,
            before.scl,
            green_calibration=calibration,
            nir_calibration=calibration,
        )

        after_result = compute_ndwi(
            after.green,
            after.nir,
            after.scl,
            green_calibration=calibration,
            nir_calibration=calibration,
        )

        change = compare_water(
            before_result,
            after_result,
            before_grid=before.green,
            after_grid=after.green,
        )

        common = ~np.ma.getmaskarray(before_result.water_mask) & ~np.ma.getmaskarray(
            after_result.water_mask
        )

        before_water = before_result.water_mask.filled(False)
        after_water = after_result.water_mask.filled(False)

        transitions = np.zeros(common.shape, dtype=np.uint8)

        transitions[common & ~before_water & ~after_water] = 1

        transitions[common & before_water & after_water] = 2

        transitions[common & ~before_water & after_water] = 3

        transitions[common & before_water & ~after_water] = 4

        before_display = np.where(
            common,
            np.where(before_water, 2, 1),
            0,
        )

        after_display = np.where(
            common,
            np.where(after_water, 2, 1),
            0,
        )

        for column, image in enumerate((before_display, after_display, transitions)):
            axes[row, column].imshow(
                image,
                cmap=cmap,
                norm=norm,
                interpolation="nearest",
            )

        axes[row, 0].set_title(f"May 12 | Offset {offset}")

        axes[row, 1].set_title(f"May 27 | Offset {offset}")

        axes[row, 2].set_title(f"Net change: {change.net_change_km2:+.4f} km²")

        summaries.append(
            {
                "calibration": asdict(calibration),
                **asdict(change),
                "common_valid_fraction": change.common_valid_fraction,
                "gained_area_km2": change.gained_area_km2,
                "lost_area_km2": change.lost_area_km2,
                "net_change_km2": change.net_change_km2,
            }
        )

    for axis in axes.flat:
        axis.set_xticks([])
        axis.set_yticks([])

    labels = [
        "Excluded",
        "Non-water",
        "Persistent water",
        "Gained water",
        "Lost water",
    ]

    fig.legend(
        handles=[
            Patch(color=color, label=label) for color, label in zip(COLORS, labels)
        ],
        loc="lower center",
        ncol=5,
        bbox_to_anchor=(0.5, 0.045),
    )

    fig.suptitle(
        "TELLURIS | Temporal Surface Water Change\nMississippi River · May 12–27, 2024",
        fontsize=17,
        fontweight="bold",
    )

    fig.text(
        0.5,
        0.025,
        "Common valid pixels only. Preliminary classification. Calibration unverified.",
        ha="center",
        fontsize=9,
    )

    fig.subplots_adjust(
        top=0.88,
        bottom=0.12,
        hspace=0.25,
        wspace=0.1,
    )

    image_path = OUTPUT_DIR / "temporal_water_change.png"

    fig.savefig(image_path, dpi=180)
    plt.close(fig)

    report = {
        "before_id": BEFORE_ID,
        "after_id": AFTER_ID,
        "bbox": BBOX,
        "interval_days": (
            after_observation.observed_at.date() - before_observation.observed_at.date()
        ).days,
        "calibration_status": "unverified",
        "before_metadata": before.stac_metadata,
        "after_metadata": after.stac_metadata,
        "analyses": summaries,
    }

    report_path = OUTPUT_DIR / "temporal_water_change.json"

    report_path.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print(json.dumps(report, indent=2))
    print(f"\nFigure: {image_path}")
    print(f"Report: {report_path}")


if __name__ == "__main__":
    main()
