from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from pystac_client import Client

from telluris.catalog import COLLECTION, STAC_URL
from telluris.raster import read_band_window
from telluris.water import (
    BandCalibration,
    align_scl,
    compute_ndwi,
)

ITEM_ID = "S2A_15SYC_20240527_0_L2A"
BBOX = (-90.20, 38.60, -90.16, 38.64)
OUTPUT_DIR = Path("outputs")


def main() -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)

    client = Client.open(STAC_URL, timeout=30)

    item = next(
        client.search(
            collections=[COLLECTION],
            ids=[ITEM_ID],
            max_items=1,
        ).items(),
        None,
    )

    if item is None:
        raise RuntimeError("Observation not found")

    bands = {}

    for key in ("red", "green", "blue", "nir", "scl"):
        print(f"Acquiring {key}...")

        bands[key] = read_band_window(
            source=item.assets[key].href,
            bbox=BBOX,
        )

    green = bands["green"]
    nir = bands["nir"]
    scl = bands["scl"]

    results = {}

    for offset in (0.0, -0.1):
        calibration = BandCalibration(
            scale=0.0001,
            offset=offset,
        )

        results[offset] = compute_ndwi(
            green,
            nir,
            scl,
            green_calibration=calibration,
            nir_calibration=calibration,
        )

    primary = results[0.0]
    alternative = results[-0.1]

    valid_primary = ~np.ma.getmaskarray(primary.ndwi)
    valid_alternative = ~np.ma.getmaskarray(alternative.ndwi)

    common_valid = valid_primary & valid_alternative

    water_primary = primary.water_mask.filled(False)
    water_alternative = alternative.water_mask.filled(False)

    disagreements = (water_primary != water_alternative) & common_valid

    common_count = int(common_valid.sum())
    disagreement_count = int(disagreements.sum())

    print("\nCOMMON SUPPORT ANALYSIS")
    print("Total pixels:", green.total_pixels)
    print("Common valid pixels:", common_count)

    print(
        "Valid only with offset 0.0:",
        int((valid_primary & ~valid_alternative).sum()),
    )

    print(
        "Valid only with offset -0.1:",
        int((valid_alternative & ~valid_primary).sum()),
    )

    print("Classification disagreements:", disagreement_count)

    if common_count:
        agreement = 1 - disagreement_count / common_count
        print(f"Classification agreement: {agreement:.4%}")

    # Construct a contrast-stretched true-color image.

    for key in ("red", "blue"):
        band = bands[key]

        if (
            band.crs != green.crs
            or band.transform != green.transform
            or band.values.shape != green.values.shape
        ):
            raise RuntimeError("RGB grids do not match")

    rgb_raw = np.ma.stack(
        [
            bands["red"].values,
            green.values,
            bands["blue"].values,
        ],
        axis=-1,
    ).astype(np.float64)

    samples = rgb_raw.compressed()

    if samples.size == 0:
        raise RuntimeError("No valid RGB pixels")

    lower, upper = np.percentile(samples, [2, 98])

    if upper <= lower:
        raise RuntimeError("Insufficient RGB contrast")

    rgb = np.clip(
        (rgb_raw.filled(np.nan) - lower) / (upper - lower),
        0,
        1,
    )

    rgb[~np.isfinite(rgb).all(axis=-1)] = 0.25

    # Sentinel-2 SCL water classification for comparison.

    aligned_scl = align_scl(scl, green)

    scl_water = np.ma.array(
        aligned_scl == 6,
        mask=~np.isin(aligned_scl, [4, 5, 6]),
    )

    # Plot all results on their shared pixel grid.

    ndwi_cmap = plt.get_cmap("RdBu").copy()
    ndwi_cmap.set_bad("#444444")

    water_cmap = ListedColormap(["#d9d4c7", "#1687c4"])
    water_cmap.set_bad("#444444")

    fig, axes = plt.subplots(
        2,
        3,
        figsize=(13, 9),
        layout="constrained",
    )

    axes[0, 0].imshow(rgb)
    axes[0, 0].set_title("Sentinel-2 true color")

    axes[1, 0].imshow(
        scl_water,
        cmap=water_cmap,
        vmin=0,
        vmax=1,
        interpolation="nearest",
    )
    axes[1, 0].set_title("SCL water reference")

    for row, offset in enumerate((0.0, -0.1)):
        result = results[offset]

        index_plot = axes[row, 1].imshow(
            result.ndwi,
            cmap=ndwi_cmap,
            vmin=-1,
            vmax=1,
            interpolation="nearest",
        )

        axes[row, 1].set_title(f"NDWI | Offset {offset}")

        axes[row, 2].imshow(
            result.water_mask,
            cmap=water_cmap,
            vmin=0,
            vmax=1,
            interpolation="nearest",
        )

        area = result.water_pixels * 0.0001

        axes[row, 2].set_title(f"Candidate water | {area:.4f} km²")

    fig.colorbar(
        index_plot,
        ax=axes[:, 1],
        shrink=0.8,
        label="NDWI",
    )

    for axis in axes.flat:
        axis.set_xticks([])
        axis.set_yticks([])

    axes[1, 2].legend(
        handles=[
            Patch(color="#1687c4", label="Water"),
            Patch(color="#d9d4c7", label="Non-water"),
            Patch(color="#444444", label="Excluded"),
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, -0.04),
        ncol=3,
        fontsize=8,
    )

    fig.suptitle(
        "TELLURIS | Surface Water Calibration Study\nMississippi River · May 27, 2024",
        fontsize=17,
        fontweight="bold",
    )

    fig.supxlabel(
        "Contains modified Copernicus Sentinel data 2024. "
        "Preliminary classification; calibration unverified.",
        fontsize=9,
    )

    output_path = OUTPUT_DIR / "ndwi_calibration_study.png"

    fig.savefig(output_path, dpi=180)
    plt.close(fig)

    print(f"\nFigure saved to: {output_path}")


if __name__ == "__main__":
    main()
