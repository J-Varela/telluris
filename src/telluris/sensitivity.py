from dataclasses import dataclass
from math import isfinite

import numpy as np

from telluris.change import ChangeResult, compare_water
from telluris.raster import RasterWindow
from telluris.water import WaterResult

DEFAULT_THRESHOLDS = (-0.2, -0.1, 0.0, 0.1, 0.2)


@dataclass(frozen=True, slots=True)
class ThresholdEvaluation:
    threshold: float
    change: ChangeResult

    @property
    def water_iou(self) -> float | None:
        intersection = self.change.persistent_water_pixels

        union = (
            intersection
            + self.change.gained_water_pixels
            + self.change.lost_water_pixels
        )

        return intersection / union if union else None


def _classify(
    result: WaterResult,
    threshold: float,
) -> WaterResult:
    ndwi = result.ndwi

    water_mask = np.ma.array(
        np.ma.getdata(ndwi) > threshold,
        mask=np.ma.getmaskarray(ndwi),
    )

    return WaterResult(
        ndwi=ndwi,
        water_mask=water_mask,
    )


def evaluate_thresholds(
    before: WaterResult,
    after: WaterResult,
    *,
    before_grid: RasterWindow,
    after_grid: RasterWindow,
    thresholds: tuple[float, ...] = DEFAULT_THRESHOLDS,
) -> tuple[ThresholdEvaluation, ...]:
    if not thresholds:
        raise ValueError("At least one threshold is required")

    if any(
        not isfinite(threshold) or not -1.0 <= threshold <= 1.0
        for threshold in thresholds
    ):
        raise ValueError("Thresholds must be finite and within [-1, 1]")

    if len(set(thresholds)) != len(thresholds):
        raise ValueError("Thresholds must be unique")

    evaluations = []

    for threshold in thresholds:
        before_classified = _classify(before, threshold)
        after_classified = _classify(after, threshold)

        change = compare_water(
            before_classified,
            after_classified,
            before_grid=before_grid,
            after_grid=after_grid,
        )

        evaluations.append(
            ThresholdEvaluation(
                threshold=threshold,
                change=change,
            )
        )

    return tuple(evaluations)
