from dataclasses import dataclass

import numpy as np

from telluris.raster import RasterWindow
from telluris.water import WaterResult


@dataclass(frozen=True, slots=True)
class ChangeResult:
    total_pixels: int
    common_valid_pixels: int
    persistent_water_pixels: int
    persistent_nonwater_pixels: int
    gained_water_pixels: int
    lost_water_pixels: int
    pixel_area_km2: float

    @property
    def excluded_pixels(self) -> int:
        return self.total_pixels - self.common_valid_pixels

    @property
    def common_valid_fraction(self) -> float:
        return self.common_valid_pixels / self.total_pixels

    @property
    def gained_area_km2(self) -> float:
        return self.gained_water_pixels * self.pixel_area_km2

    @property
    def lost_area_km2(self) -> float:
        return self.lost_water_pixels * self.pixel_area_km2

    @property
    def net_change_km2(self) -> float:
        return self.gained_area_km2 - self.lost_area_km2


def compare_water(
    before: WaterResult,
    after: WaterResult,
    *,
    before_grid: RasterWindow,
    after_grid: RasterWindow,
) -> ChangeResult:
    """Compare water classifications on common valid pixels."""

    if (
        before_grid.crs != after_grid.crs
        or before_grid.transform != after_grid.transform
        or before_grid.values.shape != after_grid.values.shape
    ):
        raise ValueError("Temporal observation grids must match")

    shape = before_grid.values.shape

    if before.water_mask.shape != shape or after.water_mask.shape != shape:
        raise ValueError("Water masks must match their spatial grids")

    if not before_grid.crs.is_projected:
        raise ValueError("Projected coordinate system required")

    common_valid = ~np.ma.getmaskarray(before.water_mask) & ~np.ma.getmaskarray(
        after.water_mask
    )

    if not common_valid.any():
        raise ValueError("No common valid pixels")

    before_water = before.water_mask.filled(False)
    after_water = after.water_mask.filled(False)

    persistent_water = common_valid & before_water & after_water

    persistent_nonwater = common_valid & ~before_water & ~after_water

    gained = common_valid & ~before_water & after_water

    lost = common_valid & before_water & ~after_water

    transform = before_grid.transform

    native_area = abs(transform.a * transform.e - transform.b * transform.d)

    _, factor = before_grid.crs.linear_units_factor

    pixel_area_km2 = native_area * factor**2 / 1_000_000

    return ChangeResult(
        total_pixels=int(common_valid.size),
        common_valid_pixels=int(common_valid.sum()),
        persistent_water_pixels=int(persistent_water.sum()),
        persistent_nonwater_pixels=int(persistent_nonwater.sum()),
        gained_water_pixels=int(gained.sum()),
        lost_water_pixels=int(lost.sum()),
        pixel_area_km2=pixel_area_km2,
    )
