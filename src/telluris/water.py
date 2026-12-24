from dataclasses import dataclass
from math import isfinite

import numpy as np
from rasterio.enums import Resampling
from rasterio.warp import reproject

from telluris.raster import RasterWindow

VALID_SCL_CLASSES = (4, 5, 6)


@dataclass(frozen=True, slots=True)
class BandCalibration:
    scale: float
    offset: float

    def __post_init__(self) -> None:
        if not isfinite(self.scale) or self.scale <= 0:
            raise ValueError("Scale must be finite and positive")

        if not isfinite(self.offset):
            raise ValueError("Offset must be finite")


@dataclass(frozen=True, slots=True)
class WaterResult:
    ndwi: np.ma.MaskedArray
    water_mask: np.ma.MaskedArray

    @property
    def valid_pixels(self) -> int:
        return int(self.ndwi.count())

    @property
    def water_pixels(self) -> int:
        return int(self.water_mask.filled(False).sum())

    @property
    def water_fraction(self) -> float | None:
        if self.valid_pixels == 0:
            return None

        return self.water_pixels / self.valid_pixels


def align_scl(
    scl: RasterWindow,
    target: RasterWindow,
) -> np.ndarray:
    """Align the categorical SCL raster to a target grid."""

    values = scl.values.filled(0)

    source = np.where(
        np.isin(values, np.arange(12)),
        values,
        0,
    ).astype(np.uint8)

    aligned = np.zeros(
        target.values.shape,
        dtype=np.uint8,
    )

    reproject(
        source=source,
        destination=aligned,
        src_transform=scl.transform,
        src_crs=scl.crs,
        src_nodata=0,
        dst_transform=target.transform,
        dst_crs=target.crs,
        dst_nodata=0,
        resampling=Resampling.nearest,
    )

    return aligned


def compute_ndwi(
    green: RasterWindow,
    nir: RasterWindow,
    scl: RasterWindow,
    *,
    green_calibration: BandCalibration,
    nir_calibration: BandCalibration,
    threshold: float = 0.0,
) -> WaterResult:
    """Compute masked NDWI and preliminary water classification."""

    if not isfinite(threshold) or not -1 <= threshold <= 1:
        raise ValueError("NDWI threshold must be between -1 and 1")

    if (
        green.crs != nir.crs
        or green.transform != nir.transform
        or green.values.shape != nir.values.shape
    ):
        raise ValueError("Green and NIR grids must match")

    aligned_scl = align_scl(scl, green)

    green_values = (
        green.values.data.astype(np.float64) * green_calibration.scale
        + green_calibration.offset
    )

    nir_values = (
        nir.values.data.astype(np.float64) * nir_calibration.scale
        + nir_calibration.offset
    )

    denominator = green_values + nir_values

    valid = (
        ~np.ma.getmaskarray(green.values)
        & ~np.ma.getmaskarray(nir.values)
        & np.isin(aligned_scl, VALID_SCL_CLASSES)
        & np.isfinite(green_values)
        & np.isfinite(nir_values)
        & np.isfinite(denominator)
        & (green_values >= 0)
        & (nir_values >= 0)
        & (denominator > 1e-6)
    )

    index = np.full(
        green.values.shape,
        np.nan,
        dtype=np.float64,
    )

    np.divide(
        green_values - nir_values,
        denominator,
        out=index,
        where=valid,
    )

    return WaterResult(
        ndwi=np.ma.array(index, mask=~valid),
        water_mask=np.ma.array(
            index > threshold,
            mask=~valid,
        ),
    )
