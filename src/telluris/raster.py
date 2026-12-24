from dataclasses import dataclass
from math import ceil, floor, isfinite

import numpy as np
import rasterio
from affine import Affine
from rasterio.crs import CRS
from rasterio.errors import RasterioError
from rasterio.warp import transform_bounds
from rasterio.windows import Window, from_bounds


class RasterError(RuntimeError):
    """Raised when raster acquisition fails."""


@dataclass(frozen=True, slots=True)
class RasterWindow:
    source: str
    values: np.ma.MaskedArray
    transform: Affine
    crs: CRS
    nodata: float | None
    source_scale: float
    source_offset: float

    @property
    def valid_pixels(self) -> int:
        return int(self.values.count())

    @property
    def total_pixels(self) -> int:
        return int(self.values.size)


def read_band_window(
    source: str,
    bbox: tuple[float, float, float, float],
    *,
    max_pixels: int = 1_000_000,
) -> RasterWindow:
    """Read a bounded single-band raster using a WGS84 bounding box."""

    west, south, east, north = bbox

    if not all(isfinite(value) for value in bbox):
        raise ValueError("Bounding box must contain finite coordinates")

    if not -180 <= west < east <= 180:
        raise ValueError("Invalid longitude bounds")

    if not -90 <= south < north <= 90:
        raise ValueError("Invalid latitude bounds")

    if max_pixels < 1:
        raise ValueError("max_pixels must be positive")

    options = {}

    if source.startswith(("https://", "http://")):
        options = {
            "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
            "GDAL_HTTP_TIMEOUT": "30",
        }

    try:
        with rasterio.Env(**options), rasterio.open(source) as dataset:
            if dataset.crs is None:
                raise RasterError("Raster has no coordinate reference system")

            if dataset.count != 1:
                raise RasterError("Expected a single-band raster")

            transform = dataset.transform

            if (
                transform.b != 0
                or transform.d != 0
                or transform.a <= 0
                or transform.e >= 0
            ):
                raise RasterError("Expected a north-up raster")

            bounds = transform_bounds(
                "EPSG:4326",
                dataset.crs,
                *bbox,
                densify_pts=21,
            )

            requested = from_bounds(
                *bounds,
                transform=transform,
            )

            col_start = floor(requested.col_off)
            row_start = floor(requested.row_off)

            col_end = ceil(requested.col_off + requested.width)
            row_end = ceil(requested.row_off + requested.height)

            if (
                col_start < 0
                or row_start < 0
                or col_end > dataset.width
                or row_end > dataset.height
            ):
                raise RasterError("Requested window exceeds raster coverage")

            width = col_end - col_start
            height = row_end - row_start

            if width * height > max_pixels:
                raise RasterError("Requested window exceeds pixel budget")

            window = Window(
                col_off=col_start,
                row_off=row_start,
                width=width,
                height=height,
            )

            values = dataset.read(
                1,
                window=window,
                masked=True,
            )

            return RasterWindow(
                source=source,
                values=values,
                transform=dataset.window_transform(window),
                crs=dataset.crs,
                nodata=dataset.nodata,
                source_scale=dataset.scales[0],
                source_offset=dataset.offsets[0],
            )

    except RasterioError as exc:
        raise RasterError("Unable to read raster window") from exc
