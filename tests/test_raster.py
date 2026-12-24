import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from telluris.raster import RasterError, read_band_window


@pytest.fixture
def sample_raster(tmp_path):
    path = tmp_path / "sample.tif"

    values = np.arange(16, dtype=np.uint16).reshape(4, 4)
    values[1, 2] = 65535

    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=4,
        width=4,
        count=1,
        dtype="uint16",
        crs="EPSG:4326",
        transform=from_origin(0, 4, 1, 1),
        nodata=65535,
    ) as dataset:
        dataset.write(values, 1)

    return str(path)


def test_read_window(sample_raster):
    result = read_band_window(
        sample_raster,
        bbox=(1, 1, 3, 3),
    )

    assert result.values.shape == (2, 2)
    assert result.total_pixels == 4
    assert result.valid_pixels == 3
    assert result.crs.to_epsg() == 4326
    assert result.transform == from_origin(1, 3, 1, 1)

    np.testing.assert_array_equal(
        result.values.compressed(),
        [5, 9, 10],
    )

    assert np.ma.getmaskarray(result.values)[0, 1]


def test_pixel_budget(sample_raster):
    with pytest.raises(RasterError, match="pixel budget"):
        read_band_window(
            sample_raster,
            bbox=(0, 0, 4, 4),
            max_pixels=10,
        )


def test_window_outside_coverage(sample_raster):
    with pytest.raises(RasterError, match="raster coverage"):
        read_band_window(
            sample_raster,
            bbox=(-1, 1, 3, 3),
        )


@pytest.mark.parametrize(
    "bbox",
    [
        (3, 1, 1, 3),
        (1, 3, 3, 1),
        (float("nan"), 1, 3, 3),
    ],
)
def test_invalid_bbox(sample_raster, bbox):
    with pytest.raises(ValueError):
        read_band_window(sample_raster, bbox)


def test_invalid_pixel_budget(sample_raster):
    with pytest.raises(ValueError):
        read_band_window(
            sample_raster,
            bbox=(1, 1, 3, 3),
            max_pixels=0,
        )


def test_missing_raster(tmp_path):
    with pytest.raises(RasterError):
        read_band_window(
            str(tmp_path / "missing.tif"),
            bbox=(1, 1, 3, 3),
        )
