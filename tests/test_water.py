import numpy as np
import pytest
from rasterio.crs import CRS
from rasterio.transform import from_origin

from telluris.raster import RasterWindow
from telluris.water import (
    BandCalibration,
    align_scl,
    compute_ndwi,
)

IDENTITY = BandCalibration(scale=1.0, offset=0.0)


def make_window(values, *, resolution=1, mask=False):
    return RasterWindow(
        source="synthetic",
        values=np.ma.array(values, mask=mask),
        transform=from_origin(0, 4, resolution, resolution),
        crs=CRS.from_epsg(32615),
        nodata=None,
        source_scale=1.0,
        source_offset=0.0,
    )


def test_ndwi_and_cloud_mask():
    green = make_window([[0.3, 0.1], [0.2, 0.4]])
    nir = make_window([[0.1, 0.3], [0.2, 0.1]])
    scl = make_window([[6, 4], [5, 8]])

    result = compute_ndwi(
        green,
        nir,
        scl,
        green_calibration=IDENTITY,
        nir_calibration=IDENTITY,
    )

    np.testing.assert_allclose(
        result.ndwi.compressed(),
        [0.5, -0.5, 0.0],
        atol=1e-8,
    )

    assert result.valid_pixels == 3
    assert result.water_pixels == 1
    assert result.water_fraction == pytest.approx(1 / 3)


def test_scl_nearest_neighbor_alignment():
    scl = make_window([[4, 8], [6, 5]], resolution=2)
    target = make_window(np.zeros((4, 4)))

    aligned = align_scl(scl, target)

    expected = np.array(
        [
            [4, 4, 8, 8],
            [4, 4, 8, 8],
            [6, 6, 5, 5],
            [6, 6, 5, 5],
        ]
    )

    np.testing.assert_array_equal(aligned, expected)


def test_reflectance_calibration():
    green = make_window([[2000]])
    nir = make_window([[1000]])
    scl = make_window([[6]])

    calibration = BandCalibration(
        scale=0.0001,
        offset=-0.1,
    )

    result = compute_ndwi(
        green,
        nir,
        scl,
        green_calibration=calibration,
        nir_calibration=calibration,
    )

    assert result.ndwi[0, 0] == pytest.approx(1.0)


def test_invalid_signals_are_masked():
    green = make_window([[0.0, -0.1, 0.3]])
    nir = make_window([[0.0, 0.2, 0.1]])
    scl = make_window([[6, 6, 6]])

    result = compute_ndwi(
        green,
        nir,
        scl,
        green_calibration=IDENTITY,
        nir_calibration=IDENTITY,
    )

    assert result.valid_pixels == 1
    assert result.water_pixels == 1


def test_mismatched_grids():
    green = make_window([[0.3]])
    nir = make_window([[0.1]], resolution=2)
    scl = make_window([[6]])

    with pytest.raises(ValueError, match="grids must match"):
        compute_ndwi(
            green,
            nir,
            scl,
            green_calibration=IDENTITY,
            nir_calibration=IDENTITY,
        )


def test_no_valid_pixels():
    green = make_window([[0.3]])
    nir = make_window([[0.1]])
    scl = make_window([[9]])

    result = compute_ndwi(
        green,
        nir,
        scl,
        green_calibration=IDENTITY,
        nir_calibration=IDENTITY,
    )

    assert result.valid_pixels == 0
    assert result.water_pixels == 0
    assert result.water_fraction is None
