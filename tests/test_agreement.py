import numpy as np
import pytest
from rasterio.crs import CRS
from rasterio.transform import from_origin

from telluris.agreement import compare_masks, scl_water_mask
from telluris.raster import RasterWindow


def test_classification_agreement():
    candidate = np.ma.array(
        [
            [True, True, False],
            [False, True, False],
        ]
    )

    reference = np.ma.array(
        [
            [True, False, False],
            [True, True, False],
        ]
    )

    result = compare_masks(candidate, reference)

    assert result.total_pixels == 6
    assert result.common_valid_pixels == 6

    assert result.both_water == 2
    assert result.both_nonwater == 2
    assert result.candidate_only == 1
    assert result.reference_only == 1

    assert result.candidate_water_pixels == 3
    assert result.reference_water_pixels == 3

    assert result.water_iou == pytest.approx(0.5)
    assert result.agreement_fraction == pytest.approx(4 / 6)


def test_masked_pixels_are_excluded():
    candidate = np.ma.array(
        [True, True, False, False, True, False],
        mask=[False, True, False, False, False, False],
    )

    reference = np.ma.array(
        [True, False, False, True, True, False],
        mask=[False, False, False, True, False, False],
    )

    result = compare_masks(candidate, reference)

    assert result.common_valid_pixels == 4
    assert result.common_valid_fraction == pytest.approx(4 / 6)

    assert result.both_water == 2
    assert result.both_nonwater == 2
    assert result.candidate_only == 0
    assert result.reference_only == 0

    assert result.water_iou == 1.0
    assert result.agreement_fraction == 1.0


def test_empty_water_union():
    candidate = np.ma.array([False, False])
    reference = np.ma.array([False, False])

    result = compare_masks(candidate, reference)

    assert result.water_iou is None
    assert result.agreement_fraction == 1.0


def test_mismatched_shapes():
    candidate = np.ma.array([True, False])
    reference = np.ma.array([True])

    with pytest.raises(ValueError):
        compare_masks(candidate, reference)


def test_no_common_valid_pixels():
    candidate = np.ma.array(
        [True, False],
        mask=[True, False],
    )

    reference = np.ma.array(
        [True, False],
        mask=[False, True],
    )

    with pytest.raises(ValueError):
        compare_masks(candidate, reference)


def test_reject_non_boolean_masks():
    candidate = np.ma.array([1, 0])
    reference = np.ma.array([True, False])

    with pytest.raises(ValueError):
        compare_masks(candidate, reference)


def test_scl_water_classification():
    grid = RasterWindow(
        source="synthetic-scl",
        values=np.ma.array(
            [
                [4, 5, 6],
                [0, 8, 6],
            ],
            dtype=np.uint8,
            mask=[
                [False, False, False],
                [False, False, True],
            ],
        ),
        transform=from_origin(
            500_000,
            4_000_000,
            20,
            20,
        ),
        crs=CRS.from_epsg(32615),
        nodata=0,
        source_scale=1.0,
        source_offset=0.0,
    )

    result = scl_water_mask(grid, grid)

    assert result.count() == 3
    assert result.filled(False).sum() == 1

    assert not bool(result[0, 0])
    assert not bool(result[0, 1])
    assert bool(result[0, 2])
