import numpy as np
import pytest
from rasterio.crs import CRS
from rasterio.transform import from_origin

from telluris.raster import RasterWindow
from telluris.sensitivity import evaluate_thresholds
from telluris.water import WaterResult


def make_grid() -> RasterWindow:
    return RasterWindow(
        source="synthetic",
        values=np.ma.array(np.ones((2, 3), dtype=np.uint16)),
        transform=from_origin(
            500_000,
            4_000_000,
            10,
            10,
        ),
        crs=CRS.from_epsg(32615),
        nodata=0,
        source_scale=1.0,
        source_offset=0.0,
    )


def make_water(
    values: list[list[float]],
    mask: bool | list[list[bool]] = False,
) -> WaterResult:
    ndwi = np.ma.array(
        values,
        mask=mask,
        dtype=np.float64,
    )

    return WaterResult(ndwi=ndwi, water_mask=ndwi > 0.0)


@pytest.fixture
def observations():
    before = make_water(
        [
            [-0.2, 0.1, 0.4],
            [0.3, -0.1, 0.2],
        ],
        mask=[
            [False, False, False],
            [False, False, True],
        ],
    )

    after = make_water(
        [
            [0.2, 0.2, 0.4],
            [-0.1, -0.1, 0.0],
        ]
    )

    return before, after


def test_baseline_threshold(observations):
    before, after = observations
    grid = make_grid()

    result = evaluate_thresholds(
        before,
        after,
        before_grid=grid,
        after_grid=grid,
        thresholds=(0.0,),
    )[0]

    assert result.change.common_valid_pixels == 5
    assert result.change.persistent_water_pixels == 2
    assert result.change.gained_water_pixels == 1
    assert result.change.lost_water_pixels == 1
    assert result.change.net_change_km2 == pytest.approx(0.0)
    assert result.water_iou == pytest.approx(0.5)


def test_threshold_changes_classification(observations):
    before, after = observations
    grid = make_grid()

    results = evaluate_thresholds(
        before,
        after,
        before_grid=grid,
        after_grid=grid,
        thresholds=(-0.15, 0.0, 0.25),
    )

    assert results[0].change.gained_water_pixels == 1
    assert results[0].change.lost_water_pixels == 0

    assert results[1].change.gained_water_pixels == 1
    assert results[1].change.lost_water_pixels == 1

    assert results[2].change.gained_water_pixels == 0
    assert results[2].change.lost_water_pixels == 1


def test_common_support_remains_fixed(observations):
    before, after = observations
    grid = make_grid()

    results = evaluate_thresholds(
        before,
        after,
        before_grid=grid,
        after_grid=grid,
    )

    assert len(results) == 5

    assert all(result.change.common_valid_pixels == 5 for result in results)


def test_empty_water_union(observations):
    before, after = observations
    grid = make_grid()

    result = evaluate_thresholds(
        before,
        after,
        before_grid=grid,
        after_grid=grid,
        thresholds=(1.0,),
    )[0]

    assert result.water_iou is None


@pytest.mark.parametrize(
    "thresholds",
    [
        (),
        (-1.1,),
        (1.1,),
        (float("nan"),),
        (float("inf"),),
        (0.0, 0.0),
    ],
)
def test_invalid_thresholds(observations, thresholds):
    before, after = observations
    grid = make_grid()

    with pytest.raises(ValueError):
        evaluate_thresholds(
            before,
            after,
            before_grid=grid,
            after_grid=grid,
            thresholds=thresholds,
        )
