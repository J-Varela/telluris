import numpy as np
import pytest
from rasterio.crs import CRS
from rasterio.transform import from_origin

from telluris.change import compare_water
from telluris.raster import RasterWindow
from telluris.water import WaterResult


def make_grid(x_offset=0, epsg=32615):
    return RasterWindow(
        source="synthetic",
        values=np.ma.array(np.zeros((2, 3))),
        transform=from_origin(x_offset, 20, 10, 10),
        crs=CRS.from_epsg(epsg),
        nodata=None,
        source_scale=1.0,
        source_offset=0.0,
    )


def make_water(values, mask=False):
    water = np.ma.array(
        values,
        dtype=bool,
        mask=mask,
    )

    return WaterResult(
        ndwi=water.astype(float),
        water_mask=water,
    )


def test_common_support_change_detection():
    before = make_water(
        [[True, False, True], [False, True, False]],
        mask=[[False, False, False], [False, True, False]],
    )

    after = make_water(
        [[True, True, False], [False, False, True]],
        mask=[[False, False, False], [False, False, True]],
    )

    result = compare_water(
        before,
        after,
        before_grid=make_grid(),
        after_grid=make_grid(),
    )

    assert result.total_pixels == 6
    assert result.common_valid_pixels == 4
    assert result.excluded_pixels == 2

    assert result.persistent_water_pixels == 1
    assert result.persistent_nonwater_pixels == 1
    assert result.gained_water_pixels == 1
    assert result.lost_water_pixels == 1

    assert result.net_change_km2 == pytest.approx(0.0)


def test_net_water_gain():
    before = make_water([[False, False, True], [False, False, False]])

    after = make_water([[True, True, True], [False, False, False]])

    result = compare_water(
        before,
        after,
        before_grid=make_grid(),
        after_grid=make_grid(),
    )

    assert result.gained_water_pixels == 2
    assert result.lost_water_pixels == 0
    assert result.net_change_km2 == pytest.approx(0.0002)


def test_mismatched_temporal_grids():
    water = make_water(np.zeros((2, 3)))

    with pytest.raises(ValueError, match="grids must match"):
        compare_water(
            water,
            water,
            before_grid=make_grid(),
            after_grid=make_grid(x_offset=10),
        )


def test_no_common_valid_pixels():
    water = make_water(
        np.zeros((2, 3)),
        mask=True,
    )

    with pytest.raises(ValueError, match="No common valid pixels"):
        compare_water(
            water,
            water,
            before_grid=make_grid(),
            after_grid=make_grid(),
        )


def test_geographic_grid_rejected():
    water = make_water(np.zeros((2, 3)))

    with pytest.raises(ValueError, match="Projected"):
        compare_water(
            water,
            water,
            before_grid=make_grid(epsg=4326),
            after_grid=make_grid(epsg=4326),
        )
