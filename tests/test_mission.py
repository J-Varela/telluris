from datetime import UTC, date, datetime
from unittest.mock import Mock

import numpy as np
import pytest
from rasterio.crs import CRS
from rasterio.transform import from_origin

from telluris.agent import Decision
from telluris.catalog import Observation, SearchRequest
from telluris.mission import SceneBands, run_water_mission
from telluris.raster import RasterWindow
from telluris.water import BandCalibration


@pytest.fixture
def search_request():
    return SearchRequest(
        bbox=(-90.20, 38.60, -90.16, 38.64),
        start_date=date(2024, 5, 1),
        end_date=date(2024, 5, 31),
        max_items=5,
    )


def make_window(values, source):
    return RasterWindow(
        source=source,
        values=np.ma.array(values),
        transform=from_origin(0, 20, 10, 10),
        crs=CRS.from_epsg(32615),
        nodata=None,
        source_scale=1.0,
        source_offset=0.0,
    )


def test_mission_executes_selected_observation(search_request):
    observation = Observation(
        item_id="scene-001",
        collection="sentinel-2-l2a",
        observed_at=datetime(2024, 5, 27, tzinfo=UTC),
        cloud_cover=2.0,
        asset_keys=("green", "nir", "scl"),
    )

    bands = SceneBands(
        green=make_window(
            [[2000, 1000], [1000, 500]],
            "green",
        ),
        nir=make_window(
            [[1000, 2000], [1000, 1000]],
            "nir",
        ),
        scl=make_window(
            [[6, 4], [5, 8]],
            "scl",
        ),
    )

    loader = Mock(return_value=bands)

    result = run_water_mission(
        search_request,
        objective="Analyze surface water",
        planner=Mock(
            return_value=Decision(
                action="select",
                item_id="scene-001",
                reason="Low cloud coverage",
            )
        ),
        calibrations=(
            BandCalibration(0.0001, 0.0),
            BandCalibration(0.0001, -0.1),
        ),
        discover=Mock(return_value=(observation,)),
        load_bands=loader,
    )

    assert result.selection.status == "selected"
    assert len(result.summaries) == 2

    primary, alternative = result.summaries

    assert primary.valid_pixels == 3
    assert primary.water_pixels == 1
    assert primary.projected_water_area_km2 == pytest.approx(0.0001)

    assert alternative.valid_pixels == 2
    assert alternative.water_pixels == 1

    loader.assert_called_once_with(
        observation,
        search_request.bbox,
    )


def test_mission_does_not_analyze_without_selection(search_request):
    loader = Mock()

    result = run_water_mission(
        search_request,
        objective="Analyze surface water",
        planner=Mock(
            return_value=Decision(
                action="stop",
                reason="No suitable observations",
            )
        ),
        calibrations=(BandCalibration(0.0001, 0.0),),
        discover=Mock(return_value=()),
        load_bands=loader,
    )

    assert result.selection.status == "stopped"
    assert result.summaries == ()

    loader.assert_not_called()


def test_mission_requires_calibration(search_request):
    with pytest.raises(ValueError, match="calibration scenarios"):
        run_water_mission(
            search_request,
            objective="Analyze surface water",
            planner=Mock(),
            calibrations=(),
        )
