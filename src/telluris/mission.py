from collections.abc import Callable
from dataclasses import dataclass

from pystac_client import Client

from telluris.agent import (
    AgentResult,
    Discover,
    Planner,
    run_observation_agent,
)
from telluris.catalog import (
    STAC_URL,
    CatalogError,
    Observation,
    SearchRequest,
    discover_observations,
)
from telluris.raster import RasterWindow, read_band_window
from telluris.water import BandCalibration, compute_ndwi


@dataclass(frozen=True, slots=True)
class SceneBands:
    green: RasterWindow
    nir: RasterWindow
    scl: RasterWindow
    stac_metadata: dict[str, object] | None = None


@dataclass(frozen=True, slots=True)
class WaterSummary:
    calibration: BandCalibration
    total_pixels: int
    valid_pixels: int
    water_pixels: int
    water_fraction: float | None
    projected_water_area_km2: float | None


@dataclass(frozen=True, slots=True)
class MissionResult:
    selection: AgentResult
    summaries: tuple[WaterSummary, ...]
    sources: tuple[str, ...] = ()
    crs: str | None = None
    shape: tuple[int, ...] = ()
    stac_metadata: dict[str, object] | None = None


def load_scene_bands(
    observation: Observation,
    bbox: tuple[float, float, float, float],
) -> SceneBands:
    """Retrieve the exact selected observation and spectral windows."""

    try:
        client = Client.open(STAC_URL, timeout=30)

        item = next(
            client.search(
                collections=[observation.collection],
                ids=[observation.item_id],
                max_items=1,
            ).items(),
            None,
        )

    except Exception as exc:
        raise CatalogError("Unable to retrieve selected observation") from exc

    if item is None or item.id != observation.item_id:
        raise CatalogError("Selected observation could not be retrieved")

    if (
        item.collection_id != observation.collection
        or item.datetime != observation.observed_at
    ):
        raise CatalogError("Selected observation metadata has changed")

    required = ("green", "nir", "scl")

    if not all(key in item.assets for key in required):
        raise CatalogError("Selected observation has incomplete assets")

    bands = {
        key: read_band_window(
            source=item.assets[key].href,
            bbox=bbox,
        )
        for key in required
    }

    metadata = {
        key: item.assets[key].extra_fields.get("raster:bands") for key in required
    }

    metadata["boa_offset_applied"] = item.properties.get(
        "earthsearch:boa_offset_applied"
    )

    metadata["processing_baseline"] = item.properties.get("s2:processing_baseline")

    return SceneBands(
        green=bands["green"],
        nir=bands["nir"],
        scl=bands["scl"],
        stac_metadata=metadata,
    )


BandLoader = Callable[
    [Observation, tuple[float, float, float, float]],
    SceneBands,
]


def run_water_mission(
    request: SearchRequest,
    *,
    objective: str,
    planner: Planner,
    calibrations: tuple[BandCalibration, ...],
    discover: Discover = discover_observations,
    load_bands: BandLoader = load_scene_bands,
) -> MissionResult:
    """Select an observation and execute preliminary water analysis."""

    if not 1 <= len(calibrations) <= 4:
        raise ValueError("Provide between 1 and 4 calibration scenarios")

    selection = run_observation_agent(
        request,
        objective=objective,
        planner=planner,
        discover=discover,
    )

    if selection.selected is None:
        return MissionResult(
            selection=selection,
            summaries=(),
        )

    bands = load_bands(selection.selected, request.bbox)

    pixel_area_m2 = None

    if bands.green.crs.is_projected:
        transform = bands.green.transform

        native_area = abs(transform.a * transform.e - transform.b * transform.d)

        _, factor = bands.green.crs.linear_units_factor

        pixel_area_m2 = native_area * factor**2

    summaries = []

    for calibration in calibrations:
        result = compute_ndwi(
            bands.green,
            bands.nir,
            bands.scl,
            green_calibration=calibration,
            nir_calibration=calibration,
        )

        area = None

        if pixel_area_m2 is not None:
            area = result.water_pixels * pixel_area_m2 / 1_000_000

        summaries.append(
            WaterSummary(
                calibration=calibration,
                total_pixels=bands.green.total_pixels,
                valid_pixels=result.valid_pixels,
                water_pixels=result.water_pixels,
                water_fraction=result.water_fraction,
                projected_water_area_km2=area,
            )
        )

    return MissionResult(
        selection=selection,
        summaries=tuple(summaries),
        sources=(
            bands.green.source,
            bands.nir.source,
            bands.scl.source,
        ),
        crs=bands.green.crs.to_string(),
        shape=bands.green.values.shape,
        stac_metadata=bands.stac_metadata,
    )
