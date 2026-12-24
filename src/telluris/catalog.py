from dataclasses import dataclass
from datetime import date, datetime
from math import isfinite

from pystac import Item
from pystac_client import Client

STAC_URL = "https://earth-search.aws.element84.com/v1"
COLLECTION = "sentinel-2-l2a"


class CatalogError(RuntimeError):
    """Raised when satellite observation discovery fails."""


@dataclass(frozen=True, slots=True)
class SearchRequest:
    bbox: tuple[float, float, float, float]
    start_date: date
    end_date: date
    max_items: int = 20

    def __post_init__(self) -> None:
        west, south, east, north = self.bbox

        if not all(isfinite(value) for value in self.bbox):
            raise ValueError("Bounding box must contain finite coordinates")

        if not -180 <= west < east <= 180:
            raise ValueError("Invalid longitude bounds")

        if not -90 <= south < north <= 90:
            raise ValueError("Invalid latitude bounds")

        if self.start_date > self.end_date:
            raise ValueError("Start date must not exceed end date")

        if not 1 <= self.max_items <= 100:
            raise ValueError("max_items must be between 1 and 100")


@dataclass(frozen=True, slots=True)
class Observation:
    item_id: str
    collection: str
    observed_at: datetime
    cloud_cover: float | None
    asset_keys: tuple[str, ...]


def _to_observation(item: Item) -> Observation:
    observed_at = item.datetime

    if observed_at is None:
        raise CatalogError(f"Observation {item.id} has no acquisition timestamp")

    if item.collection_id is None:
        raise CatalogError(f"Observation {item.id} has no collection identifier")

    cloud_cover = item.properties.get("eo:cloud_cover")

    if cloud_cover is not None:
        cloud_cover = float(cloud_cover)

        if not isfinite(cloud_cover) or not 0 <= cloud_cover <= 100:
            raise CatalogError(f"Observation {item.id} has invalid cloud coverage")

    return Observation(
        item_id=item.id,
        collection=item.collection_id,
        observed_at=observed_at,
        cloud_cover=cloud_cover,
        asset_keys=tuple(sorted(item.assets)),
    )


def discover_observations(
    request: SearchRequest,
) -> tuple[Observation, ...]:
    """Discover Sentinel-2 observations without downloading imagery."""

    try:
        client = Client.open(STAC_URL, timeout=30)

        search = client.search(
            collections=[COLLECTION],
            bbox=list(request.bbox),
            datetime=(
                f"{request.start_date.isoformat()}/{request.end_date.isoformat()}"
            ),
            max_items=request.max_items,
        )

        return tuple(_to_observation(item) for item in search.items())

    except CatalogError:
        raise
    except Exception as exc:
        raise CatalogError("Satellite observation discovery failed") from exc
