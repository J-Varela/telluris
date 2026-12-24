from datetime import UTC, datetime

import pytest

from telluris.catalog import Observation
from telluris.quality import assess_observations


def make_observation(
    item_id: str,
    cloud_cover: float | None,
    assets: tuple[str, ...] = ("green", "nir", "scl"),
) -> Observation:
    return Observation(
        item_id=item_id,
        collection="sentinel-2-l2a",
        observed_at=datetime(2024, 5, 27, tzinfo=UTC),
        cloud_cover=cloud_cover,
        asset_keys=assets,
    )


def test_filter_and_rank_observations():
    observations = (
        make_observation("cloudy", 65.0),
        make_observation("acceptable", 20.0),
        make_observation("clear", 2.0),
        make_observation("mostly-clear", 7.0),
    )

    result = assess_observations(observations)

    assert [item.item_id for item in result.accepted] == [
        "clear",
        "mostly-clear",
        "acceptable",
    ]

    assert len(result.rejected) == 1
    assert result.rejected[0].observation.item_id == "cloudy"

    assert result.rejected[0].reasons == ("cloud_cover_above_threshold",)


def test_missing_cloud_coverage():
    result = assess_observations([make_observation("unknown", None)])

    assert not result.accepted
    assert result.rejected[0].reasons == ("missing_cloud_cover",)


def test_missing_required_assets():
    result = assess_observations([make_observation("incomplete", 5.0, ("green",))])

    assert not result.accepted
    assert result.rejected[0].reasons == ("missing_assets:nir,scl",)


def test_multiple_rejection_reasons():
    result = assess_observations([make_observation("poor-quality", 80.0, ("green",))])

    assert result.rejected[0].reasons == (
        "cloud_cover_above_threshold",
        "missing_assets:nir,scl",
    )


@pytest.mark.parametrize(
    "cloud_cover",
    [float("nan"), float("inf"), -1.0, 101.0],
)
def test_invalid_cloud_metadata(cloud_cover):
    result = assess_observations([make_observation("invalid", cloud_cover)])

    assert not result.accepted
    assert result.rejected[0].reasons == ("invalid_cloud_cover",)


@pytest.mark.parametrize(
    "threshold",
    [float("nan"), -1.0, 101.0],
)
def test_invalid_cloud_threshold(threshold):
    with pytest.raises(ValueError):
        assess_observations([], max_cloud_cover=threshold)


def test_empty_observations():
    result = assess_observations([])

    assert result.accepted == ()
    assert result.rejected == ()
