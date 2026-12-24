from datetime import UTC, date, datetime
from unittest.mock import Mock

import pytest
from pystac import Asset, Item

from telluris.catalog import (
    COLLECTION,
    STAC_URL,
    CatalogError,
    SearchRequest,
    discover_observations,
)


@pytest.fixture
def request_params() -> SearchRequest:
    return SearchRequest(
        bbox=(-90.3, 38.5, -89.8, 38.9),
        start_date=date(2024, 5, 1),
        end_date=date(2024, 5, 31),
        max_items=5,
    )


def test_discover_observations(monkeypatch, request_params):
    item = Item(
        id="sentinel-test-001",
        geometry=None,
        bbox=None,
        datetime=datetime(2024, 5, 10, 16, 0, tzinfo=UTC),
        properties={"eo:cloud_cover": 12.5},
        collection=COLLECTION,
    )

    item.add_asset(
        "green",
        Asset(href="https://example.test/green.tif"),
    )

    item.add_asset(
        "nir",
        Asset(href="https://example.test/nir.tif"),
    )

    client = Mock()
    client.search.return_value.items.return_value = iter([item])
    opener = Mock(return_value=client)

    monkeypatch.setattr("telluris.catalog.Client.open", opener)

    observations = discover_observations(request_params)

    assert len(observations) == 1

    observation = observations[0]

    assert observation.item_id == "sentinel-test-001"
    assert observation.collection == COLLECTION
    assert observation.cloud_cover == 12.5
    assert observation.asset_keys == ("green", "nir")

    opener.assert_called_once_with(STAC_URL, timeout=30)

    client.search.assert_called_once_with(
        collections=[COLLECTION],
        bbox=[-90.3, 38.5, -89.8, 38.9],
        datetime="2024-05-01/2024-05-31",
        max_items=5,
    )


def test_empty_results(monkeypatch, request_params):
    client = Mock()
    client.search.return_value.items.return_value = iter([])

    monkeypatch.setattr(
        "telluris.catalog.Client.open",
        Mock(return_value=client),
    )

    assert discover_observations(request_params) == ()


def test_catalog_failure(monkeypatch, request_params):
    monkeypatch.setattr(
        "telluris.catalog.Client.open",
        Mock(side_effect=RuntimeError("Connection failed")),
    )

    with pytest.raises(CatalogError):
        discover_observations(request_params)


@pytest.mark.parametrize(
    "bbox",
    [
        (10, 20, -10, 30),
        (-90, 40, -80, 30),
        (-190, 30, -80, 40),
        (-90, 30, -80, 100),
        (float("nan"), 30, -80, 40),
    ],
)
def test_invalid_bbox(bbox):
    with pytest.raises(ValueError):
        SearchRequest(
            bbox=bbox,
            start_date=date(2024, 5, 1),
            end_date=date(2024, 5, 31),
        )


def test_invalid_date_range():
    with pytest.raises(ValueError):
        SearchRequest(
            bbox=(-90.3, 38.5, -89.8, 38.9),
            start_date=date(2024, 5, 31),
            end_date=date(2024, 5, 1),
        )


@pytest.mark.parametrize("max_items", [0, -1, 101])
def test_invalid_max_items(max_items):
    with pytest.raises(ValueError):
        SearchRequest(
            bbox=(-90.3, 38.5, -89.8, 38.9),
            start_date=date(2024, 5, 1),
            end_date=date(2024, 5, 31),
            max_items=max_items,
        )
