import numpy as np
import planetary_computer
from pystac_client import Client

from telluris.catalog import COLLECTION, STAC_URL
from telluris.raster import read_band_window

PC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"

ITEM_ID = "S2A_15SYC_20240527_0_L2A"
BBOX = (-90.20, 38.60, -90.16, 38.64)


def product_id(item):
    uri = item.properties.get("s2:product_uri")

    if not uri:
        return None

    return uri.rsplit("/", 1)[-1].removesuffix(".SAFE")


def acquisition_key(item) -> tuple[str, ...] | None:
    """Identify a matching acquisition without its product discriminator."""

    identifier = product_id(item)

    if identifier is None:
        return None

    parts = identifier.split("_")

    if len(parts) != 7:
        return None

    return tuple(parts[:-1])


def main() -> None:
    earth_client = Client.open(STAC_URL, timeout=30)
    pc_client = Client.open(PC_URL, timeout=30)

    earth_item = next(
        earth_client.search(
            collections=[COLLECTION],
            ids=[ITEM_ID],
            max_items=1,
        ).items(),
        None,
    )

    if earth_item is None:
        raise RuntimeError("Earth Search observation not found")

    earth_product = product_id(earth_item)

    print("Earth Search item:", earth_item.id)
    print("Earth Search product:", earth_product)
    print(
        "Processing baseline:",
        earth_item.properties.get("s2:processing_baseline"),
    )

    candidates = list(
        pc_client.search(
            collections=["sentinel-2-l2a"],
            bbox=BBOX,
            datetime="2024-05-27/2024-05-27",
            max_items=30,
        ).items()
    )

    print("\nPLANETARY COMPUTER CANDIDATES")

    for candidate in candidates:
        print(candidate.id)
        print("Product:", product_id(candidate))

    matches = [
        candidate
        for candidate in candidates
        if earth_product is not None and product_id(candidate) == earth_product
    ]

    match_type = "exact_product"

    if not matches:
        key = acquisition_key(earth_item)

        if key is None:
            raise RuntimeError("Invalid source product identifier")

        matches = [
            candidate for candidate in candidates if acquisition_key(candidate) == key
        ]

        match_type = "matching_acquisition"

    if len(matches) != 1:
        raise RuntimeError("Unable to identify exactly one comparable observation")

    pc_item = matches[0]

    print("\nMATCHED OBSERVATION")
    print("Match type:", match_type)
    print("Earth Search:", earth_item.id)
    print("Planetary Computer:", pc_item.id)

    if match_type != "exact_product":
        print("WARNING: Product discriminators differ. Comparison is exploratory.")

    for earth_key, pc_key in (
        ("green", "B03"),
        ("nir", "B08"),
    ):
        earth_asset = earth_item.assets[earth_key]
        pc_asset = pc_item.assets[pc_key]

        print(f"\nBAND: {pc_key}")
        print(
            "Earth Search metadata:",
            earth_asset.extra_fields.get("raster:bands"),
        )
        print(
            "Planetary Computer metadata:",
            pc_asset.extra_fields.get("raster:bands"),
        )

        earth = read_band_window(
            source=earth_asset.href,
            bbox=BBOX,
        )

        pc = read_band_window(
            source=planetary_computer.sign(pc_asset.href),
            bbox=BBOX,
        )

        if (
            earth.crs != pc.crs
            or earth.transform != pc.transform
            or earth.values.shape != pc.values.shape
        ):
            raise RuntimeError("Provider raster grids do not match")

        valid = ~np.ma.getmaskarray(earth.values) & ~np.ma.getmaskarray(pc.values)

        difference = (
            pc.values.data.astype(np.int64) - earth.values.data.astype(np.int64)
        )[valid]

        if difference.size == 0:
            raise RuntimeError("No common valid pixels")

        print("Common pixels:", difference.size)
        print("Median DN difference:", np.median(difference))

        print(
            "Difference percentiles:",
            np.percentile(difference, [1, 25, 50, 75, 99]),
        )

        print(f"Exactly equal: {np.mean(difference == 0):.4%}")

        print(
            f"Planetary Computer higher by 1000 DN: {np.mean(difference == 1000):.4%}"
        )


if __name__ == "__main__":
    main()
