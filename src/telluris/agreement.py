from dataclasses import dataclass

import numpy as np

from telluris.raster import RasterWindow
from telluris.water import VALID_SCL_CLASSES, align_scl

SCL_WATER_CLASS = 6


@dataclass(frozen=True, slots=True)
class MaskAgreement:
    total_pixels: int
    common_valid_pixels: int
    both_water: int
    both_nonwater: int
    candidate_only: int
    reference_only: int

    @property
    def common_valid_fraction(self) -> float:
        return self.common_valid_pixels / self.total_pixels

    @property
    def agreement_fraction(self) -> float:
        return (self.both_water + self.both_nonwater) / self.common_valid_pixels

    @property
    def water_iou(self) -> float | None:
        union = self.both_water + self.candidate_only + self.reference_only

        return self.both_water / union if union else None

    @property
    def candidate_water_pixels(self) -> int:
        return self.both_water + self.candidate_only

    @property
    def reference_water_pixels(self) -> int:
        return self.both_water + self.reference_only


def scl_water_mask(
    scl: RasterWindow,
    target: RasterWindow,
) -> np.ma.MaskedArray:
    """Construct a masked binary water classification from SCL."""

    aligned = align_scl(scl, target)

    valid = np.isin(
        aligned,
        VALID_SCL_CLASSES,
    )

    return np.ma.array(
        aligned == SCL_WATER_CLASS,
        mask=~valid,
    )


def compare_masks(
    candidate: np.ma.MaskedArray,
    reference: np.ma.MaskedArray,
) -> MaskAgreement:
    """Compare binary masks on an already aligned spatial grid."""

    if candidate.shape != reference.shape:
        raise ValueError("Classification masks must have matching shapes")

    if candidate.dtype.kind != "b" or reference.dtype.kind != "b":
        raise ValueError("Classification masks must be boolean")

    common = ~np.ma.getmaskarray(candidate) & ~np.ma.getmaskarray(reference)

    valid_pixels = int(np.count_nonzero(common))

    if valid_pixels == 0:
        raise ValueError("No common valid pixels")

    candidate_valid = np.ma.getdata(candidate)[common]
    reference_valid = np.ma.getdata(reference)[common]

    return MaskAgreement(
        total_pixels=candidate.size,
        common_valid_pixels=valid_pixels,
        both_water=int(np.count_nonzero(candidate_valid & reference_valid)),
        both_nonwater=int(np.count_nonzero(~candidate_valid & ~reference_valid)),
        candidate_only=int(np.count_nonzero(candidate_valid & ~reference_valid)),
        reference_only=int(np.count_nonzero(~candidate_valid & reference_valid)),
    )
