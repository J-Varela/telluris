from collections.abc import Iterable
from dataclasses import dataclass
from math import isfinite

from telluris.catalog import Observation

REQUIRED_ASSETS = frozenset({"green", "nir", "scl"})


@dataclass(frozen=True, slots=True)
class RejectedObservation:
    observation: Observation
    reasons: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class QualityResult:
    accepted: tuple[Observation, ...]
    rejected: tuple[RejectedObservation, ...]


def assess_observations(
    observations: Iterable[Observation],
    *,
    max_cloud_cover: float = 20.0,
) -> QualityResult:
    """Filter and rank candidate observations."""

    if not isfinite(max_cloud_cover) or not 0 <= max_cloud_cover <= 100:
        raise ValueError("Cloud threshold must be between 0 and 100")

    accepted: list[Observation] = []
    rejected: list[RejectedObservation] = []

    for observation in observations:
        reasons: list[str] = []
        cloud_cover = observation.cloud_cover

        if cloud_cover is None:
            reasons.append("missing_cloud_cover")

        elif not isfinite(cloud_cover) or not 0 <= cloud_cover <= 100:
            reasons.append("invalid_cloud_cover")

        elif cloud_cover > max_cloud_cover:
            reasons.append("cloud_cover_above_threshold")

        missing_assets = REQUIRED_ASSETS.difference(observation.asset_keys)

        if missing_assets:
            reasons.append(f"missing_assets:{','.join(sorted(missing_assets))}")

        if reasons:
            rejected.append(
                RejectedObservation(
                    observation=observation,
                    reasons=tuple(reasons),
                )
            )
        else:
            accepted.append(observation)

    accepted.sort(
        key=lambda observation: (
            observation.cloud_cover
            if observation.cloud_cover is not None
            else float("inf"),
            observation.item_id,
        )
    )

    return QualityResult(
        accepted=tuple(accepted),
        rejected=tuple(rejected),
    )
