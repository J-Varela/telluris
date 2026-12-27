# Telluris

**Autonomous Earth Observation and Geospatial Scientific Computing**

Telluris is an experimental Python framework for reproducible
Earth observation investigations. It combines satellite data
discovery, geospatial computation, constrained AI planning,
and scientific validation to investigate environmental phenomena.

## Capabilities

- Sentinel-2 observation discovery through STAC catalogs
- Observation quality assessment and selection
- Bounded geospatial raster acquisition
- Masked Normalized Difference Water Index (NDWI) analysis
- Temporal surface water change detection
- Threshold sensitivity analysis
- Scene classification agreement analysis
- USGS hydrological observation acquisition
- Local LLM-assisted observation planning
- Reusable scientific investigation workflows

## Scientific Approach

Telluris separates observation selection, numerical computation,
and scientific validation into distinct components.

The language model assists with constrained observation planning.
Geospatial calculations and classification metrics are performed
by deterministic numerical methods.

The framework emphasizes reproducibility, explicit assumptions,
uncertainty, and comparison against external observations.

## Initial Investigation

The initial research focuses on surface water analysis along
the Mississippi River using Sentinel-2 observations.

An investigation of reflectance calibration sensitivity
produced the following results:

| Metric | Offset 0.0 | Offset -0.1 |
|---|---:|---:|
| Valid pixels | 162,372 | 86,092 |
| Candidate water pixels | 13,565 | 6,734 |
| Candidate water area (km²) | 1.3565 | 0.6734 |

On 86,092 common valid pixels, classification agreement
was 100%.

These results demonstrate the importance of pixel eligibility
and common-support analysis when interpreting estimated
surface water area.

They do not independently establish the correct calibration.

![Sentinel-2 surface water calibration sensitivity study](docs/figures/ndwi_calibration_study.png)

*Figure 1. Mississippi River surface water classification, May 27, 2024.
Differences in estimated water area reflect alternative calibration
and pixel eligibility assumptions applied to the same acquisition,
not physical changes in river extent. Contains modified Copernicus
Sentinel data 2024.*

See [Experiment 001](docs/experiments/001-ndwi-calibration.md)
for the methodology and limitations.

## Installation

Requirements:

- Python 3.12 or newer
- uv
- Internet access for remote observation acquisition
- Ollama for LLM-assisted planning experiments

From the repository root:

    uv sync --locked

## Reproduce an Experiment

Run the NDWI calibration sensitivity study:

    MPLBACKEND=Agg uv run python experiments/ndwi_calibration_study.py

Generated experimental artifacts are stored in the `outputs/`
directory.

## Development

Run automated tests:

    uv run pytest -q

Check code quality:

    uv run ruff check .
    uv run ruff format --check .

## Repository Structure

- `src/telluris/` — Reusable scientific computing components
- `experiments/` — Reproducible investigations
- `tests/` — Automated verification and regression tests
- `docs/` — Scientific methodology and experimental findings
- `outputs/` — Locally generated experimental artifacts

## Current Limitations

- Reflectance calibration requires further independent validation.
- NDWI classification is sensitive to threshold selection.
- Sentinel-2 scene classification is not independent ground truth.
- Satellite-derived water extent and river gauge measurements
  represent different physical quantities.
- Current investigations cover a limited geographic region
  and observation period.

Telluris is under active development and is not intended
as an operational environmental monitoring system.

## License

Released under the [MIT License](LICENSE).

## Author

Jonathan Varela
