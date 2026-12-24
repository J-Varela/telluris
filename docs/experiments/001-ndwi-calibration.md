# Experiment 001: NDWI Calibration Sensitivity

## Objective

Investigate how alternative reflectance calibration assumptions
affect surface water detection.

## Observation

- Provider: Element 84 Earth Search
- Collection: sentinel-2-l2a
- Item: S2A_15SYC_20240527_0_L2A
- Acquisition date: 2024-05-27
- CRS: EPSG:32615
- Spatial resolution: 10 m
- Total pixels: 165528

## Results

| Metric | Offset 0.0 | Offset -0.1 |
|---|---:|---:|
| Valid pixels | 162372 | 86092 |
| Candidate water pixels | 13565 | 6734 |
| Candidate water area (km²) | 1.3565 | 0.6734 |

Common valid pixels: 86092
Classification disagreements: 0
Classification agreement: 100%

## Finding

The discrepancy in candidate water area is explained by
differences in pixel eligibility rather than classification
disagreements on common valid pixels.

## Limitations

- Calibration remains independently unverified.
- The NDWI threshold is preliminary.
- SCL is not independent ground truth.
- Results represent one geographic region and acquisition date.

## Reproduction

MPLBACKEND=Agg uv run python experiments/ndwi_calibration_study.py