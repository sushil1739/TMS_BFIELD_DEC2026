# DUNE TMS Magnetic-Field Mapper

> **December 2026 update:** The current 30/40/50 kA source-derived gridded mapper workflow is documented in [Current December 2026 mapper workflow](docs/CURRENT_DEC2026_MAPPER_WORKFLOW.md). The older scripts and figures below are historical research references. The current field is **not yet certified for edep-sim**.


## Overview

This project develops a three-dimensional magnetic-field mapper
for the DUNE Muon Spectrometer (TMS).

The TMS uses magnetized steel plates to measure muon trajectories,
momentum, and charge. Accurate simulation requires a realistic,
spatially varying magnetic field.

This repository focuses on reconstructing and validating the
magnetic field before integrating it into detector simulation.

## Magnetic-Field Datasets

Three excitation settings are investigated:

- 30 kA
- 40 kA
- 50 kA

The source data is supplied in two formats:

| Format | Contents | Purpose |
|---|---|---|
| FLD | X, Y, Z, Bx, By, Bz | 3D vector-field reconstruction |
| CSV | Distance, magnetic-field magnitude | Longitudinal field analysis |

Each excitation dataset contains 160 FLD files covering
80 longitudinal plate positions and two transverse regions.

## TMS Longitudinal Geometry

| Plate type | Number | Thickness | Pitch | Air gap |
|---|---:|---:|---:|---:|
| Thin | 34 | 15 mm | 65 mm | 50 mm |
| Thick | 22 | 40 mm | 90 mm | 50 mm |
| Double-thick | 24 | 80 mm | 130 mm | 50 mm |

Total stack length: 7260 mm.

The newer 40 kA FLD dataset has been checked against the
baseline longitudinal geometry.

Full 3D GDML alignment remains to be verified.

## Finite-Element Structure

The FLD records are grouped into 10-node tetrahedral elements:

- Four vertex nodes
- Six edge-midpoint nodes

A geometric audit of 2574 elements across six representative
40 kA files found zero midpoint-consistency failures.

Some identical XYZ coordinates have different element-associated
magnetic-field vectors.

The appropriate interpolation method remains under investigation.

## Representative Magnetic Field

Longitudinal representative-field profiles are calculated
from CSV and FLD datasets.

For each plate, a mean magnetic-field magnitude is estimated.

A 400 mm moving longitudinal window combines plate values
using weights proportional to the steel thickness inside
that window. Air gaps are excluded from the average.

The three steel regions are:

- Thin: 0–2160 mm
- Thick: 2210–4140 mm
- Double-thick: 4190–7260 mm

The CSV estimates use samples along supplied paths.

The FLD estimates use provisional finite-element volume
integration and are not yet physically validated.

These analyses will be repeated using the completed mapper.

## Repository Organization

- mapper_code/ : Mapping implementation and validation tests
- scripts/     : Dataset audits, prototypes, and analyses
- notebooks/   : Research and validation notebooks
- docs/        : Documentation and script inventory
- plots/       : Generated visualizations
- inputs/      : Original datasets (excluded from Git)
- output/      : Generated mapper data (excluded from Git)
- incoming/    : Original incoming archives (excluded from Git)

## Current Canonical Representative-Field Script

scripts/tms_brep_region_means_v3.py

Generate the CSV representative-field plot:

    python scripts/tms_brep_region_means_v3.py --mode csv

Generate the provisional FLD representative-field plot:

    python scripts/tms_brep_region_means_v3.py --mode fld

Run with the project's Python virtual environment and required
scientific Python dependencies installed.

## Development Roadmap

1. Complete dataset and geometry validation.
2. Validate finite-element magnetic-field interpolation.
3. Construct 3D maps for 30, 40, and 50 kA.
4. Validate Bx, By, Bz, field magnitude, and polarity.
5. Compare mapped fields with source-data reference profiles.
6. Prepare GDML integration and detector-simulation studies.

## Project Status

Active research and development — December 2026.

The longitudinal geometry and representative-field analysis
have been investigated.

The final 3D magnetic-field mapper is not yet physically validated.

## Data Availability

Original magnetic-field datasets are not distributed in this
repository pending review of data-sharing permissions.
