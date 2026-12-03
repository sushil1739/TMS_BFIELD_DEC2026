# Marco's Magnetic-Field Data — Format and Geometry

## Dataset Overview

Excitation settings:
- 30 kA
- 40 kA
- 50 kA

Each current dataset contains 160 FLD files:
80 longitudinal positions, each with Plate1 and Plate2.

Total: 480 FLD files.

## CSV Format

Columns:

    Distance [meter],Mag_B [tesla]

Three supplied CSV profiles:

- 30kA_400mm_comb6.csv
- 40kA_400mm_comb1.csv
- 50kA_400mm_comb8.csv

Each CSV contains:
- 500 numerical samples
- Distance range: 0 to 7.26 m
- Sampling interval: approximately 14.549 mm
- Magnetic-field magnitude, not vector components

The precise meaning of 400mm and the comb identifiers
has not been established.

## FLD Format

Each numerical record contains:

    X Y Z Bx By Bz

Source spatial coordinates are interpreted as meters.
Magnetic-field components are interpreted as tesla;
the FLD header itself does not explicitly label field units.

Each element is represented by 10 records.

Geometric structure:
- Four tetrahedral vertices
- Six edge midpoints

Zero-based vertex row indices:

    0, 4, 7, 9

Zero-based edge-midpoint row indices:

    1, 2, 3, 5, 6, 8

A structural audit of six representative 40 kA files
examined 2574 elements and found zero midpoint failures.

## Longitudinal Geometry

| Region | Plates | Thickness | Pitch | Air gap |
|---|---:|---:|---:|---:|
| Thin | 34 | 15 mm | 65 mm | 50 mm |
| Thick | 22 | 40 mm | 90 mm | 50 mm |
| Double-thick | 24 | 80 mm | 130 mm | 50 mm |

Total stack length: 7260 mm.

These spacings were verified from the newer 40 kA FLD data.

## Important Unresolved Issue

Identical XYZ coordinates can appear in different element
records with substantially different magnetic-field vectors.

Therefore, the FLD values must not automatically be treated
as independent samples of a single continuous vector field.

Quadratic element-aware interpolation requires validation.

## Representative-Field Definition

First estimate the mean field magnitude for each steel plate.

CSV:
Mean of available magnitude samples within the plate.

FLD:
Provisional finite-element volume-weighted estimate.

Then apply a 400 mm longitudinal moving window, weighting
each plate by its steel-thickness overlap within the window.

Exclude air gaps from the weighting denominator.

Region-divider positions:
- Thin to thick: 2185 mm
- Thick to double-thick: 4165 mm

This definition will also be applied to the validated mapper
for future comparison.

## Validation Status

Verified:
- CSV numerical structure and longitudinal sampling range
- 40 kA longitudinal plate geometry
- Six representative FLD tetrahedral geometries

Not yet verified:
- Full 30/50 kA source geometry
- Exact CSV transverse sampling paths
- Complete GDML/source coordinate alignment
- Correct interpretation of element-associated B vectors
- Physical accuracy of the final 3D mapper
