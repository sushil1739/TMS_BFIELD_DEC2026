# TMS Magnetic-Field Mapper — Script Index

## Canonical Representative-Field Analysis

### scripts/tms_brep_region_means_v3.py
Status: CURRENT

Purpose:
- Calculate representative magnetic-field profiles from CSV and FLD.
- Apply a 400 mm moving longitudinal window.
- Weight by steel-thickness overlap.
- Exclude air gaps from the representative-field average.
- Show thin, thick and double-thick region boundaries.
- Report numerical representative fields for all three regions.

Commands:

    ./.venv/bin/python scripts/tms_brep_region_means_v3.py --mode csv

    ./.venv/bin/python scripts/tms_brep_region_means_v3.py --mode fld

Final outputs:

- plots/CSV_BREP_REGION_MEANS_V3_DEC2026.png
- plots/CSV_BREP_REGION_MEANS_V3_DEC2026.csv
- plots/FLD_BREP_REGION_MEANS_V3_PROVISIONAL_DEC2026.png
- plots/FLD_BREP_REGION_MEANS_V3_PROVISIONAL_DEC2026.csv

Important: FLD finite-element interpolation is not yet validated.

## Mapper Implementation

### mapper_code/tms_mapper/core.py
Existing magnetic-field mapper core.
Status: BASELINE — preserve.

### mapper_code/build_mapper.py
Main mapper command-line entry point.
Status: BASELINE — preserve.

### mapper_code/tms_mapper/edep.py
Mapper-file reading and validation utilities.
Status: BASELINE — preserve.

### scripts/build_plateaware_quarter_40kA.py
Plate-aware 40 kA quarter-map builder.
Status: EXPERIMENTAL — preserve.

### scripts/plateaware_80mm_prototype.py
Experimental plate-aware interpolation prototype.
Status: EXPERIMENTAL — preserve.

## Dataset Inspection

### scripts/audit_fld_structure.py
FLD structural inspection.

### scripts/audit_z_geometry_local.py
Longitudinal geometry audit.

### scripts/check_field_values.py
Source magnetic-field value inspection.

## Mapper Validation and Visualization

The following scripts are retained for review:

- mapper_code/compare_raw_vs_mapper.py
- mapper_code/mapper_masking.py
- mapper_code/mapper_same_slice_validation_plots.py
- mapper_code/plot_mapper.py
- mapper_code/representative_field.py
- mapper_code/validate_mapper.py
- mapper_code/validate_raw_vs_mapper.py
- mapper_code/validate_raw_vs_mapper_gdml.py

The raw-versus-mapper validation scripts must be compared
before consolidating their functionality.

## Automated Tests

All tests under mapper_code/tests/ are preserved.

They cover coordinate conventions, field parsing, reflection,
mapper formatting, GDML utilities and plotting behavior.

Test execution and results must be recorded separately.

## Superseded Representative-Field Scripts

Moved to the external project archive:

- tms_brep_thickness_weighted_dec2026.py
- tms_brep_region_boundaries_v2.py

These are not active analysis scripts.

## Development Rule

Maintain one canonical implementation for each validated task.

Keep baseline implementations until replacements are validated.

Archive obsolete experiments before deletion.

Never modify original source datasets.
