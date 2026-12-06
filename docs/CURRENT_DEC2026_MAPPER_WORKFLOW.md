# December 2026 TMS magnetic-field mapper — current workflow

This is the **current source-code handoff** for the December 2026 Marco finite-element field datasets. The repository also contains earlier work in `mapper_code/` and `scripts/`; those files are preserved as historical research, **not the current production map**.

## Source datasets (not committed)
- Original files live locally in `inputs/{30,40,50}kA/` (80 plates x 2 FLD files per excitation).
- Original FLD exports and generated arrays are deliberately **excluded from Git**. Do not upload them without data-sharing clearance.
- Run scripts from the `TMS_BFIELD_DEC2026` project root, using `./.venv/bin/python`.

## Build (code preserved; existing outputs should not be overwritten)

| Purpose | Script |
| --- | --- |
| 40 kA source-quarter and provisional full-field grids | `scripts/build_40ka_dualgrid_v1.py` |
| 30 and 50 kA grids | `scripts/build_tms_30_50ka_100mm.py` |
| Copy-on-write Y=0 source-boundary correction | `scripts/build_y0_fixed_candidate_v2.py` |
| Boundary-repair dependencies | `scripts/audit_mapper_source_only_v1.py`, `scripts/audit_y0_full_40ka_v3.py` |

The current **analysis mapper arrays** on the original Mac are located at:

- `output/30kA/element_100mm_v1/mapper_100x100x5mm_y0_fixed_v2/`
- `output/40kA/dualgrid_element_v1/mapper_100x100x5mm_y0_fixed_v2/`
- `output/50kA/element_100mm_v1/mapper_100x100x5mm_y0_fixed_v2/`

Use `quarter_source/` for source-quarter analysis; `full_gdml_candidate/` is **provisional and NOT certified for edep-sim**. The older `output/{current}kA/FINAL_MAPPERS/*.txt` exports predate the Y=0 repair and must **not** be distributed as final maps.

## Read-only validation and plots

- `scripts/verify_y0_v2_candidate_independent.py` — verify Y=0 repair and unchanged other nodes
- `scripts/audit_signed_field_v2_three_currents.py` — sampled sign/parity checks (internal consistency only)
- `scripts/compare_brep_v1_v2_raw_v3.py` — regional raw FEM vs gridded field averages
- `scripts/compare_exact_raw_v2_grid_lines_v1.py` — exact-coordinate comparison on four X/Y lines; requires `scripts/validate_marco_four_polylines_new_v2.py`
- `scripts/plot_raw_vs_mapper_clean_regions.py` — four-panel 400 mm steel-only profile overlay, simplified labels
- `scripts/audit_fem_shared_faces_v1.py`, `scripts/audit_fem_nodal_projection_sensitivity_v1.py`, `scripts/audit_fem_divergence_vs_projection_v1.py` — unresolved FEM source diagnostics; **diagnostic, not corrections**

To reproduce the final clean plot **without modifying maps**, choose a new output folder:

```bash
./.venv/bin/python scripts/compare_exact_raw_v2_grid_lines_v1.py --out-dir plots/RAW_MAPPER_VALIDATION_RECHECK
./.venv/bin/python scripts/plot_raw_vs_mapper_clean_regions.py --csv plots/RAW_MAPPER_VALIDATION_RECHECK/same_xyz_raw_vs_v2.csv --out-dir plots/RAW_DATA_VS_MAPPER_400MM_REGIONS_RECHECK
```

These scripts refuse to overwrite some existing outputs. Reuse existing results or choose a fresh output path for a new run.

## Reproduced results (as reported on 6 Dec 2026)

At selected **on-grid** coordinates `(x,y)=(900,0),(900,900),(2800,0),(2800,900)` mm and 662 steel-center Z samples per line:

- Raw `.fld` vs mapper field magnitudes: **7,941 / 7,944 matched** across 30/40/50 kA; 3 source-ambiguous points excluded; line RMSE approximately `3.3e-8` to `3.6e-8 T`.
- 400 mm steel-only profiles: 30 kA `2648` paired, RMSE `4.871e-9 T`; 40 kA `2611` paired, RMSE `5.990e-9 T`; 50 kA `2597` paired, RMSE `6.780e-9 T`.
- The expected GDML-baseline transverse `By` sign pattern `+ - - +` was confirmed in sampled areas, **but the full-field reflection convention is not independently certified**.

These are **same-source numerical checks**; the mapper was constructed from the same FEM data. Agreement does not independently validate the physical Maxwell model.

## Remaining blockers before detector simulation

1. Off-grid interpolation accuracy for the **full vector**, not only `|B|` at stored grid nodes.
2. Element-face disagreements and nonzero reconstructed divergence in the original `.fld` data.
3. Undefined air gaps and boundary points; a simulation field reader needs a justified policy.
4. Independent full-detector polarity/reflection and GDML spatial alignment.
5. Reproduce Tracy's muon-transport and reconstruction studies after these issues are resolved.

**Handoff status:** appropriate for Tracy's technical review and source-consistency studies; **not production-ready for edep-sim**.
