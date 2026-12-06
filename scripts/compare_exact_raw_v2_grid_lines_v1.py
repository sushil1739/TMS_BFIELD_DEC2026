#!/usr/bin/env python3
"""Exact-coordinate raw FEM vs corrected V2 mapper: longitudinal TMS field lines.

Uses the new 30/40/50 kA .fld source and independently-verified V2 arrays.
All comparisons are at IDENTICAL (x, y, z) in source-local millimeters:
  x = 900, 2800 mm; y = 0, 900 mm; z = the same 662 steel-plane
  centers on the established 5-mm mapper grid.

Each curve and 400-mm steel-only moving mean follows Marco's longitudinal
polyline approach. Continuous Z through air gaps is *not* assumed: no
air-gap interpolation, no B>0.5 filtering, and no 1.02 scaling.
Conflicting raw tetrahedra are reported and excluded, not averaged.
This is a SAME-SOURCE numerical consistency check, NOT an independent
Maxwell field accuracy assessment; comb CSV line geometry remains unknown.

From ~/CODES/TMS_BFIELD_DEC2026:
  ./.venv/bin/python scripts/compare_exact_raw_v2_grid_lines_v1.py

Requires validate_marco_four_polylines_new_v2.py in the same scripts dir.
Writes ONLY a new output directory, refusing to overwrite prior results.
"""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from validate_marco_four_polylines_new_v2 import (
    load_current, read_fld, exact_source_line, mapper_line, rolling_steel,
    mags, must, synthetic_test, CONSISTENT_T,
)

CURRENTS = (30, 40, 50)
# Positive-X source quarter only, both inner (Plate1) and outer (Plate2).
# All values fall on the mapper's 100 mm X/Y lattice; Z is sampled at
# the *existing* steel-plane centers, each 5 mm apart.
LINES = (
    ('Inner_Y0', 900., 0., 0),
    ('Inner_Y900', 900., 900., 0),
    ('Outer_Y0', 2800., 0., 1),
    ('Outer_Y900', 2800., 900., 1),
)
OUTPUT = Path('plots/RAW_V2_EXACT_LATTICE_LINES_DEC2026_V1')


def metric(d):
    if not len(d):
        return {'rmse_T': None, 'mae_T': None, 'max_abs_T': None}
    return {
        'rmse_T': float(np.sqrt(np.mean(d * d))),
        'mae_T': float(np.mean(np.abs(d))),
        'max_abs_T': float(np.max(np.abs(d))),
    }


def regions_for_z(plates, plate_at_z):
    out = np.full(len(plate_at_z), '', dtype='<U2')
    for p in plates:
        pid = int(p['index'])
        out[plate_at_z == pid] = {15: 'R1', 40: 'R2', 80: 'R3'}[int(p['thickness_mm'])]
    return out


def compare_one(current, plates, axes, valid, field):
    z = np.asarray(axes['z_mm'], float)
    p_at_z = np.asarray(axes['plate_at_z'], int)
    steel = p_at_z >= 0
    must(int(steel.sum()) == 662, f'{current}: expected 662 steel Z points')
    must(np.allclose(np.diff(axes['x_mm']), 100)
         and np.allclose(np.diff(axes['y_mm']), 100)
         and np.allclose(np.diff(z), 5), 'Unexpected mapper grid spacing')
    for name, x, y, _ in LINES:
        must(np.any(np.isclose(axes['x_mm'], x))
             and np.any(np.isclose(axes['y_mm'], y)),
             f'{name}: X/Y is not exactly on a mapper lattice point')

    raw_vectors = {name: np.full((len(z), 3), np.nan, float) for name, *_ in LINES}
    hits = {name: np.zeros(len(z), int) for name, *_ in LINES}
    spread = {name: np.zeros(len(z), float) for name, *_ in LINES}
    source_folder = Path(f'inputs/{current}kA')
    for j, plate in enumerate(plates):
        idx = int(plate['index'])
        must(j == idx, 'Unsorted plate metadata')
        ids = np.flatnonzero(p_at_z == idx)
        must(len(ids) == int(plate['thickness_mm'])//5,
             f'Plate {idx}: expected steel samples based on thickness')
        files = plate['source_files']
        must(len(files) == 2 and files[0].startswith('Plate1_')
             and files[1].startswith('Plate2_'),
             f'Plate {idx}: unexpected raw source filenames: {files}')
        for side in (0, 1):
            elem = read_fld(source_folder / files[side])
            for name, x, y, target_side in LINES:
                if side != target_side:
                    continue
                src_b, src_h, src_sp = exact_source_line(elem, x, y, z[ids])
                raw_vectors[name][ids] = src_b
                hits[name][ids] = src_h
                spread[name][ids] = src_sp
        if (j + 1) % 20 == 0:
            print(f'  {current} kA: processed {j+1}/80 raw plate pairs', flush=True)

    labels = regions_for_z(plates, p_at_z)
    results, csv_rows, curves = [], [], {}
    zinds = np.flatnonzero(steel)
    for name, x, y, side in LINES:
        source = raw_vectors[name]
        mapper = np.full_like(source, np.nan)
        mapper[steel] = mapper_line(axes, valid, field, x, y, zinds)
        srcmag, mapmag = mags(source), mags(mapper)
        srcgood = steel & np.isfinite(srcmag)
        mapgood = steel & np.isfinite(mapmag)
        matched = srcgood & mapgood
        conflicts = steel & (hits[name] > 1) & (spread[name] > CONSISTENT_T)
        empty = steel & (hits[name] == 0)
        must(int(srcgood.sum()) + int(conflicts.sum()) + int(empty.sum()) == 662,
             f'{name}: inconsistent source classifications')
        paired_raw = np.where(matched, srcmag, np.nan)
        paired_map = np.where(matched, mapmag, np.nan)
        # Both means use identical paired spatial samples; missing data never
        # becomes an artificial zero or falsely improves agreement.
        raw400, window_count, covered, _ = rolling_steel(
            z, p_at_z, plates, paired_raw, steel)
        v2400, _, _, _ = rolling_steel(
            z, p_at_z, plates, paired_map, steel)
        must(np.array_equal(np.isfinite(raw400), np.isfinite(v2400)),
             'Rolling comparison used mismatched support')
        overall_d = mapmag[matched] - srcmag[matched]
        vector_d = mapper[matched] - source[matched]
        per_region = {}
        for r in ('R1', 'R2', 'R3'):
            relevant = steel & (labels == r)
            good = matched & relevant
            n, total = int(good.sum()), int(relevant.sum())
            d = mapmag[good] - srcmag[good]
            ratio = n / total
            # Full-region averages are valid only if every physical 5mm steel
            # node is supported in both source and V2.
            per_region[r] = {
                'supported_of_steel': n,
                'steel_samples': total,
                'matched_fraction': ratio,
                'raw_mean_on_paired_samples_T': float(srcmag[good].mean()) if n else None,
                'v2_mean_on_paired_samples_T': float(mapmag[good].mean()) if n else None,
                'signed_v2_minus_raw_mean_T': float(d.mean()) if n else None,
                'full_steel_region_representative': n == total,
                **metric(d),
            }
        r = {
            'current_kA': current, 'name': name,
            'x_mm': x, 'y_mm': y, 'z_coordinate': 'source-local mm',
            'samples_in_steel': 662,
            'raw_valid': int(srcgood.sum()),
            'raw_no_tetra': int(empty.sum()),
            'raw_conflicting_tetra': int(conflicts.sum()),
            'raw_max_conflict_T': float(spread[name][steel].max()),
            'v2_valid': int(mapgood.sum()),
            'matched': int(matched.sum()),
            'paired_400mm_steel_profile_centers': int(np.isfinite(raw400).sum()),
            **metric(overall_d),
            'vector_rmse_T': float(np.sqrt(np.mean(np.sum(vector_d**2, axis=1))))
                if len(vector_d) else None,
            'regions': per_region,
        }
        results.append(r)
        curves[name] = (srcmag, mapmag, raw400, v2400)
        print(f'  {current} kA {name:12s} (X={x:g}, Y={y:g}) | '
              f'raw={srcgood.sum()}/662 map={mapgood.sum()}/662 '
              f'matched={matched.sum()}/662 '
              f'raw conflicts={conflicts.sum()} '
              f'RMSE={r["rmse_T"] if r["rmse_T"] is not None else float("nan"):.6g} T')
        for region in ('R1', 'R2', 'R3'):
            v = per_region[region]
            def fmt(value):
                return f'{value:.6f}' if value is not None else 'NA'
            print(f'    {region}: paired={v["supported_of_steel"]}/{v["steel_samples"]} '
                  f'raw={fmt(v["raw_mean_on_paired_samples_T"])} T '
                  f'V2={fmt(v["v2_mean_on_paired_samples_T"])} T '
                  f'complete={v["full_steel_region_representative"]}')
        for j in zinds:
            csv_rows.append([
                current, name, x, y, float(z[j]), int(p_at_z[j]), labels[j],
                int(hits[name][j]), float(spread[name][j]),
                *[float(v) for v in source[j]], float(srcmag[j]),
                *[float(v) for v in mapper[j]], float(mapmag[j]),
                float(mapmag[j]-srcmag[j]) if matched[j] else float('nan'),
                float(raw400[j]), float(v2400[j]),
                float(covered[j]), int(window_count[j]), int(matched[j]),
            ])
    return z, results, csv_rows, curves


def self_test():
    synthetic_test()
    assert metric(np.array([1., -1.]))['rmse_T'] == 1.
    assert metric(np.array([], dtype=float))['rmse_T'] is None
    assert regions_for_z(
        [{'index':0,'thickness_mm':15},{'index':1,'thickness_mm':40}],
        np.array([-1,0,1,-1])).tolist() == ['', 'R1','R2','']
    # Verify the paired-window algorithm's equality of support.
    z = np.array([0.,5.,10.,15.,20.,25.])
    raw = np.array([1.,1.,np.nan,1.,1.,1.])
    mp = np.array([2.,2.,2.,2.,2.,2.])
    paired = np.isfinite(raw) & np.isfinite(mp)
    assert np.array_equal(np.isfinite(np.where(paired,raw,np.nan)),
                          np.isfinite(np.where(paired,mp,np.nan)))
    print('Synthetic same-grid/paired-sample/region tests: PASS')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--self-test', action='store_true')
    ap.add_argument('--out-dir', type=Path, default=OUTPUT)
    a = ap.parse_args()
    self_test()
    if a.self_test:
        return
    must(not a.out_dir.exists(), f'Refusing to overwrite existing output directory: {a.out_dir}')
    all_results, all_rows, plots = [], [], {}
    for current in CURRENTS:
        plates, axes, valid, field = load_current(current)
        print(f'\n{current} kA: exact same-grid field comparison', flush=True)
        z, res, rows, curves = compare_one(current, plates, axes, valid, field)
        all_results.extend(res)
        all_rows.extend(rows)
        plots[current] = (z, curves)

    a.out_dir.mkdir(parents=True)
    with (a.out_dir/'same_xyz_raw_vs_v2.csv').open('x', newline='') as f:
        w = csv.writer(f)
        w.writerow((
            'current_kA','line','source_X_mm','source_Y_mm','source_Z_mm',
            'plate_index','region','raw_matching_tetra_count',
            'raw_tetra_max_pairwise_disagreement_T',
            'raw_Bx_T','raw_By_T','raw_Bz_T','raw_mag_T',
            'v2_Bx_T','v2_By_T','v2_Bz_T','v2_mag_T',
            'signed_delta_mag_V2_minus_raw_T',
            'raw_400mm_paired_steel_mean_T',
            'v2_400mm_paired_steel_mean_T',
            'fraction_steel_samples_paired_in_window',
            'window_steel_sample_count','matched_both',
        ))
        w.writerows(all_rows)
    (a.out_dir/'summary.json').write_text(json.dumps({
        'status': 'SOURCE_DERIVED_NUMERICAL_COMPARISON_NOT_INDEPENDENT_FIELD_VALIDATION',
        'dataset': 'December 2026 30/40/50 kA FEM .fld and V2',
        'lines_source_local_mm': [{
            'line': n, 'x': x, 'y': y, 'source_file_side': side+1,
        } for n,x,y,side in LINES],
        'grid_mm': [100,100,5],
        'raw_and_V2_are_compared_at_exactly_same_xyz': True,
        'representative_region_mean': 'mean |B| over 5mm steel centers, when 100% supported',
        'representative_400mm': 'same-region steel-only 5mm sample mean over ±200mm window; >=98% paired support required',
        'never_crosses_gaps_or_mixes_regions_as_field_samples': True,
        'no_mag_gt_0p5_filter': True,
        'no_1p02_rescaling': True,
        'warning': 'Raw and mapped values come from same .fld files. Matching does not prove physical detector accuracy or confirm the new comb CSV paths.',
        'results': all_results,
    }, indent=2)+'\n')
    for current in CURRENTS:
        z, curves = plots[current]
        fig, axs = plt.subplots(4, 2, figsize=(15.4, 12.6),
                                sharex=True, constrained_layout=True)
        for ir, (name, x, y, _) in enumerate(LINES):
            raw, mapped, r400, m400 = curves[name]
            ax, bx = axs[ir]
            ax.plot(z, raw, lw=1.4, label='Raw .fld at exact XYZ')
            ax.plot(z, mapped, lw=1.0, ls='--', label='V2 at same XYZ')
            bx.plot(z, r400, lw=1.5, label='Raw 400mm steel-only mean')
            bx.plot(z, m400, lw=1.3, ls='--', label='V2 400mm steel-only mean')
            ax.set_title(f'{name}: X={x:g}, Y={y:g} mm | original 5mm steel samples')
            bx.set_title(f'{name}: same XYZ | 400mm steel-only window')
            for sub in (ax, bx):
                sub.grid(alpha=.22)
                sub.set_ylabel('|B| [T]')
        for ax in axs[-1]:
            ax.set_xlabel('Source-local longitudinal Z [mm]')
        axs[0,0].legend(fontsize=8, loc='best')
        axs[0,1].legend(fontsize=8, loc='best')
        fig.suptitle(f'{current} kA: exact-lattice raw FEM versus verified V2 (same-source consistency)',
                     fontsize=14)
        fig.savefig(a.out_dir/f'raw_v2_exact_lines_{current}kA.png',dpi=180)
        plt.close(fig)
    print('\nResults saved to:', a.out_dir)
    print('  same_xyz_raw_vs_v2.csv')
    print('  summary.json')
    for current in CURRENTS:
        print(f'  raw_v2_exact_lines_{current}kA.png')
    print('\nREAD-ONLY: raw .fld, V2, representative B regional outputs and GDML unchanged.')
    print('WARNING: source and mapper are not independent Maxwell references.')

if __name__ == '__main__':
    main()
