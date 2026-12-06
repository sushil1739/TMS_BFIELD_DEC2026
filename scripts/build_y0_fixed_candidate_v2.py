#!/usr/bin/env python3
"""Copy-on-write Y=0 tetrahedron-boundary repair for December 2026 TMS maps.

Run from the TMS_BFIELD_DEC2026 project root:
  ./.venv/bin/python scripts/build_y0_fixed_candidate_v2.py --current 40

Requires the prior *read-only* audit helper scripts in scripts/:
  audit_mapper_source_only_v1.py, audit_y0_full_40ka_v3.py

Corrects only missing source-quarter Y=0 grid cells that have exactly ONE
containing tetrahedron in the original source .fld data. All other cells are
copied byte-for-byte. Propagates the repaired Y=0 data to the EXISTING FULL
CANDIDATE using the same UNVALIDATED sign convention as its baseline, solely
for apples-to-apples comparison. Never converts NaN gaps to 0. Never overwrites
existing output. This is NOT an edep-sim-ready map.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np

from audit_mapper_source_only_v1 import ROOTS, load_quarter, source_elements
from audit_y0_full_40ka_v3 import evaluate_plate_y0

SOURCE_X_RANGES_MM = ((10, 1860), (1880, 3730))
SYM_COMPONENT_TOL_T = 1e-6  # sanity guard; not a physics fit tolerance


def exact_index(axis: np.ndarray, value: float) -> int:
    j = int(np.searchsorted(axis, value))
    if j >= len(axis) or abs(float(axis[j]) - value) > 1e-7:
        raise ValueError(f"Expected coordinate {value} mm is missing from axis")
    return j


def reflection_on_y0(B: np.ndarray, x_sign: int) -> np.ndarray:
    """Baseline candidate's signs at Y=0; NOT a validated physical parity.

    +X: source * (-1,-1,-1), -X: source * (+1,-1,-1).
    """
    return B * (np.array([-1., -1., -1.]) if x_sign > 0 else
                np.array([+1., -1., -1.]))


def self_test():
    sample = np.array([0., 1.23, 0.])
    assert np.allclose(reflection_on_y0(sample, 1), [0., -1.23, 0.])
    assert np.allclose(reflection_on_y0(sample, -1), [0., -1.23, 0.])
    assert exact_index(np.array([-100., 0., 100.]), -100.) == 0
    assert exact_index(np.array([-100., 0., 100.]), 100.) == 2
    print('Synthetic Y=0 candidate/reflection test: PASS')


def preflight(current: int):
    source = ROOTS[current]
    qx, qy, qz, plate_at_z, qvalid, qB, meta = load_quarter(current)
    if int(meta.get('current_kA', -1)) != current:
        raise ValueError('Input metadata current mismatch')
    if tuple(meta.get('spacing_mm', ())) != (100, 100, 5):
        raise ValueError('Expected baseline 100 x 100 x 5 mm grid')
    if len(meta['plates']) != 80:
        raise ValueError('Expected 80 source plates')
    qyi = exact_index(qy, 0.)
    fxdir = source / 'full_gdml_candidate'
    with np.load(fxdir / 'axes_mm.npz') as a:
        fx, fy, fz, fplate_at_z = [a[k].copy() for k in
                                     ('x_mm', 'y_mm', 'z_mm', 'plate_at_z')]
    if not np.array_equal(fz, qz) or not np.array_equal(fplate_at_z, plate_at_z):
        raise ValueError('Quarter/full Z coordinates mismatch')
    if not np.array_equal(fx, np.r_[-qx[:0:-1], qx]):
        raise ValueError('Full X is not the reflection of quarter X')
    if not np.array_equal(fy, np.r_[-qy[:0:-1], qy]):
        raise ValueError('Full Y is not the reflection of quarter Y')
    fyi = exact_index(fy, 0.)
    full_valid = np.load(fxdir / 'valid.npy', mmap_mode='r')
    full_B = np.load(fxdir / 'B_xyz_T.npy', mmap_mode='r')
    if full_valid.shape != (len(fz), len(fy), len(fx)):
        raise ValueError('Full mask shape mismatch')
    if full_B.shape != full_valid.shape + (3,):
        raise ValueError('Full B shape mismatch')
    source_x = np.zeros(len(qx), dtype=bool)
    for left, right in SOURCE_X_RANGES_MM:
        source_x |= (qx >= left-1e-7) & (qx <= right+1e-7)
    xindices = np.flatnonzero(source_x)
    if len(xindices) != 37:
        raise ValueError(f'Expected 37 supported +X positions, got {len(xindices)}')
    if not np.all(qx[xindices] > 0):
        raise ValueError('Y=0 source-support X coordinates should be strictly positive')
    if 'candidate legacy GDML' not in meta.get('full_reflection',''):
        raise ValueError('Full baseline reflection convention is unexpected; refusing to patch')

    updates=[]
    max_abs_bx=max_abs_bz=0.0
    for plate in meta['plates']:
        pi = int(plate['index'])
        zi = np.flatnonzero(plate_at_z == pi)
        if not len(zi) or len(zi) != int(plate['thickness_mm']) // 5:
            raise ValueError(f'Bad source Z slice coverage for plate {pi}')
        raw = np.concatenate([source_elements(Path(f'inputs/{current}kA')/fn)
                              for fn in plate['source_files']], axis=0)
        hits = evaluate_plate_y0(raw, qx, qz[zi])
        for j, gz in enumerate(zi):
            for xi in xindices:
                if bool(qvalid[gz, qyi, xi]):
                    raise ValueError(f'Already valid at plate={pi}, z={gz}, x={xi}')
                if len(hits[j][xi]) != 1:
                    raise ValueError(f'Expected exactly one source tetrahedron at '
                                     f'plate={pi}, z={gz}, x={xi}; found {len(hits[j][xi])}')
                b=np.asarray(hits[j][xi][0], dtype=np.float32)
                if not np.all(np.isfinite(b)):
                    raise ValueError('Non-finite source B candidate')
                max_abs_bx=max(max_abs_bx, abs(float(b[0])))
                max_abs_bz=max(max_abs_bz, abs(float(b[2])))
                if not np.all(np.isnan(qB[gz,qyi,xi,:])):
                    raise ValueError('Expected all NaNs at source-quarter missing Y=0 point')
                xp=exact_index(fx,float(qx[xi]))
                xn=exact_index(fx,float(-qx[xi]))
                if full_valid[gz,fyi,xp] or full_valid[gz,fyi,xn]:
                    raise ValueError('Existing full candidate has valid data at a proposed repair')
                if not np.all(np.isnan(full_B[gz,fyi,[xp,xn],:])):
                    raise ValueError('Existing full candidate B should be NaN at target')
                updates.append((int(gz),int(xi),int(xp),int(xn),b))
        if pi % 10 == 0 or pi == 79:
            print(f'  checked plate {pi:02d}/79: {int(plate["thickness_mm"])}mm, '
                  f'proposed {len(updates):,} quarter repairs cumulative', flush=True)
    expected = 37*int(np.count_nonzero(plate_at_z>=0))
    if len(updates) != expected:
        raise ValueError(f'Expected {expected} positive-X repairs; found {len(updates)}')
    if max_abs_bx > SYM_COMPONENT_TOL_T or max_abs_bz > SYM_COMPONENT_TOL_T:
        raise ValueError(f'Y0 symmetry inconsistency: max |Bx|={max_abs_bx}, |Bz|={max_abs_bz}')
    print(f'Preflight PASS: {len(updates):,} uniquely supported Y=0 quarter repairs; '
          f'{2*len(updates):,} full-candidate reflected repairs')
    print(f'Max |Bx|={max_abs_bx:.3e} T; max |Bz|={max_abs_bz:.3e} T')
    return source, meta, updates, qyi, fyi, int(qvalid.sum()), int(full_valid.sum())


def build(current: int):
    (src,meta,updates,qyi,fyi,q_before,f_before)=preflight(current)
    dst=src.with_name('mapper_100x100x5mm_y0_fixed_v2')
    if dst.exists():
        raise FileExistsError(f'Refusing to overwrite existing candidate: {dst}')
    dq=dst/'quarter_source'; df=dst/'full_gdml_candidate'
    dq.mkdir(parents=True);df.mkdir()
    # Copy original arrays and axes exactly; no source/B-grid files modified.
    for folder_in,folder_out in ((src/'quarter_source',dq),(src/'full_gdml_candidate',df)):
        for name in ('axes_mm.npz','B_xyz_T.npy','valid.npy'):
            shutil.copy2(folder_in/name,folder_out/name)
    shutil.copy2(src/'quarter_source'/'hit_count.npy',dq/'hit_count.npy')
    qB=np.load(dq/'B_xyz_T.npy',mmap_mode='r+')
    qvalid=np.load(dq/'valid.npy',mmap_mode='r+')
    qhits=np.load(dq/'hit_count.npy',mmap_mode='r+')
    fB=np.load(df/'B_xyz_T.npy',mmap_mode='r+')
    fvalid=np.load(df/'valid.npy',mmap_mode='r+')
    for gz,xi,xp,xn,b in updates:
        qB[gz,qyi,xi,:]=b
        qvalid[gz,qyi,xi]=True
        qhits[gz,qyi,xi]=1
        fB[gz,fyi,xp,:]=reflection_on_y0(b,+1)
        fB[gz,fyi,xn,:]=reflection_on_y0(b,-1)
        fvalid[gz,fyi,xp]=fvalid[gz,fyi,xn]=True
    for a in (qB,qvalid,qhits,fB,fvalid): a.flush()
    q_after=int(qvalid.sum()); f_after=int(fvalid.sum())
    if q_after-q_before != len(updates) or f_after-f_before != 2*len(updates):
        raise ValueError('Post-write valid counts inconsistent with exact patch size')
    # Confirm every corrected quarter and full row equals source, plus expected signs.
    for gz,xi,xp,xn,b in updates:
        if not np.array_equal(qB[gz,qyi,xi,:],b):
            raise ValueError('Output quarter B mismatch')
        if not np.array_equal(fB[gz,fyi,xp,:],reflection_on_y0(b,+1)):
            raise ValueError('Output +X full B mismatch')
        if not np.array_equal(fB[gz,fyi,xn,:],reflection_on_y0(b,-1)):
            raise ValueError('Output -X full B mismatch')
    # Grid-sampled (not tetrahedron-volume-weighted) per-region means;
    # used ONLY as a before/after regression diagnostic, NOT published B_rep.
    with np.load(dq/'axes_mm.npz') as aa:
        plate_at_z=aa['plate_at_z']
    src_qB=np.load(src/'quarter_source'/'B_xyz_T.npy',mmap_mode='r')
    src_qV=np.load(src/'quarter_source'/'valid.npy',mmap_mode='r')
    grid_regression={}
    for thickness,region in ((15,'R1'),(40,'R2'),(80,'R3')):
        ids=[int(p['index']) for p in meta['plates'] if int(p['thickness_mm'])==thickness]
        zids=np.flatnonzero(np.isin(plate_at_z,ids))
        oldv=np.asarray(src_qV[zids])
        newv=np.asarray(qvalid[zids])
        oldb=np.asarray(src_qB[zids]); newb=np.asarray(qB[zids])
        oldmean=float(np.linalg.norm(oldb[oldv],axis=1).mean())
        newmean=float(np.linalg.norm(newb[newv],axis=1).mean())
        grid_regression[region]={
            'thickness_mm':thickness,
            'old_valid_nodes':int(oldv.sum()),
            'new_valid_nodes':int(newv.sum()),
            'added_nodes':int(newv.sum()-oldv.sum()),
            'old_grid_sampled_mean_Bmag_T':oldmean,
            'new_grid_sampled_mean_Bmag_T':newmean,
            'relative_change_percent':100*(newmean/oldmean-1),
        }

    validation={
        'grid_sampled_region_regression_NOT_BREP':grid_regression,
        'status':'Y0_FIX_ONLY__SOURCE_SUPPORTED__NOT_SIMULATION_READY',
        'current_kA':current,
        'original_baseline':str(src),
        'new_candidate':str(dst),
        'source_quarter_y0_recovered':len(updates),
        'reflected_full_y0_recovered':2*len(updates),
        'quarter_valid_before':q_before,'quarter_valid_after':q_after,
        'full_valid_before':f_before,'full_valid_after':f_after,
        'source_interpolation':'unique containing tetrahedron, inclusive barycentric linear interpolation',
        'field_selection':'Exactly one source tetrahedron required; conflicts/unsupported abort',
        'full_field_signs':'EXISTING, PROVISIONAL full-candidate signs (no symmetry correction)',
        'all_other_grid_nodes':'Unchanged copies of prior baseline',
        'Brep_validation':'NOT YET DONE; compare numerical values after candidate build',
        'caveats':['NaN remain in source-unsupported areas and all inter-plate air gaps',
                   'Field discontinuity across shared tetrahedral faces unresolved',
                   'Full field reflection/polarity NOT independently validated',
                   'Map is NOT edep-sim-ready'],
    }
    new_meta=dict(meta)
    new_meta['candidate_version']='v2_Y0_boundary_only'
    new_meta['derived_from_baseline']=str(src)
    new_meta['y0_repaired_source_quarter_nodes']=len(updates)
    new_meta['y0_repaired_full_candidate_nodes']=2*len(updates)
    new_meta['edep_sim_ready']=False
    new_meta['limitations']=list(meta.get('limitations',[]))+[
        'Y0 repaired only; field domain elsewhere remains unsupported or unverified']
    (dst/'metadata.json').write_text(json.dumps(new_meta,indent=2)+'\n')
    (dst/'validation_y0_v2.json').write_text(json.dumps(validation,indent=2)+'\n')
    print('\n=== CANDIDATE COMPLETED ===')
    for k in ('source_quarter_y0_recovered','reflected_full_y0_recovered',
              'quarter_valid_before','quarter_valid_after',
              'full_valid_before','full_valid_after'):
        print(f'{k}: {validation[k]:,}')
    print('Grid-sampled regional |B| means (not volume-weighted B_rep):')
    for region,rec in grid_regression.items():
        print(f'  {region}: added={rec["added_nodes"]:,}; mean {rec["old_grid_sampled_mean_Bmag_T"]:.6f} -> {rec["new_grid_sampled_mean_Bmag_T"]:.6f} T; '+
              f'change={rec["relative_change_percent"]:+.4f}%')
    print('Candidate:',dst)
    print('Validation:',dst/'validation_y0_v2.json')
    print('Original mapper/FLD/GDML files NOT MODIFIED.')
    print('IMPORTANT: Provisional reflection and NaN field domain remain; NOT for edep-sim.')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--current',type=int,choices=(30,40,50),default=40)
    p.add_argument('--self-test',action='store_true',help='Run synthetic logic test only')
    a=p.parse_args()
    self_test()
    if not a.self_test: build(a.current)

if __name__=='__main__': main()
