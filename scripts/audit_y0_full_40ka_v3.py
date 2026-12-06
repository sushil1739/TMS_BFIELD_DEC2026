#!/usr/bin/env python3
"""Read-only, all-plate Y=0 source-boundary audit for the December TMS mapper.

Run from ~/CODES/TMS_BFIELD_DEC2026:
    ./.venv/bin/python scripts/audit_y0_full_40ka_v3.py

Requires scripts/audit_mapper_source_only_v1.py from the earlier audit.
Inspects ALL Y=0 grid intersections in all 80 steel plates (not nine sampled slices),
and detects ambiguous multi-tetrahedral fields; never fills field values.

The optional --current selects 30/40/50 kA; run 40 first.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from audit_mapper_source_only_v1 import load_quarter, source_elements, VERTEX

EPS = 1e-9  # barycentric coordinate comparison tolerance, not field-error tolerance
CONFLICT_T = 0.1  # diagnostic reporting threshold ONLY, not acceptable interpolation error


def evaluate_plate_y0(elements, x_mm, z_mm):
    """Evaluate all (x,0,z) lattice intersections across many tetrahedra.

    Return nested lists of field candidates, shape [len(z_mm)][len(x_mm)].
    Raw source XYZ in metres; source B in tesla. No extrapolation.
    """
    xx = np.asarray(x_mm, dtype=float) / 1000.0
    zz = np.asarray(z_mm, dtype=float) / 1000.0
    hits = [[[] for _ in xx] for _ in zz]
    for element in elements:
        v = element[VERTEX, :3]
        bv = element[VERTEX, 3:]
        lo, hi = v.min(axis=0), v.max(axis=0)
        if not (lo[1]-1e-12 <= 0 <= hi[1]+1e-12):
            continue
        xi = np.flatnonzero((xx >= lo[0]-1e-12) & (xx <= hi[0]+1e-12))
        zi = np.flatnonzero((zz >= lo[2]-1e-12) & (zz <= hi[2]+1e-12))
        if not len(xi) or not len(zi):
            continue
        M = np.column_stack((v[1]-v[0], v[2]-v[0], v[3]-v[0]))
        if abs(float(np.linalg.det(M))) < 1e-15:
            raise ValueError('Degenerate tetrahedron in source')
        # Rows are flattened in z-major, x-minor order.
        zloc, xloc = np.meshgrid(zi, xi, indexing='ij')
        xyz = np.column_stack((xx[xloc.ravel()],
                               np.zeros(xloc.size),
                               zz[zloc.ravel()]))
        uvw = np.linalg.solve(M, (xyz-v[0]).T).T
        lam = np.column_stack((1.0-uvw.sum(axis=1), uvw))
        inside = np.all((lam >= -EPS) & (lam <= 1+EPS), axis=1)
        values = lam[inside] @ bv
        for iz, ix, b in zip(zloc.ravel()[inside], xloc.ravel()[inside], values):
            hits[int(iz)][int(ix)].append(np.asarray(b, float))
    return hits


def audit_plate(hits, mapper_valid, source_x):
    """Classify only currently-missing cells within +X source steel support."""
    n_missing = n_supported = unique = multi = ambiguous = unsupported = 0
    max_pairwise = max_abs_bx = max_abs_bz = max_abs_by = 0.0
    n_shared = 0
    conflict_cells = []
    for zi, row in enumerate(hits):
        for ix, values in enumerate(row):
            if not source_x[ix]:
                continue
            if mapper_valid[zi,ix]:
                n_supported += 1
            if not values:
                if not mapper_valid[zi,ix]:
                    n_missing += 1; unsupported += 1
                continue
            arr = np.asarray(values, dtype=float)
            max_abs_bx = max(max_abs_bx, float(np.max(np.abs(arr[:,0]))))
            max_abs_bz = max(max_abs_bz, float(np.max(np.abs(arr[:,2]))))
            max_abs_by = max(max_abs_by, float(np.max(np.abs(arr[:,1]))))
            if len(arr)>1:
                n_shared += 1
                delta = float(np.max(np.linalg.norm(arr[:,None,:]-arr[None,:,:],axis=-1)))
                max_pairwise = max(max_pairwise,delta)
            else:
                delta=0.0
            if not mapper_valid[zi,ix]:
                n_missing += 1
                if len(arr)==1:
                    unique += 1
                elif delta <= CONFLICT_T:
                    multi += 1
                else:
                    ambiguous += 1
                    conflict_cells.append({'local_z_index':zi,'x_index':ix,
                                           'tetra_count':len(arr),'max_difference_T':delta})
    assert n_missing==unique+multi+ambiguous+unsupported
    return {'mapper_missing_on_supported_source_X':n_missing,
            'inclusive_unique':unique,'inclusive_multi_below_0p1T':multi,
            'inclusive_multi_above_0p1T':ambiguous,
            'inclusive_unsupported':unsupported,
            'existing_mapper_valid_on_source_X':n_supported,
            'source_supported_shared_tetra_cells':n_shared,
            'max_pairwise_B_difference_T':max_pairwise,
            'max_abs_Bx_on_Y0_T':max_abs_bx,
            'max_abs_By_on_Y0_T':max_abs_by,
            'max_abs_Bz_on_Y0_T':max_abs_bz,
            'example_conflicts':conflict_cells[:12]}


def synthetic_test():
    v=np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[0.,0.,1.]])
    elem=np.zeros((10,6))
    elem[VERTEX,:3]=v
    elem[VERTEX,3:]=[0,1,0]
    h=evaluate_plate_y0(np.stack([elem]),np.array([500.]),np.array([500.]))
    assert len(h[0][0])==1 and np.allclose(h[0][0][0],[0,1,0])
    s=audit_plate(h,np.array([[False]]),np.array([True]))
    assert s['inclusive_unique']==1
    elem2=elem.copy();elem2[VERTEX,3:]=[0.2,1,0]
    h=evaluate_plate_y0(np.stack([elem,elem2]),np.array([500.]),np.array([500.]))
    s=audit_plate(h,np.array([[False]]),np.array([True]))
    assert s['inclusive_multi_above_0p1T']==1
    print('Synthetic unique-boundary and ambiguous-face tests: PASS')


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--current',type=int,choices=(30,40,50),default=40)
    args=ap.parse_args()
    synthetic_test()
    current=args.current
    x,y,z,plate_at_z,valid,B,metadata=load_quarter(current)
    yi=np.flatnonzero(np.isclose(y,0))
    if len(yi)!=1:
        raise ValueError('No single Y=0 grid line')
    yi=int(yi[0])
    source_x=((x>=10-1e-7)&(x<=1860+1e-7)) | ((x>=1880-1e-7)&(x<=3730+1e-7))
    print(f'{current} kA | source X supported lattice points: {source_x.sum()} | plates: 80')
    print('Checking every steel-Z plane at Y=0; no field output will be written.')
    report={'current_kA':current,'classification':'Y=0 source-only; all 80 plates',
            'warning':'0.1 T is a diagnostic conflict threshold, not a physical error allowance',
            'source_x_ranges_mm':[[10,1860],[1880,3730]],
            'plates':[]}
    summary={key:0 for key in ('mapper_missing_on_supported_source_X',
                              'inclusive_unique','inclusive_multi_below_0p1T',
                              'inclusive_multi_above_0p1T','inclusive_unsupported',
                              'existing_mapper_valid_on_source_X',
                              'source_supported_shared_tetra_cells')}
    global_max_pair=global_max_bx=global_max_bz=0.0
    for plate in metadata['plates']:
        i=int(plate['index']); th=int(plate['thickness_mm'])
        zinds=np.flatnonzero(plate_at_z==i)
        if not len(zinds):
            raise ValueError(f'No steel Z planes for plate {i}')
        raw=np.concatenate([source_elements(Path(f'inputs/{current}kA')/name)
                            for name in plate['source_files']],axis=0)
        hits=evaluate_plate_y0(raw,x,z[zinds])
        mapped=np.asarray(valid[zinds,yi,:],bool)
        stat=audit_plate(hits,mapped,source_x)
        stat.update({'plate_index':i,'thickness_mm':th,'n_z_planes':len(zinds),
                     'z_min_mm':float(z[zinds].min()),'z_max_mm':float(z[zinds].max())})
        for k in summary:summary[k]+=stat[k]
        global_max_pair=max(global_max_pair,stat['max_pairwise_B_difference_T'])
        global_max_bx=max(global_max_bx,stat['max_abs_Bx_on_Y0_T'])
        global_max_bz=max(global_max_bz,stat['max_abs_Bz_on_Y0_T'])
        report['plates'].append(stat)
        if i%10==0 or i==79:
            print(f'  plate {i:02d} / 79: {th}mm; missing={stat["mapper_missing_on_supported_source_X"]}; '
                  f'unique={stat["inclusive_unique"]}; conflicts={stat["inclusive_multi_above_0p1T"]}; '
                  f'unsupported={stat["inclusive_unsupported"]}',flush=True)
    summary.update({'max_pairwise_B_difference_T':global_max_pair,
                    'max_abs_Bx_on_Y0_T':global_max_bx,
                    'max_abs_Bz_on_Y0_T':global_max_bz,
                    'total_steel_z_planes':int((plate_at_z>=0).sum()),
                    'source_X_lattice_points':int(source_x.sum())})
    report['summary']=summary
    dest=Path(f'output/MAPPER_Y0_ALL_PLATES_{current}kA_V3.json')
    dest.parent.mkdir(parents=True,exist_ok=True)
    dest.write_text(json.dumps(report,indent=2)+'\n')
    print('\n=== ALL-PLATE Y=0 SUMMARY ===')
    for k,v in summary.items():print(f'{k}: {v}')
    print('Saved:',dest)
    print('Read-only. No map, raw field file, or GDML modified.')

if __name__=='__main__':main()
