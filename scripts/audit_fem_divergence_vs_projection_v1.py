#!/usr/bin/env python3
"""Read-only magnetostatic consistency diagnostic for original FEM B and
hypothetical volume-weighted vertex averaging. Does not edit any source/map.

From the TMS_BFIELD_DEC2026 project root:
  ./.venv/bin/python scripts/audit_fem_divergence_vs_projection_v1.py --current 40
  ./.venv/bin/python scripts/audit_fem_divergence_vs_projection_v1.py --self-test

Default examines first Plate1/Plate2 source for each 15, 40, 80 mm family.
The field stored by each 10-row FEM element is treated as linear B interpolated
from its four corner vertices (row indices 0,4,7,9). Data coordinates are metres.

Reports: volume-weighted RMS and average |div B| [T/m], 95th percentile
(unweighted by volume), shared-face area-weighted normal-B jump [T], and
max normal jump [T]. The projected field is only a *counterfactual numerical
experiment*, not a recommended replacement. A continuous field need not be
solenoidal and a discontinuous field can have div B=0 inside each element.
"""
from __future__ import annotations
import argparse
import json
from collections import defaultdict
from itertools import combinations
from pathlib import Path
import numpy as np

VERT = (0, 4, 7, 9)
KEY_TOL_M = 1e-8
FACES = tuple(combinations(range(4),3))


def require(test, explanation):
    if not test:
        raise ValueError(explanation)


def point_key(p):
    return tuple(int(round(float(v) / KEY_TOL_M)) for v in p)


def load_fld(path):
    require(path.is_file(), f"Missing raw FLD file: {path}")
    with path.open(errors='replace') as f:
        hdr1, hdr2 = f.readline().strip(), f.readline().split()
    require(hdr1.startswith('Vector data') and len(hdr2) == 2 and hdr2[0] == 'NumElems',
            f"Unexpected FLD header: {path}")
    count = int(hdr2[1])
    rows = np.loadtxt(path, skiprows=2, dtype=np.float64)
    require(rows.shape == (count*10,6) and np.all(np.isfinite(rows)),
            f"Invalid FEM records: {path}")
    return rows.reshape(count,10,6)


def projection(xyz, B, volumes):
    owners = defaultdict(list)
    for e in range(len(xyz)):
        for j in range(4):
            owners[point_key(xyz[e,j])].append((e,j))
    projected = np.empty_like(B)
    for owner_list in owners.values():
        weights = np.array([volumes[e] for e,_ in owner_list])
        values = np.array([B[e,j] for e,j in owner_list])
        avg = np.average(values, weights=weights, axis=0)
        for e,j in owner_list:
            projected[e,j] = avg
    return projected


def geometry(xyz):
    D = np.stack([xyz[:,j] - xyz[:,0] for j in (1,2,3)], axis=-1)
    det = np.linalg.det(D)
    vols = np.abs(det)/6
    require(np.all(vols>1e-16), 'Encountered degenerate FEM tetrahedron')
    return np.linalg.inv(D), vols


def per_element_divergence(B, inv_D):
    dB = np.stack([B[:,j] - B[:,0] for j in (1,2,3)], axis=-1)
    grad_B = dB @ inv_D
    return np.trace(grad_B, axis1=1,axis2=2)


def stats(values,weights):
    return {
        'volume_weighted_mean_abs_T_per_m': float(np.dot(np.abs(values),weights)/weights.sum()),
        'volume_weighted_rms_T_per_m': float(np.sqrt(np.dot(values**2,weights)/weights.sum())),
        'p95_abs_T_per_m_unweighted': float(np.percentile(np.abs(values),95)),
        'max_abs_T_per_m': float(np.max(np.abs(values))),
    }


def shared_face_normal_jumps(xyz, B):
    faces = defaultdict(list)
    for e in range(len(xyz)):
        for face in FACES:
            coords = xyz[e,list(face)]
            narea = np.cross(coords[1]-coords[0], coords[2]-coords[0])
            norm = np.linalg.norm(narea)
            require(norm>0, f'Zero area face in tetrahedron {e}')
            unit = narea / norm
            bf = B[e,list(face)].mean(axis=0)  # P1 field, exact face centroid B
            faces[tuple(sorted(point_key(p) for p in coords))].append((unit,norm/2,bf))
    js, areas=[] ,[]
    for pair in faces.values():
        if len(pair)==1:continue
        require(len(pair)==2, 'Non-manifold face: more than two adjacent tetrahedra')
        (n,a,b0),(other_n,other_a,b1) = pair
        require(np.isclose(a,other_a,rtol=1e-7,atol=1e-13), 'Face area mismatch')
        j=abs(np.dot(b0-b1,n))
        js.append(j); areas.append(a)
    require(len(js)>0, 'No shared tetrahedral faces found')
    return np.asarray(js),np.asarray(areas)


def analyze_cells(cells):
    xyz = cells[:,VERT,:3]
    B0 = cells[:,VERT,3:]
    inv_D, vol = geometry(xyz)
    B1 = projection(xyz,B0,vol)
    div0, div1 = per_element_divergence(B0,inv_D),per_element_divergence(B1,inv_D)
    jump0,areas0=shared_face_normal_jumps(xyz,B0)
    jump1,areas1=shared_face_normal_jumps(xyz,B1)
    require(np.allclose(areas0,areas1), 'Shared-face area arrays differ')
    out={
        'tetrahedra':int(len(xyz)),
        'shared_faces':int(len(jump0)),
        'original_div_B':stats(div0,vol),
        'projected_div_B':stats(div1,vol),
        'original_shared_face':{
            'area_weighted_rms_abs_normal_jump_T':float(np.sqrt(np.dot(jump0**2,areas0)/areas0.sum())),
            'area_weighted_mean_abs_normal_jump_T':float(np.dot(jump0,areas0)/areas0.sum()),
            'max_abs_normal_jump_T':float(jump0.max()),
            'faces_normal_jump_gt_0p1T':int(np.sum(jump0>0.1)),
        },
        'projected_shared_face':{
            'area_weighted_rms_abs_normal_jump_T':float(np.sqrt(np.dot(jump1**2,areas1)/areas1.sum())),
            'max_abs_normal_jump_T':float(jump1.max()),
            'faces_normal_jump_gt_0p1T':int(np.sum(jump1>0.1)),
        }
    }
    return out


def synthetic_tests():
    # Two tetrahedra sharing z=0 triangle; B constant but different normal
    # across the face. Each original element has div B=0, but the continuous
    # vertex-averaged projection is generally not locally divergence free.
    c=np.zeros((2,10,6),dtype=np.float64)
    v0=np.array([[0,0,0],[1,0,0],[0,1,0],[0,0,1]],float)
    v1=np.array([[0,0,0],[1,0,0],[0,1,0],[0,0,-1]],float)
    c[0,VERT,:3]=v0
    c[1,VERT,:3]=v1
    c[0,VERT,3:]=[0,0,1]
    c[1,VERT,3:]=[0,0,2]
    r=analyze_cells(c)
    assert r['shared_faces']==1
    assert r['original_div_B']['max_abs_T_per_m']<1e-12
    assert abs(r['original_shared_face']['max_abs_normal_jump_T']-1)<1e-12
    assert r['projected_shared_face']['max_abs_normal_jump_T']<1e-12
    assert r['projected_div_B']['volume_weighted_rms_T_per_m']>0.1
    print('Synthetic normal-flux/divergence tradeoff test: PASS')


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--current',type=int,choices=(30,40,50),default=40)
    ap.add_argument('--self-test',action='store_true')
    args=ap.parse_args()
    synthetic_tests()
    if args.self_test:return
    outfile=Path(f'output/FEM_DIVERGENCE_VS_NODAL_PROJECTION_{args.current}kA_V1.json')
    require(not outfile.exists(),f'Refusing to overwrite {outfile}')
    results=[]
    for thickness in (15,40,80):
        for part in (1,2):
            name=f'Plate{part}_{thickness}.fld'
            path=Path(f'inputs/{args.current}kA/{name}')
            r=analyze_cells(load_fld(path))
            r['source_file']=str(path)
            results.append(r)
            b0=r['original_div_B']['volume_weighted_rms_T_per_m']
            b1=r['projected_div_B']['volume_weighted_rms_T_per_m']
            j0=r['original_shared_face']['area_weighted_rms_abs_normal_jump_T']
            j1=r['projected_shared_face']['area_weighted_rms_abs_normal_jump_T']
            print(f'{name:16} divB RMS original={b0:.4f} T/m projected={b1:.4f} T/m'
                  f' | normal-jump RMS original={j0:.4f} T projected={j1:.2e} T',flush=True)
    outfile.parent.mkdir(parents=True,exist_ok=True)
    outfile.write_text(json.dumps({
        'status':'READ_ONLY_PHYSICAL_CONSISTENCY_DIAGNOSTIC_NOT_FIELD_CORRECTION',
        'current_kA':args.current,
        'source_units':'xyz metres, B tesla',
        'scope':'first Plate1 and Plate2 source files from each plate-thickness family',
        'model':'piecewise-linear B from FEM element corners',
        'projection':'hypothetical tetra-volume-weighted average at coincident vertices',
        'limitation':'divergence within each tetrahedron AND shared-face normal jumps must be considered; this diagnostic does not show which field is physically correct',
        'per_file':results
    },indent=2)+'\n')
    print('Saved:',outfile)
    print('No raw .fld, mapper V1/V2, reference B_rep, or GDML modified.')

if __name__=='__main__':main()
