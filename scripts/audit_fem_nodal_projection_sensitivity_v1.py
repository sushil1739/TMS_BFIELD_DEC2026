#!/usr/bin/env python3
"""READ-ONLY sensitivity study of source FEM B to shared-node projection.

From ~/CODES/TMS_BFIELD_DEC2026:
  ./.venv/bin/python scripts/audit_fem_nodal_projection_sensitivity_v1.py --current 40

Compares original element-local linear B and two artificial continuous nodal
projections (simple and tetra-volume-weighted averaging of element-local B
at coincident vertices). PROJECTIONS ARE DIAGNOSTIC COUNTERFACTUALS, NOT
PHYSICALLY APPROVED CORRECTIONS. Uses 4-point tetrahedral interior quadrature.
Only the first Plate1/Plate2 files of each 15/40/80mm family are sampled.
Original maps, raw FLDs, GDMLs, and baseline B_rep files are untouched.
"""
from __future__ import annotations
import argparse, json
from collections import defaultdict
from itertools import combinations
from pathlib import Path
import numpy as np

VERT_ROWS = (0, 4, 7, 9)
KEY_TOL_M = 1e-8
BARY = np.full((4,4), 0.1381966011250105, dtype=np.float64)
np.fill_diagonal(BARY, 0.5854101966249685)
FACES = tuple(combinations(range(4), 3))

def require(ok,msg):
    if not ok: raise ValueError(msg)

def key(pos):
    return tuple(int(v) for v in np.rint(np.asarray(pos)/KEY_TOL_M).astype(np.int64))

def load(path):
    require(path.is_file(), f'Missing input: {path}')
    with path.open(errors='replace') as f:
        lines = [f.readline(), f.readline()]
    require(lines[0].strip().startswith('Vector data') and lines[1].strip().startswith('NumElems'),
            f'Unexpected FLD header: {path}')
    count = int(lines[1].split()[-1])
    rows = np.loadtxt(path, skiprows=2)
    require(rows.ndim == 2 and rows.shape == (count*10,6) and np.all(np.isfinite(rows)),
            f'Invalid FLD records: {path}')
    return rows.reshape(-1,10,6)

def metrics(arr,vol):
    q = np.einsum('qv,evc->eqc', BARY, arr)
    norms = np.linalg.norm(q,axis=2)
    return float(np.dot(norms.mean(axis=1),vol)/vol.sum()),q

def jumps(xyz,original,projected):
    faces=defaultdict(list)
    for eid in range(len(xyz)):
        for face in FACES:
            keys=tuple(key(xyz[eid,i]) for i in face)
            if len(set(keys)) != 3: continue
            fv0=original[eid,list(face)].mean(axis=0)
            fv1=projected[eid,list(face)].mean(axis=0)
            faces[tuple(sorted(keys))].append((fv0,fv1))
    raw=[];proj=[]
    for v in faces.values():
        if len(v)==2:
            raw.append(float(np.linalg.norm(v[0][0]-v[1][0])))
            proj.append(float(np.linalg.norm(v[0][1]-v[1][1])))
        elif len(v)>2:
            raise ValueError('Nonmanifold face in test mesh')
    return np.asarray(raw),np.asarray(proj)

def analyze(cells):
    xyz=np.asarray(cells[:,VERT_ROWS,:3],dtype=np.float64)
    orig=np.asarray(cells[:,VERT_ROWS,3:],dtype=np.float64)
    mat=np.stack([xyz[:,j]-xyz[:,0] for j in (1,2,3)],axis=-1)
    vol=np.abs(np.linalg.det(mat))/6
    require(bool(np.all(vol>1e-16)), 'Zero-volume tetrahedron')
    owners=defaultdict(list)
    for e in range(len(xyz)):
        for j in range(4):owners[key(xyz[e,j])].append((e,j))
    uv=np.empty_like(orig);wv=np.empty_like(orig)
    affected=0
    for entries in owners.values():
        values=np.asarray([orig[e,j] for e,j in entries])
        weights=np.asarray([vol[e] for e,j in entries])
        avg=values.mean(axis=0)
        weighted=np.average(values,axis=0,weights=weights)
        if len(entries)>1:affected+=1
        for e,j in entries: uv[e,j]=avg;wv[e,j]=weighted
    m0,q0=metrics(orig,vol)
    mu,qu=metrics(uv,vol)
    mw,qw=metrics(wv,vol)
    jump0,jumpw=jumps(xyz,orig,wv)
    require(len(jump0)>0, 'No shared faces detected')
    d=np.linalg.norm(qw-q0,axis=2)
    weighted_rmse=float(np.sqrt(np.dot((d*d).mean(axis=1),vol)/vol.sum()))
    return {
      'tetrahedra':len(xyz), 'unique_vertices':len(owners),
      'vertices_shared_by_multiple_elements':affected, 'true_shared_faces':len(jump0),
      'original_volume_mean_Bmag_T':m0,
      'hypothetical_unweighted_nodal_mean_Bmag_T':mu,
      'hypothetical_volweighted_nodal_mean_Bmag_T':mw,
      'volweighted_delta_Bmag_pct':100*(mw/m0-1),
      'unweighted_delta_Bmag_pct':100*(mu/m0-1),
      'volweighted_B_vector_RMSE_T':weighted_rmse,
      'original_faces_over_0p1T':int(np.sum(jump0>0.1)),
      'original_face_jump_max_T':float(jump0.max()),
      'projected_face_jump_max_T':float(jumpw.max()),
    }

def selftest():
    c=np.zeros((2,10,6),float)
    v0=np.array([[0,0,0],[1,0,0],[0,1,0],[0,0,1]],float)
    v1=np.array([[0,0,0],[1,0,0],[0,1,0],[0,0,-1]],float)
    for i,(v,b) in enumerate(((v0,[0.,1.,0.]),(v1,[0.,2.,0.]))):
        c[i,VERT_ROWS,:3]=v
        c[i,VERT_ROWS,3:]=b
    r=analyze(c)
    assert r['true_shared_faces']==1 and abs(r['original_face_jump_max_T']-1)<1e-9
    assert r['projected_face_jump_max_T']<1e-12
    assert r['original_faces_over_0p1T']==1
    print('Synthetic shared-face projection test: PASS')

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--current',type=int,choices=(30,40,50),default=40)
    ap.add_argument('--self-test',action='store_true')
    a=ap.parse_args(); selftest()
    if a.self_test:return
    dest=Path(f'output/FEM_NODAL_PROJECTION_SENSITIVITY_{a.current}kA_V1.json')
    require(not dest.exists(), f'Refusing to overwrite {dest}')
    results=[]
    for t in (15,40,80):
        for part in (1,2):
            fn=Path(f'inputs/{a.current}kA/Plate{part}_{t}.fld')
            result=analyze(load(fn))
            result['source_file']=str(fn)
            results.append(result)
            print(f'{fn.name:18s} original_mean={result["original_volume_mean_Bmag_T"]:.6f}T'
                  f' projected_mean={result["hypothetical_volweighted_nodal_mean_Bmag_T"]:.6f}T'
                  f' change={result["volweighted_delta_Bmag_pct"]:+.3f}%'
                  f'  vector_RMSE={result["volweighted_B_vector_RMSE_T"]:.3f}T'
                  f'  original_max_face_jump={result["original_face_jump_max_T"]:.3f}T')
    dest.parent.mkdir(parents=True,exist_ok=True)
    dest.write_text(json.dumps({
        'status':'HYPOTHETICAL_PROJECTION_SENSITIVITY_ONLY_NOT_SOURCE_CORRECTION',
        'current_kA':a.current,
        'method':'average conflicting vertex B over incident tetrahedra; reinterpolate linearly',
        'mean_B':'four-point tetrahedral interior-quadrature, tetra-volume-weighted',
        'scope':'six first plate files only, not full detector or final regional B_rep',
        'caveat':'Lower face jumps are guaranteed by shared-node projection and do not prove physical accuracy.',
        'per_file':results},indent=2)+'\n')
    print('\nSaved:',dest)
    print('Diagnostic only. No mapper, .fld, or GDML modified.')

if __name__ == '__main__': main()
