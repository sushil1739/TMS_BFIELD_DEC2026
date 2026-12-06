#!/usr/bin/env python3
"""Read-only signed-field spot audit for the verified Dec-2026 TMS V2 candidates.

Run from ~/CODES/TMS_BFIELD_DEC2026:
  ./.venv/bin/python scripts/audit_signed_field_v2_three_currents.py

Checks sampled field signs in four X steel columns across all 80 plates and
three excitations; and tests reflection identities at sampled grid points.
The expected + - - + signs are the older GDML/tag convention, NOT a claim
about the *absolute polarity* of Marco's coil excitation.

CAUTION: the parity identities are inherited by construction from the V1
reflection. They check for regressions only. This is NOT independent Maxwell
validation, NOT validation of the GDML position, and NOT simulation-ready.
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
from collections import defaultdict
import numpy as np

BASES = {
  30: Path('output/30kA/element_100mm_v1/mapper_100x100x5mm_y0_fixed_v2'),
  40: Path('output/40kA/dualgrid_element_v1/mapper_100x100x5mm_y0_fixed_v2'),
  50: Path('output/50kA/element_100mm_v1/mapper_100x100x5mm_y0_fixed_v2'),
}
# Consistent with the four-column earlier GDML baseline; not guaranteed as
# the current excitation polarity of Marco's Maxwell solution.
XCOL = (-2800., -900., +900., +2800.)
EXPECT = (+1, -1, -1, +1)
YSAMP = (0., 300., 700., 1100.)
THRESH_T = 0.10  # purely a sign-decision threshold; small |By| is ambiguous
REGION = {15:'R1',40:'R2',80:'R3'}

def require(test, why):
    if not test: raise ValueError(why)

def exact_index(a, x):
    ids = np.flatnonzero(np.isclose(a,x,rtol=0,atol=1e-6))
    require(len(ids)==1, f'Grid coordinate {x} missing or duplicate')
    return int(ids[0])

def self_test():
    # A vector field even in By and Bz, odd in Bx under x-reflection;
    # Bx/By even and Bz odd under y-reflection.
    src = np.array([.12,-1.31,.03])
    original = src.copy()
    mirrorx = np.array([-src[0],src[1],src[2]])
    mirrory = np.array([src[0],src[1],-src[2]])
    assert np.max(np.abs(original - mirrorx*np.array([-1,1,1]))) == 0
    assert np.max(np.abs(original - mirrory*np.array([1,1,-1]))) == 0
    assert list(EXPECT) == [1,-1,-1,1]
    print('Synthetic x/y parity test: PASS')

def audit_one(current):
    d=BASES[current]
    require(d.is_dir(), f'{current} kA: V2 candidate directory does not exist: {d}')
    vfile=d/'verification_independent_v2.json'
    require(vfile.is_file(), f'{current}: V2 independent verification missing')
    vr=json.loads(vfile.read_text())
    require(vr.get('overall_status')=='PASS_Y0_ONLY_NOT_SIMULATION_READY',
            f'{current}: V2 independent verification was not PASS')
    md=json.loads((d/'metadata.json').read_text())
    require(int(md['current_kA'])==current and len(md['plates'])==80,
            f'{current}: unexpected metadata')
    with np.load(d/'full_gdml_candidate/axes_mm.npz') as axes:
        xx,yy,zz,pz=[axes[k].copy() for k in ('x_mm','y_mm','z_mm','plate_at_z')]
    B=np.load(d/'full_gdml_candidate/B_xyz_T.npy',mmap_mode='r')
    valid=np.load(d/'full_gdml_candidate/valid.npy',mmap_mode='r')
    require(B.shape == (len(zz),len(yy),len(xx),3), 'Array shape unexpected')
    require(valid.shape == B.shape[:3], 'Mask shape unexpected')
    require(np.array_equal(xx,-xx[::-1]) and np.array_equal(yy,-yy[::-1]),
            'Full grid is not symmetric around X=0 and Y=0')
    ix=[exact_index(xx,a) for a in XCOL]
    iy=[exact_index(yy,a) for a in YSAMP]
    data=defaultdict(lambda:[[],[],[],[]])
    auditstats=defaultdict(lambda:dict(
        x_parity_checked=0,x_parity_max_T=0.,
        y_parity_checked=0,y_parity_max_T=0.,
        missing=0))
    for plate in md['plates']:
        p=int(plate['index']); t=int(plate['thickness_mm']); r=REGION[t]
        zs=np.flatnonzero(pz==p)
        require(len(zs)==t//5, f'Plate {p} Z plane count wrong')
        chosen=sorted(set((int(zs[0]),int(zs[len(zs)//2]),int(zs[-1]))))
        for iz in chosen:
            for j,jy in enumerate(iy):
                ym=exact_index(yy,-YSAMP[j])
                for col,xidx in enumerate(ix):
                    xmirror=exact_index(xx,-XCOL[col]);
                    if not valid[iz,jy,xidx]:
                        auditstats[r]['missing'] += 1
                        continue
                    b=np.asarray(B[iz,jy,xidx,:],dtype=float)
                    require(np.all(np.isfinite(b)),f'{current} {r}: invalid finite B')
                    data[r][col].append(float(b[1]))
                    if bool(valid[iz,jy,xmirror]):
                        b2=np.asarray(B[iz,jy,xmirror,:],dtype=float)
                        residual=np.max(np.abs(b-np.array([-1,1,1])*b2))
                        auditstats[r]['x_parity_checked']+=1
                        auditstats[r]['x_parity_max_T']=max(auditstats[r]['x_parity_max_T'],float(residual))
                    if bool(valid[iz,ym,xidx]):
                        b2=np.asarray(B[iz,ym,xidx,:],dtype=float)
                        residual=np.max(np.abs(b-np.array([1,1,-1])*b2))
                        auditstats[r]['y_parity_checked']+=1
                        auditstats[r]['y_parity_max_T']=max(auditstats[r]['y_parity_max_T'],float(residual))
    result={'current_kA':current,'candidate':str(d),
            'sampled_X_mm':XCOL,'sampled_Y_mm':YSAMP,
            'design_expected_By_signs':EXPECT,'near_zero_ambiguity_threshold_T':THRESH_T,
            'regions':{}}
    print(f'\n{current} kA | V2 verified | target GDML/tag sign pattern: + - - +')
    for r in ('R1','R2','R3'):
        cs=[]
        for col in range(4):
            values=np.asarray(data[r][col],dtype=float)
            require(len(values)>0,f'{current} {r}: NO samples for column {col}')
            strong=values[np.abs(values)>=THRESH_T]
            frac=(float(np.mean(np.sign(strong)==EXPECT[col])) if len(strong) else None)
            cs.append(dict(x_mm=XCOL[col],sample_count=len(values),
                           sign_decidable_count=len(strong),
                           By_median_T=float(np.median(values)),
                           fraction_matching_GDML_sign=frac))
        m=[float(c['By_median_T']) for c in cs]
        s=' '.join('+' if a>THRESH_T else '-' if a < -THRESH_T else '?' for a in m)
        print(f'  {r}: median By left→right {m[0]:+.3f}, {m[1]:+.3f}, '
              f'{m[2]:+.3f}, {m[3]:+.3f} T | signs {s}')
        v=auditstats[r]
        print(f'      sample-based parity residuals: x max {v["x_parity_max_T"]:.2e} T, '
              f'y max {v["y_parity_max_T"]:.2e} T; missing selected samples {v["missing"]}')
        result['regions'][r]=dict(columns=cs,median_sign_pattern=s,
                                  sampled_parity=v)
    return result

def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--self-test',action='store_true')
    args=a.parse_args()
    self_test()
    if args.self_test:return
    out=Path('output/V2_SIGNED_FIELD_THREE_CURRENTS_DIAGNOSTIC.json')
    require(not out.exists(),f'Refusing to overwrite prior report: {out}')
    allresults=[audit_one(c) for c in (30,40,50)]
    rep={'note':'DIAGNOSTIC ONLY. Mirror parity holds by construction; Maxwell polarity '
         'and source-export correctness remain independently unverified.',
         'currents':allresults,
         'next_validation':'Obtain independent Maxwell vector field values at known XYZ; '
         'compare all three vector components against mapper at matching points.'}
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('x') as f:json.dump(rep,f,indent=2);f.write('\n')
    print(f'\nSaved: {out}\nRead-only: source .fld, V2 arrays, and GDML unchanged.')

if __name__=='__main__':main()
