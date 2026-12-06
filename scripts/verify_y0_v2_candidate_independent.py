#!/usr/bin/env python3
"""Independent read-only regression check of source-quarter and full Y=0 V2 repair.

Checks V1 vs V2 NPY arrays, mask, axes, and corresponding full/quarter Y=0
values without importing the V2 builder. Checks exact preservation elsewhere.
Does NOT certify field reflection polarity, continuity, or edep-sim readiness.
Run from TMS_BFIELD_DEC2026 project root:
  ./.venv/bin/python scripts/verify_y0_v2_candidate_independent.py --current 40
"""
import argparse
import json
from pathlib import Path
import numpy as np

BASE={
30:Path('output/30kA/element_100mm_v1/mapper_100x100x5mm_v1'),
40:Path('output/40kA/dualgrid_element_v1/mapper_100x100x5mm_v1'),
50:Path('output/50kA/element_100mm_v1/mapper_100x100x5mm_v1'),
}

def req(cond,msg):
    if not cond:
        raise AssertionError(msg)

def eq(a,b):
    return bool(np.array_equal(a,b,equal_nan=True))

def loadfolder(root,branch):
    p=root/branch
    with np.load(p/'axes_mm.npz') as a:
        axes={k:a[k].copy() for k in ('x_mm','y_mm','z_mm','plate_at_z')}
    return axes,np.load(p/'valid.npy',mmap_mode='r'),np.load(p/'B_xyz_T.npy',mmap_mode='r')

def validate(current):
    old=BASE[current]
    new=old.with_name('mapper_100x100x5mm_y0_fixed_v2')
    req(old.is_dir() and new.is_dir(), 'V1 baseline and/or V2 candidate missing')
    checks={}
    arrays={}
    for branch in ('quarter_source','full_gdml_candidate'):
        a0,v0,b0=loadfolder(old,branch)
        a1,v1,b1=loadfolder(new,branch)
        for k in a0:
            req(np.array_equal(a0[k],a1[k]),f'{branch}: {k} axes changed')
        req(v0.shape==v1.shape==b0.shape[:3]==b1.shape[:3],f'{branch}: array shape changed')
        req(b0.shape==b1.shape and b1.shape[3]==3,f'{branch}: field shape changed')
        yi=np.flatnonzero(np.isclose(a0['y_mm'],0.0,atol=1e-7))
        req(len(yi)==1,f'{branch}: expected one Y=0 plane')
        yi=int(yi[0]); mask0=v0[:,yi,:];mask1=v1[:,yi,:]
        req(not np.any(mask0 & ~mask1),f'{branch}: previously valid Y0 cells were removed')
        added=np.asarray(~mask0 & mask1)
        req(eq(b0[:,yi,:][mask0],b1[:,yi,:][mask0]),f'{branch}: old Y=0 valid B values changed')
        req(np.all(np.isfinite(b1[:,yi,:][added])),f'{branch}: added Y=0 values not finite')
        req(np.all(np.isnan(b0[:,yi,:][added])),f'{branch}: added positions were not NaN')
        req(eq(b0[:,yi,:][~added],b1[:,yi,:][~added]),f'{branch}: non-repair Y=0 values changed')
        # Check entire 3D field, validity and exact values for every non-Y0 layer.
        for jy in range(len(a0['y_mm'])):
            if jy == yi: continue
            req(np.array_equal(v0[:,jy,:],v1[:,jy,:]),f'{branch}: valid mask changed at y-index {jy}')
            req(eq(b0[:,jy,:,:],b1[:,jy,:,:]),f'{branch}: field changed at y-index {jy}')
        count=int(np.count_nonzero(added))
        totalchange=int(np.count_nonzero(v1))-int(np.count_nonzero(v0))
        req(count==totalchange,f'{branch}: changes outside Y=0 or removed points')
        zsteel=np.flatnonzero(a0['plate_at_z']>=0)
        req(not np.any(added[a0['plate_at_z']<0]),f'{branch}: changes on air-gap Z planes')
        bnew=np.asarray(b1[:,yi,:][added])
        checks[branch]={'Y0_repaired_count':count,'full_valid_before':int(np.count_nonzero(v0)),
                        'full_valid_after':int(np.count_nonzero(v1)),
                        'max_abs_Bx_on_repair_T':float(np.max(np.abs(bnew[:,0]))),
                        'max_abs_Bz_on_repair_T':float(np.max(np.abs(bnew[:,2]))),
                        'off_Y0_unchanged':True,'preexisting_Y0_unchanged':True,'axes_unchanged':True}
        arrays[branch]=(a0,v0,b0,a1,v1,b1,added,yi)
        print(f'{branch}: PASS, repaired={count:,}; all non-repaired nodes unchanged',flush=True)
    qa,qv0,qb0,qa1,qv1,qb1,adq,qyi=arrays['quarter_source']
    fa,fv0,fb0,fa1,fv1,fb1,adf,fyi=arrays['full_gdml_candidate']
    req(checks['full_gdml_candidate']['Y0_repaired_count'] == 2*checks['quarter_source']['Y0_repaired_count'],
        'Full reflected added count != 2x quarter added count')
    xq=qa['x_mm'];xf=fa['x_mm']
    iq=np.flatnonzero((xq>=10)&(xq<=3730)&~((xq>1860)&(xq<1880)))
    req(len(iq)==37,f'Expected 37 source-supported positive X cells; got {len(iq)}')
    steel=qa['plate_at_z']>=0
    expect=np.zeros_like(adq,dtype=bool)
    expect[np.ix_(steel,iq)] = True
    req(np.array_equal(adq,expect),'Quarter changes not exactly all supported Y0 steel grid points')
    for i in iq:
        px=np.flatnonzero(np.isclose(xf,+xq[i],atol=1e-7));nx=np.flatnonzero(np.isclose(xf,-xq[i],atol=1e-7))
        req(len(px)==1 and len(nx)==1,'Missing corresponding reflected X grid coordinate')
        xp=int(px[0]);xn=int(nx[0]);B=np.asarray(qb1[steel,qyi,i,:]);
        req(np.array_equal(adf[:,xp],steel) and np.array_equal(adf[:,xn],steel),
            'Full Y=0 repairs do not exactly match reflected source X cells')
        # This confirms only V2's *provisional stored* convention; it does not certify polarity.
        req(eq(np.asarray(fb1[steel,fyi,xp,:]),B*np.array([-1.,-1.,-1.])),
            f'+X provisional sign pattern differs at x={xq[i]}')
        req(eq(np.asarray(fb1[steel,fyi,xn,:]),B*np.array([+1.,-1.,-1.])),
            f'-X provisional sign pattern differs at x={xq[i]}')
    checks['overall_status']='PASS_Y0_ONLY_NOT_SIMULATION_READY'
    print('PASS: exact source-support recovery, 2x full reflection and no unrelated changes.')
    print('Remaining: field polarity, other NaNs, and FEM element-face discontinuities.')
    out=new/'verification_independent_v2.json'
    if out.exists():
        raise FileExistsError(f'Refusing to overwrite existing report: {out}')
    out.write_text(json.dumps(checks,indent=2)+'\n')
    print('Saved:',out)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--current',type=int,choices=(30,40,50),default=40)
    validate(p.parse_args().current)
