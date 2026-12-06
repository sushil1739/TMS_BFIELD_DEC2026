#!/usr/bin/env python3
"""Read-only, source-local Marco 4-line check on new December TMS .fld and V2.

Four OLD polyline geometries, in source-local mm:
  P1: X=10,   Y=0,   Z=-4000..3260
  P2: X=2795, Y=0,   Z=-4000..3260
  P3: X=2795, Y=900, Z=-4000..3260
  P4: X=10,   Y=900, Z=-4000..3260
These reproduce the OLD line definitions but ARE NOT proven to be the paths
of the new 2026 'comb' CSV exports. This script does not compare with 'comb'.

Evaluates original source .fld piecewise-linear tetrahedral B at EXACT XYZ
and the verified V2 quarter-grid B at SAME XYZ (strict trilinear), never
extrapolates or substitutes a nearest grid coordinate. Shared-tetrahedron
conflicts in original source are marked ambiguous, not silently averaged.
Computes 400mm within-region steel-sample-weighted profiles only if 98%+ of
the expected 5mm steel samples in a window are supported. Original inputs are
never changed. This audit does NOT establish independent physical accuracy.

Run from ~/CODES/TMS_BFIELD_DEC2026:
  ./.venv/bin/python scripts/validate_marco_four_polylines_new_v2.py
Requires numpy and matplotlib in .venv, and earlier verified V2 candidates.
"""
from __future__ import annotations
import argparse, csv, json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

MAPS={
  30:Path('output/30kA/element_100mm_v1/mapper_100x100x5mm_y0_fixed_v2'),
  40:Path('output/40kA/dualgrid_element_v1/mapper_100x100x5mm_y0_fixed_v2'),
  50:Path('output/50kA/element_100mm_v1/mapper_100x100x5mm_y0_fixed_v2'),
}
LINES=[('P1',10.,0.), ('P2',2795.,0.), ('P3',2795.,900.), ('P4',10.,900.)]
VERTEX=(0,4,7,9)
OUT=Path('plots/MARCO_FOUR_EXACT_SOURCE_LINES_V2_DEC2026_V1')
EPS=1.e-9
CONSISTENT_T=1.e-6  # if two elements' B differ by <= 1 microtesla, treat as numerically matching


def must(cond,msg):
    if not cond: raise ValueError(msg)


def load_current(current):
    root=MAPS[current]
    ck=root/'verification_independent_v2.json'
    must(ck.exists(),f'Missing independent V2 verification: {ck}')
    verdict=json.loads(ck.read_text())
    must(verdict.get('overall_status')=='PASS_Y0_ONLY_NOT_SIMULATION_READY',
         f'V2 independent verification status unexpected for {current} kA')
    info=json.loads((root/'metadata.json').read_text())
    plates=info['plates']
    must(len(plates)==80 and [p['thickness_mm'] for p in plates]==[15]*34+[40]*22+[80]*24,
         'Unexpected source plate layout')
    src=root/'quarter_source'
    with np.load(src/'axes_mm.npz') as f:
        axes={name:f[name].copy() for name in ('x_mm','y_mm','z_mm','plate_at_z')}
    b=np.load(src/'B_xyz_T.npy',mmap_mode='r')
    valid=np.load(src/'valid.npy',mmap_mode='r')
    nz,ny,nx=valid.shape
    must(b.shape==(nz,ny,nx,3),'B and valid shape mismatch')
    must((nz,ny,nx)==(len(axes['z_mm']),len(axes['y_mm']),len(axes['x_mm'])),
         'Grid shape and axes mismatch')
    must(np.allclose(np.diff(axes['z_mm']),5.),'Expected 5 mm longitudinal grid')
    return plates,axes,valid,b


def corners(grid,value):
    grid=np.asarray(grid,float)
    if value < grid[0]-1e-9 or value>grid[-1]+1e-9: return ()
    idx=int(np.searchsorted(grid,value))
    for j in (idx,idx-1):
        if 0<=j<len(grid) and abs(grid[j]-value)<1e-7: return ((j,1.),)
    if idx==0 or idx==len(grid): return ()
    f=(value-grid[idx-1])/(grid[idx]-grid[idx-1])
    return ((idx-1,1.-f),(idx,f))


def mapper_line(axes,valid,B,x,y,zindices):
    cx=corners(axes['x_mm'],x)
    cy=corners(axes['y_mm'],y)
    out=np.full((len(zindices),3),np.nan,float)
    if not cx or not cy: return out
    for j,zi in enumerate(zindices):
        val=np.zeros(3)
        for ix,wx in cx:
            for iy,wy in cy:
                if not bool(valid[zi,iy,ix]): break
                bvec=np.asarray(B[zi,iy,ix],float)
                if not np.all(np.isfinite(bvec)): raise ValueError('Valid V2 field has NaN')
                val+=wx*wy*bvec
            else:
                continue
            break
        else:
            out[j]=val
    return out


def read_fld(path):
    with path.open('r') as f:
        title=f.readline().strip()
        count=f.readline().split()
        must(title.startswith('Vector data') and len(count)==2 and count[0]=='NumElems',
             f'Bad FLD header: {path}')
        n=int(count[1]); data=np.loadtxt(f,dtype=np.float64)
    must(data.shape==(n*10,6) and np.isfinite(data).all(),
         f'Bad FLD records: {path}')
    return data.reshape(n,10,6)


def exact_source_line(elements,x_mm,y_mm,z_mm):
    """Return field where unique or mutually consistent; never choose conflicting hits."""
    x,y=float(x_mm)/1000.,float(y_mm)/1000.
    z=np.asarray(z_mm,float)/1000.
    choices=[[] for _ in z]
    for e in elements:
        coords=e[list(VERTEX),:3]
        fields=e[list(VERTEX),3:]
        lo,hi=coords.min(axis=0),coords.max(axis=0)
        if x<lo[0]-EPS or x>hi[0]+EPS or y<lo[1]-EPS or y>hi[1]+EPS:
            continue
        picks=np.flatnonzero((z>=lo[2]-EPS)&(z<=hi[2]+EPS))
        if len(picks)==0: continue
        J=np.column_stack([coords[i]-coords[0] for i in (1,2,3)])
        must(abs(np.linalg.det(J))>1e-15,'Degenerate tetrahedron')
        xyz=np.column_stack((np.full(len(picks),x),np.full(len(picks),y),z[picks]))
        uvw=np.linalg.solve(J,(xyz-coords[0]).T).T
        lam=np.column_stack((1.-uvw.sum(axis=1),uvw))
        inside=np.all(lam>=-EPS,axis=1)&np.all(lam<=1.+EPS,axis=1)
        for i,v in zip(picks[inside],lam[inside]@fields):
            choices[int(i)].append(v)
    result=np.full((len(z),3),np.nan)
    hits=np.zeros(len(z),np.int16)
    spread=np.zeros(len(z))
    for i,group in enumerate(choices):
        if len(group)==0: continue
        a=np.asarray(group)
        hits[i]=len(a)
        spread[i]=float(np.max(np.linalg.norm(a[:,None,:]-a[None,:,:],axis=2)))
        if spread[i]<=CONSISTENT_T:
            result[i]=a[0]
    return result,hits,spread


def mags(b):
    return np.where(np.isfinite(b).all(axis=1),np.linalg.norm(np.nan_to_num(b),axis=1),np.nan)


def region(t):
    return 'R1' if t==15 else ('R2' if t==40 else 'R3')


def rolling_steel(z,plate_at_z,plates,mag,steel_z):
    """Per 400mm physical-Z window, within the same thickness region only.

    Discrete 5mm midpoint integration approximates steel overlap; requiring
    >=98% availability avoids silently weighting only a biased supported slice.
    No output is provided where support is incomplete.
    """
    out=np.full(len(z),np.nan)
    count=np.zeros(len(z),int)
    frac=np.zeros(len(z))
    region_ids=np.full(len(z),'',dtype='<U2')
    thickness=np.array([p['thickness_mm'] for p in plates])
    for i in np.flatnonzero(steel_z):
        th=thickness[plate_at_z[i]]
        sel=steel_z & (thickness[np.maximum(plate_at_z,0)]==th) & (np.abs(z-z[i])<=200.+1.e-8)
        n=int(sel.sum());count[i]=n
        ok=sel & np.isfinite(mag)
        n_ok=int(ok.sum());frac[i]=n_ok/max(n,1)
        region_ids[i]=region(th)
        if n and n_ok/n>=.98:
            out[i]=float(mag[ok].mean())
    return out,count,frac,region_ids


def synthetic_test():
    # A field linear in X and Y is recovered by bilinear interpolation.
    axes={'x_mm':np.array([0.,100.]),'y_mm':np.array([0.,100.]),'z_mm':np.array([2.5])}
    v=np.ones((1,2,2),bool)
    arr=np.zeros((1,2,2,3))
    for iy in range(2):
        for ix in range(2): arr[0,iy,ix]=[ix,iy,1.]
    r=mapper_line(axes,v,arr,25.,75.,[0])
    must(np.allclose(r[0],[.25,.75,1.]),'Mapper interpolation failed')
    v[0,0,0]=False
    must(np.isnan(mapper_line(axes,v,arr,25.,75.,[0])).all(),
         'Masked grid corner incorrectly interpolated')
    # One valid tetrahedron, with constant field.
    raw=np.zeros((10,6))
    raw[list(VERTEX),:3]=[[0,0,0],[1,0,0],[0,1,0],[0,0,1]]
    raw[list(VERTEX),3:]=[0,1.5,0]
    out,h,dis=exact_source_line(np.array([raw]),100,100,[100,900])
    must(h.tolist()==[1,0] and np.allclose(out[0],[0,1.5,0]),'Raw source test failed')
    raw2=raw.copy();raw2[list(VERTEX),3:]=[0,0.5,0]
    out,h,dis=exact_source_line(np.array([raw,raw2]),100,100,[100])
    must(h[0]==2 and np.isnan(out[0]).all() and dis[0]>.9,
         'Shared-source conflict should remain undefined')
    print('Synthetic exact-tetra and strict-V2 interpolation tests: PASS')


def main():
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument('--self-test',action='store_true')
    arg.add_argument('--out-dir',type=Path,default=OUT)
    a=arg.parse_args()
    synthetic_test()
    if a.self_test:return
    must(not a.out_dir.exists(),f'Refusing to overwrite output: {a.out_dir}')
    summaries=[];series=[];curves={}
    for current in (30,40,50):
        plates,ax,mask,field=load_current(current)
        z=ax['z_mm']; p_at_z=ax['plate_at_z']
        steel=p_at_z>=0
        must(int(steel.sum())==662,'Expected 662 sampled steel Z planes')
        values={}
        for line,x,y in LINES:
            raw_v=np.full((len(z),3),np.nan); mh=np.zeros(len(z),int); spreads=np.zeros(len(z))
            for p in plates:
                ip=int(p['index'])
                ids=np.flatnonzero(p_at_z==ip)
                # Plate1 is inner X, Plate2 outer X. Verify by actual geometry anyway.
                src=Path(f'inputs/{current}kA')
                fname=p['source_files'][0 if x<=1860 else 1]
                elements=read_fld(src/fname)
                vec,hits,delta=exact_source_line(elements,x,y,z[ids])
                raw_v[ids]=vec; mh[ids]=hits; spreads[ids]=delta
            mz=mapper_line(ax,mask,field,x,y,np.flatnonzero(steel))
            map_v=np.full_like(raw_v,np.nan)
            map_v[steel]=mz
            raw_m, map_m=mags(raw_v),mags(map_v)
            source_good=np.isfinite(raw_m);map_good=np.isfinite(map_m)
            matching=steel & source_good & map_good
            diff=map_m[matching]-raw_m[matching]
            raw_roll,window_n,raw_coverage,reg=rolling_steel(z,p_at_z,plates,raw_m,steel)
            map_roll,_,map_coverage,_=rolling_steel(z,p_at_z,plates,map_m,steel)
            summary={
                'current_kA':current,'polyline':line,'x_mm':x,'y_mm':y,
                'total_steel_z_samples':int(steel.sum()),
                'raw_exact_supported':int(np.count_nonzero(steel & source_good)),
                'raw_no_tetra':int(np.count_nonzero(steel & (mh==0))),
                'raw_ambiguous_tetra':int(np.count_nonzero(steel & (mh>1) & (spreads>CONSISTENT_T))),
                'raw_multi_consistent':int(np.count_nonzero(steel & (mh>1)&(spreads<=CONSISTENT_T))),
                'v2_supported':int(np.count_nonzero(steel & map_good)),
                'raw_v2_matched_samples':int(matching.sum()),
                'raw_v2_magnitude_rmse_T':float(np.sqrt(np.mean(diff**2))) if len(diff) else None,
                'raw_v2_magnitude_mae_T':float(np.mean(np.abs(diff))) if len(diff) else None,
                'raw_v2_vector_rmse_T':float(np.sqrt(np.mean(np.sum((map_v[matching]-raw_v[matching])**2,axis=1)))) if len(diff) else None,
                'raw_400mm_profiles_supported':int(np.count_nonzero(np.isfinite(raw_roll))),
                'v2_400mm_profiles_supported':int(np.count_nonzero(np.isfinite(map_roll))),
                'warning':'Source-vs-V2 is NOT independent Maxwell validation; original .fld has element-face jumps'
            }
            summaries.append(summary)
            values[line]=(raw_m,map_m,raw_roll,map_roll)
            print(f'{current} kA {line} X={x:g} Y={y:g}: source valid {summary["raw_exact_supported"]}/662; '
                  f'V2 valid {summary["v2_supported"]}/662; matched {matching.sum()}; '
                  f'ambiguous raw {summary["raw_ambiguous_tetra"]}; '
                  f'raw 400mm supported {summary["raw_400mm_profiles_supported"]}',flush=True)
            if len(diff):
                print(f'   matched raw .fld versus V2: RMSE={summary["raw_v2_magnitude_rmse_T"]:.5g} T '
                      f'(source-derived, NOT independent)',flush=True)
            for i in range(len(z)):
                if not steel[i]:continue
                series.append((current,line,x,y,float(z[i]),reg[i],int(mh[i]),float(spreads[i]),
                               float(raw_m[i]),float(map_m[i]),float(raw_roll[i]),float(map_roll[i]),
                               float(raw_coverage[i]),float(map_coverage[i]),int(window_n[i])))
        curves[current]=values
    a.out_dir.mkdir(parents=True)
    with (a.out_dir/'line_samples_and_profiles.csv').open('x',newline='') as f:
        w=csv.writer(f)
        w.writerow(('current_kA','line','source_local_x_mm','source_local_y_mm','source_local_z_mm',
                    'region','raw_fld_tetra_count','raw_fld_max_disagreement_T',
                    'raw_fld_absB_T_or_NaN','v2_absB_T_or_NaN',
                    'raw_400mm_steel_mean_T_or_NaN','v2_400mm_steel_mean_T_or_NaN',
                    'raw_window_fraction_supported','v2_window_fraction_supported',
                    'window_steel_samples'))
        w.writerows(series)
    (a.out_dir/'summary.json').write_text(json.dumps({
        'status':'SOURCE_DERIVED_LOCAL_LINE_AUDIT_NOT_INDEPENDENT_MAXWELL_VALIDATION',
        'exact_old_polyline_geometry':{'P1':[10,0,-4000,3260], 'P2':[2795,0,-4000,3260],
                                        'P3':[2795,900,-4000,3260],'P4':[10,900,-4000,3260]},
        'no_new_comb_geometry_assumed':True,
        'v2_grid_spacing_mm':[100,100,5],
        'raw_source_conflicting_hits_are_undefined':True,
        'no_extrapolation_or_nearest_x_approximation':True,
        'regional_profiles_steel_only_400mm_require_98pct_supported_samples':True,
        'results':summaries,
    },indent=2)+'\n')
    fig,axes=plt.subplots(4,3,figsize=(15.5,11),sharex=True,constrained_layout=True)
    for ir,(line,x,y) in enumerate(LINES):
        for ic,current in enumerate((30,40,50)):
            ax=axes[ir,ic]
            raw,mapper,rroll,mroll=curves[current][line]
            ax.plot(z,raw,lw=.7,alpha=.55,label='Raw .fld at exact XYZ')
            ax.plot(z,mapper,lw=.8,alpha=.6,label='V2 at exact XYZ')
            ax.plot(z,rroll,lw=1.6,label='Raw 400mm steel mean')
            ax.plot(z,mroll,lw=1.4,ls='--',label='V2 400mm steel mean')
            ax.set_title(f'{line}: X={x:g}, Y={y:g} mm | {current} kA',fontsize=10)
            ax.set_ylabel('|B| [T]')
            ax.grid(alpha=.2)
            if ir==3:ax.set_xlabel('Source-local beam direction Z [mm]')
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc='lower center',ncol=4,fontsize=9)
    fig.suptitle('Marco original 4 XYZ lines tested on new raw FLD and V2 (NOT Maxwell comb CSV matching)',fontsize=12)
    fig.savefig(a.out_dir/'four_lines_raw_vs_v2.png',dpi=170,bbox_inches='tight')
    plt.close(fig)
    print('\nOutput:',a.out_dir)
    print('Files: four_lines_raw_vs_v2.png, line_samples_and_profiles.csv, summary.json')
    print('Warning: X=10 mm is near original source boundary and not necessarily representable')
    print('on the 100mm V2 grid. Unsupported data are shown as gaps, never extrapolated.')
    print('No .fld, V1/V2 or GDML files modified. New comb paths still unverified.')

if __name__=='__main__':main()
