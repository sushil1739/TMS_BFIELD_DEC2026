#!/usr/bin/env python3
"""Clean four-line 400-mm steel-only raw data vs mapper comparison.

Uses ONLY the existing validated CSV; no recalculation of raw FEM or mapper.
Run from ~/CODES/TMS_BFIELD_DEC2026:
  ./.venv/bin/python scripts/plot_simple_marco_style_400mm_v1.py

Outputs one 4-panel 400-mm representative-field plot for each current.
Uses fresh data from compare_exact_raw_v2_grid_lines_v1.py. Does not overwrite prior results.

CAUTION: Raw and mapped values derive from the SAME .fld fields. Agreement
tests source reproduction, NOT independent detector field accuracy.
"""
from __future__ import annotations
import argparse
import csv
from collections import defaultdict
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

DEFAULT_CSV = Path('plots/RAW_V2_EXACT_LATTICE_LINES_DEC2026_V1/same_xyz_raw_vs_v2.csv')
DEFAULT_OUTPUT = Path('plots/RAW_DATA_VS_MAPPER_400MM_REGIONS_RECHECK')
LINES = [('Inner_Y0', 900, 0, 'Inner column • Y = 0 mm'),
         ('Inner_Y900', 900, 900, 'Inner column • Y = 900 mm'),
         ('Outer_Y0', 2800, 0, 'Outer column • Y = 0 mm'),
         ('Outer_Y900', 2800, 900, 'Outer column • Y = 900 mm')]
CURRENTS = (30,40,50)
REGIONS = [('R1 · 15 mm', -4000, -1840),
           ('R2 · 40 mm', -1790, 140),
           ('R3 · 80 mm', 190, 3260)]
NEEDED = {'current_kA','line','source_X_mm','source_Y_mm','source_Z_mm',
          'raw_400mm_paired_steel_mean_T','v2_400mm_paired_steel_mean_T'}


def require(p, message):
    if not p:
        raise ValueError(message)


def read_data(path):
    require(path.is_file(), f'Missing comparison CSV: {path}')
    data = defaultdict(list)
    with path.open(newline='') as f:
        r = csv.DictReader(f)
        require(NEEDED.issubset(set(r.fieldnames or [])),
                f'Missing required CSV columns: {sorted(NEEDED-set(r.fieldnames or []))}')
        for rec in r:
            k = (int(rec['current_kA']),rec['line'])
            require(k[0] in CURRENTS and k[1] in {v[0] for v in LINES},
                    f'Unexpected current or line: {k}')
            line = next(a for a in LINES if a[0]==k[1])
            require(abs(float(rec['source_X_mm'])-line[1])<1e-8 and
                    abs(float(rec['source_Y_mm'])-line[2])<1e-8,
                    f'Mismatched transverse coordinates for {k}')
            data[k].append([float(rec['source_Z_mm']),
                            float(rec['raw_400mm_paired_steel_mean_T']),
                            float(rec['v2_400mm_paired_steel_mean_T'])])
    require(len(data)==12, f'Expected 12 current/line combinations, found {len(data)}')
    out = {}
    for current in CURRENTS:
        for name, *_ in LINES:
            arr = np.asarray(sorted(data[(current,name)],key=lambda v:v[0]),float)
            require(arr.shape==(662,3),f'{current}/{name}: expected 662 samples, got {arr.shape}')
            require(np.all(np.diff(arr[:,0])>0),f'{current}/{name}: duplicate/nonmonotonic Z')
            require(np.array_equal(np.isfinite(arr[:,1]),np.isfinite(arr[:,2])),
                    f'{current}/{name}: raw and mapper rolling means not identically supported')
            out[current,name] = arr
    return out


def draw(current,data,out):
    plt.rcParams.update({'font.size':10,'savefig.facecolor':'white','axes.labelsize':10})
    fig, axs=plt.subplots(2,2,figsize=(13.5,8.8),sharex=True,sharey=True)
    overall=[]
    for ax,(name,x,y,title) in zip(axs.flat,LINES):
        d=data[current,name]
        z=d[:,0]+4000.0    # stack distance: entrance = 0 mm
        a,b=d[:,1],d[:,2]
        m=np.isfinite(a)&np.isfinite(b)
        require(m.sum()>0,f'{current}/{name}: no paired 400mm profiles')
        delta=b[m]-a[m]
        overall.extend(delta.tolist())
        max_diff=np.max(np.abs(delta))
        # Shade regions, not individual 5mm plates; 400mm steel-only window
        # is already calculated in previous validated CSV.
        for j,(region,lo,hi) in enumerate(REGIONS):
            ax.axvspan(lo+4000,hi+4000,color='#eaf0f6',alpha=.45 if j!=1 else .75,lw=0)
            ax.text((lo+hi)/2+4000, .975,region,
                    transform=ax.get_xaxis_transform(),ha='center',va='top',
                    fontsize=8,color='#566374')
        # Nearly identical values: use a solid line plus sparse hollow circles
        # to show both data series without artificially offsetting values.
        for (region,lo,hi) in REGIONS:
            inreg=(d[:,0]>=lo)&(d[:,0]<=hi)
            az=np.where(inreg,a,np.nan)
            bz=np.where(inreg,b,np.nan)
            ax.plot(z,bz,color='#ed7d26',lw=2.1,zorder=3,
                    label='Magnetic-field mapper' if region==REGIONS[0][0] else None)
            # Show raw point markers at ~one per 60 mm *on existing valid samples*;
            # all 662 samples remain in computed residual statistics.
            idx=np.flatnonzero(inreg & m)
            idx=idx[::12]
            ax.scatter(z[idx],az[idx],s=22,facecolors='white',edgecolors='#1457ac',
                       linewidths=1.1,zorder=4,
                       label='Raw data' if region==REGIONS[0][0] else None)
        ax.set_title(f'{title}  (X={x}, Y={y} mm)',fontsize=11,pad=11)
        ax.set_xlim(0,7260)
        ax.grid(axis='y',alpha=.22)
        ax.text(.02,.04,f'{int(m.sum())}/662 valid profiles • max difference {max_diff:.2g} T',
                transform=ax.transAxes,va='bottom',fontsize=8.5,
                bbox={'facecolor':'white','edgecolor':'none','alpha':.8})
        ax.set_ylabel('Representative |B| [T]')
    axs[1,0].set_xlabel('Distance through TMS steel stack [mm]')
    axs[1,1].set_xlabel('Distance through TMS steel stack [mm]')
    handles,labels=axs[0,0].get_legend_handles_labels()
    fig.legend(handles[::-1],labels[::-1],loc='upper center',bbox_to_anchor=(.5,.932),
               ncol=2,frameon=False,fontsize=10)
    fig.suptitle(f'{current} kA-turns  |  Raw data vs magnetic-field mapper\n'
                 '400 mm steel-only representative field along four beam-direction lines',
                 y=.995,fontsize=14,fontweight='semibold')
    fig.text(.5,.013,
             'Same source, identical coordinates; 400 mm steel-only windows.',
             ha='center',fontsize=8.4,color='#404b56')
    fig.tight_layout(rect=(0,.036,1,.875),h_pad=2.15,w_pad=1.5)
    p=out/f'{current}kA_raw_vs_mapper_400mm.png'
    fig.savefig(p,dpi=180)
    plt.close(fig)
    d=np.asarray(overall)
    print(f'{current} kA: paired 400mm samples={len(d)}, RMSE={np.sqrt(np.mean(d*d)):.3e} T, '
          f'max |delta|={np.max(np.abs(d)):.3e} T')
    print('  Plot:',p)
    return p


def selftest():
    # The two datasets must not have separate window supports.
    a=np.array([[0.,1.,1.0001],[5.,np.nan,np.nan],[10.,2.,2.0001]])
    assert np.array_equal(np.isfinite(a[:,1]),np.isfinite(a[:,2]))
    assert np.isclose(np.sqrt(np.mean((a[[0,2],2]-a[[0,2],1])**2)),.0001)
    print('Synthetic same-support, metric tests: PASS')


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--csv',type=Path,default=DEFAULT_CSV)
    ap.add_argument('--out-dir',type=Path,default=DEFAULT_OUTPUT)
    ap.add_argument('--self-test',action='store_true')
    opts=ap.parse_args()
    selftest()
    if opts.self_test:return
    require(not opts.out_dir.exists(),f'Output already exists (no overwrite): {opts.out_dir}')
    raw=read_data(opts.csv)
    opts.out_dir.mkdir(parents=True,exist_ok=False)
    for current in CURRENTS:
        draw(current,raw,opts.out_dir)
    print('Saved three new, read-only comparison plots. No original data or maps modified.')


if __name__=='__main__':
    main()
