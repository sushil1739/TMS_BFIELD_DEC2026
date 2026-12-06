#!/usr/bin/env python3
"""Read-only source-only diagnostic of the December 2026 TMS magnetic-field maps.

Does NOT change source FLD, mapper NPY/TXT, or GDML. No extrapolation.
Reports 30/40/50 kA steel-Z coverage from quarter arrays and, for one
representative plate per thickness at 40 kA, compares the existing strict
interior rule against inclusive tetrahedral face evaluation.

Usage from $HOME/CODES/TMS_BFIELD_DEC2026:
  ./.venv/bin/python scripts/audit_mapper_source_only_v1.py
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np

ROOTS = {
    30: Path("output/30kA/element_100mm_v1/mapper_100x100x5mm_v1"),
    40: Path("output/40kA/dualgrid_element_v1/mapper_100x100x5mm_v1"),
    50: Path("output/50kA/element_100mm_v1/mapper_100x100x5mm_v1"),
}
VERTEX = np.array([0, 4, 7, 9])
TOL = 1e-9


def load_quarter(current):
    p = ROOTS[current] / "quarter_source"
    with np.load(p / "axes_mm.npz") as d:
        x, y, z, plate_at_z = [d[k].copy() for k in ("x_mm", "y_mm", "z_mm", "plate_at_z")]
    valid = np.load(p / "valid.npy", mmap_mode="r")
    B = np.load(p / "B_xyz_T.npy", mmap_mode="r")
    meta = json.loads((ROOTS[current] / "metadata.json").read_text())
    assert valid.shape == (len(z), len(y), len(x))
    assert B.shape == valid.shape + (3,)
    assert len(meta["plates"]) == 80
    return x, y, z, plate_at_z, valid, B, meta


def summary(current, make_plot=False):
    x, y, z, plate_z, valid, B, meta = load_quarter(current)
    steel = plate_z >= 0
    covered = np.asarray(valid[steel])
    bad_finite = int(np.count_nonzero(~np.all(np.isfinite(B[steel]), axis=-1) & covered))
    if bad_finite:
        raise ValueError(f"{current}: {bad_finite} valid=true but nonfinite B vectors")
    X, Y = np.meshgrid(x, y)
    # Envelope is not a steel mask; X=0 is intentionally outside the +X source.
    x0, y0 = np.isclose(X, 0), np.isclose(Y, 0)
    envelope = (X >= 10 - 1e-8) & (X <= 3730 + 1e-8) & (Y >= 0) & (Y <= 2420 + 1e-8)
    region_names = {15: "R1", 40: "R2", 80: "R3"}
    result = {"current_kA": current, "steel_plane_count": int(steel.sum()),
              "quarter_grid_steel_cells": int(covered.size),
              "valid": int(covered.sum()), "missing": int((~covered).sum()),
              "missing_x0_all_y": int(np.count_nonzero((~covered) & x0)),
              "missing_y0_x_nonzero": int(np.count_nonzero((~covered) & y0 & ~x0)),
              "missing_outside_approx_source_bbox": int(np.count_nonzero((~covered) & ~envelope)),
              "missing_inside_approx_source_bbox_excluding_y0": int(np.count_nonzero((~covered) & envelope & ~y0)),
              "bbox_warning": "Bounding rectangle is NOT a physical steel mask; cutouts/boundaries included",
              "regions": {}}
    for th, reg in region_names.items():
        ids = [p["index"] for p in meta["plates"] if p["thickness_mm"] == th]
        zi = np.flatnonzero(np.isin(plate_z, ids))
        v = np.asarray(valid[zi])
        result["regions"][reg] = {
            "thickness_mm": th, "z_planes": len(zi), "valid": int(v.sum()),
            "missing": int((~v).sum()),
            "missing_y0_x_nonzero": int(np.count_nonzero((~v) & y0 & ~x0)),
            "missing_in_bbox_y_positive": int(np.count_nonzero((~v) & envelope & ~y0)),
            "source_bbox_not_geometry": True,
        }
    if make_plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 3, figsize=(13, 4), constrained_layout=True)
        im = None
        for ax, (th, reg) in zip(axes, region_names.items()):
            ids = [p["index"] for p in meta["plates"] if p["thickness_mm"] == th]
            zi = np.flatnonzero(np.isin(plate_z, ids))
            fraction = 100 * np.asarray(valid[zi]).mean(axis=0)
            im = ax.imshow(fraction, origin="lower", interpolation="nearest", vmin=0, vmax=100,
                           cmap="viridis", extent=(x[0]-50,x[-1]+50,y[0]-50,y[-1]+50), aspect="equal")
            ax.set_title(f"{reg}: {th} mm steel")
            ax.set_xlabel("Source-quarter X [mm]")
            ax.set_ylabel("Source-quarter Y [mm]")
        fig.colorbar(im, ax=axes, label="% valid over steel-Z planes", shrink=.8)
        path = Path("plots/MAPPER_SOURCE_ONLY_XY_COVERAGE_40kA_V1.png")
        path.parent.mkdir(exist_ok=True, parents=True)
        fig.savefig(path, dpi=170)
        plt.close(fig)
        print("Saved coverage plot:", path)
    return result


def source_elements(path):
    with path.open() as f:
        header = f.readline().strip()
        nline = f.readline().split()
        if not header.startswith("Vector data") or len(nline) != 2 or nline[0] != "NumElems":
            raise ValueError(f"Unexpected source header in {path}")
        n = int(nline[1]); rows = np.loadtxt(f)
    if rows.shape != (10*n, 6):
        raise ValueError(f"Unexpected raw record count: {path}")
    return rows.reshape(n,10,6)


def inclusive_candidates_one_plane(data, x_mm, y_mm, z_mm):
    """Count tetrahedra containing each XY point, allowing boundary barycentric coordinates.

    On multiply-assigned boundaries, max_difference_to_first_T measures numerical
    ambiguity; this function *never* chooses or writes a value into the mapper.
    """
    n_y, n_x = len(y_mm), len(x_mm)
    hits = np.zeros((n_y, n_x), np.int32)
    first = np.full((n_y, n_x, 3), np.nan)
    max_delta = np.zeros((n_y, n_x), float)
    z = z_mm/1000
    x, y = x_mm/1000, y_mm/1000
    for element in data:
        v = element[VERTEX, :3]; bv = element[VERTEX, 3:]
        lo, hi = v.min(axis=0), v.max(axis=0)
        if not (lo[2]-1e-12 <= z <= hi[2]+1e-12):
            continue
        xi = np.flatnonzero((x >= lo[0]-1e-12) & (x <= hi[0]+1e-12))
        yi = np.flatnonzero((y >= lo[1]-1e-12) & (y <= hi[1]+1e-12))
        if not len(xi) or not len(yi):
            continue
        j = np.column_stack((v[1]-v[0], v[2]-v[0], v[3]-v[0]))
        if abs(np.linalg.det(j)) < 1e-15:
            raise ValueError("Degenerate tetrahedron")
        ix, iy = np.meshgrid(xi, yi)
        xx, yy = np.meshgrid(x[xi], y[yi])
        p = np.column_stack((xx.ravel(), yy.ravel(), np.full(xx.size, z)))
        uvw = (p-v[0]) @ np.linalg.inv(j).T
        lam = np.column_stack((1-uvw.sum(axis=1), uvw))
        inside = np.all(lam >= -TOL,axis=1) & np.all(lam <= 1+TOL,axis=1)
        for iy0, ix0, B0 in zip(iy.ravel()[inside], ix.ravel()[inside], lam[inside] @ bv):
            h = hits[iy0,ix0]
            if h == 0: first[iy0,ix0] = B0
            else: max_delta[iy0,ix0] = max(max_delta[iy0,ix0], float(np.linalg.norm(B0-first[iy0,ix0])))
            hits[iy0,ix0] += 1
    return hits, max_delta


def boundary_test_40():
    x, y, z, plate_z, valid, _, meta = load_quarter(40)
    out={}
    src=Path("inputs/40kA")
    for th, r in ((15,"R1"),(40,"R2"),(80,"R3")):
        plate=next(p for p in meta["plates"] if p["thickness_mm"]==th)
        zi = int(np.argmin(np.abs(z-plate["center_mm"])))
        assert plate_z[zi] == plate["index"]
        hits=np.zeros((len(y),len(x)), np.int32)
        spread=np.zeros_like(hits, float)
        for filename in plate["source_files"]:
            data=source_elements(src/filename)
            h,s=inclusive_candidates_one_plane(data,x,y,float(z[zi]))
            # Plate1 and Plate2 occupy disjoint X regions, so no cross-part overlap expected.
            spread=np.maximum(spread,s)
            hits+=h
        mapped=np.asarray(valid[zi]); missing=~mapped
        recovered = missing & (hits>0)
        out[r]={
            "source_files":plate["source_files"], "z_slice_mm":float(z[zi]),
            "mapped_valid":int(mapped.sum()), "mapped_missing":int(missing.sum()),
            "inclusive_recoverable":int(recovered.sum()),
            "recoverable_unique_tetra":int(np.count_nonzero(recovered & (hits==1))),
            "recoverable_shared_face":int(np.count_nonzero(recovered & (hits>1))),
            "remaining_missing_no_source_tetra":int(np.count_nonzero(missing & (hits==0))),
            "multi_tetra_anypoint":int(np.count_nonzero(hits>1)),
            "shared_face_disagreement_gt_0p1T":int(np.count_nonzero((hits>1)&(spread>0.1))),
            "max_shared_face_disagreement_T":float(spread[hits>1].max(initial=0)),
            "notes":"One representative Z slice only. Inclusive multi-face candidates are NOT safe to average without source validation"
        }
    return out


def synthetic_test():
    # Triangle face of the unit tetra x+y+z=1 is accepted by inclusive rule.
    v=np.array([[0,0,0],[1,0,0],[0,1,0],[0,0,1.]])
    rows=np.zeros((10,6)); rows[VERTEX,:3]=v; rows[VERTEX,3:]=v
    hits,_=inclusive_candidates_one_plane(rows[None,:,:],np.array([500.]),np.array([0.]),500.)
    assert hits[0,0]==1, "Inclusive face check did not accept a boundary point"
    print("Synthetic boundary test: PASS")


def main():
    synthetic_test()
    report={"purpose":"source-only mapper quality; no GDML interpretation", "currents":{}, "boundary_case_40kA":{}}
    for current in (30,40,50):
        res=summary(current,make_plot=(current==40))
        report["currents"][str(current)]=res
        print(f"\n{current} kA: valid={res['valid']:,}; missing on steel Z planes={res['missing']:,}; "
              f"X=0 missing={res['missing_x0_all_y']:,}; Y=0 (X!=0) missing={res['missing_y0_x_nonzero']:,}")
        for name,r in res["regions"].items():
            print(f"  {name}: valid={r['valid']:,}; missing={r['missing']:,}; "
                  f"Y=0 missing={r['missing_y0_x_nonzero']:,}")
    report["boundary_case_40kA"]=boundary_test_40()
    print("\n40 kA strict vs inclusive tetrahedron test (one Z slice in each region):")
    for name,r in report["boundary_case_40kA"].items():
        print(f"  {name}: missing={r['mapped_missing']}, inclusive recovery candidates="
              f"{r['inclusive_recoverable']} (unique={r['recoverable_unique_tetra']}, "
              f"shared-face={r['recoverable_shared_face']}), still unsupported="
              f"{r['remaining_missing_no_source_tetra']}, shared-face disagreement >0.1T="
              f"{r['shared_face_disagreement_gt_0p1T']}")
    dst=Path("output/MAPPER_SOURCE_ONLY_AUDIT_V1.json")
    dst.parent.mkdir(parents=True,exist_ok=True)
    dst.write_text(json.dumps(report,indent=2)+"\n")
    print("\nSaved:",dst)
    print("No mapper/FLD/GDML files modified. No fields invented or filled.")

if __name__=="__main__":
    main()
