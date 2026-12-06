#!/usr/bin/env python3
"""Source-only B_rep V1 vs V2 vs raw .fld, December 2026 TMS.

Run from ~/CODES/TMS_BFIELD_DEC2026:
  ./.venv/bin/python scripts/compare_brep_v1_v2_raw_v3.py

Uses the SAME 80-plate, 400-mm steel-overlap-weighted definition and
region-constrained windows as the previous R1/R2/R3 overlay. V1/V2
means are VALID GRID NODE means per plate; RAW uses approximate tetrahedron
volume-weighted linear-field |B| quadrature per plate.

No GDML or simulation assumptions. Does NOT modify any input and refuses to
overwrite existing output. Cached RAW per-plate reference from the earlier
validated V1 analysis is used if present and fully consistent; otherwise
the raw .fld fields are re-integrated with the same quadrature.

This is a SOURCE-CONSISTENCY comparison, not independent proof of physical
field accuracy. The unresolved FEM element-face jumps must be studied.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

CURRENTS = (30, 40, 50)
BASES = {
    30: Path("output/30kA/element_100mm_v1/mapper_100x100x5mm_v1"),
    40: Path("output/40kA/dualgrid_element_v1/mapper_100x100x5mm_v1"),
    50: Path("output/50kA/element_100mm_v1/mapper_100x100x5mm_v1"),
}
REGIONS = (
    ("R1", 15, -4000., -1840.),
    ("R2", 40, -1790., 140.),
    ("R3", 80, 190., 3260.),
)
REGION_COUNTS = {15: 34, 40: 22, 80: 24}
RAW_CACHE = Path(
    "plots/TMS_R1_R2_R3_BREP_RAW_MAPPER_100mm_DEC2026_PLATES.csv"
)
STEM = "TMS_BREP_RAW_V1_V2_Y0_DEC2026"
WINDOW_MM = 400.

# Exactly the four-point tetrahedral quadrature from prior raw comparison.
A, B = 0.5854101966249685, 0.1381966011250105
BARY = np.full((4, 4), B, dtype=np.float64)
np.fill_diagonal(BARY, A)
VERT = (0, 4, 7, 9)
EDGES = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))
MIDS = (1, 2, 3, 5, 6, 8)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_meta(current):
    base = BASES[current]
    v2 = base.with_name("mapper_100x100x5mm_y0_fixed_v2")
    require(base.is_dir() and v2.is_dir(),
            f"{current} kA: V1 and/or V2 directory missing")
    meta = json.loads((base / "metadata.json").read_text())
    meta2 = json.loads((v2 / "metadata.json").read_text())
    require(int(meta["current_kA"]) == current
            and int(meta2["current_kA"]) == current, "Current mismatch")
    require(len(meta["plates"]) == len(meta2["plates"]) == 80,
            "Expected 80 mapped plate metadata entries")
    require(tuple(meta["spacing_mm"]) == (100, 100, 5),
            "Expected 100x100x5 mm baseline")
    plates = sorted(meta["plates"], key=lambda p: int(p["index"]))
    plates2 = sorted(meta2["plates"], key=lambda p: int(p["index"]))
    require(plates == plates2, "V2 plate metadata changed from V1")
    require([int(p["index"]) for p in plates] == list(range(80)),
            "Plate indices not consecutive 0..79")
    require([int(p["thickness_mm"]) for p in plates] ==
            [15]*34 + [40]*22 + [80]*24,
            "Plate thickness order unexpected")

    zintervals = np.array([[float(p["z_min_mm"]), float(p["z_max_mm"])]
                           for p in plates])
    thickness = np.array([int(p["thickness_mm"]) for p in plates])
    require(np.allclose(np.diff(zintervals, axis=1).ravel(),
                        thickness, atol=0.02, rtol=0),
            "Plate widths not equal to thickness")
    require(np.allclose(zintervals[1:, 0] - zintervals[:-1, 1],
                        50., atol=0.02, rtol=0), "Expected 50 mm interplate gaps")
    require(np.isclose(zintervals[0, 0], -4000, atol=0.02)
            and np.isclose(zintervals[-1, 1], 3260, atol=0.02),
            "Source Z endpoints unexpected")

    check_file = v2 / "verification_independent_v2.json"
    require(check_file.exists(),
            f"{current}: missing independent V2 verification: {check_file}")
    check = json.loads(check_file.read_text())
    require(check.get("overall_status") == "PASS_Y0_ONLY_NOT_SIMULATION_READY",
            f"{current}: independent V2 verification not PASS")
    return base, v2, plates, zintervals, thickness


def plate_grid_means(folder, plates):
    p = folder / "quarter_source"
    field = np.load(p / "B_xyz_T.npy", mmap_mode="r")
    valid = np.load(p / "valid.npy", mmap_mode="r")
    with np.load(p / "axes_mm.npz") as axes:
        data = {k: axes[k].copy()
                for k in ("x_mm", "y_mm", "z_mm", "plate_at_z")}
    shape = (len(data["z_mm"]), len(data["y_mm"]), len(data["x_mm"]))
    require(field.shape == shape + (3,) and valid.shape == shape,
            f"{folder}: inconsistent field/mask shape")
    plate_at_z = data["plate_at_z"]
    require(len(plate_at_z) == shape[0], "Z plate index length mismatch")
    require(np.allclose(np.diff(data["x_mm"]), 100)
            and np.allclose(np.diff(data["y_mm"]), 100)
            and np.allclose(np.diff(data["z_mm"]), 5),
            "Grid spacing mismatch")

    means, counts = np.empty(80), np.empty(80, dtype=np.int64)
    for i, plate in enumerate(plates):
        zs = np.flatnonzero(plate_at_z == i)
        require(len(zs) == int(plate["thickness_mm"]) // 5,
                f"Plate {i}: bad Z count")
        sums = 0.
        count = 0
        for iz in zs:
            v = np.asarray(valid[iz])
            bs = np.asarray(field[iz])[v]
            require(np.all(np.isfinite(bs)), f"Plate {i}: valid but non-finite B")
            sums += float(np.linalg.norm(bs.astype(np.float64), axis=1).sum())
            count += len(bs)
        require(count > 0, f"No mapped values for plate {i}")
        means[i], counts[i] = sums / count, count
    return means, counts, data


def cache_raw_plate_means(current, plates):
    if not RAW_CACHE.is_file():
        return None
    with RAW_CACHE.open(newline="") as f:
        rows = list(csv.DictReader(f))
    require(len(rows) == 240,
            f"Previous raw plate reference has {len(rows)}, not 240 rows")
    hits = {}
    for row in rows:
        key = (int(row["Current_kA"]), int(row["Plate_1_based"]) - 1)
        require(key not in hits, f"Duplicate raw plate key {key}")
        hits[key] = row
    means = np.empty(80)
    for i, plate in enumerate(plates):
        row = hits.get((current, i))
        require(row is not None, f"Missing raw plate {current}, {i}")
        require(int(row["Thickness_mm"]) == int(plate["thickness_mm"])
                and abs(float(row["Z_start_mm"])-float(plate["z_min_mm"])) < .02
                and abs(float(row["Z_end_mm"])-float(plate["z_max_mm"])) < .02,
                f"Cached raw plate {current} #{i} geometry mismatch")
        means[i] = float(row["Raw_FLD_volume_mean_T"])
    require(np.all(np.isfinite(means)) and np.all(means > 0),
            "Invalid cached raw field values")
    return means


def raw_fld_integral(path):
    """Approximate volume mean of |linear-vector B|, consistent with V1."""
    with path.open("r") as f:
        label = f.readline().strip()
        count_line = f.readline().split()
        require(label.startswith("Vector data") and len(count_line) == 2
                and count_line[0] == "NumElems",
                f"Unexpected .fld header {path}")
        n = int(count_line[1])
        data = np.loadtxt(f, dtype=np.float64)
    require(data.shape == (n * 10, 6) and np.all(np.isfinite(data)),
            f"Invalid records in {path}")
    cells = data.reshape(n, 10, 6)
    xyz, bv = cells[:, VERT, :3], cells[:, VERT, 3:]
    expected_xyz = np.stack([.5*(xyz[:, a]+xyz[:, b]) for a,b in EDGES],axis=1)
    expected_b = np.stack([.5*(bv[:, a]+bv[:, b]) for a,b in EDGES],axis=1)
    actual_xyz = cells[:, MIDS, :3]
    actual_b = cells[:, MIDS, 3:]
    distances = np.linalg.norm(actual_xyz[:,:,None,:] - expected_xyz[:,None,:,:],axis=3)
    pairing = distances.argmin(axis=2)
    require(np.all(np.sort(pairing,axis=1)==np.arange(6)),
            f"Midpoint-to-edge assignments are not one-to-one in {path}")
    dx = np.max(np.take_along_axis(distances, pairing[:,:,None],axis=2))
    db = np.max(np.abs(actual_b -
                       np.take_along_axis(expected_b, np.repeat(pairing[:,:,None],3,axis=2),axis=1)))
    require(dx <= 1e-7 and db <= 1e-5,
            f"Midpoint mismatch in {path}: {dx}, {db}")
    mat = np.stack([xyz[:, j] - xyz[:, 0] for j in (1, 2, 3)], axis=-1)
    volumes = np.abs(np.linalg.det(mat)) / 6.
    require(np.all(volumes > 1e-16), f"Zero-volume source tetrahedron {path}")
    fieldq = np.einsum("qv,evc->eqc", BARY, bv)
    mags = np.linalg.norm(fieldq, axis=2).mean(axis=1)
    return float(np.dot(volumes, mags)), float(volumes.sum()), \
        float(cells[:, :, 2].min() * 1000), float(cells[:, :, 2].max() * 1000)


def compute_raw_plate_means(current, plates):
    means = np.empty(80)
    folder = Path(f"inputs/{current}kA")
    for i, plate in enumerate(plates):
        fnames = plate["source_files"]
        require(len(fnames) == 2, f"Plate {i} missing Plate1/Plate2")
        sums, vols = 0., 0.
        for name in fnames:
            integ, volume, z0, z1 = raw_fld_integral(folder / name)
            require(abs(z0 - float(plate["z_min_mm"])) < .02
                    and abs(z1 - float(plate["z_max_mm"])) < .02,
                    f"{name} source Z differs from mapper plate {i}")
            sums += integ
            vols += volume
        means[i] = sums / vols
        if (i + 1) % 20 == 0:
            print(f"    raw {current} kA: {i+1}/80 plate pairs processed", flush=True)
    return means


def region_mean(intervals, thick, vals, region_thickness):
    sel = (thick == region_thickness)
    widths = intervals[sel, 1] - intervals[sel, 0]
    return float(np.dot(widths, vals[sel]) / widths.sum())


def region_profile(intervals, thick, vals, zaxis):
    """400mm steel-overlap-weighted mean, NO mixing of thickness families."""
    result = np.full(len(zaxis), np.nan, dtype=np.float64)
    halfwidth = WINDOW_MM / 2
    for label, t, lo, hi in REGIONS:
        use_z = (zaxis >= lo) & (zaxis <= hi)
        src = (thick == t)
        low = zaxis[use_z, None] - halfwidth
        high = zaxis[use_z, None] + halfwidth
        overlap = np.maximum(
            0., np.minimum(intervals[src, 1][None, :], high)
            - np.maximum(intervals[src, 0][None, :], low)
        )
        denom = overlap.sum(axis=1)
        require(np.all(denom > 0), "Empty steel overlap within region")
        result[use_z] = (overlap @ vals[src]) / denom
    return result


def test_math():
    interval = np.array([[0, 10], [60, 70]], dtype=float)
    vals = np.array([1., 3.])
    plate = np.array([10, 10])
    assert region_mean(interval, plate, vals, 10) == 2.0
    overlap = np.maximum(0., np.minimum(interval[:, 1], 80.) -
                         np.maximum(interval[:, 0], -20.))
    assert np.allclose(overlap, [10, 10])
    assert np.isclose(np.dot(overlap, vals) / overlap.sum(), 2.0)
    assert np.isnan(region_profile(np.array([[-4000, -3985]]),
                                   np.array([15]), np.array([1.5]),
                                   np.array([-1810.]))[0])
    print("Synthetic steel-weighting checks: PASS")


def write_csv(path, fieldnames, rows):
    with path.open("x", newline="") as f:
        w = csv.writer(f)
        w.writerow(fieldnames)
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--self-test", action="store_true",
                    help="Test weighting math only; do not access local data")
    a = ap.parse_args()
    test_math()
    if a.self_test:
        return

    outputs = {
        "regions": Path(f"plots/{STEM}_REGIONS.csv"),
        "plates": Path(f"plots/{STEM}_PLATES.csv"),
        "profiles": Path(f"plots/{STEM}_PROFILES.csv"),
        "plot": Path(f"plots/{STEM}_OVERLAY.png"),
        "report": Path(f"output/{STEM}_REPORT.json"),
    }
    for path in outputs.values():
        require(not path.exists(),
                f"Refusing to overwrite: {path}")
    for path in outputs.values():
        path.parent.mkdir(parents=True, exist_ok=True)

    summary, plate_rows, profile_rows, curves = [], [], [], {}
    master_intervals = None
    z = np.arange(-4000., 3260.001, 10.)
    for current in CURRENTS:
        v1, v2, plates, interval, thick = read_meta(current)
        if master_intervals is None:
            master_intervals = interval.copy()
        else:
            require(np.allclose(master_intervals, interval, atol=.02, rtol=0),
                    "30/40/50 kA physical source Z positions differ")
        print(f"\n{current} kA: reading valid-grid V1 and V2 per plate", flush=True)
        v1mean, v1count, axis1 = plate_grid_means(v1, plates)
        v2mean, v2count, axis2 = plate_grid_means(v2, plates)
        for k in axis1:
            require(np.array_equal(axis1[k], axis2[k]),
                    f"{current}: V1/V2 grid axes mismatch ({k})")
        require(np.all(v2count >= v1count), "V2 removed valid nodes")
        require(int((v2count - v1count).sum()) == 24494,
                f"{current}: unexpected source-quarter Y=0 count")
        raw = cache_raw_plate_means(current, plates)
        if raw is None:
            print("    cached per-plate raw reference not found; re-integrating .fld",
                  flush=True)
            raw = compute_raw_plate_means(current, plates)
            raw_source = "recomputed from raw .fld"
        else:
            print("    using verified metadata-matched cached raw .fld plate reference",
                  flush=True)
            raw_source = str(RAW_CACHE)
        curves[current] = {
            "raw": region_profile(interval, thick, raw, z),
            "v1": region_profile(interval, thick, v1mean, z),
            "v2": region_profile(interval, thick, v2mean, z),
        }
        for i, p in enumerate(plates):
            plate_rows.append([
                current, i+1, int(thick[i]), float(interval[i, 0]),
                float(interval[i, 1]), int(v1count[i]), int(v2count[i]),
                float(raw[i]), float(v1mean[i]), float(v2mean[i]),
                float(100*(v1mean[i]/raw[i]-1)),
                float(100*(v2mean[i]/raw[i]-1))
            ])
        for label, t, zlo, zhi in REGIONS:
            rr = region_mean(interval, thick, raw, t)
            r1 = region_mean(interval, thick, v1mean, t)
            r2 = region_mean(interval, thick, v2mean, t)
            summary.append({
                "current": current, "region": label, "thickness": t,
                "raw_T": rr, "v1_T": r1, "v2_T": r2,
                "v1_vs_raw_pct": 100*(r1/rr-1),
                "v2_vs_raw_pct": 100*(r2/rr-1),
                "v2_vs_v1_pct": 100*(r2/r1-1),
                "raw_reference": raw_source,
            })
            print(f"  {label} ({t} mm): raw={rr:.6f} T | "
                  f"V1={r1:.6f} T ({100*(r1/rr-1):+.3f}% raw) | "
                  f"V2={r2:.6f} T ({100*(r2/rr-1):+.3f}% raw)", flush=True)
    write_csv(outputs["regions"],
              ["Current_kA", "Region", "Thickness_mm",
               "Raw_FLD_volume_mean_T", "V1_grid_plateweighted_Brep_T",
               "V2_grid_plateweighted_Brep_T",
               "V1_vs_raw_pct", "V2_vs_raw_pct", "V2_vs_V1_pct"],
              [[s["current"],s["region"],s["thickness"],
                s["raw_T"],s["v1_T"],s["v2_T"],
                s["v1_vs_raw_pct"],s["v2_vs_raw_pct"],s["v2_vs_v1_pct"]]
               for s in summary])
    write_csv(outputs["plates"],
              ["Current_kA", "Plate_1_based", "Thickness_mm", "Z_start_mm",
               "Z_end_mm", "V1_valid_nodes", "V2_valid_nodes",
               "Raw_FLD_volume_mean_T", "V1_grid_mean_T", "V2_grid_mean_T",
               "V1_vs_raw_pct", "V2_vs_raw_pct"],
              plate_rows)
    for j, zz in enumerate(z):
        profile_rows.append([float(zz)] + [
            float(curves[cur][name][j]) for cur in CURRENTS
            for name in ("raw", "v1", "v2")
        ])
    write_csv(outputs["profiles"],
              ["Physical_Z_mm"] + [f"{name}_{cur}kA_T" for cur in CURRENTS
                                  for name in ("raw","v1","v2")],
              profile_rows)

    fig, axs = plt.subplots(3, 1, figsize=(12.4, 10.6), sharex=True)
    for ax, cur in zip(axs, CURRENTS):
        d = curves[cur]
        ax.plot(z, d["raw"], lw=1.7, label=f"{cur} kA raw .fld (vol. weighted)")
        ax.plot(z, d["v1"], lw=1.5, ls="--", label=f"{cur} kA V1 valid-grid")
        ax.plot(z, d["v2"], lw=1.5, ls="-.", label=f"{cur} kA V2 Y=0 fixed")
        for reg, t, lo, hi in REGIONS:
            ax.axvspan(lo, hi, color="gray", alpha=0.07)
            ax.text((lo+hi)/2, .98, f"{reg} ({t} mm)",
                    transform=ax.get_xaxis_transform(),
                    ha="center", va="top", fontsize=9)
        ax.grid(alpha=.22)
        ax.legend(fontsize=9)
        ax.set_ylabel(r"Steel-only $|B|$ [T]")
    axs[0].set_title("TMS: raw .fld vs V1 and Y=0-corrected V2 | 400 mm steel-only windows")
    axs[-1].set_xlabel("Local TMS Z [mm] (source frame)")
    fig.text(.5, .014,
             "Windows confined to R1/R2/R3; air gaps excluded from denominator. "
             "RAW: approximate tetrahedral volume mean; V1/V2: per-plate valid-grid mean.",
             ha="center", fontsize=8)
    fig.tight_layout(rect=(0,.028,1,1))
    fig.savefig(outputs["plot"], dpi=180)
    plt.close(fig)
    report = {
        "status": "SOURCE_CONSISTENCY_ONLY_NOT_SIMULATION_READY",
        "window_mm": WINDOW_MM,
        "plate_mean": "per-plate mean magnitude at valid source-quarter grid points",
        "region_mean": "plate means weighted by physical steel thickness",
        "profile": "400mm steel-overlap weighted, confined to R1/R2/R3",
        "raw_reference": "previous raw plate reference if present and checked; otherwise .fld quadrature",
        "field_geometry": "source-only; not GDML",
        "limitations": [
            "Raw and mapped samples derive from the same .fld source",
            "RAW and mapper per-plate spatial weighting differ",
            "Input finite-element fields have unresolved face discontinuities",
            "Existing full-field symmetry/polarity remains provisional",
            "NaN source-unsupported areas persist",
        ],
        "regions": summary
    }
    outputs["report"].write_text(json.dumps(report,indent=2)+"\n")
    print("\nSaved:")
    for out in outputs.values():
        print(" ", out)
    print("No source files, existing map arrays, or GDML files modified.")


if __name__ == "__main__":
    main()
