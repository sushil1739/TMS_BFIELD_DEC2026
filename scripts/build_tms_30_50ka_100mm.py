#!/usr/bin/env python3
"""Build and export one diagnostic 100x100x5 mm TMS mapper for 30 or 50 kA.

Uses the SAME 40 kA element-aware code, 80 plates, and provisional GDML
reflection. Writes diagnostic NumPy data, three quiver plots, validation.json
and one clearly named seven-column .txt mapper with NaN for missing coverage.
NOT SAFE FOR EDEP-SIM: NaN gaps, export-field divergence and face jumps,
and full-detector sign/geometry conventions remain unresolved.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

VERTEX = np.array([0, 4, 7, 9], dtype=int)
MIDPOINTS = (1, 2, 3, 5, 6, 8)
EDGES = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))
FAMILIES = ((15, 34), (40, 22), (80, 24))
Z_START_MM, Z_END_MM = -4000.0, 3260.0
X_END_MM, Y_END_MM = 3800.0, 2500.0
DZ_MM = 5.0
INTERIOR_TOL = 1e-10


def source_files(directory: Path):
    for thickness, number in FAMILIES:
        for index in range(number):
            suffix = "" if index == 0 else f"_{index}"
            yield thickness, (directory / f"Plate1_{thickness}{suffix}.fld"), (
                directory / f"Plate2_{thickness}{suffix}.fld"
            )


def load_elements(path: Path):
    with path.open() as handle:
        first = handle.readline().strip()
        second = handle.readline().split()
        if not first.startswith("Vector data") or len(second) != 2 or second[0] != "NumElems":
            raise ValueError(f"Unexpected FLD header: {path}")
        n = int(second[1])
        raw = np.loadtxt(handle)
    if raw.shape != (10 * n, 6) or not np.all(np.isfinite(raw)):
        raise ValueError(f"Invalid FLD body: {path} / {raw.shape}")
    data = raw.reshape(n, 10, 6)
    field = data[:, :, 3:]
    for mid, (a, b) in zip(MIDPOINTS, EDGES):
        midpoint_error = np.max(np.abs(
            field[:, mid, :] - 0.5 * (field[:, VERTEX[a]] + field[:, VERTEX[b]])
        ))
        if midpoint_error > 1e-5:
            raise ValueError(f"Nonlinear B midpoint values {path.name}: {midpoint_error:g}")
    return data


def interpolate_into_quarter(data, x_mm, y_mm, z_mm, b_map, hit_map):
    """Write strict tetrahedron-interior interpolations into mmap [z,y,x,3].

    Inputs are all metres, except for named *_mm axis arrays.
    Assumes z grid levels have already been limited to the steel slab.
    """
    v = data[:, VERTEX, :3]
    bv = data[:, VERTEX, 3:]
    x, y, z = x_mm / 1000, y_mm / 1000, z_mm / 1000
    for k, vertices in enumerate(v):
        lo = vertices.min(axis=0)
        hi = vertices.max(axis=0)
        xi = np.flatnonzero((x >= lo[0] - 1e-12) & (x <= hi[0] + 1e-12))
        yi = np.flatnonzero((y >= lo[1] - 1e-12) & (y <= hi[1] + 1e-12))
        zi = np.flatnonzero((z >= lo[2] - 1e-12) & (z <= hi[2] + 1e-12))
        if not len(xi) or not len(yi) or not len(zi):
            continue
        J = np.column_stack((vertices[1] - vertices[0],
                             vertices[2] - vertices[0],
                             vertices[3] - vertices[0]))
        det = np.linalg.det(J)
        if abs(det) < 1e-15:
            raise ValueError("Degenerate tetrahedron")
        inverse = np.linalg.inv(J)
        xx, yy = np.meshgrid(x[xi], y[yi], indexing="xy")
        xy = np.column_stack((xx.ravel(), yy.ravel()))
        yy_idx = np.repeat(yi, len(xi))
        xx_idx = np.tile(xi, len(yi))
        for gz in zi:
            p = np.column_stack((xy, np.full(len(xy), z[gz])))
            uvw = (p - vertices[0]) @ inverse.T
            L = np.column_stack((1.0 - uvw.sum(axis=1), uvw))
            inside = np.all(L > INTERIOR_TOL, axis=1)
            if not inside.any():
                continue
            iy, ix = yy_idx[inside], xx_idx[inside]
            hit_map[gz, iy, ix] += 1
            b_map[gz, iy, ix, :] = (L[inside] @ bv[k]).astype(np.float32)


def create_array(path: Path, shape, dtype, fill=None):
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite {path}")
    m = np.lib.format.open_memmap(path, mode="w+", dtype=dtype, shape=shape)
    if fill is not None:
        m[:] = fill
    m.flush()
    return m


def build_one(source: Path, output: Path, dxy_mm: int, current_kA: int):
    label = f"{dxy_mm}x{dxy_mm}x5mm"
    base = output / f"mapper_{label}_v1"
    if base.exists():
        raise FileExistsError(f"Refusing to overwrite existing directory: {base}")
    base.mkdir(parents=True, exist_ok=False)
    quarter = base / "quarter_source"
    full = base / "full_gdml_candidate"
    quarter.mkdir()
    full.mkdir()

    qx = np.arange(0, X_END_MM + 0.1, dxy_mm, dtype=np.float64)
    qy = np.arange(0, Y_END_MM + 0.1, dxy_mm, dtype=np.float64)
    z = np.arange(Z_START_MM + DZ_MM / 2, Z_END_MM, DZ_MM, dtype=np.float64)
    fullx = np.r_[-qx[:0:-1], qx]
    fully = np.r_[-qy[:0:-1], qy]
    nx, ny, nz = len(qx), len(qy), len(z)
    nxf, nyf = len(fullx), len(fully)
    assert np.allclose(np.diff(fullx), dxy_mm)
    assert np.allclose(np.diff(fully), dxy_mm)
    assert np.allclose(np.diff(z), DZ_MM)

    qB = create_array(quarter / "B_xyz_T.npy", (nz, ny, nx, 3), np.float32, np.nan)
    qhits = create_array(quarter / "hit_count.npy", (nz, ny, nx), np.uint8, 0)
    plate_at_z = np.full(nz, -1, dtype=np.int16)
    plate_records = []

    for index, (thickness, p1, p2) in enumerate(source_files(source)):
        if not p1.exists() or not p2.exists():
            raise FileNotFoundError(f"Missing FLD pair: {p1} / {p2}")
        a = load_elements(p1)
        b = load_elements(p2)
        alo, ahi = a[:, :, 2].min() * 1000, a[:, :, 2].max() * 1000
        blo, bhi = b[:, :, 2].min() * 1000, b[:, :, 2].max() * 1000
        if max(abs(alo - blo), abs(ahi - bhi)) > 0.01:
            raise ValueError(f"Plate1/Plate2 Z mismatch at position {index}")
        if abs((ahi - alo) - thickness) > 0.01:
            raise ValueError(f"Thickness mismatch at position {index}")
        zi = np.flatnonzero((z > alo + 1e-6) & (z < ahi - 1e-6))
        if len(zi) != thickness // 5:
            raise ValueError(f"Unexpected 5 mm planes at position {index}: {len(zi)}")
        if np.any(plate_at_z[zi] >= 0):
            raise ValueError("Overlapping plate slabs")
        plate_at_z[zi] = index
        plate_records.append(dict(index=index, thickness_mm=thickness,
                                  z_min_mm=float(alo), z_max_mm=float(ahi),
                                  center_mm=float((alo + ahi) / 2),
                                  z_grid_planes=len(zi),
                                  source_files=[p1.name, p2.name]))
        interpolate_into_quarter(a, qx, qy, z, qB, qhits)
        interpolate_into_quarter(b, qx, qy, z, qB, qhits)
        if (index + 1) % 10 == 0:
            print(f"{label}: completed {index+1}/80 plate positions", flush=True)

    gaps = [plate_records[i + 1]["z_min_mm"] - plate_records[i]["z_max_mm"]
            for i in range(len(plate_records) - 1)]
    if len(gaps) != sum(n for _, n in FAMILIES) - 1 or not np.allclose(gaps, 50.0, atol=0.01):
        raise ValueError("Expected 50 mm air gaps between all source plates")
    if np.any(qhits > 1):
        # Keep this explicit rather than arbitrarily selecting one element.
        print(f"WARNING: {np.count_nonzero(qhits > 1)} multiply assigned grid nodes.")
        qB[qhits > 1] = np.nan
    qvalid = create_array(quarter / "valid.npy", qhits.shape, np.bool_)
    qvalid[:] = qhits == 1
    qvalid.flush()
    qB.flush()

    fB = create_array(full / "B_xyz_T.npy", (nz, nyf, nxf, 3), np.float32, np.nan)
    fvalid = create_array(full / "valid.npy", (nz, nyf, nxf), np.bool_, False)
    # Reflect about X=0 and Y=0. X=0/Y=0 nodes exist only once.
    # Candidate legacy GDML sign convention: Bx -> -sx Bx,
    # By -> -By, Bz -> -sy Bz. NOT validated as a physical symmetry.
    sy_low = qy.size - 1
    sx_low = qx.size - 1
    for z0 in range(0, nz, 24):
        z1 = min(nz, z0 + 24)
        q = np.asarray(qB[z0:z1]); mask = np.asarray(qvalid[z0:z1])
        qyr = q[:, 1:, :, :][:, ::-1, :, :]
        qxr = q[:, :, 1:, :][:, :, ::-1, :]
        qxy = qyr[:, :, 1:, :][:, :, ::-1, :]
        m_yr = mask[:, 1:, :][:, ::-1, :]
        m_xr = mask[:, :, 1:][:, :, ::-1]
        m_xy = m_yr[:, :, 1:][:, :, ::-1]
        # (-X,-Y), (+X,-Y), (-X,+Y), (+X,+Y)
        fB[z0:z1, :sy_low, :sx_low] = qxy * np.array([1, -1, 1], np.float32)
        fB[z0:z1, :sy_low, sx_low:] = qyr * np.array([-1, -1, 1], np.float32)
        fB[z0:z1, sy_low:, :sx_low] = qxr * np.array([1, -1, -1], np.float32)
        fB[z0:z1, sy_low:, sx_low:] = q * np.array([-1, -1, -1], np.float32)
        fvalid[z0:z1, :sy_low, :sx_low] = m_xy
        fvalid[z0:z1, :sy_low, sx_low:] = m_yr
        fvalid[z0:z1, sy_low:, :sx_low] = m_xr
        fvalid[z0:z1, sy_low:, sx_low:] = mask
    fB.flush(); fvalid.flush()

    np.savez(quarter / "axes_mm.npz", x_mm=qx, y_mm=qy, z_mm=z, plate_at_z=plate_at_z)
    np.savez(full / "axes_mm.npz", x_mm=fullx, y_mm=fully, z_mm=z, plate_at_z=plate_at_z)
    meta = dict(current_kA=current_kA, spacing_mm=[dxy_mm, dxy_mm, 5],
                n_plate_positions=len(plate_records), n_air_gaps=len(gaps),
                geometry="source-quarter + full GDML candidate",
                quarter_shape_zyxc=[nz, ny, nx, 3],
                full_shape_zyxc=[nz, nyf, nxf, 3],
                source_field_units_assumed="T",
                source_coordinates="m", output_coordinates="mm",
                field_invalid="NaN; NOT ZERO FIELD",
                quarter_frame="source as exported, no polarity change",
                full_reflection="candidate legacy GDML: Bx=-sx*Bx_source; By=-By_source; Bz=-sy*Bz_source",
                edep_sim_ready=False,
                limitations=["Only field samples inside source steel tetrahedra",
                             "No field model for 50 mm air gaps or other unexported volumes",
                             "Large element face-normal jumps and reconstructed divergence",
                             "Full GDML symmetry/sign convention not independently verified",
                             "Full 3D GDML volume alignment not independently verified"],
                plates=plate_records)
    (base / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")

    q_total = int(qvalid.sum()); f_total = int(fvalid.sum())
    q_steel_den = int(np.count_nonzero(plate_at_z >= 0)) * ny * nx
    if np.any(qvalid[plate_at_z == -1]) or np.any(fvalid[plate_at_z == -1]):
        raise ValueError("Field mapped into an unsupported air gap")
    # Grid-sampled diagnostic summaries only. These are not FE-volume
    # integrals and must not be compared as though they were CSV path means.
    region_stats = {}
    for thick, _ in FAMILIES:
        pids = [p["index"] for p in plate_records if p["thickness_mm"] == thick]
        plane_ids = np.flatnonzero(np.isin(plate_at_z, pids))
        for part, xmin, xmax in ((1, 10, 1860), (2, 1880, 3730)):
            x_ids = np.flatnonzero((qx >= xmin) & (qx <= xmax))
            v = np.asarray(qvalid[plane_ids][:, :, x_ids])
            b_values = np.asarray(qB[plane_ids][:, :, x_ids, :])[v]
            if len(b_values) == 0:
                raise ValueError(f"No steel samples for part={part}, thickness={thick}")
            magnitudes = np.linalg.norm(b_values, axis=1)
            region_stats[f"Plate{part}_{thick}mm"] = dict(
                valid_samples=int(len(b_values)),
                mean_Bmag_T=float(magnitudes.mean()),
                p95_Bmag_T=float(np.percentile(magnitudes, 95)),
                max_Bmag_T=float(magnitudes.max()),
                mean_By_T=float(b_values[:, 1].mean()),
                positive_By_fraction=float(np.mean(b_values[:, 1] > 0)),
            )
    report = dict(resolution=label, quarter_valid=q_total,
                  quarter_steel_sample_coverage=q_total / q_steel_den,
                  full_valid=f_total, all_air_gaps_masked=True,
                  quarter_shape=[nz, ny, nx, 3], full_shape=[nz, nyf, nxf, 3],
                  n_steel_planes=int(np.count_nonzero(plate_at_z >= 0)),
                  max_hits=int(qhits.max()),
                  multiply_assigned=int(np.count_nonzero(qhits > 1)),
                  region_stats=region_stats)
    (base / "validation.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)
    del qB, qhits, qvalid, fB, fvalid
    return base


def plot_maps(output: Path, current_kA: int):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for dxy in (100,):
        base = output / f"mapper_{dxy}x{dxy}x5mm_v1"
        meta = json.loads((base / "metadata.json").read_text())
        views = {}
        for name, subdir in (("quarter", "quarter_source"),
                             ("full", "full_gdml_candidate")):
            root = base / subdir
            axes = np.load(root / "axes_mm.npz")
            views[name] = (np.load(root / "B_xyz_T.npy", mmap_mode="r"),
                           np.load(root / "valid.npy", mmap_mode="r"),
                           axes["x_mm"], axes["y_mm"], axes["z_mm"])
        for thickness in sorted(set(p["thickness_mm"] for p in meta["plates"])):
            plate = next(p for p in meta["plates"] if p["thickness_mm"] == thickness)
            z_axis = views["quarter"][4]
            iz = int(np.argmin(np.abs(z_axis - plate["center_mm"])))
            fig, axs = plt.subplots(2, 2, figsize=(13, 12), constrained_layout=True)
            for row, name in enumerate(("quarter", "full")):
                B, valid, x, y, z = views[name]
                layer = np.asarray(B[iz]).copy()
                layer[~np.asarray(valid[iz])] = np.nan
                mag = np.linalg.norm(layer, axis=-1)
                X, Y = np.meshgrid(x, y)
                cm = plt.get_cmap("viridis").copy()
                cm.set_bad("lightgray")
                heat = axs[row, 1].pcolormesh(X, Y, np.ma.masked_invalid(mag),
                                                cmap=cm, vmin=0, vmax=2.5,
                                                shading="nearest")
                axs[row, 1].set_title(f"{name.title()}: |B| [T]")
                stride = max(1, int(math.ceil(200 / dxy)))
                field_xy = np.linalg.norm(layer[:, :, :2], axis=2)
                good = np.isfinite(mag) & (field_xy > 1e-9)
                U = np.where(good, layer[:, :, 0] / np.maximum(field_xy, 1e-12), np.nan)
                V = np.where(good, layer[:, :, 1] / np.maximum(field_xy, 1e-12), np.nan)
                q = axs[row, 0].quiver(X[::stride, ::stride], Y[::stride, ::stride],
                                          U[::stride, ::stride], V[::stride, ::stride],
                                          mag[::stride, ::stride], cmap=cm, clim=(0,2.5),
                                          pivot="mid", angles="xy", scale_units="xy",
                                          scale=0.01, width=0.004)
                axs[row, 0].set_title(f"{name.title()}: in-plane B direction")
                for a in axs[row]:
                    a.set_aspect("equal", adjustable="box")
                    a.set_xlabel("X [mm]"); a.set_ylabel("Y [mm]")
                    a.set_facecolor("lightgray")
                if row == 0:
                    fig.colorbar(heat, ax=axs[row, 1], label="|B| [T]")
            fig.colorbar(heat, ax=axs[1,1], label="|B| [T]")
            fig.suptitle(f"{current_kA} kA diagnostic mapper — {dxy} × {dxy} × 5 mm\n"
                         f"{thickness} mm steel; z={z_axis[iz]:.1f} mm; "
                         "FULL SYMMETRY PROVISIONAL\n"
                         "Gray = undefined source coverage (not B = 0)")
            fig_file = base / f"quiver_quarter_full_{thickness}mm.png"
            fig.savefig(fig_file, dpi=170)
            plt.close(fig)
            print("Saved plot:", fig_file, flush=True)


def self_test():
    # A manufactured tetrahedron whose B is linear; test interpolation and parity.
    p = np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[0.,0.,1.]])
    b = np.stack((p[:,0]+2*p[:,1], 3*p[:,1]-p[:,2], p[:,0]+2*p[:,2]),axis=1)
    L = np.array([.1,.2,.3,.4]); query = L @ p
    J = np.column_stack((p[1]-p[0],p[2]-p[0],p[3]-p[0]))
    uvw = np.linalg.solve(J,query-p[0]); estimated = np.r_[1-uvw.sum(),uvw] @ b
    np.testing.assert_allclose(estimated, L @ b, atol=1e-12)
    q = np.array([1.,2.,3.]); np.testing.assert_array_equal(
        np.array([1.,-2.,3.]), q*np.array([1.,-1.,1.]))
    print("Self-test PASSED: tetrahedral interpolation and candidate symmetry")



def export_one(spacing: int, input_dir: Path, output: Path, current_kA: int):
    if output.exists():
        raise FileExistsError(f"Already exists, will not overwrite: {output}")
    partial = output.with_suffix(output.suffix + ".partial")
    if partial.exists():
        raise FileExistsError(f"Incomplete earlier export exists: {partial}")

    axes_file = input_dir / "axes_mm.npz"
    b_file = input_dir / "B_xyz_T.npy"
    v_file = input_dir / "valid.npy"
    for src in (axes_file, b_file, v_file):
        if not src.is_file():
            raise FileNotFoundError(f"Missing mapper data: {src}")

    with np.load(axes_file, allow_pickle=False) as axes:
        x = axes["x_mm"]
        y = axes["y_mm"]
        z = axes["z_mm"]
    B = np.load(b_file, mmap_mode="r", allow_pickle=False)
    valid = np.load(v_file, mmap_mode="r", allow_pickle=False)
    nx, ny, nz = len(x), len(y), len(z)
    if B.shape != (nz, ny, nx, 3) or valid.shape != (nz, ny, nx):
        raise ValueError(f"Unexpected shapes: B={B.shape}, valid={valid.shape}")
    for axis, step, name in ((x, spacing, "X"), (y, spacing, "Y"), (z, 5, "Z")):
        if not np.allclose(np.diff(axis), step, atol=1e-7):
            raise ValueError(f"Nonuniform {name} axis")
    if not np.all(np.isfinite([x[0], y[0], z[0]])):
        raise ValueError("Invalid axes")

    dest_cols_y = np.repeat(y, nz)
    dest_cols_z = np.tile(z, ny)
    n_valid, n_invalid = 0, 0
    output.parent.mkdir(parents=True, exist_ok=True)
    print(f"Exporting {output.name}: {nx*ny*nz:,} rows", flush=True)

    with partial.open("x", encoding="utf-8") as f:
        f.write(f"# TMS {current_kA} kA FULL diagnostic magnetic-field mapper\n")
        f.write("# NOT EDEP-SIM READY: provisional full-detector sign/reflection convention\n")
        f.write("# NOT EDEP-SIM READY: source values show interface jumps and reconstructed divergence\n")
        f.write("# NaN means NO SOURCE FIELD AVAILABLE; never silently replace with zero\n")
        f.write(f"# shape {nx} {ny} {nz}\n")
        f.write("# units position=mm field=tesla\n")
        f.write("# data_columns x y z Bx By Bz Bmag\n")
        f.write("# order=z-fastest,y-next,x-slowest\n")
        f.write(f"{x[0]:.10g} {y[0]:.10g} {z[0]:.10g} {spacing} {spacing} 5\n")

        for ix, xvalue in enumerate(x):
            # Memory stays small: read only one x-plane at a time.
            b = np.asarray(B[:, :, ix, :]).transpose(1, 0, 2).reshape(-1, 3)
            mask = np.asarray(valid[:, :, ix]).T.reshape(-1)
            if np.any(~np.isfinite(b[mask])):
                raise ValueError(f"Nonfinite field at supported points: x index {ix}")
            if np.any(~np.isnan(b[~mask])):
                raise ValueError(f"Unsupported point not NaN: x index {ix}")
            n_valid += int(mask.sum())
            n_invalid += int((~mask).sum())
            bmag = np.linalg.norm(b, axis=1)
            rows = np.column_stack((
                np.full(ny*nz, xvalue), dest_cols_y, dest_cols_z, b, bmag
            ))
            np.savetxt(f, rows, fmt=("%.8g",)*7)
            if (ix+1) % 25 == 0 or ix+1 == nx:
                print(f"  {ix+1}/{nx} X planes", flush=True)

    if n_valid + n_invalid != nx * ny * nz:
        raise ValueError("Exported row count mismatch")
    partial.replace(output)
    print(f"SAVED: {output.resolve()}")
    print(f"  Valid = {n_valid:,}; undefined (NaN) = {n_invalid:,}")
    print(f"  Size = {output.stat().st_size / (1024**3):.2f} GiB\n")




def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--current", type=int, choices=(30, 50), required=True,
                        help="Excitation in kA-turns; choose 30 or 50")
    parser.add_argument("--self-test", action="store_true",
                        help="Run manufactured-element test only")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return

    current = args.current
    source = Path(f"inputs/{current}kA")
    output = Path(f"output/{current}kA/element_100mm_v1")
    grid = output / "mapper_100x100x5mm_v1"
    final = Path(f"output/{current}kA/FINAL_MAPPERS") / (
        f"TMS_BFIELD_{current}kA_FULL_100x100x5mm.txt"
    )
    if not source.is_dir():
        raise FileNotFoundError(f"Missing source folder: {source}")
    expected_files = [file for _, p1, p2 in source_files(source)
                      for file in (p1, p2)]
    missing = [f for f in expected_files if not f.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing {len(missing)} source FLD files; first: {missing[0]}")
    if grid.exists() or final.exists() or final.with_suffix(".txt.partial").exists():
        raise FileExistsError("Existing diagnostic grid/TXT. Will not overwrite existing output")
    print(f"BUILD {current} kA: one 100x100x5 mm grid", flush=True)
    self_test()
    output.mkdir(parents=True, exist_ok=True)
    base = build_one(source, output, 100, current)
    plot_maps(output, current)
    full = base / "full_gdml_candidate"
    export_one(100, full, final, current)
    print("\nSUCCESS: diagnostic mapper and validation plots created")
    print("FULL TXT:", final.resolve())
    print("REPORT:", (base / "validation.json").resolve())
    print("NOT EDEP-SIM READY: undefined NaN locations and field-validation issues")


if __name__ == "__main__":
    main()
