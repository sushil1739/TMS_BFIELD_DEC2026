#!/usr/bin/env python3
"""
Make consistent mapper-only validation plots from ONE TMS Z slice.

Outputs from the same selected Mapper.txt slice:
  01_quarter_quiver_mapper.png
  02_quarter_heatmap_mapper.png
  03_full_quiver_mapper.png
  04_full_heatmap_mapper.png
  05_mapper_same_slice_overview.png

Notes
-----
- Uses Mapper.txt only; no raw .fld data are read.
- Quarter geometry is extracted from the full mapper using X >= 0 and Y >= 0.
- Full geometry uses the complete selected Z slice.
- Quiver arrow lengths are normalized to emphasize direction.
- Quiver colour represents |B|.
- Heatmaps and quiver plots share the same |B| colour scale.
- No magnetic-field threshold is applied by default.
"""

from __future__ import annotations

import argparse
import math
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


SHAPE_RE = re.compile(r"\bshape\s+(\d+)\s+(\d+)\s+(\d+)\b", re.I)


def read_mapper_metadata(path: Path):
    """Read '# shape NX NY NZ' and the six-number ArbBField grid header."""
    shape = None
    header = None

    with path.open("r") as handle:
        for line in handle:
            s = line.strip()
            if not s:
                continue

            if s.startswith("#"):
                m = SHAPE_RE.search(s)
                if m:
                    shape = tuple(int(v) for v in m.groups())
                continue

            vals = s.split()
            if len(vals) != 6:
                raise ValueError(
                    "First non-comment line must contain "
                    "offset_x offset_y offset_z dx dy dz."
                )
            header = tuple(float(v) for v in vals)
            break

    if shape is None:
        raise ValueError("Mapper.txt is missing '# shape NX NY NZ' metadata.")
    if header is None:
        raise ValueError("Mapper.txt grid header not found.")

    ox, oy, oz, dx, dy, dz = header
    nx, ny, nz = shape

    return {
        "shape": (nx, ny, nz),
        "offset_x": ox,
        "offset_y": oy,
        "offset_z": oz,
        "dx": dx,
        "dy": dy,
        "dz": dz,
    }


def resolve_target_z(meta, requested_z: float):
    """Snap requested z to nearest mapper z plane."""
    _, _, nz = meta["shape"]
    oz = meta["offset_z"]
    dz = meta["dz"]

    iz = int(round((requested_z - oz) / dz))
    iz = max(0, min(nz - 1, iz))
    actual_z = oz + iz * dz
    return iz, actual_z


def read_slice(path: Path, target_z: float, dz: float):
    """Stream Mapper.txt and retain only rows belonging to target_z."""
    rows = []
    header_seen = False
    tol = max(1e-8, abs(dz) * 1e-6)

    with path.open("r") as handle:
        for line in handle:
            s = line.strip()
            if not s or s.startswith("#"):
                continue

            vals = s.split()

            if not header_seen:
                if len(vals) != 6:
                    raise ValueError("Expected six-number mapper grid header.")
                header_seen = True
                continue

            if len(vals) < 6:
                continue

            x, y, z, bx, by, bz = map(float, vals[:6])

            if abs(z - target_z) > tol:
                continue

            if len(vals) >= 7:
                bmag = float(vals[6])
            else:
                bmag = math.sqrt(bx * bx + by * by + bz * bz)

            rows.append((x, y, z, bx, by, bz, bmag))

    if not rows:
        raise ValueError(f"No rows found at z = {target_z:g} mm.")

    return np.asarray(rows, dtype=float)


def grid_from_slice(data: np.ndarray):
    """Convert selected slice into regular X-Y matrices."""
    x = np.unique(data[:, 0])
    y = np.unique(data[:, 1])

    x_index = {float(v): i for i, v in enumerate(x)}
    y_index = {float(v): j for j, v in enumerate(y)}

    shape = (len(y), len(x))
    bx = np.full(shape, np.nan)
    by = np.full(shape, np.nan)
    bz = np.full(shape, np.nan)
    bmag = np.full(shape, np.nan)

    for row in data:
        xx, yy, _, bxx, byy, bzz, bb = row
        i = x_index[float(xx)]
        j = y_index[float(yy)]
        bx[j, i] = bxx
        by[j, i] = byy
        bz[j, i] = bzz
        bmag[j, i] = bb

    xx, yy = np.meshgrid(x, y)
    return {
        "x": x,
        "y": y,
        "X": xx,
        "Y": yy,
        "Bx": bx,
        "By": by,
        "Bz": bz,
        "Bmag": bmag,
    }


def quarter_masked_grid(grid):
    """Return X>=0, Y>=0 sub-grid."""
    xi = np.where(grid["x"] >= -1e-9)[0]
    yi = np.where(grid["y"] >= -1e-9)[0]

    ix0, ix1 = xi[0], xi[-1] + 1
    iy0, iy1 = yi[0], yi[-1] + 1

    return {
        "x": grid["x"][ix0:ix1],
        "y": grid["y"][iy0:iy1],
        "X": grid["X"][iy0:iy1, ix0:ix1],
        "Y": grid["Y"][iy0:iy1, ix0:ix1],
        "Bx": grid["Bx"][iy0:iy1, ix0:ix1],
        "By": grid["By"][iy0:iy1, ix0:ix1],
        "Bz": grid["Bz"][iy0:iy1, ix0:ix1],
        "Bmag": grid["Bmag"][iy0:iy1, ix0:ix1],
    }


def normalized_xy_vectors(grid, min_b=0.0):
    """
    Normalize in-plane Bx,By vectors for direction-only arrows.
    Points below min_b are hidden.
    """
    bx = np.asarray(grid["Bx"], dtype=float)
    by = np.asarray(grid["By"], dtype=float)
    bmag = np.asarray(grid["Bmag"], dtype=float)

    norm = np.hypot(bx, by)
    valid = np.isfinite(norm) & np.isfinite(bmag) & (norm > 0.0) & (bmag >= min_b)

    u = np.full_like(bx, np.nan)
    v = np.full_like(by, np.nan)
    u[valid] = bx[valid] / norm[valid]
    v[valid] = by[valid] / norm[valid]

    return u, v


def plot_quiver(
    grid,
    output,
    *,
    title,
    actual_z,
    vmin,
    vmax,
    stride,
    min_b,
):
    u, v = normalized_xy_vectors(grid, min_b=min_b)

    s = max(1, int(stride))
    X = grid["X"][::s, ::s]
    Y = grid["Y"][::s, ::s]
    U = u[::s, ::s]
    V = v[::s, ::s]
    C = grid["Bmag"][::s, ::s]

    fig, ax = plt.subplots(figsize=(8.4, 6.8), constrained_layout=True)

    q = ax.quiver(
        X,
        Y,
        U,
        V,
        C,
        cmap="viridis",
        clim=(vmin, vmax),
        pivot="mid",
        angles="xy",
        scale_units="xy",
        scale=0.012,
        width=0.0034,
        headwidth=3.4,
        headlength=4.5,
        headaxislength=4.0,
    )

    cb = fig.colorbar(q, ax=ax, pad=0.02)
    cb.set_label("|B| [T]")

    ax.set_title(
        f"{title}\nZ = {actual_z:.0f} mm\n"
        "Arrow direction = in-plane field direction; colour = |B|"
    )
    ax.set_xlabel("X [mm]")
    ax.set_ylabel("Y [mm]")
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, alpha=0.20)

    fig.savefig(output, dpi=260, bbox_inches="tight")
    plt.close(fig)


def plot_heatmap(
    grid,
    output,
    *,
    title,
    actual_z,
    vmin,
    vmax,
):
    fig, ax = plt.subplots(figsize=(8.4, 6.8), constrained_layout=True)

    mesh = ax.pcolormesh(
        grid["X"],
        grid["Y"],
        grid["Bmag"],
        shading="nearest",
        cmap="viridis",
        vmin=vmin,
        vmax=vmax,
    )

    cb = fig.colorbar(mesh, ax=ax, pad=0.02)
    cb.set_label("|B| [T]")

    ax.set_title(f"{title}\nZ = {actual_z:.0f} mm")
    ax.set_xlabel("X [mm]")
    ax.set_ylabel("Y [mm]")
    ax.set_aspect("equal", adjustable="box")

    fig.savefig(output, dpi=260, bbox_inches="tight")
    plt.close(fig)


def add_quiver_to_axis(
    ax,
    grid,
    *,
    title,
    actual_z,
    vmin,
    vmax,
    stride,
    min_b,
):
    u, v = normalized_xy_vectors(grid, min_b=min_b)
    s = max(1, int(stride))

    q = ax.quiver(
        grid["X"][::s, ::s],
        grid["Y"][::s, ::s],
        u[::s, ::s],
        v[::s, ::s],
        grid["Bmag"][::s, ::s],
        cmap="viridis",
        clim=(vmin, vmax),
        pivot="mid",
        angles="xy",
        scale_units="xy",
        scale=0.012,
        width=0.0032,
    )
    ax.set_title(f"{title}\nZ = {actual_z:.0f} mm")
    ax.set_xlabel("X [mm]")
    ax.set_ylabel("Y [mm]")
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, alpha=0.18)
    return q


def add_heatmap_to_axis(ax, grid, *, title, actual_z, vmin, vmax):
    mesh = ax.pcolormesh(
        grid["X"],
        grid["Y"],
        grid["Bmag"],
        shading="nearest",
        cmap="viridis",
        vmin=vmin,
        vmax=vmax,
    )
    ax.set_title(f"{title}\nZ = {actual_z:.0f} mm")
    ax.set_xlabel("X [mm]")
    ax.set_ylabel("Y [mm]")
    ax.set_aspect("equal", adjustable="box")
    return mesh


def plot_overview(
    quarter,
    full,
    output,
    *,
    actual_z,
    vmin,
    vmax,
    stride_quarter,
    stride_full,
    min_b,
):
    fig, axes = plt.subplots(
        2,
        2,
        figsize=(14.5, 11.0),
        constrained_layout=True,
    )

    q1 = add_quiver_to_axis(
        axes[0, 0],
        quarter,
        title="Quarter geometry — quiver",
        actual_z=actual_z,
        vmin=vmin,
        vmax=vmax,
        stride=stride_quarter,
        min_b=min_b,
    )
    m1 = add_heatmap_to_axis(
        axes[0, 1],
        quarter,
        title="Quarter geometry — |B| heatmap",
        actual_z=actual_z,
        vmin=vmin,
        vmax=vmax,
    )
    q2 = add_quiver_to_axis(
        axes[1, 0],
        full,
        title="Full geometry — quiver",
        actual_z=actual_z,
        vmin=vmin,
        vmax=vmax,
        stride=stride_full,
        min_b=min_b,
    )
    m2 = add_heatmap_to_axis(
        axes[1, 1],
        full,
        title="Full geometry — |B| heatmap",
        actual_z=actual_z,
        vmin=vmin,
        vmax=vmax,
    )

    cb = fig.colorbar(
        m2,
        ax=axes,
        shrink=0.88,
        pad=0.015,
    )
    cb.set_label("|B| [T]")

    fig.suptitle(
        "TMS magnetic-field mapper: consistent same-slice validation\n"
        "All four panels use Mapper.txt only and the same colour scale",
        fontsize=17,
    )

    fig.savefig(output, dpi=240, bbox_inches="tight")
    plt.close(fig)


def build_parser():
    p = argparse.ArgumentParser(
        description=(
            "Generate quarter/full quiver and |B| heatmaps from the same "
            "Mapper.txt Z slice."
        )
    )

    p.add_argument("mapper", nargs="?", default="Mapper.txt")
    p.add_argument(
        "--z",
        type=float,
        default=-4000.0,
        help="Requested TMS-local Z slice in mm (default: -4000).",
    )
    p.add_argument(
        "-o",
        "--output-dir",
        default="plots/mapper_same_slice_validation",
    )
    p.add_argument(
        "--quarter-stride",
        type=int,
        default=1,
        help="Quiver stride for quarter plot (default: 1).",
    )
    p.add_argument(
        "--full-stride",
        type=int,
        default=2,
        help="Quiver stride for full plot (default: 2).",
    )
    p.add_argument(
        "--min-b",
        type=float,
        default=0.0,
        help=(
            "Hide quiver arrows below this |B| value in tesla. "
            "Default 0.0 means no field threshold."
        ),
    )
    p.add_argument(
        "--vmin",
        type=float,
        default=0.0,
        help="Minimum |B| colour scale value (default: 0 T).",
    )
    p.add_argument(
        "--vmax",
        type=float,
        default=None,
        help=(
            "Maximum |B| colour scale value. Default: max |B| "
            "on the selected full slice."
        ),
    )

    return p


def main():
    args = build_parser().parse_args()

    mapper_path = Path(args.mapper)
    outdir = Path(args.output_dir)
    outdir.mkdir(parents=True, exist_ok=True)

    if not mapper_path.exists():
        raise FileNotFoundError(mapper_path)
    if args.quarter_stride < 1 or args.full_stride < 1:
        raise ValueError("Quiver strides must be >= 1.")
    if args.min_b < 0:
        raise ValueError("--min-b must be >= 0.")

    print("Reading mapper metadata ...")
    meta = read_mapper_metadata(mapper_path)

    print(
        f"  shape={meta['shape']}, spacing="
        f"({meta['dx']:g}, {meta['dy']:g}, {meta['dz']:g}) mm"
    )

    iz, actual_z = resolve_target_z(meta, args.z)
    print(
        f"Requested z = {args.z:g} mm -> using mapper slice "
        f"index {iz}, z = {actual_z:g} mm"
    )

    print("Reading selected mapper slice ...")
    data = read_slice(mapper_path, actual_z, meta["dz"])
    print(f"  rows in selected slice: {len(data):,}")

    full = grid_from_slice(data)
    quarter = quarter_masked_grid(full)

    vmin = float(args.vmin)
    vmax = (
        float(args.vmax)
        if args.vmax is not None
        else float(np.nanmax(full["Bmag"]))
    )

    print(f"  shared |B| colour scale: {vmin:g} to {vmax:.6g} T")
    print(
        f"  quarter grid: {len(quarter['x'])} x {len(quarter['y'])}"
    )
    print(f"  full grid:    {len(full['x'])} x {len(full['y'])}")

    plot_quiver(
        quarter,
        outdir / "01_quarter_quiver_mapper.png",
        title="Quarter geometry — Mapper.txt quiver",
        actual_z=actual_z,
        vmin=vmin,
        vmax=vmax,
        stride=args.quarter_stride,
        min_b=args.min_b,
    )

    plot_heatmap(
        quarter,
        outdir / "02_quarter_heatmap_mapper.png",
        title="Quarter geometry — Mapper.txt |B| heatmap",
        actual_z=actual_z,
        vmin=vmin,
        vmax=vmax,
    )

    plot_quiver(
        full,
        outdir / "03_full_quiver_mapper.png",
        title="Full geometry — Mapper.txt quiver",
        actual_z=actual_z,
        vmin=vmin,
        vmax=vmax,
        stride=args.full_stride,
        min_b=args.min_b,
    )

    plot_heatmap(
        full,
        outdir / "04_full_heatmap_mapper.png",
        title="Full geometry — Mapper.txt |B| heatmap",
        actual_z=actual_z,
        vmin=vmin,
        vmax=vmax,
    )

    plot_overview(
        quarter,
        full,
        outdir / "05_mapper_same_slice_overview.png",
        actual_z=actual_z,
        vmin=vmin,
        vmax=vmax,
        stride_quarter=args.quarter_stride,
        stride_full=args.full_stride,
        min_b=args.min_b,
    )

    print("\nSaved:")
    for name in (
        "01_quarter_quiver_mapper.png",
        "02_quarter_heatmap_mapper.png",
        "03_full_quiver_mapper.png",
        "04_full_heatmap_mapper.png",
        "05_mapper_same_slice_overview.png",
    ):
        print(f"  {outdir / name}")

    print("\nPlot conventions:")
    print("  - Mapper.txt only")
    print("  - same Z slice for all plots")
    print("  - same |B| colour scale for all plots")
    print("  - quiver arrow length normalized to show direction")
    print("  - quiver colour = |B|")
    print(
        f"  - quiver minimum |B| threshold = {args.min_b:g} T"
    )


if __name__ == "__main__":
    main()
