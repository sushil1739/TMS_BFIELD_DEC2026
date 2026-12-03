#!/usr/bin/env python3
"""
Apply a transverse steel-geometry mask to an existing TMS Mapper.txt slice.

This script does NOT rebuild the mapper. It reads one Z slice from Mapper.txt,
zeros points outside the steel outline, then makes four consistent plots:

  01_quarter_quiver_masked.png
  02_quarter_heatmap_masked.png
  03_full_quiver_masked.png
  04_full_heatmap_masked.png

Mask geometry
-------------
The default mask uses dimensions visible in the supplied quarter-plate drawing:

  X_min steel               = 10 mm
  X_max steel               = 3730 mm
  Y_max steel               = 2350 mm
  shoulder transition       = 1780 mm
  upper rectangular opening = X 1620..2120 mm
  full centre gap           = 20 mm total, implemented by X_min = 10 mm

The drawing does not explicitly label the two outer shoulder X positions or the
top edge of the rectangular opening. For a first-pass mask the defaults below
use:
  shoulder X_min = 250 mm
  shoulder X_max = 3480 mm
  opening Y_max  = 2000 mm

Those three values are deliberately command-line configurable. Replace them
with exact GDML/CAD dimensions when available.

The full-geometry mask is created by applying the quarter mask to |X| and |Y|.

Example
-------
python mapper_masking.py Mapper.txt --z -4000

Outputs
-------
plots/mapper_masked_same_slice/
  01_quarter_quiver_masked.png
  02_quarter_heatmap_masked.png
  03_full_quiver_masked.png
  04_full_heatmap_masked.png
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
        raise ValueError("Mapper.txt is missing '# shape NX NY NZ'.")
    if header is None:
        raise ValueError("Mapper.txt grid header not found.")

    ox, oy, oz, dx, dy, dz = header
    return {
        "shape": shape,
        "offset_x": ox,
        "offset_y": oy,
        "offset_z": oz,
        "dx": dx,
        "dy": dy,
        "dz": dz,
    }


def resolve_target_z(meta, requested_z):
    _, _, nz = meta["shape"]
    oz = meta["offset_z"]
    dz = meta["dz"]

    iz = int(round((requested_z - oz) / dz))
    iz = max(0, min(nz - 1, iz))
    actual_z = oz + iz * dz
    return iz, actual_z


def read_mapper_slice(path: Path, target_z: float, dz: float):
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
        raise ValueError(f"No Mapper.txt rows found at Z={target_z:g} mm.")

    return np.asarray(rows, dtype=float)


def grid_from_slice(data):
    xs = np.unique(data[:, 0])
    ys = np.unique(data[:, 1])

    xi = {float(v): i for i, v in enumerate(xs)}
    yi = {float(v): i for i, v in enumerate(ys)}

    shape = (len(ys), len(xs))
    bx = np.full(shape, np.nan)
    by = np.full(shape, np.nan)
    bz = np.full(shape, np.nan)
    bmag = np.full(shape, np.nan)

    for x, y, _, bxx, byy, bzz, bb in data:
        j = yi[float(y)]
        i = xi[float(x)]
        bx[j, i] = bxx
        by[j, i] = byy
        bz[j, i] = bzz
        bmag[j, i] = bb

    X, Y = np.meshgrid(xs, ys)

    return {
        "x": xs,
        "y": ys,
        "X": X,
        "Y": Y,
        "Bx": bx,
        "By": by,
        "Bz": bz,
        "Bmag": bmag,
    }


def quarter_steel_mask(
    qx,
    qy,
    *,
    x_min,
    x_max,
    y_max,
    shoulder_y,
    shoulder_x_min,
    shoulder_x_max,
    opening_x_min,
    opening_x_max,
    opening_y_min,
    opening_y_max,
    use_shoulder_mask=True,
    use_opening_mask=True,
):
    """
    Boolean steel mask for the +X,+Y quarter.

    qx and qy may be arrays. They must already be non-negative.
    """
    mask = (
        (qx >= x_min)
        & (qx <= x_max)
        & (qy >= 0.0)
        & (qy <= y_max)
    )

    # Above the shoulder transition, the plate becomes narrower.
    if use_shoulder_mask:
        upper = qy > shoulder_y
        upper_allowed = (
            (qx >= shoulder_x_min)
            & (qx <= shoulder_x_max)
        )
        mask &= (~upper) | upper_allowed

    # Rectangular opening visible near the upper centre of the quarter plate.
    if use_opening_mask:
        opening = (
            (qx >= opening_x_min)
            & (qx <= opening_x_max)
            & (qy >= opening_y_min)
            & (qy <= opening_y_max)
        )
        mask &= ~opening

    return mask


def full_steel_mask(grid, args):
    """
    Reflect the quarter geometry mask into the full transverse geometry.

    |X|,|Y| maps every full-geometry point back into the supplied quarter.
    X_min=10 mm naturally gives a 20 mm gap centred on X=0 after reflection.
    """
    qx = np.abs(grid["X"])
    qy = np.abs(grid["Y"])

    return quarter_steel_mask(
        qx,
        qy,
        x_min=args.x_min,
        x_max=args.x_max,
        y_max=args.y_max,
        shoulder_y=args.shoulder_y,
        shoulder_x_min=args.shoulder_x_min,
        shoulder_x_max=args.shoulder_x_max,
        opening_x_min=args.opening_x_min,
        opening_x_max=args.opening_x_max,
        opening_y_min=args.opening_y_min,
        opening_y_max=args.opening_y_max,
        use_shoulder_mask=not args.no_shoulder_mask,
        use_opening_mask=not args.no_opening_mask,
    )


def apply_mask(grid, mask):
    out = {}
    for key, value in grid.items():
        if key in ("Bx", "By", "Bz", "Bmag"):
            arr = np.array(value, copy=True)
            arr[~mask] = 0.0
            out[key] = arr
        else:
            out[key] = value
    out["Mask"] = mask
    return out


def quarter_from_full(grid):
    xi = np.where(grid["x"] >= -1e-9)[0]
    yi = np.where(grid["y"] >= -1e-9)[0]

    ix0, ix1 = xi[0], xi[-1] + 1
    iy0, iy1 = yi[0], yi[-1] + 1

    out = {}
    for key in ("X", "Y", "Bx", "By", "Bz", "Bmag", "Mask"):
        out[key] = grid[key][iy0:iy1, ix0:ix1]

    out["x"] = grid["x"][ix0:ix1]
    out["y"] = grid["y"][iy0:iy1]
    return out


def normalized_vectors(grid, min_b):
    bx = grid["Bx"]
    by = grid["By"]
    bmag = grid["Bmag"]
    steel = grid["Mask"]

    norm = np.hypot(bx, by)
    valid = steel & np.isfinite(norm) & (norm > 0.0) & (bmag >= min_b)

    u = np.full_like(bx, np.nan)
    v = np.full_like(by, np.nan)
    u[valid] = bx[valid] / norm[valid]
    v[valid] = by[valid] / norm[valid]

    return u, v


def plot_quiver(grid, output, title, z, vmin, vmax, stride, min_b):
    u, v = normalized_vectors(grid, min_b)
    s = max(1, int(stride))

    fig, ax = plt.subplots(figsize=(9.2, 7.2), constrained_layout=True)

    q = ax.quiver(
        grid["X"][::s, ::s],
        grid["Y"][::s, ::s],
        u[::s, ::s],
        v[::s, ::s],
        grid["Bmag"][::s, ::s],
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

    # Geometry boundary from the boolean mask.
    ax.contour(
        grid["X"],
        grid["Y"],
        grid["Mask"].astype(float),
        levels=[0.5],
        linewidths=1.0,
    )

    ax.set_title(
        f"{title}\nZ = {z:.0f} mm\n"
        "Arrow direction = in-plane field direction; colour = |B|"
    )
    ax.set_xlabel("X [mm]")
    ax.set_ylabel("Y [mm]")
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, alpha=0.20)

    fig.savefig(output, dpi=260, bbox_inches="tight")
    plt.close(fig)


def plot_heatmap(grid, output, title, z, vmin, vmax):
    # Use a masked array so non-steel cells are visually blank instead of being
    # interpreted as measured zero-field steel.
    display = np.ma.masked_where(~grid["Mask"], grid["Bmag"])

    fig, ax = plt.subplots(figsize=(9.2, 7.2), constrained_layout=True)

    mesh = ax.pcolormesh(
        grid["X"],
        grid["Y"],
        display,
        shading="nearest",
        vmin=vmin,
        vmax=vmax,
    )

    cb = fig.colorbar(mesh, ax=ax, pad=0.02)
    cb.set_label("|B| [T]")

    ax.contour(
        grid["X"],
        grid["Y"],
        grid["Mask"].astype(float),
        levels=[0.5],
        linewidths=1.0,
    )

    ax.set_title(f"{title}\nZ = {z:.0f} mm")
    ax.set_xlabel("X [mm]")
    ax.set_ylabel("Y [mm]")
    ax.set_aspect("equal", adjustable="box")

    fig.savefig(output, dpi=260, bbox_inches="tight")
    plt.close(fig)


def build_parser():
    p = argparse.ArgumentParser(
        description=(
            "Apply a quarter-steel geometry mask to an existing Mapper.txt "
            "slice and generate quarter/full quiver and heatmap plots."
        )
    )

    p.add_argument("mapper", nargs="?", default="Mapper.txt")
    p.add_argument("--z", type=float, default=-4000.0)
    p.add_argument(
        "-o",
        "--output-dir",
        default="plots/mapper_masked_same_slice",
    )

    # Dimensions explicitly shown in the supplied drawing.
    p.add_argument("--x-min", type=float, default=10.0)
    p.add_argument("--x-max", type=float, default=3730.0)
    p.add_argument("--y-max", type=float, default=2350.0)
    p.add_argument("--shoulder-y", type=float, default=1780.0)
    p.add_argument("--opening-x-min", type=float, default=1620.0)
    p.add_argument("--opening-x-max", type=float, default=2120.0)
    p.add_argument("--opening-y-min", type=float, default=1780.0)

    # These are visually inferred from the drawing; replace with exact GDML/CAD.
    p.add_argument("--shoulder-x-min", type=float, default=250.0)
    p.add_argument("--shoulder-x-max", type=float, default=3480.0)
    p.add_argument("--opening-y-max", type=float, default=2000.0)

    p.add_argument(
        "--no-shoulder-mask",
        action="store_true",
        help="Do not apply the upper outer-shoulder narrowing.",
    )
    p.add_argument(
        "--no-opening-mask",
        action="store_true",
        help="Do not mask the upper rectangular opening.",
    )

    p.add_argument("--quarter-stride", type=int, default=1)
    p.add_argument("--full-stride", type=int, default=1)
    p.add_argument(
        "--min-b",
        type=float,
        default=0.0,
        help="Minimum |B| for drawing quiver arrows; default is no threshold.",
    )
    p.add_argument("--vmin", type=float, default=0.0)
    p.add_argument("--vmax", type=float, default=None)

    return p


def main():
    args = build_parser().parse_args()

    mapper_path = Path(args.mapper)
    outdir = Path(args.output_dir)
    outdir.mkdir(parents=True, exist_ok=True)

    if not mapper_path.exists():
        raise FileNotFoundError(mapper_path)

    print("Reading Mapper.txt metadata ...")
    meta = read_mapper_metadata(mapper_path)
    iz, actual_z = resolve_target_z(meta, args.z)

    print(
        f"  requested Z={args.z:g} mm -> slice {iz}, "
        f"actual Z={actual_z:g} mm"
    )
    print(
        f"  mapper spacing = ({meta['dx']:g}, {meta['dy']:g}, "
        f"{meta['dz']:g}) mm"
    )

    print("Reading selected Mapper.txt slice ...")
    data = read_mapper_slice(mapper_path, actual_z, meta["dz"])
    full_unmasked = grid_from_slice(data)

    print("Applying reflected steel-geometry mask ...")
    mask = full_steel_mask(full_unmasked, args)
    full = apply_mask(full_unmasked, mask)
    quarter = quarter_from_full(full)

    steel_cells = int(mask.sum())
    total_cells = int(mask.size)
    print(
        f"  steel-mask cells: {steel_cells:,}/{total_cells:,} "
        f"({100.0 * steel_cells / total_cells:.1f}%)"
    )

    vmin = float(args.vmin)
    if args.vmax is None:
        steel_values = full["Bmag"][full["Mask"]]
        vmax = float(np.nanmax(steel_values))
    else:
        vmax = float(args.vmax)

    print(f"  shared |B| colour scale = {vmin:g} .. {vmax:.6g} T")

    plot_quiver(
        quarter,
        outdir / "01_quarter_quiver_masked.png",
        "Quarter geometry — steel-masked Mapper.txt quiver",
        actual_z,
        vmin,
        vmax,
        args.quarter_stride,
        args.min_b,
    )

    plot_heatmap(
        quarter,
        outdir / "02_quarter_heatmap_masked.png",
        "Quarter geometry — steel-masked Mapper.txt |B| heatmap",
        actual_z,
        vmin,
        vmax,
    )

    plot_quiver(
        full,
        outdir / "03_full_quiver_masked.png",
        "Full geometry — steel-masked Mapper.txt quiver",
        actual_z,
        vmin,
        vmax,
        args.full_stride,
        args.min_b,
    )

    plot_heatmap(
        full,
        outdir / "04_full_heatmap_masked.png",
        "Full geometry — steel-masked Mapper.txt |B| heatmap",
        actual_z,
        vmin,
        vmax,
    )

    print("\nSaved:")
    for name in (
        "01_quarter_quiver_masked.png",
        "02_quarter_heatmap_masked.png",
        "03_full_quiver_masked.png",
        "04_full_heatmap_masked.png",
    ):
        print(f"  {outdir / name}")

    print("\nMask definition:")
    print(
        f"  quarter X: {args.x_min:g} .. {args.x_max:g} mm, "
        f"Y: 0 .. {args.y_max:g} mm"
    )
    print(
        f"  shoulder transition: Y={args.shoulder_y:g} mm; "
        f"upper X={args.shoulder_x_min:g} .. {args.shoulder_x_max:g} mm"
    )
    print(
        f"  opening: X={args.opening_x_min:g} .. {args.opening_x_max:g} mm, "
        f"Y={args.opening_y_min:g} .. {args.opening_y_max:g} mm"
    )
    print(
        "  WARNING: shoulder X limits and opening Y_max are first-pass values "
        "inferred from the drawing; replace with exact GDML/CAD dimensions "
        "before calling this the final geometry mask."
    )


if __name__ == "__main__":
    main()
