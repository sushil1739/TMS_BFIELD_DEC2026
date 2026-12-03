#!/usr/bin/env python3
"""Validate Mapper.txt against the original .fld field values.

This script deliberately avoids assuming how the original .fld maps were generated.
It treats them simply as the source magnetic-field data used to build Mapper.txt.

Main idea
---------
1. Read the original x,y,z,Bx,By,Bz values from the .fld files.
2. Put each Plate1/Plate2 pair at the same TMS-local z used by the mapper.
3. Sample Mapper.txt near those same source positions.
4. Compare Bx, By, Bz and |B| numerically and visually.

The mapper comparison uses the nearest mapper z plane that lies inside the same
physical plate, and bilinear interpolation in x-y.  This avoids mixing a thin
steel plate with the zero-field detector gap on the next z plane.

This is a source-to-mapper consistency check.  It is not a fully independent
hold-out test of the interpolation method, because the source points were also
used to create the mapper.
"""

from __future__ import annotations

import argparse
import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np

from tms_mapper.core import determine_z_placement, discover_plate_groups, read_fld
from tms_mapper.edep import iter_mapper_rows, read_mapper_header


DEFAULT_ACTIVE_THRESHOLD_T = 0.01
DEFAULT_REGION1_END_MM = -500.0
DEFAULT_REGION2_END_MM = 2000.0
DEFAULT_REGION3_END_MM = 2900.0


@dataclass
class PlateComparison:
    label: str
    thickness_mm: float
    z_center_mm: float
    z_min_mm: float
    z_max_mm: float
    n_source_points: int
    raw_mean_B_T: float
    mapper_mean_B_T: float
    mean_delta_B_T: float
    mae_B_T: float
    rmse_B_T: float


def load_mapper_vector_cube(
    mapper_path: Path,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, object]:
    """Load Bx,By,Bz into an (NX,NY,NZ,3) float32 cube."""
    header = read_mapper_header(mapper_path)
    if header.shape is None:
        raise ValueError(
            "Mapper.txt needs '# shape NX NY NZ' metadata for this validation."
        )

    nx, ny, nz = header.shape
    expected = nx * ny * nz
    vec = np.empty((expected, 3), dtype=np.float32)

    count = 0
    for row in iter_mapper_rows(mapper_path):
        if count >= expected:
            raise ValueError("Mapper has more rows than declared by '# shape'.")
        vec[count] = row[3:6]
        count += 1

    if count != expected:
        raise ValueError(
            f"Mapper row count {count:,} != declared grid size {expected:,}."
        )

    x_mm = header.offset_x_mm + np.arange(nx, dtype=float) * header.dx_mm
    y_mm = header.offset_y_mm + np.arange(ny, dtype=float) * header.dy_mm
    z_mm = header.offset_z_mm + np.arange(nz, dtype=float) * header.dz_mm
    cube = vec.reshape(nx, ny, nz, 3)
    return cube, x_mm, y_mm, z_mm, header


def aligned_group_data(
    group,
    *,
    source_length_unit: str,
    z_placement: str,
    base_z_mm: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Load Plate1+Plate2 and apply the same z placement used by the mapper."""
    point_parts: List[np.ndarray] = []
    field_parts: List[np.ndarray] = []
    expected_start = base_z_mm + group.z_offset_mm

    for part in (1, 2):
        points, fields = read_fld(
            group.maps[part].path,
            source_length_unit=source_length_unit,
        )
        if z_placement == "zcoord":
            shift = expected_start - float(np.min(points[:, 2]))
            points = points.copy()
            points[:, 2] += shift
        point_parts.append(points)
        field_parts.append(fields)

    return np.concatenate(point_parts), np.concatenate(field_parts)


def _lower_index_and_fraction(values: np.ndarray, axis: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Return i and fraction f so q lies between axis[i] and axis[i+1]."""
    if len(axis) < 2:
        raise ValueError("Axis needs at least two grid points")

    spacing = float(axis[1] - axis[0])
    pos = (values - axis[0]) / spacing
    i = np.floor(pos).astype(int)
    i = np.clip(i, 0, len(axis) - 2)
    f = (values - axis[i]) / spacing
    f = np.clip(f, 0.0, 1.0)
    return i, f


def bilinear_xy_sample_at_plate_z(
    cube: np.ndarray,
    x_axis: np.ndarray,
    y_axis: np.ndarray,
    z_axis: np.ndarray,
    points: np.ndarray,
    *,
    plate_zmin: float,
    plate_zmax: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Sample mapper at source x-y and nearest mapper z plane inside the plate.

    Returns (sampled_B, sampled_z_mm).
    """
    valid_z_idx = np.where(
        (z_axis >= plate_zmin - 1e-6) & (z_axis <= plate_zmax + 1e-6)
    )[0]
    if valid_z_idx.size == 0:
        raise ValueError(
            f"No mapper z plane lies in plate slab [{plate_zmin:g}, {plate_zmax:g}] mm"
        )

    # For each source point choose the closest mapper z plane that remains
    # inside this physical plate.  This avoids interpolation through a gap.
    source_z = points[:, 2]
    candidates = z_axis[valid_z_idx]
    nearest_local = np.argmin(np.abs(source_z[:, None] - candidates[None, :]), axis=1)
    iz = valid_z_idx[nearest_local]

    ix, fx = _lower_index_and_fraction(points[:, 0], x_axis)
    iy, fy = _lower_index_and_fraction(points[:, 1], y_axis)

    v00 = cube[ix, iy, iz]
    v10 = cube[ix + 1, iy, iz]
    v01 = cube[ix, iy + 1, iz]
    v11 = cube[ix + 1, iy + 1, iz]

    fx = fx[:, None]
    fy = fy[:, None]
    sampled = (
        (1.0 - fx) * (1.0 - fy) * v00
        + fx * (1.0 - fy) * v10
        + (1.0 - fx) * fy * v01
        + fx * fy * v11
    )
    return sampled.astype(np.float64), z_axis[iz]


def error_summary(raw: np.ndarray, mapped: np.ndarray) -> Dict[str, float]:
    delta = mapped - raw
    abs_delta = np.abs(delta)
    return {
        "bias_T": float(np.mean(delta)),
        "mae_T": float(np.mean(abs_delta)),
        "rmse_T": float(np.sqrt(np.mean(delta * delta))),
        "p95_abs_error_T": float(np.percentile(abs_delta, 95)),
        "max_abs_error_T": float(np.max(abs_delta)),
        "correlation": float(np.corrcoef(raw, mapped)[0, 1]) if raw.size > 1 else float("nan"),
    }


def region_name(z: np.ndarray, r1_end: float, r2_end: float, r3_end: float) -> np.ndarray:
    out = np.full(z.shape, "Outside R1-R3", dtype=object)
    out[z < r1_end] = "Region 1"
    out[(z >= r1_end) & (z < r2_end)] = "Region 2"
    out[(z >= r2_end) & (z <= r3_end)] = "Region 3"
    return out


def write_plate_csv(path: Path, rows: Sequence[PlateComparison]) -> None:
    fields = [
        "label",
        "thickness_mm",
        "z_center_mm",
        "z_min_mm",
        "z_max_mm",
        "n_source_points",
        "raw_mean_B_T",
        "mapper_mean_B_T",
        "mean_delta_B_T",
        "mae_B_T",
        "rmse_B_T",
    ]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: getattr(row, field) for field in fields})


def write_region_csv(path: Path, rows: Sequence[Dict[str, object]]) -> None:
    if not rows:
        return
    fields = list(rows[0].keys())
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def make_scatter_plot(path: Path, raw_mag: np.ndarray, map_mag: np.ndarray, max_points: int) -> None:
    n = raw_mag.size
    if n > max_points:
        idx = np.linspace(0, n - 1, max_points, dtype=int)
        x = raw_mag[idx]
        y = map_mag[idx]
    else:
        x, y = raw_mag, map_mag

    lo = float(min(np.min(x), np.min(y)))
    hi = float(max(np.max(x), np.max(y)))

    fig, ax = plt.subplots(figsize=(7, 7))
    ax.scatter(x, y, s=5, alpha=0.25)
    ax.plot([lo, hi], [lo, hi], linestyle="--", linewidth=1.5, label="Perfect agreement")
    ax.set_xlabel("Original .fld |B| [T]")
    ax.set_ylabel("Mapper.txt |B| at same source location [T]")
    ax.set_title("Original field values vs generated mapper")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(path, dpi=250)
    plt.close(fig)


def make_profile_plot(path: Path, plates: Sequence[PlateComparison], r1: float, r2: float, r3: float) -> None:
    z = np.asarray([p.z_center_mm for p in plates])
    raw = np.asarray([p.raw_mean_B_T for p in plates])
    mapped = np.asarray([p.mapper_mean_B_T for p in plates])

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(z, raw, marker="o", markersize=3.5, linewidth=1.8, label="Original .fld mean |B|")
    ax.plot(z, mapped, marker="s", markersize=3.0, linewidth=1.5, linestyle="--", label="Mapper sampled at source points")
    for boundary in (r1, r2, r3):
        ax.axvline(boundary, linestyle=":", linewidth=1.2)
    ax.set_xlabel("TMS local z [mm]")
    ax.set_ylabel("Mean |B| at original source-point locations [T]")
    ax.set_title("Original field map vs Mapper.txt along TMS")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(path, dpi=250)
    plt.close(fig)


def make_residual_profile(path: Path, plates: Sequence[PlateComparison], r1: float, r2: float, r3: float) -> None:
    z = np.asarray([p.z_center_mm for p in plates])
    delta = np.asarray([p.mean_delta_B_T for p in plates])

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.axhline(0.0, linestyle="--", linewidth=1.2)
    ax.plot(z, delta, marker="o", markersize=3.5, linewidth=1.5)
    for boundary in (r1, r2, r3):
        ax.axvline(boundary, linestyle=":", linewidth=1.2)
    ax.set_xlabel("TMS local z [mm]")
    ax.set_ylabel("Mapper − original mean |B| [T]")
    ax.set_title("Mapper bias relative to original .fld field values")
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=250)
    plt.close(fig)


def make_residual_hist(path: Path, raw_mag: np.ndarray, map_mag: np.ndarray) -> None:
    delta = map_mag - raw_mag
    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.hist(delta, bins=120)
    ax.axvline(0.0, linestyle="--", linewidth=1.2)
    ax.set_xlabel("Mapper − original |B| [T]")
    ax.set_ylabel("Source points")
    ax.set_title("Residual distribution: Mapper.txt vs original .fld")
    ax.grid(True, alpha=0.2)
    fig.tight_layout()
    fig.savefig(path, dpi=250)
    plt.close(fig)


def select_example_layer(
    groups,
    *,
    example_z_mm: float,
    source_length_unit: str,
    z_placement: str,
    base_z_mm: float,
):
    """Choose the physical plate and raw source z-layer nearest example_z_mm."""
    best = None
    for group in groups:
        points, fields = aligned_group_data(
            group,
            source_length_unit=source_length_unit,
            z_placement=z_placement,
            base_z_mm=base_z_mm,
        )
        zmin = float(points[:, 2].min())
        zmax = float(points[:, 2].max())
        distance = 0.0 if zmin <= example_z_mm <= zmax else min(abs(example_z_mm - zmin), abs(example_z_mm - zmax))
        if best is None or distance < best[0]:
            best = (distance, group, points, fields)

    assert best is not None
    _, group, points, fields = best
    unique_z = np.unique(np.round(points[:, 2], 6))
    raw_z = float(unique_z[np.argmin(np.abs(unique_z - example_z_mm))])
    mask = np.isclose(points[:, 2], raw_z, atol=1e-5)
    return group, points[mask], fields[mask], raw_z


def make_raw_example_mag(path: Path, points: np.ndarray, fields: np.ndarray, z_mm: float, vmin: float, vmax: float) -> None:
    mag = np.linalg.norm(fields, axis=1)
    fig, ax = plt.subplots(figsize=(9, 6.5))
    sc = ax.scatter(points[:, 0], points[:, 1], c=mag, s=28, marker="s", vmin=vmin, vmax=vmax)
    ax.set_xlabel("X [mm]")
    ax.set_ylabel("Y [mm]")
    ax.set_title(f"Original .fld field values — XY layer at z≈{z_mm:g} mm")
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, alpha=0.15)
    cbar = fig.colorbar(sc, ax=ax)
    cbar.set_label("|B| [T]")
    fig.tight_layout()
    fig.savefig(path, dpi=250)
    plt.close(fig)


def make_raw_example_quiver(path: Path, points: np.ndarray, fields: np.ndarray, z_mm: float, vmin: float, vmax: float) -> None:
    mag = np.linalg.norm(fields, axis=1)
    fig, ax = plt.subplots(figsize=(9, 6.5))
    q = ax.quiver(
        points[:, 0], points[:, 1], fields[:, 0], fields[:, 1], mag,
        angles="xy", scale_units="xy", scale=None, width=0.0025,
        clim=(vmin, vmax),
    )
    ax.set_xlabel("X [mm]")
    ax.set_ylabel("Y [mm]")
    ax.set_title(f"Original .fld field vectors — XY layer at z≈{z_mm:g} mm")
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, alpha=0.15)
    cbar = fig.colorbar(q, ax=ax)
    cbar.set_label("|B| [T]")
    fig.tight_layout()
    fig.savefig(path, dpi=250)
    plt.close(fig)


def make_mapper_example_mag(
    path: Path,
    cube: np.ndarray,
    x_axis: np.ndarray,
    y_axis: np.ndarray,
    z_axis: np.ndarray,
    z_target: float,
    vmin: float,
    vmax: float,
) -> float:
    ix = np.where(x_axis >= -1e-9)[0]
    iy = np.where(y_axis >= -1e-9)[0]
    iz = int(np.argmin(np.abs(z_axis - z_target)))
    mag = np.linalg.norm(cube[:, :, iz, :], axis=2)
    qmag = mag[np.ix_(ix, iy)]

    fig, ax = plt.subplots(figsize=(9, 6.5))
    mesh = ax.pcolormesh(
        x_axis[ix], y_axis[iy], qmag.T,
        shading="nearest", vmin=vmin, vmax=vmax,
    )
    ax.set_xlabel("X [mm]")
    ax.set_ylabel("Y [mm]")
    ax.set_title(f"Mapper.txt quarter field — XY layer at z={z_axis[iz]:g} mm")
    ax.set_aspect("equal", adjustable="box")
    cbar = fig.colorbar(mesh, ax=ax)
    cbar.set_label("|B| [T]")
    fig.tight_layout()
    fig.savefig(path, dpi=250)
    plt.close(fig)
    return float(z_axis[iz])


def make_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Compare original .fld magnetic-field values directly with Mapper.txt."
    )
    p.add_argument("mapper", nargs="?", default="Mapper.txt")
    p.add_argument("--field-dir", default="Field_maps")
    p.add_argument("-o", "--output-dir", default="plots/raw_vs_mapper")
    p.add_argument("--source-length-unit", choices=("m", "mm"), default="m")
    p.add_argument("--z-placement", choices=("auto", "source", "zcoord"), default="auto")
    p.add_argument("--active-threshold", type=float, default=DEFAULT_ACTIVE_THRESHOLD_T)
    p.add_argument("--region1-end", type=float, default=DEFAULT_REGION1_END_MM)
    p.add_argument("--region2-end", type=float, default=DEFAULT_REGION2_END_MM)
    p.add_argument("--region3-end", type=float, default=DEFAULT_REGION3_END_MM)
    p.add_argument("--example-z", type=float, default=-4000.0, help="Raw/source XY layer to plot [mm]")
    p.add_argument("--max-scatter-points", type=int, default=100000)
    return p


def main() -> int:
    args = make_parser().parse_args()
    mapper_path = Path(args.mapper)
    field_dir = Path(args.field_dir)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    print("Loading Mapper.txt vector field ...")
    cube, x_axis, y_axis, z_axis, header = load_mapper_vector_cube(mapper_path)

    groups = discover_plate_groups(field_dir)
    resolved_z_mode, base_z_mm = determine_z_placement(
        groups,
        source_length_unit=args.source_length_unit,
        requested=args.z_placement,
    )

    raw_vec_parts: List[np.ndarray] = []
    map_vec_parts: List[np.ndarray] = []
    source_z_parts: List[np.ndarray] = []
    plate_rows: List[PlateComparison] = []

    print(f"Comparing {len(groups)} physical plate positions ...")
    for i, group in enumerate(groups, 1):
        points, raw_vec = aligned_group_data(
            group,
            source_length_unit=args.source_length_unit,
            z_placement=resolved_z_mode,
            base_z_mm=base_z_mm,
        )
        zmin = float(points[:, 2].min())
        zmax = float(points[:, 2].max())
        zcenter = 0.5 * (zmin + zmax)

        map_vec, sampled_z = bilinear_xy_sample_at_plate_z(
            cube, x_axis, y_axis, z_axis, points,
            plate_zmin=zmin,
            plate_zmax=zmax,
        )

        raw_mag = np.linalg.norm(raw_vec, axis=1)
        map_mag = np.linalg.norm(map_vec, axis=1)
        delta = map_mag - raw_mag

        plate_rows.append(
            PlateComparison(
                label=group.label,
                thickness_mm=float(group.thickness_mm),
                z_center_mm=zcenter,
                z_min_mm=zmin,
                z_max_mm=zmax,
                n_source_points=int(len(points)),
                raw_mean_B_T=float(np.mean(raw_mag)),
                mapper_mean_B_T=float(np.mean(map_mag)),
                mean_delta_B_T=float(np.mean(delta)),
                mae_B_T=float(np.mean(np.abs(delta))),
                rmse_B_T=float(np.sqrt(np.mean(delta * delta))),
            )
        )

        raw_vec_parts.append(-raw_vec)
        map_vec_parts.append(map_vec)
        source_z_parts.append(points[:, 2])

        if i % 10 == 0 or i == len(groups):
            print(f"  {i}/{len(groups)} plates")

    raw_vec_all = np.concatenate(raw_vec_parts)
    map_vec_all = np.concatenate(map_vec_parts)
    source_z_all = np.concatenate(source_z_parts)
    raw_mag_all = np.linalg.norm(raw_vec_all, axis=1)
    map_mag_all = np.linalg.norm(map_vec_all, axis=1)

    # Global numerical comparisons.
    component_names = ("Bx", "By", "Bz")
    component_stats = {
        name: error_summary(raw_vec_all[:, i], map_vec_all[:, i])
        for i, name in enumerate(component_names)
    }
    bmag_stats = error_summary(raw_mag_all, map_mag_all)

    # Same source-point weighting for region comparisons.
    labels = region_name(
        source_z_all,
        args.region1_end,
        args.region2_end,
        args.region3_end,
    )
    region_rows: List[Dict[str, object]] = []
    for name in ("Region 1", "Region 2", "Region 3", "Whole source sample"):
        mask = np.ones_like(raw_mag_all, dtype=bool) if name == "Whole source sample" else labels == name
        if not np.any(mask):
            continue
        raw_vals = raw_mag_all[mask]
        map_vals = map_mag_all[mask]
        active = raw_vals > args.active_threshold
        e = error_summary(raw_vals, map_vals)
        region_rows.append({
            "region": name,
            "n_source_points": int(mask.sum()),
            "raw_mean_all_B_T": float(np.mean(raw_vals)),
            "mapper_mean_all_at_source_points_B_T": float(np.mean(map_vals)),
            "raw_mean_active_B_T": float(np.mean(raw_vals[active])) if np.any(active) else float("nan"),
            "mapper_mean_on_raw_active_points_B_T": float(np.mean(map_vals[active])) if np.any(active) else float("nan"),
            "active_threshold_T": float(args.active_threshold),
            **e,
        })

    # CSV outputs.
    write_plate_csv(out / "raw_vs_mapper_by_plate.csv", plate_rows)
    write_region_csv(out / "raw_vs_mapper_regions.csv", region_rows)

    # Main comparison plots.
    make_scatter_plot(
        out / "raw_vs_mapper_bmag_scatter.png",
        raw_mag_all,
        map_mag_all,
        args.max_scatter_points,
    )
    make_profile_plot(
        out / "raw_vs_mapper_profile_vs_z.png",
        plate_rows,
        args.region1_end,
        args.region2_end,
        args.region3_end,
    )
    make_residual_profile(
        out / "raw_vs_mapper_residual_vs_z.png",
        plate_rows,
        args.region1_end,
        args.region2_end,
        args.region3_end,
    )
    make_residual_hist(
        out / "raw_vs_mapper_residual_hist.png",
        raw_mag_all,
        map_mag_all,
    )

    # Honest raw-data XY view and matching mapper XY view.
    group, raw_layer_points, raw_layer_fields, raw_layer_z = select_example_layer(
        groups,
        example_z_mm=args.example_z,
        source_length_unit=args.source_length_unit,
        z_placement=resolved_z_mode,
        base_z_mm=base_z_mm,
    )

    # Use a common color scale for visual comparison.
    raw_example_mag = np.linalg.norm(raw_layer_fields, axis=1)
    mapper_iz = int(np.argmin(np.abs(z_axis - raw_layer_z)))
    quarter_x = np.where(x_axis >= -1e-9)[0]
    quarter_y = np.where(y_axis >= -1e-9)[0]
    map_example_mag = np.linalg.norm(cube[:, :, mapper_iz, :], axis=2)[np.ix_(quarter_x, quarter_y)]
    vmax = float(max(np.max(raw_example_mag), np.max(map_example_mag)))
    vmin = 0.0

    make_raw_example_mag(
        out / "raw_original_quarter_mag_example.png",
        raw_layer_points,
        raw_layer_fields,
        raw_layer_z,
        vmin,
        vmax,
    )
    make_raw_example_quiver(
        out / "raw_original_quarter_quiver_example.png",
        raw_layer_points,
        raw_layer_fields,
        raw_layer_z,
        vmin,
        vmax,
    )
    mapper_example_z = make_mapper_example_mag(
        out / "mapper_quarter_mag_example.png",
        cube,
        x_axis,
        y_axis,
        z_axis,
        raw_layer_z,
        vmin,
        vmax,
    )

    print("\nRaw .fld → Mapper.txt consistency summary")
    print(f"  source field dir     : {field_dir}")
    print(f"  mapper               : {mapper_path}")
    print(f"  source z placement   : {resolved_z_mode}")
    print(f"  physical plates      : {len(groups)}")
    print(f"  source points tested : {len(raw_mag_all):,}")
    print(f"  mapper grid          : {header.shape}")
    print(f"  mapper spacing [mm]  : ({header.dx_mm:g}, {header.dy_mm:g}, {header.dz_mm:g})")

    print("\n|B| agreement at original source-point locations")
    print(f"  bias                 : {bmag_stats['bias_T']:+.6f} T")
    print(f"  MAE                  : {bmag_stats['mae_T']:.6f} T")
    print(f"  RMSE                 : {bmag_stats['rmse_T']:.6f} T")
    print(f"  95% abs error        : {bmag_stats['p95_abs_error_T']:.6f} T")
    print(f"  correlation          : {bmag_stats['correlation']:.6f}")

    print("\nComponent agreement")
    for name in component_names:
        s = component_stats[name]
        print(
            f"  {name}: bias={s['bias_T']:+.6f} T  "
            f"MAE={s['mae_T']:.6f} T  RMSE={s['rmse_T']:.6f} T  "
            f"corr={s['correlation']:.6f}"
        )

    print("\nRegion comparison using identical original source-point sampling")
    for row in region_rows:
        print(
            f"  {row['region']:<19} "
            f"raw={row['raw_mean_all_B_T']:.4f} T  "
            f"mapper={row['mapper_mean_all_at_source_points_B_T']:.4f} T  "
            f"delta={row['bias_T']:+.4f} T  "
            f"active raw={row['raw_mean_active_B_T']:.4f} T  "
            f"active mapper={row['mapper_mean_on_raw_active_points_B_T']:.4f} T"
        )

    print("\nExample raw-data layer")
    print(f"  plate                : {group.label}")
    print(f"  original z layer     : {raw_layer_z:g} mm")
    print(f"  matching mapper z    : {mapper_example_z:g} mm")

    print("\nSaved plots")
    for name in (
        "raw_original_quarter_mag_example.png",
        "raw_original_quarter_quiver_example.png",
        "mapper_quarter_mag_example.png",
        "raw_vs_mapper_bmag_scatter.png",
        "raw_vs_mapper_profile_vs_z.png",
        "raw_vs_mapper_residual_vs_z.png",
        "raw_vs_mapper_residual_hist.png",
    ):
        print(f"  {out / name}")

    print("\nImportant interpretation")
    print(
        "  This validates that Mapper.txt reproduces the original .fld values. "
        "It does not by itself prove that the original field map or magnet setting is correct."
    )
    print(
        "  The raw .fld point mean is not directly comparable to the ~0.8 T full-volume "
        "zero-inclusive mapper mean, because the raw files do not sample detector gaps "
        "with the same uniform cell weighting."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
