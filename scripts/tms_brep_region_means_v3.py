#!/usr/bin/env python3
"""CSV + exploratory .fld TMS steel-only representative B profiles.

Read-only source inspection. Outputs NEW plots only, and refuses overwrite.

Definition shared between sources:
  For each physical longitudinal steel plate i, obtain B_i (mean magnitude).
  B_rep(z) = sum_i overlap_mm(plate_i, window_z) * B_i
             / sum_i overlap_mm(plate_i, window_z).
The moving window excludes air gaps. Window length is an ANALYSIS CHOICE.

CSV B_i: arithmetic mean of available path samples in the plate.
FLD B_i: provisional tetrahedral quadratic-Lagrange B evaluated at
  four interior quadrature points per element; magnitude averaged there,
  weighted by element volume, across Plate1 and Plate2.
  This is an exploratory approximation, NOT a validated magnetic solution.

Run from the project root:
  ./.venv/bin/python scripts/tms_brep_region_means_v3.py --mode csv
  ./.venv/bin/python scripts/tms_brep_region_means_v3.py --mode fld
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

CURRENTS_COMBS = ((30, 6), (40, 1), (50, 8))
THICKNESS_COUNTS = ((15, 34), (40, 22), (80, 24))
NUM_PLATES = sum(n for _, n in THICKNESS_COUNTS)
GAP_MM = 50.0
PAIRS = np.array(list(combinations(range(4), 2)), dtype=int)
VERTEX_ROWS = np.array((0, 4, 7, 9))
MIDPOINT_ROWS = np.array((1, 2, 3, 5, 6, 8))

# Four equal-weight, interior, degree-2-exact tetrahedron quadrature points.
A = 0.5854101966249685
B = 0.1381966011250105
LAMBDA = np.full((4, 4), B)
np.fill_diagonal(LAMBDA, A)
SHAPE_V = LAMBDA * (2 * LAMBDA - 1)
SHAPE_M = np.column_stack([
    4 * LAMBDA[:, i] * LAMBDA[:, j] for i, j in PAIRS
])


def nominal_intervals():
    """Plate ranges in mm from stack front face, using VERIFIED 40 kA sequence."""
    intervals = []
    z = 0.0
    for thickness, count in THICKNESS_COUNTS:
        for _ in range(count):
            intervals.append((z, z + thickness, thickness))
            z += thickness
            if len(intervals) < NUM_PLATES:
                z += GAP_MM
    assert len(intervals) == 80 and abs(z - 7260.0) < 1e-8
    return np.array(intervals, dtype=float)


def weighted_profile(intervals, plate_means, window_mm, positions):
    """Steellength-weighted moving average with NO contributions from gaps."""
    start = intervals[:, 0][None, :]
    end = intervals[:, 1][None, :]
    lo = (positions - window_mm / 2)[:, None]
    hi = (positions + window_mm / 2)[:, None]
    overlap = np.maximum(0.0, np.minimum(end, hi) - np.maximum(start, lo))
    den = overlap.sum(axis=1)
    if np.any(den == 0):
        raise ValueError("Window has no steel in part of the requested range")
    return overlap @ plate_means / den


def print_thickness_summary(current, intervals, means):
    print(f"\n{current} kA -- thickness-weighted means of plate values")
    for thick, _ in THICKNESS_COUNTS:
        select = np.isclose(intervals[:, 2], thick, atol=0.01)
        lengths = intervals[select, 1] - intervals[select, 0]
        value = np.dot(lengths, means[select]) / lengths.sum()
        print(f"  {thick:2d} mm: {select.sum():2d} plates, "
              f"steel length {lengths.sum():.0f} mm, mean {value:.6f} T")
    lengths = intervals[:, 1] - intervals[:, 0]
    print(f"  All:  {lengths.sum():.0f} mm steel, "
          f"thickness-weighted mean {np.dot(lengths, means)/lengths.sum():.6f} T")


def csv_plate_means(root, current, comb, intervals):
    path = root / f"{current}kA_400mm_comb{comb}.csv"
    samples = np.loadtxt(path, delimiter=",", skiprows=1)
    if samples.ndim != 2 or samples.shape[1] != 2:
        raise ValueError(f"Unexpected CSV shape: {path}: {samples.shape}")
    z = samples[:, 0] * 1000.0
    mag = samples[:, 1]
    means = []
    counts = []
    for lo, hi, _ in intervals:
        mask = (z >= lo - 1e-8) & (z <= hi + 1e-8)
        counts.append(int(mask.sum()))
        means.append(float(mag[mask].mean()) if mask.any() else np.nan)
    if not np.all(np.isfinite(means)):
        raise ValueError(f"Unsampled steel plate for {current}kA; cannot interpolate silently")
    print(f"  CSV {current} kA comb{comb}: samples/plate = "
          f"{min(counts)}..{max(counts)}; 80/80 represented")
    return np.asarray(means)


def fld_file_element_stats(path):
    """Provisional volume-weighted |B| integral and Z bounds, inside each file.

    Important: quadrature is exact for a degree-2 POLYNOMIAL, but the
    magnitude of the interpolated quadratic VECTOR is not polynomial.
    This is therefore an approximation, and underlying interpolation itself
    is UNVALIDATED for this source export.
    """
    rows = np.loadtxt(path, skiprows=2)
    if rows.ndim != 2 or rows.shape[1] != 6 or len(rows) % 10:
        raise ValueError(f"Not a 10-record/element 6-column file: {path}")
    if not np.all(np.isfinite(rows)):
        raise ValueError(f"Non-finite raw source entries: {path}")
    elements = rows.reshape((-1, 10, 6))
    v = elements[:, VERTEX_ROWS, :3]
    v_field = elements[:, VERTEX_ROWS, 3:]
    mid_xyz = elements[:, MIDPOINT_ROWS, :3]
    mid_b = elements[:, MIDPOINT_ROWS, 3:]
    expected_mid_xyz = 0.5 * (v[:, PAIRS[:, 0], :] + v[:, PAIRS[:, 1], :])
    squared = np.sum(
        (mid_xyz[:, :, None, :] - expected_mid_xyz[:, None, :, :])**2,
        axis=-1,
    )
    assignments = squared.argmin(axis=2)  # (elements, six source midpoint rows)
    if not np.all(np.sort(assignments, axis=1) == np.arange(6)[None, :]):
        raise ValueError(f"Non-unique edge-midpoint assignments in {path}")
    best_sq = np.take_along_axis(squared, assignments[:, :, None], axis=2)
    if np.sqrt(best_sq.max()) > 1e-7:  # metres: 0.0001 mm
        raise ValueError(f"Geometry midpoint error exceeds 0.0001 mm: {path}")
    edge_b = np.empty_like(mid_b)
    edge_b[np.arange(len(elements))[:, None], assignments] = mid_b
    matrix = np.stack([v[:, i, :] - v[:, 0, :] for i in (1, 2, 3)], axis=-1)
    vol = np.abs(np.linalg.det(matrix)) / 6.0  # m^3
    if np.any(vol <= 1e-16):
        raise ValueError(f"Degenerate tetrahedron encountered: {path}")
    # e=element, q=quadrature, c=vector component
    b_q = np.einsum("qv,evc->eqc", SHAPE_V, v_field) + \
          np.einsum("qm,emc->eqc", SHAPE_M, edge_b)
    bmag_each = np.linalg.norm(b_q, axis=2).mean(axis=1)
    return (
        float(np.sum(vol * bmag_each)), float(np.sum(vol)),
        float(elements[:, :, 2].min() * 1000),
        float(elements[:, :, 2].max() * 1000),
    )


def fld_plate_data(folder):
    files = sorted(folder.glob("Plate[12]_*.fld"))
    if len(files) != 160:
        raise ValueError(f"Expected 160 Plate1/Plate2 FLD files in {folder}, found {len(files)}")
    groups = defaultdict(list)
    for k, path in enumerate(files, 1):
        vol_b, vol, zmin, zmax = fld_file_element_stats(path)
        part = int(path.stem[5])  # 'Plate1_...'
        key = (round(zmin, 3), round(zmax, 3))
        groups[key].append((part, vol_b, vol, path.name))
        if k % 40 == 0:
            print(f"    Read {k}/160 .fld files", flush=True)
    if len(groups) != 80:
        raise ValueError(f"Expected 80 distinct longitudinal intervals, got {len(groups)}")
    intervals = []
    means = []
    for (zmin, zmax), entry in sorted(groups.items()):
        if len(entry) != 2 or set(p for p, *_ in entry) != {1, 2}:
            raise ValueError(f"Expected one Plate1 and one Plate2 at {zmin}..{zmax} mm; got {entry}")
        vol_b = sum(e[1] for e in entry)
        vol = sum(e[2] for e in entry)
        intervals.append([zmin, zmax, zmax - zmin])
        means.append(vol_b / vol)
    intervals = np.asarray(intervals)
    # Reset Z origin for direct comparison with CSV's 0-7260 mm axis.
    intervals[:, :2] -= intervals[0, 0]
    return intervals, np.asarray(means)



def draw_plot(intervals_ref, curves, window_mm,
              title, ytext, outfile):

    """Plot longitudinal B_rep and numerical region means."""

    import csv

    summary_file = outfile.with_suffix(".csv")

    for path in (outfile, summary_file):
        if path.exists():
            raise FileExistsError(
                f"Refusing to overwrite: {path}"
            )

    z = np.arange(0, 7260.001, 10.0)

    fig, (ax, table_ax) = plt.subplots(
        2, 1,
        figsize=(13, 7),
        gridspec_kw={
            "height_ratios": [5, 1.35],
            "hspace": 0.35
        }
    )

    summary_rows = []

    for label, intervals, means in curves:

        # Same longitudinal weighted-average definition.
        profile = weighted_profile(
            intervals, means, window_mm, z
        )

        ax.plot(
            z, profile,
            linewidth=1.7,
            label=label
        )

        regional = []

        for thickness, expected_count in THICKNESS_COUNTS:

            selected = np.isclose(
                intervals[:, 2],
                thickness,
                atol=0.01
            )

            if selected.sum() != expected_count:
                raise ValueError(
                    f"Unexpected plate count for {label}"
                )

            lengths = (
                intervals[selected, 1]
                - intervals[selected, 0]
            )

            values = means[selected]

            regional_mean = (
                np.dot(lengths, values)
                / lengths.sum()
            )

            regional.append(float(regional_mean))

        summary_rows.append((label, *regional))

    # Exact category-transition gap midpoints.
    boundary1 = (
        intervals_ref[33, 1]
        + intervals_ref[34, 0]
    ) / 2

    boundary2 = (
        intervals_ref[55, 1]
        + intervals_ref[56, 0]
    ) / 2

    assert np.allclose(
        [boundary1, boundary2],
        [2185, 4165]
    )

    for boundary in (boundary1, boundary2):
        ax.axvline(
            boundary,
            color="gray",
            linestyle="--",
            linewidth=0.9,
            alpha=0.75
        )

    regions = [
        (boundary1 / 2, "15 mm thin region"),
        ((boundary1 + boundary2) / 2,
         "40 mm thick region"),
        ((boundary2 + 7260) / 2,
         "80 mm double-thick region")
    ]

    for x, name in regions:
        ax.text(
            x, 0.025, name,
            transform=ax.get_xaxis_transform(),
            ha="center",
            fontsize=9
        )

    ax.set_xlabel(
        "Longitudinal position from stack front [mm]"
    )
    ax.set_ylabel(ytext)
    ax.set_title(title)
    ax.set_xlim(0, 7260)
    ax.grid(alpha=0.25)
    ax.legend(loc="upper right")

    # Numerical table beneath the plot.
    table_ax.axis("off")

    table_ax.text(
        0.5, 1.12,
        "Regional steel-only means [T] — "
        "thickness-weighted across plates",
        transform=table_ax.transAxes,
        ha="center",
        va="bottom",
        fontsize=10
    )

    table_data = [
        [label] + [f"{value:.4f}" for value in values]
        for label, *values in summary_rows
    ]

    table = table_ax.table(
        cellText=table_data,
        colLabels=[
            "Current / source",
            "Thin (15 mm)",
            "Thick (40 mm)",
            "Double-thick (80 mm)"
        ],
        cellLoc="center",
        loc="center",
        colWidths=[0.30, 0.23, 0.23, 0.24]
    )

    table.auto_set_font_size(False)
    table.set_fontsize(9.5)
    table.scale(1, 1.55)

    outfile.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    fig.savefig(
        outfile,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)

    # Save the exact numerical values as CSV too.
    with summary_file.open("x", newline="") as f:

        writer = csv.writer(f)

        writer.writerow([
            "Current_source",
            "Thin_15mm_T",
            "Thick_40mm_T",
            "Double_thick_80mm_T"
        ])

        writer.writerows(summary_rows)

    print("\nSaved:", outfile)
    print("Saved numerical summary:", summary_file)

    for label, thin, thick, double in summary_rows:
        print(
            f"{label}: "
            f"thin={thin:.4f} T, "
            f"thick={thick:.4f} T, "
            f"double-thick={double:.4f} T"
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("csv", "fld", "both"), default="both")
    p.add_argument("--window-mm", type=float, default=400.0,
                   help="Full width of sliding STEEL-ONLY thickness-weighted window; NOT the meaning of '400mm' in CSV filenames")
    p.add_argument("--csv-dir", type=Path, default=Path.home() / "Downloads/Data")
    p.add_argument("--fld-base", type=Path, default=Path("inputs"))
    args = p.parse_args()
    if args.window_mm <= GAP_MM:
        p.error("Choose a sliding window wider than the 50 mm plate gap")
    reference = nominal_intervals()
    out = Path("plots")
    if args.mode in ("csv", "both"):
        dest = out / "CSV_BREP_REGION_MEANS_V3_DEC2026.png"
        if dest.exists():
            raise SystemExit(f"Refusing to overwrite: {dest}")
        print("\nCSV path-sampled data: one plate mean from 1-6 path samples")
        curves = []
        for current, comb in CURRENTS_COMBS:
            means = csv_plate_means(args.csv_dir, current, comb, reference)
            print_thickness_summary(current, reference, means)
            curves.append((f"{current} kA (comb{comb})", reference, means))
        draw_plot(reference, curves, args.window_mm,
                  f"CSV |B|: {args.window_mm:g} mm steel-thickness-weighted moving profile",
                  "Representative sampled |B| [T]", dest)

    if args.mode in ("fld", "both"):
        dest = out / "FLD_BREP_REGION_MEANS_V3_PROVISIONAL_DEC2026.png"
        if dest.exists():
            raise SystemExit(f"Refusing to overwrite: {dest}")
        print("\nFLD: EXPERIMENTAL quadratic-tetrahedron, element-volume-weighted estimates")
        curves = []
        for current, _ in CURRENTS_COMBS:
            print(f"\n  {current} kA: processing source elements", flush=True)
            intervals, means = fld_plate_data(args.fld_base / f"{current}kA")
            if not np.allclose(intervals, reference, atol=0.01, rtol=0):
                mismatch = float(np.max(np.abs(intervals - reference)))
                raise ValueError(f"{current} kA longitudinal intervals differ from "
                                 f"verified baseline by up to {mismatch:.4f} mm. Inspect before plotting.")
            print_thickness_summary(current, intervals, means)
            curves.append((f"{current} kA (FE provisional)", intervals, means))
        draw_plot(reference, curves, args.window_mm,
                  f"FLD |B|: {args.window_mm:g} mm steel-thickness-weighted moving profile (PROVISIONAL)",
                  "Estimated volume-mean |B| [T]", dest)
        print("\nWARNING: FLD source field interpolation remains unvalidated. "
              "Do not present this as an established physical field measurement.")


if __name__ == "__main__":
    main()
