#!/usr/bin/env python3
"""Read-only pilot diagnostic: one FLD file, one plate part, native coordinates.

Reports disagreement at coincident source nodes and FE-vs-IDW differences
at tetrahedral interior points. IDW is only a comparison, not ground truth.
No files are created and no existing mapper is modified.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from tms_mapper.finite_element import (
    INSIDE, SHARED_CONFLICT, SHARED_CONSISTENT, read_elements, sample_field
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fld", type=Path, help="One Plate1 or Plate2 FLD file")
    parser.add_argument("--samples", type=int, default=128)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    if args.samples <= 0:
        parser.error("--samples must be positive")

    mesh = read_elements(args.fld)
    print(f"Source file: {args.fld}")
    print(f"Tetrahedral elements: {mesh.count}")

    # All 10 element records, preserving element-local field values.
    from tms_mapper.finite_element import EDGES
    edge_xyz = 0.5 * (
        mesh.vertices_mm[:, EDGES[:, 0]]
        + mesh.vertices_mm[:, EDGES[:, 1]]
    )
    coords = np.concatenate(
        [mesh.vertices_mm, edge_xyz], axis=1
    ).reshape(-1, 3)
    values = np.concatenate(
        [mesh.vertex_B_t, mesh.edge_B_t], axis=1
    ).reshape(-1, 3)

    # Group identical (or sub-micron rounded) XYZ values.
    rounded = np.round(coords, 6)  # mm
    _, first, inverse, counts = np.unique(
        rounded, axis=0, return_index=True, return_inverse=True,
        return_counts=True
    )
    multi = np.flatnonzero(counts > 1)
    worst = 0.0
    conflicting = 0
    for group in multi:
        subset = values[inverse == group]
        spread = np.max(np.linalg.norm(subset - subset[0], axis=1))
        worst = max(worst, float(spread))
        conflicting += spread > 1e-3
    print(f"Repeated coordinate groups: {len(multi)}")
    print(f"Groups with >1 mT conflicting fields: {conflicting}")
    print(f"Maximum within-group spread from first value: {worst:.6g} T")

    rng = np.random.default_rng(args.seed)
    elem_ids = rng.integers(mesh.count, size=args.samples)
    bary = rng.dirichlet([2., 2., 2., 2.], size=args.samples)
    queries = np.einsum("nv,nvc->nc", bary, mesh.vertices_mm[elem_ids])
    fe = sample_field(mesh, queries)

    tree = cKDTree(coords)
    k = min(8, len(coords))
    distances, neighbors = tree.query(queries, k=k)
    if k == 1:
        distances = distances[:, None]
        neighbors = neighbors[:, None]
    weights = np.maximum(distances, 1e-9) ** -2
    idw = np.sum(values[neighbors] * weights[..., None], axis=1)
    idw /= weights.sum(axis=1)[:, None]

    clean = ((fe.status == INSIDE) | (fe.status == SHARED_CONSISTENT))
    print(f"Interior queries requested: {len(queries)}")
    print(f"Usable FE queries: {int(clean.sum())}")
    print(f"Conflicting multi-element queries: {int((fe.status == SHARED_CONFLICT).sum())}")
    print(f"Other unmatched queries: {int((~clean & (fe.status != SHARED_CONFLICT)).sum())}")
    if np.any(clean):
        delta = fe.B_t[clean] - idw[clean]
        rmse = np.sqrt(np.mean(delta ** 2, axis=0))
        print("FE-IDW component RMSE [T] (Bx, By, Bz):", rmse)
        print("FE-IDW vector difference 95th percentile [T]:",
              np.percentile(np.linalg.norm(delta, axis=1), 95))
    print("Diagnostic complete. Differences do NOT establish physical accuracy.")


if __name__ == "__main__":
    main()
