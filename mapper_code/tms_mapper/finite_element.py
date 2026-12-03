"""Experimental element-aware interpolation for Marco's 10-node tetrahedral FLD export.

No GDML transformations, polarity inversions, reflection or gap filling occur here.
This module samples *one source .fld file* in its native coordinate frame.
It is a validation prototype, not a production full-detector mapper.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import numpy as np

VERTEX_ROWS = np.array([0, 4, 7, 9], dtype=int)
MIDPOINT_ROWS = np.array([1, 2, 3, 5, 6, 8], dtype=int)
EDGES = np.array(list(combinations(range(4), 2)), dtype=int)

# Query status values; 3 means it is unsafe to select a unique B value.
OUTSIDE = 0
INSIDE = 1
SHARED_CONSISTENT = 2
SHARED_CONFLICT = 3


@dataclass
class Elements:
    vertices_mm: np.ndarray       # (n_elements, 4, 3)
    vertex_B_t: np.ndarray        # (n_elements, 4, 3)
    edge_B_t: np.ndarray          # (n_elements, 6, 3), ordered by EDGES
    inverse_jacobians: np.ndarray  # (n_elements, 3, 3)

    @property
    def count(self) -> int:
        return int(len(self.vertices_mm))


@dataclass
class Samples:
    B_t: np.ndarray                # (n_points, 3); NaN outside/ambiguous
    status: np.ndarray             # OUTSIDE / INSIDE / SHARED_*
    matching_elements: np.ndarray  # number of tetrahedra containing each query
    maximum_disagreement_t: np.ndarray


def read_elements(path: str | Path, *, midpoint_tolerance_mm: float = 1e-4) -> Elements:
    """Preserve element membership; validate 10-node tetrahedral geometry.

    Source positions are assumed metres and converted to mm. B is presumed T;
    the source FLD header does not independently specify field units.
    """
    path = Path(path)
    with path.open("r", errors="replace") as stream:
        heading = stream.readline().strip()
        count_line = stream.readline().strip()
    if not heading.startswith("Vector data") or not count_line.startswith("NumElems "):
        raise ValueError(f"Unrecognized FLD header in {path}")
    try:
        declared = int(count_line.split()[1])
    except (ValueError, IndexError) as exc:
        raise ValueError(f"Invalid NumElems in {path}") from exc
    if declared <= 0:
        raise ValueError("No elements declared")

    rows = np.loadtxt(path, skiprows=2, dtype=np.float64)
    if rows.ndim != 2 or rows.shape != (declared * 10, 6):
        raise ValueError(f"Expected {declared * 10} numeric rows x 6 columns, got {rows.shape}")
    if not np.all(np.isfinite(rows)):
        raise ValueError("Non-finite coordinates or fields")

    records = rows.reshape(declared, 10, 6)
    vertices = records[:, VERTEX_ROWS, :3] * 1000.0
    midpoints = records[:, MIDPOINT_ROWS, :3] * 1000.0
    vertex_B = records[:, VERTEX_ROWS, 3:]
    midpoint_B = records[:, MIDPOINT_ROWS, 3:]

    # COMSOL's midpoint row order is resolved from geometry, not assumed.
    expected_midpoints = 0.5 * (
        vertices[:, EDGES[:, 0], :] + vertices[:, EDGES[:, 1], :]
    )
    dist_sq = np.sum(
        (midpoints[:, :, None, :] - expected_midpoints[:, None, :, :]) ** 2,
        axis=-1,
    )
    assignment = dist_sq.argmin(axis=2)
    if not np.all(np.sort(assignment, axis=1) == np.arange(6)):
        raise ValueError("Ambiguous or repeated edge midpoint assignments")
    matched_error = np.sqrt(
        np.take_along_axis(dist_sq, assignment[:, :, None], axis=2)
    )
    if float(np.max(matched_error)) > midpoint_tolerance_mm:
        raise ValueError("Midpoint geometry is incompatible with linear-sided tetrahedra")

    edge_B = np.empty_like(midpoint_B)
    element_ids = np.arange(declared)[:, None]
    edge_B[element_ids, assignment] = midpoint_B

    jacobian = np.stack(
        [vertices[:, i, :] - vertices[:, 0, :] for i in (1, 2, 3)],
        axis=-1,
    )
    determinants = np.linalg.det(jacobian)
    if np.any(np.abs(determinants) <= 1e-9):  # mm^3
        raise ValueError("Degenerate tetrahedral element")
    return Elements(vertices, vertex_B, edge_B, np.linalg.inv(jacobian))


def _element_field(elements: Elements, element_id: int, barycentric: np.ndarray) -> np.ndarray:
    """Quadratic tetrahedral Lagrange interpolation at barycentric locations."""
    lam = np.asarray(barycentric, dtype=np.float64)
    vertex_shapes = lam * (2.0 * lam - 1.0)
    edge_shapes = 4.0 * lam[:, EDGES[:, 0]] * lam[:, EDGES[:, 1]]
    return (
        vertex_shapes @ elements.vertex_B_t[element_id]
        + edge_shapes @ elements.edge_B_t[element_id]
    )


def sample_field(
    elements: Elements,
    query_mm: np.ndarray,
    *,
    containment_tolerance: float = 1e-9,
    disagreement_tolerance_t: float = 1e-3,
) -> Samples:
    """Locate queries in source tetrahedra and interpolate their field.

    Conservative research implementation: scans per-element AABBs, then
    tests barycentric containment. For small pilot batches only, not yet
    optimized to fill a full detector grid.

    At shared faces/nodes, differing element fields are *not averaged*.
    Ambiguous queries are flagged and returned as NaN for later investigation.
    Outside-domain queries are also NaN: zero field must be justified by
    detector geometry, not inferred from missing interpolation support.
    """
    queries = np.asarray(query_mm, dtype=np.float64)
    if queries.ndim != 2 or queries.shape[1] != 3:
        raise ValueError("query_mm must have shape (N,3)")
    if not np.all(np.isfinite(queries)):
        raise ValueError("Non-finite query points")
    if containment_tolerance < 0 or disagreement_tolerance_t < 0:
        raise ValueError("Tolerances must be nonnegative")

    n = len(queries)
    B = np.full((n, 3), np.nan, dtype=np.float64)
    matches = np.zeros(n, dtype=np.int32)
    disagreement = np.zeros(n, dtype=np.float64)
    for i in range(elements.count):
        vertices = elements.vertices_mm[i]
        lo = vertices.min(axis=0) - containment_tolerance
        hi = vertices.max(axis=0) + containment_tolerance
        candidate = np.flatnonzero(
            np.all((queries >= lo) & (queries <= hi), axis=1)
        )
        if not len(candidate):
            continue
        local = (queries[candidate] - vertices[0]) @ elements.inverse_jacobians[i].T
        lam = np.column_stack((1.0 - local.sum(axis=1), local))
        contained = np.all(
            (lam >= -containment_tolerance) & (lam <= 1.0 + containment_tolerance),
            axis=1,
        )
        ids = candidate[contained]
        if not len(ids):
            continue
        values = _element_field(elements, i, lam[contained])
        new = matches[ids] == 0
        B[ids[new]] = values[new]
        old_ids = ids[~new]
        if len(old_ids):
            diffs = np.linalg.norm(B[old_ids] - values[~new], axis=1)
            disagreement[old_ids] = np.maximum(disagreement[old_ids], diffs)
        matches[ids] += 1

    status = np.full(n, OUTSIDE, dtype=np.int8)
    status[matches == 1] = INSIDE
    status[matches > 1] = SHARED_CONSISTENT
    conflict = (matches > 1) & (disagreement > disagreement_tolerance_t)
    status[conflict] = SHARED_CONFLICT
    B[conflict] = np.nan
    return Samples(B, status, matches, disagreement)
