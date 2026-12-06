#!/usr/bin/env python3
"""Read-only TMS December .fld shared-tetrahedral-face continuity audit.

Run from ~/CODES/TMS_BFIELD_DEC2026:
  ./.venv/bin/python scripts/audit_fem_shared_faces_v1.py --current 40

Checks six baseline FLD files, one Plate1 and Plate2 from each thickness
family. Uses ONLY the four corner records per 10-node element. Identifies
actual shared triangular faces by vertex coordinates (not nearest neighbors)
and compares independently stored B values on both sides of each shared face.
No field corrections, interpolation, smoothing, mapper or GDML edits.

Purpose: determine whether the original export assigns discontinuous B on
geometrically identical element faces. Does NOT establish physical correctness.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from itertools import combinations
import json
from pathlib import Path
import re

import numpy as np

VERTEX_ROWS = (0, 4, 7, 9)
MIDDLE_ROWS = (1, 2, 3, 5, 6, 8)
FACE_TRIPLES = tuple(combinations(range(4), 3))
EDGE_PAIRS = tuple(combinations(range(4), 2))
# Units in .fld XYZ are metres. 1e-8 m = 0.00001 mm resolution.
GEOMETRY_ROUND_M = 1e-8
FLAG_T = 0.1  # A diagnostic flag, NOT an acceptable physics tolerance.


def require(ok: bool, message: str):
    if not ok:
        raise ValueError(message)


def key_for_xyz(xyz):
    return tuple(tuple(int(v) for v in row)
                 for row in np.rint(np.asarray(xyz) / GEOMETRY_ROUND_M).astype(np.int64))


def shared_face_analysis(elements: np.ndarray, name: str, top_n=10):
    """Return shared-face jump summary for shape (n_tetra, 10, 6)."""
    require(elements.ndim == 3 and elements.shape[1:] == (10, 6),
            f"{name}: expected [elements, 10 nodes, XYZBxByBz]")
    require(np.isfinite(elements).all(), f"{name}: nonfinite source values")
    xyz = elements[:, VERTEX_ROWS, :3]
    bv = elements[:, VERTEX_ROWS, 3:]
    require(len(xyz) > 0, f"{name}: no elements")
    M = np.stack((xyz[:, 1]-xyz[:, 0], xyz[:, 2]-xyz[:, 0],
                  xyz[:, 3]-xyz[:, 0]), axis=-1)
    det = np.linalg.det(M)
    require(np.all(np.abs(det) > 1e-15), f"{name}: degenerate source tetrahedra")

    # Establish that the other six records really ARE edge midpoints, without
    # relying on a presumed edge order or on B-field continuity between cells.
    mid_error_xyz = 0.
    mid_error_b = 0.
    for i, cell in enumerate(elements):
        x4 = xyz[i]
        b4 = bv[i]
        candidates = np.array([.5 * (x4[a] + x4[b]) for a,b in EDGE_PAIRS])
        candidate_b = np.array([.5 * (b4[a] + b4[b]) for a,b in EDGE_PAIRS])
        seen = set()
        for row in MIDDLE_ROWS:
            distances = np.linalg.norm(candidates - cell[row, :3], axis=1)
            eidx = int(np.argmin(distances))
            require(eidx not in seen, f"{name}: duplicate midpoint-edge assignment, cell {i}")
            seen.add(eidx)
            mid_error_xyz = max(mid_error_xyz, float(distances[eidx]))
            mid_error_b = max(mid_error_b,
                              float(np.linalg.norm(candidate_b[eidx] - cell[row, 3:])))
    require(mid_error_xyz < 1e-7,
            f"{name}: midpoint geometry inconsistent with tetrahedral mesh: {mid_error_xyz} m")

    # Face vertex IDs are based on position, NOT on field values. Duplicate
    # geometric vertices can carry different B from adjacent source cells.
    faces = defaultdict(list)
    for ei in range(len(elements)):
        for trip in FACE_TRIPLES:
            pos = xyz[ei, list(trip)]
            field = bv[ei, list(trip)]
            quant = key_for_xyz(pos)
            key = tuple(sorted(quant))
            require(len(set(key)) == 3, f"{name}: coincident face vertices")
            nvec = np.cross(pos[1]-pos[0], pos[2]-pos[0])
            area2 = float(np.linalg.norm(nvec))
            require(area2 > 1e-15, f"{name}: degenerate face")
            faces[key].append({
                "cell": int(ei),
                "xyz_mm": (pos.mean(axis=0) * 1000).tolist(),
                "b_center": field.mean(axis=0),
                "normal": nvec / area2,
                "vertices": {node: field[k] for k, node in enumerate(quant)},
            })

    boundary_faces = 0
    interior_faces = 0
    nonmanifold = 0
    jumps = []
    normal_jumps = []
    tangent_jumps = []
    vertex_jumps = []
    worst = []
    bad_surface_indices = []
    for key, instances in faces.items():
        if len(instances) == 1:
            boundary_faces += 1
            continue
        if len(instances) != 2:
            nonmanifold += 1
            if len(bad_surface_indices) < 5:
                bad_surface_indices.append({"face_center_mm": instances[0]["xyz_mm"],
                                            "number_of_cells": len(instances)})
            continue
        a,b = instances
        require(a["cell"] != b["cell"],
                f"{name}: single cell contains duplicate face")
        interior_faces += 1
        d = np.asarray(a["b_center"] - b["b_center"], dtype=float)
        n = np.asarray(a["normal"], dtype=float)
        tot = float(np.linalg.norm(d))
        dn = float(abs(np.dot(d,n)))
        dt = float(np.sqrt(max(0.,tot*tot-dn*dn)))
        max_vertex = float(max(np.linalg.norm(a["vertices"][v]-b["vertices"][v])
                               for v in key))
        jumps.append(tot)
        normal_jumps.append(dn)
        tangent_jumps.append(dt)
        vertex_jumps.append(max_vertex)
        worst.append({
            "face_center_mm": [round(float(x), 5) for x in a["xyz_mm"]],
            "element_indices": [a["cell"], b["cell"]],
            "delta_B_centroid_T": [round(float(x), 6) for x in d],
            "jump_B_centroid_T": tot,
            "jump_Bnormal_T": dn,
            "jump_Btangential_T": dt,
            "max_vertex_jump_T": max_vertex,
        })
    require(interior_faces > 0, f"{name}: no shared tetrahedral faces found; check matching precision/FLD interpretation")
    arr = np.asarray(jumps)
    narr = np.asarray(normal_jumps)
    tarr = np.asarray(tangent_jumps)
    varr = np.asarray(vertex_jumps)
    top = sorted(worst, key=lambda v: v["jump_B_centroid_T"], reverse=True)[:top_n]
    result = {
        "file": name,
        "tetrahedra": len(elements),
        "unique_geometric_faces": len(faces),
        "boundary_faces_single_owner": boundary_faces,
        "shared_faces_two_owners": interior_faces,
        "nonmanifold_faces_more_than_two": nonmanifold,
        "nonmanifold_examples": bad_surface_indices,
        "source_midpoint_max_geometry_error_m": mid_error_xyz,
        "source_midpoint_max_vector_residual_T": mid_error_b,
        "shared_centroid_jump_max_T": float(arr.max()),
        "shared_centroid_jump_median_T": float(np.median(arr)),
        "shared_centroid_jump_p95_T": float(np.percentile(arr, 95)),
        "shared_jump_normal_max_T": float(narr.max()),
        "shared_jump_tangential_max_T": float(tarr.max()),
        "shared_vertex_jump_max_T": float(varr.max()),
        "centroid_jump_above_0p01T": int((arr > 0.01).sum()),
        "centroid_jump_above_0p1T": int((arr > FLAG_T).sum()),
        "centroid_jump_above_0p5T": int((arr > 0.5).sum()),
        "normal_jump_above_0p1T": int((narr > FLAG_T).sum()),
        "tangential_jump_above_0p1T": int((tarr > FLAG_T).sum()),
        "worst_shared_faces": top,
    }
    return result


def synthetic_test():
    def make_cell(z4, field):
        verts = np.array([[0,0,0], [1,0,0], [0,1,0], [0,0,z4]], float)
        cell = np.zeros((10, 6))
        for j,idx in enumerate(VERTEX_ROWS):
            cell[idx, :3] = verts[j]
            cell[idx, 3:] = field
        for idx,(i,j) in zip(MIDDLE_ROWS, EDGE_PAIRS):
            cell[idx] = .5*(cell[VERTEX_ROWS[i]]+cell[VERTEX_ROWS[j]])
        return cell
    c1=make_cell(1., np.array([0,1.,0]))
    c2=make_cell(-1., np.array([0,1.5,0]))
    r=shared_face_analysis(np.stack([c1,c2]), "synthetic", top_n=1)
    assert r["shared_faces_two_owners"] == 1
    assert r["boundary_faces_single_owner"] == 6
    assert np.isclose(r["shared_centroid_jump_max_T"], .5)
    assert np.isclose(r["shared_jump_tangential_max_T"], .5)
    assert np.isclose(r["shared_jump_normal_max_T"], 0)
    assert r["centroid_jump_above_0p1T"] == 1
    # Identical fields on both sides of a shared face must give zero jump.
    same=shared_face_analysis(np.stack([c1,make_cell(-1.,np.array([0,1.,0]))]),
                              "synthetic_consistent", top_n=1)
    assert same["shared_centroid_jump_max_T"] == 0.0
    assert same["shared_vertex_jump_max_T"] == 0.0
    print("Synthetic shared-face, continuous-face, normal/tangential tests: PASS")


def read_fld(path):
    require(path.is_file(), f"Missing source file: {path}")
    with path.open("r") as f:
        head1, head2 = f.readline(), f.readline()
    match = re.search(r"NumElems\s*[=:]?\s*(\d+)", head1+"\n"+head2, re.I)
    cells = np.loadtxt(path, skiprows=2, dtype=float)
    require(cells.ndim == 2 and cells.shape[1] == 6 and len(cells) % 10 == 0,
            f"{path}: invalid 10 rows per tetrahedron")
    if match:
        require(len(cells)//10 == int(match.group(1)),
                f"{path}: NumElems header mismatches rows")
    return cells.reshape((-1,10,6))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--current", type=int, choices=(30,40,50), default=40)
    p.add_argument("--self-test", action="store_true")
    args=p.parse_args()
    synthetic_test()
    if args.self_test:
        return
    out=Path(f"output/FEM_SHARED_FACE_CONTINUITY_{args.current}kA_V1.json")
    require(not out.exists(), f"Refusing to overwrite previous audit: {out}")
    results=[]
    for thickness in (15,40,80):
        for piece in (1,2):
            path=Path(f"inputs/{args.current}kA/Plate{piece}_{thickness}.fld")
            r=shared_face_analysis(read_fld(path),str(path), top_n=5)
            results.append(r)
            n=r["shared_faces_two_owners"]
            print(f"{path.name:17s} tetra={r['tetrahedra']:5d} "
                  f"shared_faces={n:5d} "
                  f"Bface_jump>0.1T={r['centroid_jump_above_0p1T']:5d} "
                  f"({100*r['centroid_jump_above_0p1T']/n:5.1f}%) "
                  f"max |dB|={r['shared_centroid_jump_max_T']:.3f} T "
                  f"max |dBn|={r['shared_jump_normal_max_T']:.3f} T "
                  f"max |dBt|={r['shared_jump_tangential_max_T']:.3f} T")
            if r["nonmanifold_faces_more_than_two"]:
                print("  WARNING: geometric faces owned by more than two tetrahedra; inspect report")
            if r["source_midpoint_max_vector_residual_T"] > 1e-4:
                print("  WARNING: non-linear B mid-edge values; vertex-linear approximation needs review")
    out.parent.mkdir(parents=True, exist_ok=True)
    report={
        "status":"READ_ONLY_SOURCE_FEM_CONTINUITY_DIAGNOSTIC_NOT_SIMULATION_CERTIFICATION",
        "current_kA": args.current,
        "face_match_tolerance_m": GEOMETRY_ROUND_M,
        "flag_not_physics_tolerance_T": FLAG_T,
        "source_files": results,
        "notes":[
            "Only exact shared geometric tetrahedral faces are compared, not close points",
            "B center is the average of three face-corner B vectors from each neighboring element",
            "B normal/tangent jumps are measured relative to the shared triangle plane",
            "Material boundaries and solver export semantics are not established by this test",
            "A regional B_rep agreement cannot establish pointwise B continuity",
            "Do not smooth, interpolate across unknown interfaces, or fill NaNs based on this test",
        ],
    }
    with out.open("x") as f:
        json.dump(report,f,indent=2)
    print(f"\nSaved: {out}")
    print("No source .fld, mapper array, output TXT, or GDML modified.")

if __name__=="__main__":
    main()
