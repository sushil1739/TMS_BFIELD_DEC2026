#!/usr/bin/env python3
"""Read-only geometry audit of all 480 source FLD files."""

from pathlib import Path
import csv
import math
from datetime import datetime

root = Path.home() / "CODES/TMS_BFIELD_DEC2026"
base = root / "extracted/Data"
refpath = root / "notes/z_coord_OLD_REFERENCE.csv"

with refpath.open(newline="") as f:
    ref = {
        r["Name"]: float(r["z[mm]"])
        for r in csv.DictReader(f)
    }

families = {15: 34, 40: 22, 80: 24}

def stem(piece, family, i):
    return f"Plate{piece}_{family}" + (f"_{i}" if i else "")

def inspect(path):
    zlo, zhi = math.inf, -math.inf
    n = bad = 0

    with path.open(errors="replace") as f:
        for line in f:
            fields = line.split()
            if len(fields) != 6:
                continue

            try:
                vals = [float(v) for v in fields]
            except ValueError:
                continue

            n += 1
            if not all(math.isfinite(v) for v in vals):
                bad += 1
                continue

            z = vals[2] * 1000
            zlo = min(zlo, z)
            zhi = max(zhi, z)

    if n == 0 or n == bad:
        raise ValueError(f"No finite samples: {path}")

    return zlo, zhi, n, bad

records = []
locations = {}

for current in (30, 40, 50):
    folder = base / f"{current}kA_fld"
    actual = {p.stem for p in folder.glob("*.fld")}
    expected = {
        stem(p, t, i)
        for t, count in families.items()
        for i in range(count)
        for p in (1, 2)
    }

    if actual != expected:
        raise ValueError(
            f"{current} kA: missing={sorted(expected-actual)}, "
            f"extra={sorted(actual-expected)}"
        )

    for t, count in families.items():
        for i in range(count):
            for piece in (1, 2):
                name = stem(piece, t, i)
                z0, z1, n, bad = inspect(folder / f"{name}.fld")
                locations[current, t, i, piece] = (z0, z1)

                records.append(dict(
                    current_kAt=current,
                    file=name + ".fld",
                    family_mm=t,
                    index=i,
                    piece=piece,
                    z_min_mm=z0,
                    z_max_mm=z1,
                    sampled_span_mm=z1-z0,
                    n_samples=n,
                    nonfinite=bad
                ))

    print(f"{current} kA: 160 files inspected")

for current in (30, 40, 50):
    print(f"\n=== {current} kA-turns ===")
    first = locations[current, 15, 0, 1][0]

    for t, count in families.items():
        pos = [locations[current, t, i, 1]
               for i in range(count)]

        pairs = [
            max(
                abs(locations[current,t,i,1][j] -
                    locations[current,t,i,2][j])
                for j in (0, 1)
            )
            for i in range(count)
        ]

        pitches = [
            pos[i][0] - pos[i-1][0]
            for i in range(1, count)
        ]

        gaps = [
            pos[i][0] - pos[i-1][1]
            for i in range(1, count)
        ]

        spans = [p[1]-p[0] for p in pos]

        diffs = [
            (pos[i][0]-first) - ref[stem(1,t,i)]
            for i in range(count)
        ]

        print(f"\n {t} mm region ({count} positions)")
        print(f" Pitch min/max: {min(pitches):.3f} / "
              f"{max(pitches):.3f} mm")
        print(f" Sampled plate span min/max: "
              f"{min(spans):.3f} / {max(spans):.3f} mm")
        print(f" Sampled gap min/max: "
              f"{min(gaps):.3f} / {max(gaps):.3f} mm")
        print(f" Plate1/Plate2 max Z mismatch: "
              f"{max(pairs):.6f} mm")
        print(f" Max difference from old CSV: "
              f"{max(map(abs,diffs)):.3f} mm")
        print(f" First/last plate Z: "
              f"{pos[0][0]:.3f} / {pos[-1][0]:.3f} mm")

    for t0, i0, t1 in ((15,33,40), (40,21,80)):
        prev = locations[current,t0,i0,1]
        nxt = locations[current,t1,0,1]

        print(f"\n Boundary {t0}->{t1} mm:")
        print(f" Pitch: {nxt[0]-prev[0]:.3f} mm")
        print(f" Sampled gap: {nxt[0]-prev[1]:.3f} mm")

maxdiff = max(
    abs(locations[a,t,i,p][j] -
        locations[b,t,i,p][j])
    for a,b in ((30,40),(30,50),(40,50))
    for t,count in families.items()
    for i in range(count)
    for p in (1,2)
    for j in (0,1)
)

print(f"\nMaximum Z difference between current datasets: "
      f"{maxdiff:.6f} mm")

print("Nonfinite records:",
      sum(r["nonfinite"] for r in records))

out = root / "notes" / (
    "fld_z_audit_" +
    datetime.now().strftime("%Y%m%d_%H%M%S_%f") +
    ".csv"
)

with out.open("x", newline="") as f:
    writer = csv.DictWriter(
        f, fieldnames=list(records[0])
    )
    writer.writeheader()
    writer.writerows(records)

print("\nPer-file results saved to:", out)
