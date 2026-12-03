from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from tms_mapper.core import (
    discover_plate_groups,
    read_fld,
    _interpolate_tree,
    _parse_support_radius,
    _write_edep_file,
)

SOURCE = Path("inputs/40kA")
OUTPUT = Path("output/40kA/plateaware_candidate")

DX, DY, DZ = 50.0, 50.0, 5.0

# Source-quarter X boundaries match the inspected
# four-column TMS baseline steel geometry.
X_BOUNDS = {
    1: (10.0, 1860.0),
    2: (1880.0, 3730.0),
}

Y = np.arange(0.0, 2350.0 + DY/2, DY)
Z = np.arange(-4000.0, 3260.0 + DZ/2, DZ)

groups = discover_plate_groups(SOURCE)

if len(groups) != 80:
    raise SystemExit(
        f"Expected 80 plate positions, found {len(groups)}"
    )

OUTPUT.mkdir(parents=True, exist_ok=True)

paths = [
    OUTPUT / f"Plate{part}_40kA_QUARTER_50x50x5.txt"
    for part in (1, 2)
]

if any(p.exists() or p.with_suffix(".partial").exists()
       for p in paths):
    raise SystemExit(
        "STOP: Candidate or partial output already exists."
    )

for part, dest in zip((1, 2), paths):
    xmin, xmax = X_BOUNDS[part]
    X = np.arange(xmin, xmax + DX/2, DX)

    grid = np.zeros(
        (len(X), len(Y), len(Z), 3),
        dtype=np.float32
    )

    xx, yy = np.meshgrid(X, Y, indexing="ij")
    xy = np.column_stack([xx.ravel(), yy.ravel()])

    print(f"\nBuilding Plate{part}")
    print("Grid shape:", grid.shape)
    print("Physical plate positions:", len(groups))

    for number, group in enumerate(groups, 1):
        points, fields = read_fld(
            group.maps[part].path,
            source_length_unit="m"
        )

        zmin = float(points[:, 2].min())
        zmax = float(points[:, 2].max())

        indices = np.where(
            (Z >= zmin - 1e-6) &
            (Z <= zmax + 1e-6)
        )[0]

        tree = cKDTree(points)
        radius = _parse_support_radius("auto", points)

        for iz in indices:
            q = np.column_stack([
                xy,
                np.full(len(xy), Z[iz])
            ])

            values = _interpolate_tree(
                tree,
                fields,
                q,
                mode="idw",
                k=8,
                idw_power=2.0,
                support_radius_mm=radius,
                workers=1,
            )

            # GDML baseline polarity, positive XY quarter.
            values = -values

            grid[:, :, iz, :] = values.reshape(
                len(X), len(Y), 3
            )

        if number % 10 == 0:
            print(f"  {number}/80 plates processed")

    metadata = [
        "plateaware_candidate=true",
        f"source_part=Plate{part}",
        "frame=TMS_local",
        "geometry=positive_quarter",
        "z_placement=source",
        "interpolation=idw k=8 power=2",
        "reflection=gdml_positive_quarter",
        "units position=mm field=tesla",
    ]

    temporary = dest.with_suffix(".partial")

    _write_edep_file(
        temporary,
        grid,
        X, Y, Z,
        dx=DX,
        dy=DY,
        dz=DZ,
        metadata=metadata,
    )

    temporary.rename(dest)
    print("Saved:", dest)

print("\nBoth independent quarter maps generated.")
print("Original mapper unchanged.")
