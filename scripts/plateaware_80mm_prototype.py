import numpy as np
from pathlib import Path
from scipy.spatial import cKDTree
from scipy.interpolate import RegularGridInterpolator
from tms_mapper.core import read_fld, discover_plate_groups

outdir = Path("output/40kA/prototypes")
group = next(
    g for g in discover_plate_groups(Path("inputs/40kA"))
    if g.label == "80mm@5135mm"
)

rng = np.random.default_rng(2026)

def make_axis(low, high, step):
    n = int(round((high - low) / step))
    axis = low + step * np.arange(n + 1)
    if not np.isclose(axis[-1], high, atol=1e-5):
        raise ValueError("Grid does not match source bounds")
    return axis

def predict(tree, fields, q):
    d, idx = tree.query(q, k=8)
    weights = 1 / np.maximum(d, 1e-9)**2
    result = np.sum(fields[idx] * weights[:, :, None], axis=1)
    result /= weights.sum(axis=1)[:, None]
    exact = d[:, 0] < 1e-9
    result[exact] = fields[idx[exact, 0]]
    return result

paths = [
    outdir / "plate1_10x10x5.npz",
    outdir / "plate2_10x10x5.npz"
]
if any(path.exists() for path in paths):
    raise SystemExit("STOP: Prototype output already exists. No files changed.")

for part, output in zip((1, 2), paths):
    points, raw = read_fld(
        group.maps[part].path,
        source_length_unit="m"
    )

    # Positive-quarter GDML field convention
    fields = -raw

    # Hold out 20% for independent interpolation validation
    permutation = rng.permutation(len(points))
    cut = int(0.8 * len(points))
    train, test = permutation[:cut], permutation[cut:]

    tree = cKDTree(points[train])
    train_fields = fields[train]

    xs = make_axis(points[:, 0].min(), points[:, 0].max(), 10)
    ys = make_axis(points[:, 1].min(), points[:, 1].max(), 10)
    zs = make_axis(points[:, 2].min(), points[:, 2].max(), 5)

    grid = np.empty((len(xs), len(ys), len(zs), 3), dtype=np.float32)

    xx, yy = np.meshgrid(xs, ys, indexing="ij")
    xy = np.column_stack([xx.ravel(), yy.ravel()])

    for iz, z in enumerate(zs):
        q = np.column_stack([
            xy,
            np.full(len(xy), z)
        ])
        values = np.empty((len(q), 3))

        for start in range(0, len(q), 10000):
            stop = min(start + 10000, len(q))
            values[start:stop] = predict(
                tree, train_fields, q[start:stop]
            )

        grid[:, :, iz, :] = values.reshape(len(xs), len(ys), 3)

    interpolator = RegularGridInterpolator(
        (xs, ys, zs), grid, bounds_error=True
    )
    reconstructed = interpolator(points[test])
    reference = fields[test]

    delta = reconstructed - reference
    mag_error = (
        np.linalg.norm(reconstructed, axis=1)
        - np.linalg.norm(reference, axis=1)
    )

    active = np.abs(reference[:, 1]) > 0.2
    wrong = np.count_nonzero(
        np.sign(reconstructed[active, 1])
        != np.sign(reference[active, 1])
    )

    np.savez_compressed(
        output, x=xs, y=ys, z=zs,
        B=grid,
        source_part=part
    )

    print(f"\nPLATE {part}")
    print("Grid shape:", grid.shape)
    print("Held-out points:", len(test))
    print("Bmag RMSE:", np.sqrt(np.mean(mag_error**2)), "T")
    for i, name in enumerate(("Bx", "By", "Bz")):
        print(f"{name} RMSE:", np.sqrt(np.mean(delta[:,i]**2)), "T")
    print("Wrong By signs:", wrong, "/", active.sum())
    print("Saved:", output)

print("\nPrototype complete. Original mapper unchanged.")
