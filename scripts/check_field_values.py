from pathlib import Path
import numpy as np

root = Path("extracted/Data")
datasets = {}

for current in (30, 40, 50):
    path = root / f"{current}kA_fld/Plate1_15.fld"
    data = np.loadtxt(path, skiprows=2)

    xyz = data[:, :3]
    B = data[:, 3:6]
    Bmag = np.linalg.norm(B, axis=1)
    datasets[current] = xyz

    print(f"\n===== {current} kA: Plate1_15 =====")
    print("Samples:", len(data))
    print("All finite:", np.isfinite(data).all())

    for i, axis in enumerate("xyz"):
        print(f"{axis}: {xyz[:, i].min():.6f} to "
              f"{xyz[:, i].max():.6f}")

    for i, axis in enumerate(("Bx", "By", "Bz")):
        print(f"{axis}: {B[:, i].min():.6f} to "
              f"{B[:, i].max():.6f}")

    print(f"|B| min: {Bmag.min():.6f}")
    print(f"|B| max: {Bmag.max():.6f}")
    print(f"|B| median: {np.median(Bmag):.6f}")
    print("Unique positions:", len(np.unique(xyz, axis=0)))

print("\n===== COORDINATE COMPARISON =====")

for a, b in ((30, 40), (30, 50), (40, 50)):
    xyz_a = datasets[a]
    xyz_b = datasets[b]

    same_shape = xyz_a.shape == xyz_b.shape
    same_order = (
        same_shape and
        np.allclose(xyz_a, xyz_b, rtol=0, atol=1e-9)
    )

    print(f"{a} vs {b} kA:")
    print("  Same dimensions:", same_shape)
    print("  Same ordered coordinates:", same_order)

    if same_shape:
        print("  Maximum coordinate difference:",
              np.max(np.abs(xyz_a - xyz_b)))
