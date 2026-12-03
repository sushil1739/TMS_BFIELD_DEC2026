from pathlib import Path
from collections import Counter
import csv

root = Path("extracted/Data")
results = []

for path in sorted(root.glob("*_fld/*.fld")):
    with path.open() as f:
        header = f.readline().strip()
        second = f.readline().strip()

        if not second.startswith("NumElems "):
            raise ValueError(f"Unexpected header: {path}")

        num_elems = int(second.split()[1])
        n_rows = sum(1 for line in f if line.strip())

    ratio = n_rows / num_elems if num_elems else 0

    results.append({
        "current": path.parent.name,
        "file": path.name,
        "num_elems": num_elems,
        "rows": n_rows,
        "samples_per_element": ratio,
        "valid_header": header.startswith("Vector data")
    })

output = Path("notes/fld_structure_summary.csv")

with output.open("w", newline="") as f:
    writer = csv.DictWriter(
        f, fieldnames=results[0].keys()
    )
    writer.writeheader()
    writer.writerows(results)

print("Total FLD files:", len(results))
print("Ratios:", Counter(
    r["samples_per_element"] for r in results
))

for current in sorted(set(r["current"] for r in results)):
    subset = [r for r in results if r["current"] == current]
    print(current, ":", len(subset), "files")

issues = [
    r for r in results
    if r["samples_per_element"] != 10
    or not r["valid_header"]
]

print("Files requiring inspection:", len(issues))

for issue in issues[:20]:
    print(issue)

print("Report:", output)
