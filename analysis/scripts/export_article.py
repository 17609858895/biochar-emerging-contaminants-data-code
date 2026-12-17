"""Copy verified CSVs and optional PNGs to analysis/article/ by article number."""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
from shutil import copyfile

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "analysis/article"
RESULTS = "analysis/results/water/"
TABLES = {
    "1": "table_3.csv",
    "S2": "table_1.csv",
    "S3": "table_s2.csv",
    "S4": "table_2.csv",
    "S6": "table_s4.csv",
    "S7": "table_s5.csv",
    "S8": "water_gains.csv",
    "S9": "table_s8.csv",
    "S10": "table_s11.csv",
    "S11": "table_s6.csv",
    "S12": "table_s7.csv",
    "S13": "table_s9.csv",
}
# S1 describes fields and S5 describes model settings. Neither is a single result CSV.
SOURCES = {
    "S1": ("dataset/Raw_data.csv", "analysis/data/condition_data.csv",
           "analysis/data/raw_to_condition.csv"),
    "S5": (RESULTS + "table_s3.csv", "analysis/evidence/full24_v5/full_estimator_parameters.json",
           "analysis/scripts/model24_registry.py"),
    "S8": (RESULTS + "water_blocks.csv",),
    "S10": (RESULTS + "matched_gains.csv", RESULTS + "matched_scores.csv",
            RESULTS + "pair_coverage.csv"),
}
FIGURES = {
    "1": "Fig03", "2": "Fig04", "3": "Fig05",
    "S1": "Fig01", "S2": "FigS01", "S3": "FigS03", "S4": "Fig02",
    "S5": "FigS04", "S6": "FigS02", "S7": "FigS05", "S8": "Fig06",
}


def verify(path, expected):
    if not path.is_file():
        raise SystemExit(f"Missing file: {path.relative_to(ROOT)}")
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise SystemExit(f"SHA-256 mismatch: {path.relative_to(ROOT)}")


def table_rows():
    for number in ("1", *(f"S{i}" for i in range(1, 14))):
        if number in TABLES:
            yield number, RESULTS + TABLES[number], f"Table_{number}.csv"
        for name in SOURCES.get(number, ()):
            yield number, name, ""


def export(kind, rows, hashes, check):
    index = OUT / f"{kind}.csv"
    rows = list(rows)
    for _, source, _ in rows:
        verify(ROOT / source, hashes[source])
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(["number", "source", "copy", "sha256"])
    for number, source, name in rows:
        if name:
            if not check:
                copyfile(ROOT / source, OUT / name)
            verify(OUT / name, hashes[source])
        writer.writerow([number, source, name, hashes[source]])
    data = buffer.getvalue().encode("utf-8")
    if not check:
        index.write_bytes(data)
    verify(index, hashlib.sha256(data).hexdigest())
    print(f"Verified {sum(bool(name) for _, _, name in rows)} copies and {index.relative_to(ROOT)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figures", action="store_true", help="Include all 11 locally rendered PNGs")
    parser.add_argument("--check", action="store_true", help="Verify existing copies and indexes without writing")
    args = parser.parse_args()
    release = json.loads((ROOT / "SHA256SUMS.json").read_bytes())
    if not args.check:
        OUT.mkdir(exist_ok=True)
    export("tables", table_rows(), release, args.check)
    if args.figures:
        manifest = "docs/figure_checksums.json"
        verify(ROOT / manifest, release[manifest])
        pngs = json.loads((ROOT / manifest).read_bytes())
        paths = {Path(path).parent.name: path for path in pngs}
        if paths.keys() != set(FIGURES.values()) or len(paths) != len(pngs):
            raise SystemExit("Unexpected plot IDs in docs/figure_checksums.json")
        rows = ((n, paths[key], f"Figure_{n}.png") for n, key in FIGURES.items())
        export("figures", rows, pngs, args.check)


if __name__ == "__main__":
    main()
