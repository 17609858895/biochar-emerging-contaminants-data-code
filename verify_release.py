"""Verify the release or locally rendered article figures without loading estimators."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def matches(entry):
    name, expected = entry
    path = ROOT / name
    if path.is_file():
        with path.open("rb") as source:
            if hashlib.file_digest(source, "sha256").hexdigest() == expected:
                return None
    return name


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figures", action="store_true",
                        help="Check the eleven locally rendered article PNGs instead of release files")
    args = parser.parse_args()
    path = "docs/figure_checksums.json" if args.figures else "SHA256SUMS.json"
    manifest = json.loads((ROOT / path).read_text(encoding="utf-8"))
    with ThreadPoolExecutor(max_workers=8) as pool:
        failures = [name for name in pool.map(matches, manifest.items()) if name]
    if failures:
        raise SystemExit("Missing or changed files:\n" + "\n".join(failures))
    group = "article figures" if args.figures else "release files"
    print(f"Verified {len(manifest)} {group}.")


if __name__ == "__main__":
    main()
