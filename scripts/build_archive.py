"""
Assemble the replication archive for Zenodo.

Writes dist/zenodo/ with

- ``prisk-inputs-<date>.zip``   data/raw, data/processed and data/external (without
                                the EM-DAT extract, which may not be redistributed),
                                plus the IBTrACS release the cyclone event set was
                                built from (IBTrACS is reissued and old releases are
                                not kept online);
- ``prisk-results-<date>.zip``  results/ (Monte Carlo output with the provenance
                                manifest of every experiment, tables, figures);
- ``SHA256SUMS``                checksums of the zip files and of every file in them.

The code itself is archived through the GitHub-Zenodo integration (a GitHub
release of the repository; metadata in .zenodo.json). Upload the two zip files to
the same Zenodo record, or to a separate data record that cites the code DOI.

Refuses to run while any experiment in config/experiments.yaml has stale or
missing results (override with --allow-incomplete).

Usage::

    python scripts/build_archive.py --dry-run     # list what would be archived
    python scripts/build_archive.py
"""

import argparse
import hashlib
import json
import sys
import zipfile
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from prisk import paths, provenance  # noqa: E402

OUT = paths.ROOT / "dist" / "zenodo"
EXCLUDE_PARTS = {"emdat", "__pycache__", ".DS_Store", "stale"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def files_under(*folders: Path):
    for folder in folders:
        for path in sorted(folder.rglob("*")):
            if path.is_file() and not EXCLUDE_PARTS & set(path.relative_to(paths.ROOT).parts):
                yield path


def ibtracs_file() -> Path:
    manifest = json.loads(paths.TC_MANIFEST.read_text())
    path = Path.home() / "climada" / "data" / manifest["ibtracs_file"]  # CLIMADA's download folder
    if not path.exists():
        raise FileNotFoundError(f"IBTrACS release of the event set not found: {path}")
    if sha256(path) != manifest["ibtracs_sha256"]:
        raise ValueError(f"{path} does not match the checksum in {paths.TC_MANIFEST.name}")
    return path


def incomplete_experiments() -> list:
    config = provenance.load_config()
    problems = []
    for name in config["experiments"]:
        parameters = provenance.experiment_parameters(config, name)
        if any(v is None for v in parameters.values()):
            problems.append(f"{name}: parameters not set")
            continue
        state = provenance.status(name, parameters)
        n = len(list((paths.ASSET_RESULTS / name).glob("*.parquet"))) if state == "current" else 0
        if state != "current" or n < config["seeds"][name]:
            problems.append(f"{name}: {state}, {n}/{config['seeds'][name]} seeds")
    return problems


def write_zip(target: Path, members: list) -> list:
    sums = []
    with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for source, arcname in members:
            archive.write(source, arcname)
            sums.append((sha256(source), f"{target.name}:{arcname}"))
    return sums


def main() -> int:
    parser = argparse.ArgumentParser(description="Assemble the Zenodo replication archive.")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--allow-incomplete", action="store_true",
                        help="archive even if some experiments have stale or missing results")
    args = parser.parse_args()

    problems = incomplete_experiments()
    if problems:
        print("Experiments without complete, current results:")
        print("\n".join(f"  {p}" for p in problems))
        if not (args.allow_incomplete or args.dry_run):
            return 2

    stamp = date.today().isoformat()
    inputs = [(p, str(p.relative_to(paths.ROOT))) for p in files_under(paths.RAW, paths.PROCESSED, paths.EXTERNAL)]
    ibtracs = ibtracs_file()
    inputs.append((ibtracs, f"data/external/ibtracs/{ibtracs.name}"))
    results = [(p, str(p.relative_to(paths.ROOT))) for p in files_under(paths.RESULTS)]

    for label, members in [("inputs", inputs), ("results", results)]:
        size = sum(p.stat().st_size for p, _ in members) / 2**20
        print(f"{label:8s} {len(members):6d} files  {size:8.1f} MB (uncompressed)")
    if args.dry_run:
        return 0

    OUT.mkdir(parents=True, exist_ok=True)
    sums = []
    for label, members in [("inputs", inputs), ("results", results)]:
        target = OUT / f"prisk-{label}-{stamp}.zip"
        sums += write_zip(target, members)
        sums.append((sha256(target), target.name))
        print(f"Wrote {target.relative_to(paths.ROOT)}")
    (OUT / "SHA256SUMS").write_text("".join(f"{h}  {name}\n" for h, name in sums))
    print(f"Wrote {(OUT / 'SHA256SUMS').relative_to(paths.ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
