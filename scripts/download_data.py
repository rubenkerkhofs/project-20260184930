"""
Download the input files that are too large (or not ours) to version in git.

Every file is checked against a SHA-256 checksum, so a replication run fails
loudly if the upstream copy has changed.

Usage::

    python scripts/download_data.py            # download whatever is missing
    python scripts/download_data.py --force    # download everything again

Not downloaded here: the per-storm cyclone tracks (rebuilt by
``scripts/build_tc_event_set.py``) and the GIRI flood depths (extracted by
``scripts/extract_flood_depths.py``; the result is versioned).
"""

import argparse
import hashlib
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from prisk import paths  # noqa: E402

FILES = [
    {
        "path": paths.DISCHARGE_TIMESERIES,
        "url": "https://kuleuven-prisk.s3.eu-central-1.amazonaws.com/india_basins_timeseries.csv",
        "sha256": "8b90934125c4eb56993adfb625d7fce291a1251b8df8485fb95cd0c0416ddc63",
        "description": "Daily GloFAS river discharge per HydroBASINS level-6 basin (India)",
    },
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main(force: bool = False) -> int:
    failures = 0
    for item in FILES:
        target = Path(item["path"])
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists() and not force:
            status = "ok" if sha256(target) == item["sha256"] else "CHECKSUM MISMATCH"
            print(f"[{status}] {target.relative_to(paths.ROOT)} (already present)")
            failures += status != "ok"
            continue
        print(f"Downloading {item['description']} ...")
        urllib.request.urlretrieve(item["url"], target)
        if sha256(target) != item["sha256"]:
            print(f"[CHECKSUM MISMATCH] {target.relative_to(paths.ROOT)}")
            failures += 1
        else:
            print(f"[ok] {target.relative_to(paths.ROOT)}")

    if not any(paths.TC_TRACK_DIR.glob("*.pkl")):
        print(
            f"[NEXT] {paths.TC_TRACK_DIR.relative_to(paths.ROOT)}/*.pkl not found.\n"
            "       Run `python scripts/build_tc_event_set.py --skip-existing` (`make data` does this for you)."
        )
    return 1 if failures else 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--force", action="store_true", help="re-download existing files")
    sys.exit(main(parser.parse_args().force))
