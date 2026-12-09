"""Download the project dataset and record a manifest (hash, rows, source).

Usage:
    python scripts/download_data.py --list
    python scripts/download_data.py --source creditcard
    python scripts/download_data.py --source ieee

IEEE-CIS needs a Kaggle token at ~/.kaggle/kaggle.json AND the competition rules
accepted on the website once; without that the API returns 403.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
MANIFEST = ROOT / "data" / "manifest.json"

SOURCES = {
    "creditcard": {
        "url": "https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv",
        "file": "creditcard.csv",
        "note": "ULB credit card fraud, 284,807 rows, 492 frauds",
    },
    "ieee": {
        "competition": "ieee-fraud-detection",
        "files": ["train_transaction.csv", "train_identity.csv", "test_transaction.csv"],
        "note": "IEEE-CIS fraud detection, ~590k transactions with card/merchant/device ids",
    },
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def count_rows(path: Path) -> int | None:
    if path.suffix != ".csv":
        return None
    with path.open("rb") as handle:
        return max(sum(1 for _ in handle) - 1, 0)


def update_manifest(name: str, files: list[Path]) -> None:
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    data = json.loads(MANIFEST.read_text(encoding="utf-8")) if MANIFEST.exists() else {}
    data[name] = {
        "files": [
            {
                "name": path.name,
                "bytes": path.stat().st_size,
                "rows": count_rows(path),
                "sha256": sha256(path),
            }
            for path in files
        ],
        "note": SOURCES[name].get("note", ""),
    }
    MANIFEST.write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(f"manifest updated: {MANIFEST}")


def download_creditcard() -> None:
    import urllib.request

    target = RAW / SOURCES["creditcard"]["file"]
    if target.exists():
        print(f"already present: {target}")
    else:
        RAW.mkdir(parents=True, exist_ok=True)
        print(f"downloading {SOURCES['creditcard']['url']}")
        urllib.request.urlretrieve(SOURCES["creditcard"]["url"], target)
    update_manifest("creditcard", [target])


def download_ieee() -> None:
    token = Path.home() / ".kaggle" / "kaggle.json"
    if not token.exists():
        sys.exit(
            "No Kaggle token at ~/.kaggle/kaggle.json.\n"
            "1. kaggle.com -> Account -> Create New API Token\n"
            "2. move kaggle.json to %USERPROFILE%\\.kaggle\\kaggle.json\n"
            "3. open https://www.kaggle.com/c/ieee-fraud-detection/rules and accept once"
        )

    CLI = shutil.which("kaggle") or str(ROOT / ".venv" / "Scripts" / "kaggle.exe")
    if not Path(CLI).exists():
        sys.exit("kaggle CLI missing. Run: .venv\\Scripts\\python -m pip install kaggle")

    RAW.mkdir(parents=True, exist_ok=True)
    result = subprocess.run(
        [CLI, "competitions", "download", "-c", "ieee-fraud-detection", "-p", str(RAW)],
        text=True,
        capture_output=True,
    )
    if result.returncode != 0:
        sys.exit(
            "kaggle download failed:\n"
            + (result.stderr or result.stdout)
            + "\nIf it says 403, accept the competition rules in the browser once."
        )

    archive = next(RAW.glob("ieee-fraud-detection*.zip"), None)
    if archive:
        with zipfile.ZipFile(archive) as bundle:
            bundle.extractall(RAW)
        archive.unlink()

    wanted = [RAW / name for name in SOURCES["ieee"]["files"]]
    missing = [path.name for path in wanted if not path.exists()]
    if missing:
        sys.exit(f"missing after extraction: {', '.join(missing)}")
    update_manifest("ieee", wanted)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", choices=sorted(SOURCES))
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args()

    if args.list or not args.source:
        for name, meta in SOURCES.items():
            print(f"{name}: {meta['note']}")
        return

    if args.source == "creditcard":
        download_creditcard()
    elif args.source == "ieee":
        download_ieee()


if __name__ == "__main__":
    main()
