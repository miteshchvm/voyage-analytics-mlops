"""Download and check the Voyage Analytics travel dataset.

The three CSVs are not in the repository. ``--download`` fetches the course archive
and extracts them into ``data/``. ``--verify`` compares sizes and SHA-256 hashes.

Usage
-----
    python scripts/prepare_data.py --download
    python scripts/prepare_data.py --verify
    python scripts/prepare_data.py --download --force
"""
from __future__ import annotations

import argparse
import shutil
import sys
import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"

# Official course dataset link from the Module 9 brief (AlmaBetter project ID 95).
COURSE_DRIVE_FILE_ID = "1fd21ljY3KS3B6ZPITmSlDHVD2yff46OC"
EXPECTED = {
    "users.csv": ("D551FA03528B1C79E090AB6C3C4FA17EEED8D7E78DCFDF1A0CF65ECB51A68A56", 51_723),
    "flights.csv": ("D223EF92841D871B26A6A148AAF755075A9BAFC0856EFE4F2051604768ECF64B", 24_570_411),
    "hotels.csv": ("18B21C8E9CA406C6332B15446B2E6F1C10928DF142FC70B3F3FD72ABD35337D0", 2_505_538),
}


def _sha256(path: Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def verify(data_dir: Path = DATA_DIR, verbose: bool = True) -> bool:
    """Check that the CSVs exist and match the recorded hashes."""
    ok = True
    for name, (digest, size) in EXPECTED.items():
        path = data_dir / name
        if not path.exists():
            print(f"MISSING  {name} (expected {size:,} bytes)")
            ok = False
            continue
        actual_hash = _sha256(path)
        actual_size = path.stat().st_size
        match = actual_hash == digest and actual_size == size
        status = "OK      " if match else "MISMATCH"
        if verbose:
            print(f"{status} {name}: {actual_size:,} bytes, sha256 {actual_hash[:16]}…")
        ok = ok and match
    print("All data files match the recorded SHA-256 hashes." if ok else "Data verification FAILED.")
    return ok


def download(data_dir: Path = DATA_DIR, force: bool = False) -> bool:
    """Download the official course archive and extract the three CSVs."""
    try:
        import gdown
    except ImportError:
        print("gdown is not installed. Install it with `pip install gdown` or download the files by hand (see data/DATA_SOURCE.md).")
        return False
    data_dir.mkdir(parents=True, exist_ok=True)
    if not force and all((data_dir / name).exists() for name in EXPECTED):
        print("CSV files already exist; use --force to overwrite.")
        return verify(data_dir)
    tmp_zip = data_dir / "_course_travel_dataset.zip"
    url = f"https://drive.google.com/uc?id={COURSE_DRIVE_FILE_ID}"
    print(f"Downloading {url} ...")
    gdown.download(url, str(tmp_zip), quiet=False)
    if not tmp_zip.exists():
        print("Download failed: archive not found.")
        return False
    with zipfile.ZipFile(tmp_zip) as zf:
        names = {Path(n).name: n for n in zf.namelist()}
        for name in EXPECTED:
            if name not in names:
                print(f"Archive does not contain {name}: {zf.namelist()}")
                return False
            with zf.open(names[name]) as src, open(data_dir / name, "wb") as dst:
                shutil.copyfileobj(src, dst)
    tmp_zip.unlink(missing_ok=True)
    print("Extracted users.csv, flights.csv, hotels.csv.")
    return verify(data_dir)


def main() -> int:
    parser = argparse.ArgumentParser(description="Download or verify the Voyage Analytics dataset.")
    parser.add_argument("--verify", action="store_true", help="Verify the CSVs against recorded SHA-256 hashes.")
    parser.add_argument("--download", action="store_true", help="Download the official course archive and extract CSVs.")
    parser.add_argument("--force", action="store_true", help="Overwrite existing CSVs when downloading.")
    args = parser.parse_args()
    if not args.verify and not args.download:
        parser.print_help()
        return 0
    ok = True
    if args.download:
        ok = download(force=args.force) and ok
    if args.verify or not args.download:
        ok = verify() and ok
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
