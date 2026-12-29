"""Download the raw data (45 MB) so the repo stays small."""
from __future__ import annotations

import subprocess
import sys
import zipfile
from pathlib import Path

URL = "https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip"
RAW = Path("data/raw")


def main() -> int:
    RAW.mkdir(parents=True, exist_ok=True)
    target = RAW / "online_retail_II.xlsx"
    if target.exists():
        print(f"already there: {target}")
        return 0
    zip_path = RAW / "online_retail_II.zip"
    subprocess.run(["curl", "-sL", "-o", str(zip_path), URL], check=True)
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(RAW)
    zip_path.unlink()
    print(f"downloaded: {target}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
