"""Extract the Home Credit archive into data/raw and print a manifest."""

from __future__ import annotations

import hashlib
import zipfile
from pathlib import Path

RAW = Path("data/raw")
ARCHIVE = RAW / "home-credit-default-risk.zip"


def sha256(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    if not ARCHIVE.exists():
        raise SystemExit(f"missing archive: {ARCHIVE}")

    print(f"archive  {ARCHIVE.name}")
    print(f"bytes    {ARCHIVE.stat().st_size}")
    print(f"sha256   {sha256(ARCHIVE)}")

    with zipfile.ZipFile(ARCHIVE) as zf:
        members = zf.namelist()
        zf.extractall(RAW)

    print(f"files    {len(members)}")
    for name in sorted(members):
        size = (RAW / name).stat().st_size
        print(f"  {size:>12,}  {name}")


if __name__ == "__main__":
    main()
