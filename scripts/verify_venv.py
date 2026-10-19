"""Check every file of every installed package against its RECORD sha256.

`uv sync` on this NFS can crash mid-install (ENOMEM on rename) and afterwards
report the half-written packages as installed. Run this after any sync:

    python scripts/verify_venv.py
    # if it lists packages:  uv sync --reinstall-package <name> ...
"""

import base64
import csv
import hashlib
import sys
import sysconfig
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SITE = Path(sysconfig.get_paths()["purelib"])


def check(entry):
    dist, rel, expected = entry
    h = hashlib.sha256()
    try:
        with open(SITE / rel, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 22), b""):
                h.update(chunk)
    except FileNotFoundError:
        return dist
    got = "sha256=" + base64.urlsafe_b64encode(h.digest()).rstrip(b"=").decode()
    return None if got == expected else dist


def main():
    entries = [
        (record.parent.name, row[0], row[1])
        for record in SITE.glob("*.dist-info/RECORD")
        for row in csv.reader(open(record))
        if row and row[1]
    ]
    with ThreadPoolExecutor(32) as ex:  # NFS is latency-bound; parallel reads help
        bad = [d for d in ex.map(check, entries) if d]
    if not bad:
        print(f"OK: {len(entries)} files verified in {SITE}")
        return
    for dist in sorted(set(bad)):
        print(f"BROKEN {dist}: {bad.count(dist)} files missing or modified")
    sys.exit(1)


if __name__ == "__main__":
    main()
