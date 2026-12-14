"""Verify the processed panel against data_proc/MANIFEST.sha256 (hashes of the decompressed CSV content)."""
import gzip
import hashlib
import pathlib
import sys

d = pathlib.Path(__file__).resolve().parent.parent / "data_proc"
bad = 0
for line in (d / "MANIFEST.sha256").read_text().splitlines():
    h, name = line.split()
    got = hashlib.sha256(gzip.decompress((d / name).read_bytes())).hexdigest()
    print(("ok   " if got == h else "FAIL ") + name)
    bad += got != h
sys.exit(1 if bad else 0)
