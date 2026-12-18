"""Read level-three Vesuvius binary annotations in the pinned archive."""

import csv
import json
from pathlib import Path

import cv2 as cv
import numpy as np
from numcodecs import blosc

cv.setNumThreads(1)
blosc.set_nthreads(1)
ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "raw"
OUT = ROOT / "results"


def table(file, rows):
    file.parent.mkdir(exist_ok=True, parents=True)
    with file.open("w", newline="", encoding="utf8") as stream:
        w = csv.DictWriter(stream, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def crc32c(data):
    value = 0xFFFFFFFF
    for b in data:
        value ^= b
        for _ in range(8):
            value = (value >> 1) ^ (0x82F63B78 if (value & 1) else 0)
    return value ^ 0xFFFFFFFF


def mask(s, field):
    """Read only the archive's known uint8, single-shard Zarr v3 format."""
    path = SOURCE / (s + "_" + field)
    meta = json.loads(path.with_suffix(".json").read_text())
    h, w = meta["shape"]
    shard = meta["chunk_grid"]["configuration"]["chunk_shape"]
    (spec,) = meta["codecs"]
    args = spec["configuration"]
    th, tw = args["chunk_shape"]
    if (
        spec["name"] != "sharding_indexed"
        or meta["data_type"] != "uint8"
        or meta["zarr_format"] != 3
        or meta["fill_value"] != 0
        or h > shard[0]
        or w > shard[1]
        or h * w > 350000000
        or args["index_location"] != "end"
        or [x["name"] for x in args["index_codecs"]] != ["bytes", "crc32c"]
        or [x["name"] for x in args["codecs"]] != ["bytes", "blosc"]
        or (th, tw) != (512, 512)
    ):
        raise ValueError(f"Unexpected layout in {path.name}")
    nr, nc = shard[0] // th, shard[1] // tw
    raw = path.with_suffix(".bin").read_bytes()
    ix = raw[-16 * nr * nc - 4 : -4]
    if crc32c(ix) != int.from_bytes(raw[-4:], "little"):
        raise ValueError("index checksum")
    pairs = np.frombuffer(ix, dtype="<u8").reshape(nr, nc, 2)
    out = np.zeros((h, w), np.uint8)
    for i, j in zip(*np.where(pairs[:, :, 0] != 2**64 - 1), strict=True):
        pos, length = map(int, pairs[i, j])
        if pos + length > len(raw) - len(ix) - 4:
            raise ValueError("Bad index")
        block = np.frombuffer(
            blosc.decompress(raw[pos : pos + length]), dtype="u1"
        ).reshape(th, tw)
        dst = out[i * th : (i + 1) * th, j * tw : (j + 1) * tw]
        dst[:] = block[: dst.shape[0], : dst.shape[1]]
    return out
