"""Transfer fine supervision to 8x-downsampled surface CT. Missing labels have zero weight."""

import json

import numpy as np

from align import ROOT, SOURCE

MISSING = set(json.loads((ROOT / "complete_empty.json").read_text()))


def read_volume(tag, source=SOURCE):
    meta = json.loads((source / f"{tag}_z3.json").read_text())
    d, h, w = meta["shape"]
    expected = {
        "chunks": [d, 128, 128],
        "dtype": "|u1",
        "compressor": None,
        "order": "C",
        "fill_value": 0,
        "filters": None,
        "dimension_separator": "/",
        "zarr_format": 2,
    }
    if (
        any(meta[k] != v for k, v in expected.items())
        or d not in [28, 31]
        or h * w > 5000000
    ):
        raise ValueError("Unrecognized surface volume")
    vol = np.empty((d, h, w), np.uint8)
    for r, c in np.ndindex(((h + 127) // 128, (w + 127) // 128)):
        path = source / f"{tag}_ct_{r}_{c}.bin"
        if source == SOURCE and path.name in MISSING:
            chunk = np.zeros((d, 128, 128), dtype=np.uint8)
        else:
            chunk = np.fromfile(path, dtype=np.uint8).reshape((d, 128, 128))
        view = vol[:, r * 128 : r * 128 + 128, c * 128 : c * 128 + 128]
        view[:] = chunk[:, : view.shape[1], : view.shape[2]]
    return vol


def raster(shape, xy, ink):
    """Average only accepted observations. Preserve subpixel disagreement as a soft target."""
    h, w = shape
    ix, iy = np.rint(xy).astype(np.int32).T
    if np.any((ix < 0) | (ix >= w) | (iy < 0) | (iy >= h)):
        raise ValueError("Outside grid")
    bins = iy * w + ix
    counts = np.bincount(bins, minlength=h * w).reshape(h, w)
    hits = np.bincount(bins[ink], minlength=h * w).reshape(h, w)
    if counts.max() > 65535:
        raise ValueError("Unexpected projection density")
    return (hits / np.maximum(1, counts)).astype(np.float32), counts.astype(np.uint16)
