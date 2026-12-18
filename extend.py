"""Propose weak labels outside existing physically labeled regions.

Two scan products are required. A retained point is still a model estimate.
"""

import csv
import json

import cv2 as cv
import numpy as np
from scipy.spatial import cKDTree

from align import OUT, ROOT, SOURCE, boolean, mesh, pixel_locations, table, valid
from metrics import metrics

PAIRS = json.loads((ROOT / "all_pairs.json").read_text())
WEAK = ROOT / "weak"
CELL = 32
PITCH = 2.399
MIN_UM = 250
LIMIT = MIN_UM / PITCH + np.sqrt(3) * CELL


def images(k):
    a = cv.imread(str(SOURCE / f"{k}_score.jpg"), 0)
    b = cv.imread(str(SOURCE / f"{k}_mrg.jpg"), 0)
    if a is None or b is None:
        raise ValueError(k)
    if max(abs(s / t - 0.94) for s, t in zip(a.shape, b.shape, strict=True)) > 0.03:
        raise ValueError("Secondary image is not on the expected normalized grid")
    return a, cv.resize(b, a.shape[::-1], interpolation=cv.INTER_AREA)


def propose(a, b):
    """An ink anchor must survive small registration changes. Blanks stay local."""
    kernel = np.ones((5, 5), np.uint8)
    lo = cv.erode(b, kernel)
    ink = (a >= 217) & (lo >= 102) & (cv.add(a, lo, dtype=cv.CV_16U) >= 380)
    _n, ids, stats, _ = cv.connectedComponentsWithStats(ink.astype(np.uint8))
    keep = stats[:, -1] >= 40
    keep[0] = False
    ink = keep[ids]
    dark = (cv.dilate(a, kernel) < 45) & (cv.dilate(b, kernel) < 45) & (a > 3) & (b > 3)
    # Both inputs should contain signal in the neighborhood. Avoid blank padding.
    near = cv.dilate(ink.astype(np.uint8), np.ones((121, 121), np.uint8)) > 0
    return ink, dark & near


def cells(xyz):
    bins = np.rint(xyz / CELL).astype(np.int32)
    return np.unique(bins, axis=0)


def exclude(k):
    y, x = np.nonzero(boolean(k, "supervision"))
    xyz = pixel_locations(mesh(k, "fine"), y, x)
    if valid(xyz).mean() < 0.995:
        raise ValueError("Missing annotation geometry")
    bins = [cells(xyz[valid(xyz)])]
    if (SOURCE / f"{k}_gold_supervision.json").exists():
        from align import transform
        from release import CATALOG

        matrix = np.vstack([CATALOG[k]["affine"], [0, 0, 0, 1]])
        y, x = np.nonzero(boolean(k + "_gold", "supervision"))
        raw = pixel_locations(mesh(k, "native"), y, x)
        other = transform(raw, np.linalg.inv(matrix)[:3])
        bins.append(cells(other[valid(other)]))
    return np.vstack(bins)


def audit(k):
    a, b = images(k)
    ink, dark = propose(a, b)
    v = boolean(k, "supervision")
    t = boolean(k, "inklabels")[v]
    rows = []
    for key, truth, sel in [
        ("primary", t, a[v] >= 217),
        ("paired", t, ink[v]),
        ("blank", ~t, dark[v]),
    ]:
        rows.append(
            dict(paper=PAIRS[k]["paper"], segment=k, method=key, **metrics(truth, sel))
        )
    return rows


def pick(k, prior):
    a, b = images(k)
    ink, dark = propose(a, b)
    if (ink & dark).any():
        raise ValueError("Overlapping classes")
    # Avoid returning huge and mostly redundant areas of blank papyrus.
    rng = np.random.default_rng(int(k))
    pos = np.flatnonzero(ink)
    neg = np.flatnonzero(dark)
    neg = rng.choice(neg, min(2 * len(pos), len(neg)), replace=False)
    keep = np.r_[pos, neg]
    y, x = np.unravel_index(keep, ink.shape)
    m = mesh(k, "fine")
    if np.max(abs(np.array(m.shape[:2]) * 2.5 - ink.shape)) > 1:
        raise ValueError("Grid mismatch")
    xyz = pixel_locations(m, y, x)
    good = valid(xyz)
    pool = np.unique(np.vstack(prior), axis=0)
    tree = cKDTree(pool.astype(np.float64) * CELL)
    dist = tree.query(
        np.rint(xyz / CELL) * CELL, distance_upper_bound=LIMIT, workers=1
    )[0]
    chosen = good & np.isinf(dist)
    yy, xx = y[chosen], x[chosen]
    label = ink[yy, xx]
    np.savez_compressed(
        WEAK / f"{k}.npz",
        shape=a.shape,
        y=yy.astype(np.int32),
        x=xx.astype(np.int32),
        positive=label,
        primary=a[yy, xx],
        secondary=b[yy, xx],
    )
    record = {
        "paper": PAIRS[k]["paper"],
        "segment": k,
        "proposal_ink": len(pos),
        "candidate_blank": len(neg),
        "invalid": int((~good).sum()),
        "near_prior": int((good & ~chosen).sum()),
        "retained_ink": int(label.sum()),
        "retained_blank": int((~label).sum()),
    }
    return record, cells(xyz[chosen])


def run():
    WEAK.mkdir(exist_ok=True)
    audits = []
    for k, v in PAIRS.items():
        if v["annotated"]:
            audits.extend(audit(k))
    table(OUT / "paired_validation.csv", audits)
    jobs = [
        r["segment"]
        for r in csv.DictReader((OUT / "pairs.csv").open())
        if r["selected"] == "True"
    ]
    records = []
    for paper in ["PHerc0139", "PHerc0814"]:
        prior = [
            exclude(k)
            for k, v in PAIRS.items()
            if v["paper"] == paper and v["annotated"]
        ]
        for k in sorted(t for t in jobs if PAIRS[t]["paper"] == paper):
            if PAIRS[k]["annotated"]:
                raise ValueError("Already labeled")
            result, used = pick(k, prior)
            prior.append(used)
            records.append(result)
            print(result, flush=True)
            table(OUT / "extension.csv", records)


if __name__ == "__main__":
    run()
