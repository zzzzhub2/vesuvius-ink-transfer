"""Evaluate return to original 9.362 µm masks. These are not independent ink labels."""

import numpy as np

from align import OUT, SOURCE, boolean, match, mesh, table
from metrics import metrics
from release import CATALOG, FOLDER
from transfer import raster


def simple_mappings(tag, source_shape, target_shape, points):
    h, w = source_shape
    scale = np.array(target_shape[::-1]) / np.array(source_shape[::-1])
    yield "resize", (points + 0.5) * scale - 0.5
    # Register the 2-D frames on regularly spaced geometry samples only.
    y, x = np.mgrid[20 : h - 20 : 30, 20 : w - 20 : 30].reshape(2, -1)
    xy, d = match(tag, mesh(tag, "fine"), mesh(tag, "native"), y, x, CATALOG)
    ok = (d >= 0) & (d <= 3)
    if ok.sum() < 20:
        raise ValueError("Missing fit anchors")
    src = np.stack([x[ok], y[ok]], 1)
    offset = np.median(xy[ok] - ((src + 0.5) * scale - 0.5), axis=0)
    yield "translation", (points + 0.5) * scale - 0.5 + offset
    z = np.column_stack([src, np.ones(len(src))])
    b = np.linalg.lstsq(z, xy[ok], rcond=None)[0]
    yield "affine", points @ b[:2] + b[2]


def compare(tag):
    support = boolean(tag, "supervision")
    y, x = np.nonzero(support)
    ink = boolean(tag, "inklabels")[y, x]
    with np.load(FOLDER / (tag + ".npz")) as pack:
        live = pack["active"]
        candidates = {"mesh": (pack["split"] != 0, pack["hits"] * 2 >= pack["count"])}
    for name, xy in simple_mappings(
        tag, support.shape, live.shape, np.stack([x, y], axis=1)
    ):
        ok = (xy >= 0).all(1) & (xy < np.array(live.shape[::-1]) - 1).all(1)
        rate, count = raster(live.shape, xy[ok], ink[ok])
        candidates[name] = ((count >= 6) & live, rate >= 0.5)
    gold = boolean(tag + "_gold", "inklabels")
    valid = boolean(tag + "_gold", "supervision")
    if live.shape != gold.shape:
        raise ValueError("Grid mismatch")
    rows = []
    for name, (v, t) in candidates.items():
        m = metrics(gold[valid], (v & t)[valid])
        rows.append(
            dict(
                segment=tag,
                method=name,
                **m,
                coverage=float(v[valid].mean()),
                footprint_f1=metrics(valid, v)["f1"],
            )
        )
    return rows


if __name__ == "__main__":
    records = []
    for tag in sorted({f.name[:14] for f in SOURCE.glob("*_gold_inklabels.json")}):
        records.extend(compare(tag))
    table(OUT / "roundtrip.csv", records)
    for name in ["resize", "translation", "affine", "mesh"]:
        subset = [q for q in records if q["method"] == name]
        print(
            name,
            2
            * sum(q["hits"] for q in subset)
            / sum(q["selected"] + q["ink"] for q in subset),
            " ".join("{:.4f}".format(q["f1"]) for q in subset),
        )
