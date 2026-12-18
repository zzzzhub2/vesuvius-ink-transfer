"""Recompute physical exclusion and check all delivered mask and weight invariants."""

import csv
import hashlib
import json

import numpy as np
from scipy.spatial import cKDTree

from align import INDEX, OUT, ROOT, mesh, pixel_locations, valid
from export_training import arrays
from extend import CELL, LIMIT, PAIRS, WEAK, cells, exclude
from ranker import weights
from release import CATALOG, FOLDER


def verify_data():
    rows = {r["segment"]: r for r in csv.DictReader((OUT / "data.csv").open())}
    assert set(rows) == set(CATALOG)
    for k, row in rows.items():
        file = FOLDER / f"{k}.npz"
        record = np.load(file, allow_pickle=False)
        count, hits, val, codes, live = [
            record[a] for a in ["count", "hits", "validation", "split", "active"]
        ]
        assert np.all(hits <= count) and np.all(val <= count)
        assert not np.any((count != 0) & ~live)
        assert np.array_equal(codes > 0, (count >= 6) & live)
        assert int(count.sum()) == int(row["used"])
        assert (codes != 0).sum() == int(row["nodes"])
        assert not np.any((codes == 1) & (val > 0))
        assert not np.any((codes == 2) & (val != count))
        assert not np.any((codes == 3) & ((val == 0) | (val == count)))
        assert set(np.unique(codes)).issubset({0, 1, 2, 3, 4})
        masks = arrays(file)
        assert not np.any(masks["train"] & masks["validation"])
        assert not np.any(masks["train"][np.isin(codes, [0, 2, 3, 4])])
        assert np.all((masks["target"] >= 0) & (masks["target"] <= 1))
    print("Transfer grids checked:", len(rows))


def verify_weak():
    records = list(csv.DictReader((OUT / "extension.csv").open()))
    for paper in sorted({r["paper"] for r in records}):
        base = [
            exclude(k)
            for k, v in PAIRS.items()
            if v["paper"] == paper and v["annotated"]
        ]
        for r in records:
            if r["paper"] != paper:
                continue
            k = r["segment"]
            assert not PAIRS[k]["annotated"] and k not in CATALOG
            with np.load(WEAK / f"{k}.npz", allow_pickle=False) as d:
                y, x, t = d["y"], d["x"], d["positive"]
                assert len(np.unique(y.astype(np.int64) * d["shape"][1] + x)) == len(y)
                assert (
                    np.all(y >= 0)
                    and np.all(x >= 0)
                    and np.all(y < d["shape"][0])
                    and np.all(x < d["shape"][1])
                )
                assert t.sum() == int(r["retained_ink"]) and (~t).sum() == int(
                    r["retained_blank"]
                )
                assert np.all(d["primary"][t] >= 217)
                assert np.all(d["secondary"][~t] < 45)
                xyz = pixel_locations(mesh(k, "fine"), y, x)
                assert np.all(valid(xyz))
                cloud = cells(xyz)
                nearest = cKDTree(np.vstack(base) * CELL).query(
                    cloud * CELL, k=1, workers=1
                )[0]
                assert nearest.min() >= LIMIT - 1e-6
                base.append(cloud)
    print("Weak proposal grids checked:", len(records))


def verify_model():
    meta = json.loads((OUT / "weights.json").read_text())
    assert all(PAIRS[k]["paper"] == "PHerc0814" for k in meta["training"])
    assert all(q["paper"] != "PHerc0814" for q in INDEX.values())
    u = np.maximum(np.median(meta["effects"], axis=0), 0) ** 2
    np.testing.assert_allclose(weights(), u / u.sum(), rtol=1e-6)
    print("Verified model order, disjoint papyri and weights")


def check_hashes():
    for name, expected in json.loads((ROOT / "checksums.json").read_text()).items():
        with (ROOT / name).open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != expected:
            raise ValueError("Hash mismatch for " + name)
    print("All tracked data hashes match")


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--geometry",
        action="store_true",
        help="Also test the weak label distances using downloaded meshes.",
    )
    opt = p.parse_args()
    verify_data()
    verify_model()
    if opt.geometry:
        verify_weak()
    else:
        check_hashes()
