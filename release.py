"""Build lower-resolution ink supervision in the target surface CT frame."""

import argparse
import json

import numpy as np

from align import OUT, ROOT, boolean, match, mesh, pixel_locations, transform
from labelio import table
from transfer import raster, read_volume

CATALOG = json.loads((ROOT / "complete_layers.json").read_text())
FOLDER = ROOT / "dataset"


def compare(fine, native, y, x, shape, accepted, grid, mat):
    """Check positional error at the continuous mapping and at discretized centers."""
    h, w = grid
    stats = []
    for start in range(0, len(accepted), 50000):
        ix = accepted[start : start + 50000]
        yy, xx = y[ix], x[ix]
        actual = transform(pixel_locations(fine, yy, xx), mat)
        naive = (np.stack((xx, yy), axis=1) + 0.5) * np.array([w, h]) / np.array(
            shape[::-1]
        ) - 0.5
        expected = pixel_locations(native, naive[:, 1], naive[:, 0])
        ok = (expected >= 0).all(1)
        stats.append(np.where(ok, np.linalg.norm(expected - actual, axis=1), np.nan))
    return np.concatenate(stats)


def prepare(tag):
    info = CATALOG[tag]
    volume = read_volume(tag)
    active = volume.max(0) > 0
    shape = active.shape
    fine = mesh(tag, "fine")
    native = mesh(tag, "native")
    sup = boolean(tag, "supervision")
    for m, size in [(fine, sup.shape), (native, shape)]:
        if np.max(abs(np.array(m.shape[:2]) * 2.5 - size)) > 1:
            raise ValueError(f"Mesh mismatch for {tag}")
    y, x = np.nonzero(sup)
    truth = boolean(tag, "inklabels")[y, x]
    has_val = "validation" in info["label_info"]["arrays"]
    flags = boolean(tag, "validation")[y, x] if has_val else np.zeros(len(y), bool)
    xy, d = match(tag, fine, native, y, x, CATALOG)
    h, w = shape
    within = (d >= 0) & (d <= 3) & (xy >= 0).all(1) & (xy < [w - 1, h - 1]).all(1)
    keep = np.flatnonzero(within)
    rc = np.rint(xy[keep]).astype(int)[:, ::-1]
    keep = keep[active[tuple(rc.T)]]
    if not keep.size:
        raise ValueError(f"No alignment for {tag}")
    naive = compare(fine, native, y, x, sup.shape, keep, shape, info["affine"])
    joint = np.isfinite(naive)
    t, count = raster(shape, xy[keep], truth[keep])
    vf, _ = raster(shape, xy[keep], flags[keep])
    val = np.rint(vf * count).astype(np.uint16)
    hits = np.rint(t * count).astype(np.uint16)
    support = (count >= 6) & active
    split = np.zeros(shape, np.uint8)
    if has_val:
        split[support & (val == 0)] = 1
        split[support & (val == count)] = 2
        split[support & (val > 0) & (val < count)] = 3
    else:
        split[support] = 4
    if not joint.any():
        raise ValueError(f"No comparable coordinates in {tag}")
    if np.any(hits > count) or np.any(val > count) or np.any((count > 0) & ~active):
        raise ValueError("Mask error")
    FOLDER.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(
        FOLDER / f"{tag}.npz",
        count=count,
        hits=hits,
        validation=val,
        split=split,
        active=active,
    )
    residual = d[keep][joint].astype(float)
    baseline = naive[joint]
    return {
        "paper": info["paper"],
        "segment": tag,
        "volume": info["volume"],
        "height": h,
        "width": w,
        "source": len(y),
        "projected": int(within.sum()),
        "used": len(keep),
        "nodes": int(support.sum()),
        "ink": int((support & (t >= 0.5)).sum()),
        "unflagged": int((split == 1).sum()),
        "validation": int((split == 2).sum()),
        "mixed": int((split == 3).sum()),
        "unspecified": int((split == 4).sum()),
        "comparison_n": int(joint.sum()),
        "resize_median_um": float(np.median(baseline) * info["voxel"]),
        "mapped_median_um": float(np.median(residual) * info["voxel"]),
        "reduced_error": int((residual < baseline).sum()),
        "within_3_resize": int((baseline <= 3).sum()),
        "within_3_transfer": int((residual <= 3).sum()),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--segment", choices=sorted(CATALOG))
    args = p.parse_args()
    rows = []
    for k in [args.segment] if args.segment else CATALOG:
        row = prepare(k)
        rows.append(row)
        print(
            k,
            row["nodes"],
            round(row["resize_median_um"], 2),
            round(row["mapped_median_um"], 2),
            flush=True,
        )
        table(OUT / ("data.csv" if not args.segment else f"data_{k}.csv"), rows)


if __name__ == "__main__":
    main()
