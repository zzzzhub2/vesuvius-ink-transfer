"""Match transferred annotations and model outputs through native 3D geometry."""

import json

import cv2 as cv
import numpy as np

from labelio import OUT, ROOT, SOURCE, mask, table
from surface import project, valid

INDEX = json.loads((ROOT / "surfaces.json").read_text())
MODELS = ("reader-v3", "ink9um", "argus-v3", "reader-v4")
STEP = 20
STRIDE = 8


def mesh(tag, level):
    m = json.loads((SOURCE / f"{tag}_{level}_meta.json").read_text())
    if not np.allclose(m["scale"], 1 / STEP):
        raise ValueError("Mesh spacing differs from this release")
    return np.stack(
        [cv.imread(str(SOURCE / f"{tag}_{level}_{axis}.tif"), -1) for axis in "xyz"], -1
    ).astype(np.float64)


def transform(points, matrix):
    ok = valid(points)
    mat = np.asarray(matrix)
    z = points @ mat[:, :3].T + mat[:, 3]
    z[~ok] = -1
    return z


def pixel_locations(grid, y, x):
    """Interpolate each image pixel at its center. Reject broken or incomplete cells."""
    r, c = (np.array([y, x], dtype=np.float64) + 0.5) * STRIDE / STEP
    i, j = r.astype(int), c.astype(int)
    ok = (i >= 0) & (j >= 0) & (i + 1 < grid.shape[0]) & (j + 1 < grid.shape[1])
    i = np.clip(i, 0, grid.shape[0] - 2)
    j = np.clip(j, 0, grid.shape[1] - 2)
    u, v = (c - j)[:, None], (r - i)[:, None]
    a, b, d, e = grid[i, j], grid[i, j + 1], grid[i + 1, j], grid[i + 1, j + 1]
    for point in (a, b, d, e):
        ok &= valid(point) & (np.linalg.norm(a - point, axis=1) < 3 * STEP)
    loc = (1 - v) * ((1 - u) * a + u * b) + v * ((1 - u) * d + u * e)
    loc[~ok] = -1
    return loc


def sample(images, xy):
    """Bilinear sampling in bounded blocks with no off-image extrapolation."""
    chunks = []
    for start in range(0, len(xy), 24000):
        grid = xy[start : start + 24000].astype(np.float32).reshape(-1, 1, 2)
        chunks.append(cv.remap(images, grid, None, cv.INTER_LINEAR)[:, 0])
    return np.concatenate(chunks, axis=0)


def match(tag, fine, native, y, x, catalog=INDEX):
    xyz = pixel_locations(fine, y, x)
    mapped = transform(xyz, catalog[tag]["affine"])
    result = project(native, mapped[:, None, :])[:, 0, :]
    xy = result[:, :2] * (STEP / STRIDE) - 0.5
    return xy, result[:, 2]


def predictions(tag):
    models = [cv.imread(str(SOURCE / f"{tag}_{name}.jpg"), 0) for name in MODELS]
    if any(im is None for im in models):
        raise FileNotFoundError(tag)
    return np.stack(models, -1)


def boolean(tag, name):
    im = mask(tag, name)
    if im.max() != 255:
        raise ValueError("Unexpected annotation scale")
    return im > 127


def build(tag):
    v = boolean(tag, "supervision")
    truth = boolean(tag, "inklabels")
    val = boolean(tag, "validation")
    if not v.shape == truth.shape == val.shape:
        raise ValueError("Unequal labels")
    maps = predictions(tag)
    native = mesh(tag, "native")
    fine = mesh(tag, "fine")
    for z, shape in [(native, maps.shape[:2]), (fine, v.shape)]:
        if np.max(np.abs(np.array(z.shape[:2]) * STEP / STRIDE - shape)) > 1:
            raise ValueError("Unexpected image scale")
    y, x = np.nonzero(v)
    xy, dist = match(tag, fine, native, y, x)
    accepted = (
        (dist >= 0)
        & (dist <= 3)
        & (xy >= 0).all(1)
        & (xy < np.array(maps.shape[1::-1]) - 1).all(1)
    )
    xy = xy[accepted]
    dist = dist[accepted]
    y, x = y[accepted], x[accepted]
    naive = (np.stack([x, y], 1) + 0.5) * np.array(maps.shape[1::-1]) / np.array(
        v.shape[::-1]
    ) - 0.5
    diff = np.linalg.norm(xy - naive, axis=1)
    np.savez(
        OUT / f"{tag}_points.npz",
        y=y.astype(np.int32),
        x=x.astype(np.int32),
        shape=v.shape,
        target=truth[y, x],
        validation=val[y, x],
        residual=dist,
        xy=xy,
        score=sample(maps, xy),
        naive=sample(maps, naive),
    )
    return {
        "tag": tag,
        "paper": INDEX[tag]["paper"],
        "available": int(v.sum()),
        "matched": len(y),
        "validation": int(val[y, x].sum()),
        "ink": int(truth[y, x].sum()),
        "median_residual_vox": float(np.median(dist)),
        "p95_residual_vox": float(np.quantile(dist, 0.95)),
        "median_resize_distance_px": float(np.median(diff)),
        "p95_resize_distance_px": float(np.quantile(diff, 0.95)),
    }


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    report = []
    for key in INDEX:
        row = build(key)
        report.append(row)
        print(row, flush=True)
        table(OUT / "geometry.csv", report)
