"""Score aligned Reader v3, Ink9um, Argus v3 and Reader v4 grayscale maps."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np

ROOT = Path(__file__).resolve().parent
ORDER = ("reader-v3", "ink9um", "argus-v3", "reader-v4")
CUTS = {"broad": 0.55, "review": 0.78, "strict": 0.825}
cv.setNumThreads(1)


def weights(path=ROOT / "results" / "weights.json"):
    m = json.loads(Path(path).read_text())
    w = np.array(m["weights"], np.float32)
    if (
        m["order"] != list(ORDER)
        or w.shape != (4,)
        or (w < 0).any()
        or not np.isclose(w.sum(), 1)
    ):
        raise ValueError("Invalid weights or model order")
    return w


def combine(images, w):
    if images.dtype != np.uint8 or images.ndim != 3 or images.shape[2] != 4:
        raise ValueError("Expected H × W × 4 uint8 scores")
    return images.astype(np.float32) @ w / 255


def write(folder, maps, w):
    if folder.exists() and any(folder.iterdir()):
        raise FileExistsError("Output must be empty")
    folder.mkdir(exist_ok=True, parents=True)
    score = combine(maps, w)
    products = {
        "score.tif": np.uint16(np.rint(score * 65535)),
        "disagreement.png": maps.max(-1) - maps.min(-1),
    }
    for name, level in CUTS.items():
        products[name + ".png"] = np.uint8(score >= level) * 255
    for filename, product in products.items():
        if not cv.imwrite(str(folder / filename), product):
            raise OSError(filename)
    (folder / "settings.json").write_text(
        json.dumps({"inputs": ORDER, "weights": w.tolist(), "cutoffs": CUTS}, indent=2)
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ORDER:
        p.add_argument("--" + k, required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    a = p.parse_args()
    paths = [getattr(a, k.replace("-", "_")) for k in ORDER]
    if len({q.resolve() for q in paths}) != 4:
        p.error("Use distinct input files")
    imgs = [cv.imread(str(q), -1) for q in paths]
    if any(v is None or v.dtype != np.uint8 or v.ndim != 2 for v in imgs):
        p.error("Each model must supply a single-channel uint8 score image")
    if len({v.shape for v in imgs}) != 1:
        p.error("Co-registered maps must have equal shapes")
    write(a.out, np.stack(imgs, -1), weights())


if __name__ == "__main__":
    main()
