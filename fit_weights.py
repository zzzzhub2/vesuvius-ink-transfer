"""Learn a 9 µm ranking function using only double-scan proposals from PHerc. 814."""

import json

import numpy as np

from align import MODELS, OUT, match, mesh, predictions, sample
from extend import PAIRS, WEAK
from release import CATALOG


def training_data(k):
    with np.load(WEAK / f"{k}.npz") as z:
        t = z["positive"]
        rng = np.random.default_rng(int(k))
        n = min(30000, int(t.sum()), int((~t).sum()))
        if n < 500:
            raise ValueError("Too few labels")
        selection = np.hstack(
            [rng.choice(np.flatnonzero(t == b), n, replace=False) for b in [0, 1]]
        )
        y, x = z["y"][selection], z["x"][selection]
        ytrue = t[selection]
    ref = CATALOG["20260226000000"]
    if PAIRS[k]["primary"] != ref["annotation_grid"]:
        raise ValueError("Different annotation frames")
    maps = predictions(k)
    xy, d = match(k, mesh(k, "fine"), mesh(k, "native"), y, x, {k: ref})
    ok = (
        (d >= 0)
        & (d <= 3)
        & (xy >= 0).all(1)
        & (xy < np.array(maps.shape[1::-1]) - 1).all(1)
    )

    if not ok.any():
        raise ValueError("No training observations")
    values = sample(maps.astype(np.float32) / 255, xy[ok])
    return values, ytrue[ok]


def train():
    train = sorted(
        k.stem for k in WEAK.glob("*.npz") if PAIRS[k.stem]["paper"] == "PHerc0814"
    )
    data = [training_data(k) for k in train]
    y = np.concatenate([t for _, t in data])
    differences = []
    for featureset, labels in data:
        fields = featureset.astype(np.float64)
        bright, blank = fields[labels], fields[~labels]
        scale = np.sqrt(0.5 * (bright.var(0) + blank.var(0)) + 0.0001)
        differences.append((bright.mean(0) - blank.mean(0)) / scale)
    contrast = np.maximum(0, np.median(differences, 0))
    if not np.any(contrast):
        raise ValueError("No model separates the two classes")
    weights = contrast**2 / (contrast**2).sum()
    print("contrast", contrast, "weights", weights, flush=True)
    (OUT / "weights.json").write_text(
        json.dumps(
            {
                "training": train,
                "order": list(MODELS),
                "examples": len(y),
                "effects": np.array(differences).tolist(),
                "weights": weights.tolist(),
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    train()
