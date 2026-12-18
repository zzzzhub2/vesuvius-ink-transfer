"""Compare the 814 ranking rule with four models on exactly the same locations."""

import numpy as np

from align import INDEX, MODELS, OUT, predictions, sample, table
from metrics import metrics, ranking
from ranker import CUTS, combine, weights


def main():
    rows = []
    curves = []
    blocks = []
    w = weights()
    for tag in INDEX:
        data = np.load(OUT / f"{tag}_points.npz")
        xy = data["xy"]
        t = data["target"]
        maps = predictions(tag)
        z = combine(maps, w)
        ix, iy = np.rint(xy).astype(int).T
        direct = z[iy, ix]
        references = maps[iy, ix]
        preds = {name: direct >= level for name, level in CUTS.items()}
        preds["core_3votes"] = (references >= 189).sum(1) >= 3
        preds["argus_90"] = references[:, 2] >= 230
        for i, name in enumerate(MODELS):
            preds[name + "_50"] = references[:, i] >= 128
        preds["mean_50"] = references.mean(1) >= 127.5
        preds["weighted_50"] = direct >= 0.5
        fields = maps.astype(np.float32) / 255
        scores = {name: sample(fields[:, :, i], xy) for i, name in enumerate(MODELS)}
        scores["mean"] = sample(fields.mean(2), xy)
        scores["weighted"] = sample(z, xy)
        blocks.append((tag, t, preds, scores, data["validation"]))
    for tag in list(INDEX) + ["pooled"]:
        subset = [x for x in blocks if x[0] == tag or tag == "pooled"]
        flags = np.concatenate([a[4] for a in subset])
        truth = np.concatenate([a[1] for a in subset])
        for group, take in [("all", np.ones_like(truth, bool)), ("validation", flags)]:
            for name in subset[0][2]:
                pred = np.concatenate([s[2][name] for s in subset])
                rows.append(
                    dict(
                        segment=tag,
                        group=group,
                        method=name,
                        **metrics(truth[take], pred[take]),
                    )
                )
            for name in subset[0][3]:
                s = np.concatenate([a[3][name] for a in subset])
                curves.append(
                    dict(
                        segment=tag,
                        group=group,
                        method=name,
                        **ranking(truth[take], s[take]),
                    )
                )
    table(OUT / "thresholds.csv", rows)
    table(OUT / "curves.csv", curves)


if __name__ == "__main__":
    main()
