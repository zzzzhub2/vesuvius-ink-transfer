"""Leave out each surface in turn, without refitting the PHerc. 814 weights."""

import numpy as np

from align import INDEX, OUT, predictions, sample, table
from metrics import ranking
from ranker import combine, weights


def run():
    data = {}
    w = weights()
    for k in INDEX:
        a = np.load(OUT / f"{k}_points.npz")
        xy = a["xy"]
        maps = predictions(k)
        z = maps.astype(np.float32) / 255
        data[k] = (
            a["target"],
            sample(z[:, :, 2], xy),
            sample(z.mean(2), xy),
            sample(combine(maps, w), xy),
        )
    rows = []
    for omit in list(INDEX) + ["PHerc0841", "PHerc0009B"]:
        keep = [v for k, v in data.items() if k != omit and INDEX[k]["paper"] != omit]
        t, argus, mean, weighted = [np.concatenate(q) for q in zip(*keep, strict=True)]
        x, y, z = [ranking(t, s)["ap"] for s in [argus, mean, weighted]]
        rows.append(
            {
                "omitted": omit,
                "n": len(t),
                "argus": x,
                "uniform": y,
                "weighted": z,
                "delta_argus": z - x,
                "delta_uniform": z - y,
            }
        )
    table(OUT / "sensitivity.csv", rows)


if __name__ == "__main__":
    run()
