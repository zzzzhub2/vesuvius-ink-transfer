"""Count binary predictions and summarize the precision-recall curve by tied score."""

import numpy as np


def metrics(y, yes):
    tp = int(np.count_nonzero(y & yes))
    fg = int(yes.sum())
    gt = int(y.sum())
    return {
        "n": len(y),
        "ink": gt,
        "selected": fg,
        "hits": tp,
        "precision": tp / max(1, fg),
        "recall": tp / max(1, gt),
        "f1": 2 * tp / max(1, gt + fg),
    }


def ranking(t, score):
    # Resolve ties as a group. Recall at a target precision describes a test curve.
    perm = np.argsort(-score.astype(np.float64), kind="stable")
    s = score[perm]
    stops = np.r_[np.flatnonzero(s[:-1] != s[1:]), len(s) - 1]
    tp = t[perm].cumsum()[stops]
    p = tp / (stops + 1)
    r = tp / t.sum()
    answer = {
        "ap": float(np.sum(np.diff(np.r_[0, r]) * p)),
        "best_f1": float((2 * tp / (t.sum() + stops + 1)).max()),
    }
    for level in [0.90, 0.95]:
        answer[f"recall_at_{round(level * 100)}"] = float(r[p >= level].max(initial=0))
    return answer
