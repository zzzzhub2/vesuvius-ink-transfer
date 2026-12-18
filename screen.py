"""Reproduce the preselection of unannotated surface pairs without reading any text."""

from align import OUT, table
from extend import PAIRS, images


def select():
    rows = []
    for k, s in PAIRS.items():
        if s["annotated"]:
            continue
        a, b = images(k)
        n = int(((a > 175) & (b > 130)).sum())
        rows.append(
            {
                "segment": k,
                "paper": s["paper"],
                "w": a.shape[1],
                "h": a.shape[0],
                "screen": n,
                "selected": False,
            }
        )
    for paper in ["PHerc0139", "PHerc0814"]:
        eligible = [
            r for r in rows if r["paper"] == paper and r["w"] * r["h"] <= 30000000
        ]
        for r in sorted(eligible, key=lambda r: -r["screen"])[:4]:
            r["selected"] = True
    table(OUT / "pairs.csv", rows)


if __name__ == "__main__":
    select()
