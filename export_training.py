"""Convert ink labels to Zarr v2 without assigning unobserved cells to background."""

import argparse
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent


def arrays(path, allow_unspecified=False):
    with np.load(path, allow_pickle=False) as a:
        if "split" in a:
            n = a["count"]
            codes = a["split"]
            train = (codes == 1) | ((codes == 4) & allow_unspecified)
            return {
                "target": a["hits"].astype(np.float32) / np.maximum(n, 1),
                "count": n,
                "valid_ct": a["active"].astype(np.uint8),
                "split": codes,
                "train": train.astype(np.uint8),
                "validation": (codes == 2).astype(np.uint8),
            }
        shape = tuple(a["shape"])
        if len(shape) != 2 or min(shape) <= 0 or np.prod(shape) > 35000000:
            raise ValueError("Unexpected weak label grid")
        label = np.zeros(shape, dtype=np.uint8)
        label[a["y"], a["x"]] = np.where(a["positive"], 2, 1)
        return {"weak_class": label}


def export(path, dest, allow_unspecified=False):
    import zarr

    if dest.exists():
        raise FileExistsError(dest)
    fields = arrays(path, allow_unspecified)
    group = zarr.open_group(str(dest), mode="w")
    group.attrs.update(
        segment=path.stem,
        axes=["y", "x"],
        kind="weak" if "weak_class" in fields else "transferred",
    )
    for key, a in fields.items():
        group.create_dataset(key, data=a, chunks=(256, 256), overwrite=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("file", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument(
        "--allow-unspecified",
        action="store_true",
        help="Include split code 4 after assigning the object to training.",
    )
    a = p.parse_args()
    export(a.file, a.out, a.allow_unspecified)
