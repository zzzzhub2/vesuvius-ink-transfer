"""Recreate all results from pinned files. Run in a disposable copy of this project."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def run(*args):
    env = {
        **os.environ,
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
    }
    subprocess.run([sys.executable, "-u", *args], check=True, cwd=HERE, env=env)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--fetch", action="store_true", help="Download missing files from public S3"
    )
    args = parser.parse_args()
    run("collect.py", "inputs.json", *(["--fetch"] if args.fetch else []))
    for name in (
        "align",
        "release",
        "roundtrip",
        "screen",
        "extend",
        "fit_weights",
        "score",
        "sensitivity",
    ):
        print("Running", name, flush=True)
        run(name + ".py")
    run("verify.py", "--geometry")
