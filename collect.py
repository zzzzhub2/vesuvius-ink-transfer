"""Retrieve only named public scan products and verify file identity."""

import argparse
import hashlib
import json
import time
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import urlsplit

import requests


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def collect(plan, destination, fetch):
    entries = json.loads(plan.read_text(encoding="utf8"))
    destination.mkdir(exist_ok=True)
    session = requests.Session()
    for row in entries:
        name = row["file"]
        url = urlsplit(row["url"])
        if (
            url.scheme != "https"
            or url.netloc
            not in {
                "huggingface.co",
                "vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com",
            }
            or Path(name).name != name
            or name in ("", ".", "..")
        ):
            raise ValueError("Unexpected source")
        path = destination / name
        if not path.exists():
            if not fetch:
                raise FileNotFoundError(name)
            for attempt in range(3):
                temp = None
                try:
                    with session.get(row["url"], timeout=(15, 80), stream=True) as r:
                        r.raise_for_status()
                        with NamedTemporaryFile(dir=destination, delete=False) as f:
                            temp = Path(f.name)
                            for data in r.iter_content(1024 * 512):
                                f.write(data)
                                if f.tell() > row.get("bytes", 50000000):
                                    raise ValueError(name)
                    if temp.stat().st_size != row.get("bytes", temp.stat().st_size):
                        raise ValueError(name)
                    if "sha256" in row and digest(temp) != row["sha256"]:
                        raise ValueError(name)
                    temp.rename(path)
                    break
                except requests.RequestException as exc:
                    if attempt == 2:
                        raise RuntimeError(f"{name} {type(exc).__name__}") from None
                    time.sleep(1 + attempt * 3)
                finally:
                    if temp is not None:
                        temp.unlink(missing_ok=True)
        actual = digest(path)
        if row.get("sha256", actual) != actual or path.stat().st_size != row.get(
            "bytes", path.stat().st_size
        ):
            raise ValueError(name)
        row.update(sha256=actual, bytes=path.stat().st_size)
        print(name, path.stat().st_size, flush=True)
    if fetch:
        (destination / (plan.stem + "-verified.json")).write_text(
            json.dumps(entries, indent=2), encoding="utf8"
        )
    print(len(entries), "files checked.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("plan", type=Path)
    p.add_argument("--fetch", action="store_true")
    p.add_argument("--raw", type=Path, default=Path("raw"))
    opt = p.parse_args()
    collect(opt.plan, opt.raw, opt.fetch)
