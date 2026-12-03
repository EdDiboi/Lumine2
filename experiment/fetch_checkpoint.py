"""Download and verify the training release used by the full-checkpoint Metal trial."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
from http.client import HTTPException
from pathlib import Path
from tempfile import TemporaryDirectory
import time
from urllib.request import Request, urlopen


REVISION = "6bad6ea536dd9464fdc27b0953f494fe3b519bbb"
ORIGINAL_REVISION = "64536d015fde3c5b519b05b314ada4c64beb646f"
FILES = {
    "chat_template.jinja": (8106, "94fea52db560f12bce75812ffbf73e6bcf2d98fa8292a80e5d02e96009505319"),
    "config.json": (2855, "da9de13c95ae0801622c5770360de5f1bd2c0f8f2bc26520b387929383b67297"),
    "model.safetensors.index.json": (70357, "d5c7fee99574e9a05f901282aee04fc4fc3dccf094a659df48c6b8e9f39109c3"),
    "preprocessor_config.json": (390, "27225450ac9c6529872ee1924fcb0962ff5634834f817040f444118116f4e516"),
    "processor_config.json": (1191, "d89ef49ce9cd37fbf510158e13c1ef063d9286411c1ec9049932dbe0487143b1"),
    "tokenizer.json": (19990286, "bd6aa6dce11e0844755bdf84cc448b2e8eeb54c605e6b22eaceb565aacf96524"),
    "tokenizer_config.json": (1313, "df0d1e26054a02449c6d340836f1893e9f4a06ae192d9afc722ec67e8fc77876"),
    "model-00001-of-00004.safetensors": (4911674496, "5c72afcd27ef84de52596957dd33e24784a343d73e89608b485e69f84a0dd788"),
    "model-00002-of-00004.safetensors": (4954211152, "f6352cf90f5b0c13431f90b6000fed25b4b148836cdf6cc6c34b9688bf6d5087"),
    "model-00003-of-00004.safetensors": (4988356912, "27be65bf82537f21b2d19d0afc5b5019d54739c43bd4ccbe49c7c38d8634d55f"),
    "model-00004-of-00004.safetensors": (4452061304, "6ce3eb4ae6640c6f6bf4768b029117c2e93d2f247753acb29adf9fec2cdc00d7"),
}
ORIGINAL_SHARDS = {
    "model-00001-of-00004.safetensors": (4911674496, "b31664ea80b74bef833009a542d0a29508d7126d60023ed552eb2edb4c568432"),
    "model-00002-of-00004.safetensors": (4954211152, "4ee9f9620faca49f55dca2c1d8ddba381564a1551e3cecebfa9136aa1777f7f9"),
    "model-00003-of-00004.safetensors": (4988356912, "f4d09e8feb6b9f48ea31aeb772d75243fba04efea0806b6e2b3b42b676ee2a84"),
    "model-00004-of-00004.safetensors": (4452061304, "96aade7bae4b664e662381a864336acf11cac2d7af452966e51ffdde3ff4c328"),
}
CHUNK = 64 * 1024**2


def fetch_range(base, name, output, first, stop, size):
    url = base + name
    headers = {"Accept-Encoding": "identity"}
    partial = stop - first != size
    if partial:
        url += f"?part={first}-{stop - 1}"
        headers["Range"] = f"bytes={first}-{stop - 1}"
    for attempt in range(5):
        try:
            with urlopen(Request(url, headers=headers), timeout=45) as response, output.open("r+b") as file:
                if partial and (response.status != 206 or response.headers.get("Content-Range") != f"bytes {first}-{stop - 1}/{size}"):
                    raise OSError(f"Unexpected range response for {name} at {first}")
                file.seek(first)
                remaining = stop - first
                while remaining:
                    block = response.read(min(remaining, 1024**2))
                    if not block:
                        raise EOFError(f"Incomplete range for {name} at {stop - remaining}")
                    file.write(block)
                    remaining -= len(block)
                if response.read(1):
                    raise OSError(f"Excess response data for {name} at {first}")
                return
        except (OSError, EOFError, HTTPException) as error:
            if attempt == 4:
                raise
            print(f"Retrying {name} at {first}: {type(error).__name__}", flush=True)
            time.sleep(2**attempt)


def verified(path, size, digest):
    if not path.exists() or path.stat().st_size != size:
        return False
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest() == digest


def download(destination, original=False):
    destination.mkdir(parents=True, exist_ok=True)
    repo, revision = ("Lumine2", ORIGINAL_REVISION) if original else ("Lumine2-EN", REVISION)
    base = f"https://huggingface.co/LumineResearch/{repo}/resolve/{revision}/"
    files = FILES | ORIGINAL_SHARDS if original else FILES
    print(f"Downloading LumineResearch/{repo} revision {revision}", flush=True)
    with TemporaryDirectory(dir=destination) as temporary, ThreadPoolExecutor(max_workers=8) as pool:
        for name, (size, digest) in files.items():
            path = destination / name
            if not verified(path, size, digest):
                staging = Path(temporary) / name
                with staging.open("wb") as target:
                    target.truncate(size)
                jobs = [pool.submit(fetch_range, base, name, staging, first, min(first + CHUNK, size), size)
                        for first in range(0, size, CHUNK)]
                for count, job in enumerate(as_completed(jobs), 1):
                    job.result()
                    if count % 16 == 0:
                        print(f"{name}: {count}/{len(jobs)} ranges", flush=True)
                if not verified(staging, size, digest):
                    raise ValueError(f"Size or SHA-256 mismatch for {name}")
                staging.replace(path)
            print(f"Verified {name} ({size} bytes), SHA-256 {digest}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--original", action="store_true", help="Use the original Lumine2 checkpoint")
    args = parser.parse_args()
    download(args.destination, args.original)
