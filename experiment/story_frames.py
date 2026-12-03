"""Extract two consecutive 5 Hz observations from the pinned public Genshin recording."""

from hashlib import sha256
from pathlib import Path
import sys
import tempfile
from urllib.request import Request, urlopen

import cv2


RECORDING = "006f44a9e078aaa3b81b84cfcabaf315"
URL = ("https://huggingface.co/datasets/LumineResearch/Lumine2-data/resolve/"
       "935e1050bd11cf45415c475a9ce89f73c232ef46/genshin/shards/part-00000.tar")
RANGES = [
    (1536, 2097152, "6b67052e3573d9e43a308ced1f056d3a08abc522f1156832605b29d4ef442c08"),
    (10387675213, 22934431, "8f3527ec8f673593904b56f483b285a34df3e39588b6a2065ed6534bd63f53df"),
]


def extract(destination):
    destination.mkdir(parents=True, exist_ok=True)
    # The MP4 in the tar starts at byte 1536. Its samples and index are far apart.
    with tempfile.TemporaryDirectory(dir=destination) as directory:
        path = Path(directory) / "recording.mp4"
        with path.open("wb") as file:
            for start, length, digest in RANGES:
                request = Request(f"{URL}?twoframeoffset={start}&length={length}",
                                  headers={"Range": f"bytes={start}-{start + length - 1}"})
                with urlopen(request, timeout=90) as response:
                    data = response.read(length + 1)
                    assert response.status == 206 and response.headers["Content-Range"] == (
                        f"bytes {start}-{start + length - 1}/12293662720")
                assert len(data) == length and sha256(data).hexdigest() == digest
                file.seek(start - 1536)
                file.write(data)
        video = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG)
        try:
            fps = video.get(cv2.CAP_PROP_FPS)
            assert 59 < fps < 61, fps
            for index in range(13):
                ok, frame = video.read()
                assert ok and frame.shape == (1080, 1920, 3), index
                if index in (0, 12):
                    out = destination / f"river-{index}.png"
                    assert cv2.imwrite(str(out), frame)
                    print(f"{RECORDING} frame {index} at {index / fps:.3f}s: {out.name}", flush=True)
        finally:
            video.release()


if __name__ == "__main__":
    extract(Path(sys.argv[1]))
