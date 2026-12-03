"""Start the same Apple server using mlx-vlm's supported per-layer load observer."""

import json
from unittest.mock import patch

import mlx_vlm
from sash.apple_server import main


def progress(snapshot):
    print("BF16 loader", json.dumps(snapshot), flush=True)


if __name__ == "__main__":
    load_model = mlx_vlm.load

    def load_with_progress(*args, **kwargs):
        return load_model(*args, progress_callback=progress, **kwargs)

    with patch.object(mlx_vlm, "load", load_with_progress):
        main()
