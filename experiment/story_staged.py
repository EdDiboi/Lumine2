"""Compatibility entry point for the production server's layerwise checkpoint loader."""

import sys

from sash.apple_server import main


if __name__ == "__main__":
    main([*sys.argv[1:], "--checkpoint-loading", "layerwise"])
