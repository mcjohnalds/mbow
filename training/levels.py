import argparse
from pathlib import Path

from .export import encode


def export_levels(easy, medium):
    weights = encode(easy, standalone=True) + encode(medium, standalone=True)
    Path("web/levels.bin").write_bytes(weights)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Set Easy and Medium from two checkpoints."
    )
    parser.add_argument("easy", type=Path)
    parser.add_argument("medium", type=Path)
    args = parser.parse_args()
    export_levels(args.easy, args.medium)
