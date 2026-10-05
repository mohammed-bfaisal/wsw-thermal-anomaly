"""Command line: ``thermalanomaly run --source {synthetic,satsim,npz:<path>} --out reports/e12`` (filled in 12.10)."""

from __future__ import annotations

import argparse
import sys

from . import __version__


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="thermalanomaly", description="E12 MLX90640 thermal anomaly detection")
    p.add_argument("--version", action="version", version=f"thermalanomaly {__version__}")
    p.add_subparsers(dest="cmd")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not args.cmd:
        build_parser().print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
