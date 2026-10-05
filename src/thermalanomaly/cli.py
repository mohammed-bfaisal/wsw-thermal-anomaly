"""Command line: ``thermalanomaly run --source {synthetic,satsim[:mode],npz:<path>,dataset:<dir>} --out reports/e12``.

    thermalanomaly run --source synthetic --out reports/e12/run_synthetic
    thermalanomaly run --source dataset:data/golden_e12 --out reports/e12/run_golden
    thermalanomaly run --source synthetic --demo          # live demo: ASCII anomaly map per frame at 2 Hz
    thermalanomaly profile                                # ms per frame on this PC (Pi 5: NOT MEASURED)
"""

from __future__ import annotations

import argparse
import json
import sys

from . import __version__


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="thermalanomaly", description="E12 MLX90640 thermal anomaly detection")
    p.add_argument("--version", action="version", version=f"thermalanomaly {__version__}")
    sub = p.add_subparsers(dest="cmd")
    r = sub.add_parser("run", help="detect anomalies in frames from a source")
    r.add_argument("--source", default="synthetic",
                   help="synthetic | npz:<path> | dataset:<dir> | satsim[:i2c-tcp|frames|site]")
    r.add_argument("--out", default="reports/e12/run", help="output folder (summary.json, anomaly_map.png)")
    r.add_argument("--config", default=None, help="detector YAML (default: built-in defaults = config/detector.yaml)")
    r.add_argument("--frames", type=int, default=20, help="frames for synthetic / satsim sources")
    r.add_argument("--seed", type=int, default=1)
    r.add_argument("--alt", type=float, default=None, help="altitude AGL m (overrides the recording's)")
    r.add_argument("--demo", action="store_true", help="real-time demo: print the anomaly map per frame, paced")
    r.add_argument("--refresh-hz", type=float, default=None, help="pacing for --demo (default: recording rate)")
    r.add_argument("--no-plot", action="store_true")
    pr = sub.add_parser("profile", help="detector ms per frame on this machine")
    pr.add_argument("--frames", type=int, default=200)
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.cmd:
        parser.print_help()
        return 0
    from . import pipeline

    if args.cmd == "profile":
        print(json.dumps(pipeline.profile(args.frames), indent=1))
        return 0
    try:
        rec = pipeline.load_source(args.source, n_frames=args.frames, seed=args.seed,
                                   alt_m=args.alt if args.alt is not None else 40.0)
    except (RuntimeError, OSError, ValueError) as e:
        print(f"cannot open source {args.source!r}: {e}", file=sys.stderr)
        return 2
    clock = None
    if args.demo:
        from .clock import WallClock

        clock = WallClock()
    s = pipeline.run(rec, args.out, config=args.config, demo=args.demo, clock=clock, refresh_hz=args.refresh_hz,
                     plot=not args.no_plot, alt_m=args.alt)
    ms = s["ms_per_frame"]
    print(f"[{s['source']}] {s['frames']} frames, first alarm frame {s['first_alarm_frame']} "
          f"({s['first_alarm_after_s']} s after the first frame), detector {ms['median']:.1f} ms/frame median "
          f"(this PC; Pi 5 NOT MEASURED) -> {args.out}")
    print(s["honesty"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
