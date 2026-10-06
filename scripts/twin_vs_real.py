"""Appendix T6: compare a TWIN recording with a REAL one (same recorder): quantity | twin | real | ratio | verdict.

    python scripts/twin_vs_real.py data/golden_e12 <real_dataset_dir_or_npz>

Either argument may be a satsim dataset directory (thermal.npz) or an NPZ made by ``save_recording``. A missing
real recording prints NOT MEASURED in the real column (that is the state until hardware day).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from thermalanomaly.io.container import load_recording  # noqa: E402
from thermalanomaly.io.satsim_dataset import read_dataset  # noqa: E402
from thermalanomaly.thermal.detect import Detector  # noqa: E402

NM = "NOT MEASURED"


def load(p: str | None):
    if not p or not Path(p).exists():
        return None
    return read_dataset(p) if Path(p).is_dir() else load_recording(p)


def stats(rec) -> dict[str, float]:
    f = rec.frames
    d = np.diff(f, axis=0)
    det = Detector(source=rec.source)
    res = [det.process(x, t) for x, t in zip(f, rec.t)]
    return {
        "frame mean (C)": float(f.mean()),
        "max reading (C)": float(f.max()),
        "temporal noise, robust (K)": float(1.4826 * np.median(np.abs(d - np.median(d))) / np.sqrt(2)) if len(f) > 1
        else float("nan"),
        "spatial std (K)": float(np.median([x.std() for x in f])),
        "subpage offset |median| (K)": float(np.median([abs(r.chess_offset_c) for r in res])),
        "detector sigma (K)": float(np.median([r.sigma_c for r in res])),
        "regions per frame": float(np.mean([len(r.regions) for r in res])),
        "alarms per frame": float(np.mean([len(r.alarms) for r in res])),
        "frame period (s)": float(np.median(np.diff(rec.t))) if len(rec) > 1 else float("nan"),
    }


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if not argv:
        print(__doc__)
        return 2
    twin, real = load(argv[0]), load(argv[1] if len(argv) > 1 else None)
    if twin is None:
        print(f"twin recording {argv[0]} not found")
        return 2
    ts = stats(twin)
    rs = stats(real) if real is not None else {}
    print(f"twin: {argv[0]} [{twin.source}]   real: {argv[1] if len(argv) > 1 else '-'} "
          f"[{real.source if real is not None else NM}]")
    print("| quantity | twin | real | ratio | verdict |")
    print("|---|---|---|---|---|")
    for k, v in ts.items():
        if k in rs:
            r = rs[k]
            ratio = r / v if v else float("nan")
            verdict = "close" if np.isfinite(ratio) and 0.67 <= ratio <= 1.5 else "DIFFERS: recalibrate twin"
            print(f"| {k} | {v:.3g} | {r:.3g} | {ratio:.2f} | {verdict} |")
        else:
            print(f"| {k} | {v:.3g} | {NM} | {NM} | {NM} |")
    return 0


if __name__ == "__main__":
    sys.exit(main())
