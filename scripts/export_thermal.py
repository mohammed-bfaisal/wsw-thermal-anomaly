"""Build dist/thermal_vendor/: a self-contained, flat copy of the thermal code for wsw-rgb-thermal-fusion (E13).

    python scripts/export_thermal.py            # writes dist/thermal_vendor/ + VENDOR_MANIFEST.json
    python scripts/export_thermal.py --check    # exit 1 if dist/thermal_vendor differs from what the sources give

The consumer COPIES the folder (never imports this repo), e.g. to src/rgbthermal/_thermal/, and keeps a test that
re-hashes the files against VENDOR_MANIFEST.json to detect local drift. Fixes go upstream (this repo) first, then
the bundle is rebuilt and re-copied.

Transform: each module is copied byte-for-byte except its package-relative imports, which are flattened
(``from ..thermal.geometry import x`` -> ``from .geometry import x``). The script refuses to build if any module
imports something outside the bundle other than the standard library, NumPy, SciPy or PyYAML.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT / "src" / "thermalanomaly"
OUT = ROOT / "dist" / "thermal_vendor"

MODULES = {  # bundle file -> source file (relative to src/thermalanomaly)
    "geometry.py": "thermal/geometry.py",
    "artefacts.py": "thermal/artefacts.py",
    "subpixel.py": "sim/subpixel.py",
    "scenes.py": "sim/scenes.py",
    "background.py": "thermal/background.py",
    "components.py": "thermal/components.py",
    "track.py": "thermal/track.py",
    "autothresh.py": "thermal/autothresh.py",
    "detect.py": "thermal/detect.py",
    "regions.py": "metrics/regions.py",
    "curves.py": "metrics/curves.py",
    "readers.py": "io/readers.py",
    "container.py": "io/container.py",
    "satsim_dataset.py": "io/satsim_dataset.py",
}
ALLOWED_TOP = {"numpy", "scipy", "yaml", "__future__", "math", "time", "json", "dataclasses", "pathlib", "typing",
               "warnings", "hashlib"}
REL = re.compile(r"from \.\.?(?:(?:thermal|sim|io|metrics)\.)?(\w+) import")

INIT = '''"""thermal_vendor: E12 thermal code vendored from wsw-thermal-anomaly (see README.md, VENDOR_MANIFEST.json).

Do not edit these files in the consumer repo: fix upstream, rebuild with scripts/export_thermal.py, re-copy.
All results from the bundled simulator are SIMULATED; real-field performance is NOT MEASURED.
"""

from .detect import DEFAULT_CONFIG, CLASS_NAMES, Detector, DetectorConfig, FrameResult, Region, detect  # noqa: F401
from .geometry import SensorModel, frame_footprint_m, pixel_area_m2, pixel_size_nadir_m  # noqa: F401
from .readers import as_frame, as_frames, read_frames_csv, read_frames_npy, read_raw  # noqa: F401
from .container import FrameRecording, load_recording, save_recording  # noqa: F401
from .scenes import Fire, SceneConfig, make_scene, random_fire, simulate_sequence, world_to_pixel  # noqa: F401
from .subpixel import apparent_temperature_c, fraction_for_excess, min_detectable_area_m2  # noqa: F401
from .regions import aggregate, match_frame, score_sequence, truth_regions  # noqa: F401
from ._vendor_check import verify_manifest  # noqa: F401

__version__ = "{version}"
VENDORED_FROM = "wsw-thermal-anomaly@{commit}"
'''

CHECK = '''"""Drift check for the vendored copy: re-hash every file against VENDOR_MANIFEST.json."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


def verify_manifest(folder: str | Path | None = None) -> list[str]:
    """Return the list of files whose sha256 differs from the manifest (empty list = no drift)."""
    d = Path(folder) if folder else Path(__file__).resolve().parent
    man = json.loads((d / "VENDOR_MANIFEST.json").read_text())
    bad = []
    for name, info in man["files"].items():
        p = d / name
        if not p.exists() or hashlib.sha256(p.read_bytes()).hexdigest() != info["sha256"]:
            bad.append(name)
    return bad
'''

README = '''# thermal_vendor (from wsw-thermal-anomaly, Experiment 12)

Self-contained thermal code for the MLX90640 (32 x 24): sensor geometry and footprint, frame artefacts, sub-pixel
fire mixing, rice-field scene / frame simulator, the E12 detector (local background, hysteresis, 8-connected
components, persistence, three classes with reasons), region metrics and frame readers. Needs only NumPy and SciPy
(PyYAML only to read a YAML detector config). No import of wsw-thermal-anomaly or satsim.

Built from `wsw-thermal-anomaly@{commit}` (version {version}) by `scripts/export_thermal.py`.

## How the consumer (wsw-rgb-thermal-fusion) copies it

```powershell
Copy-Item -Recurse ..\\wsw-thermal-anomaly\\dist\\thermal_vendor src\\rgbthermal\\_thermal
```

Then import it as a sub-package (`from rgbthermal._thermal import Detector, simulate_sequence`) and keep a drift test:

```python
from rgbthermal._thermal import verify_manifest
def test_thermal_vendor_has_no_drift():
    assert verify_manifest() == []
```

Do not edit the copy: fix upstream in wsw-thermal-anomaly, run `python scripts/export_thermal.py`, commit, re-copy.

## Smoke test

```python
import numpy as np
from rgbthermal._thermal import Detector
f = 30 + np.random.default_rng(0).normal(0, 0.2, (24, 32)); f[8:10, 20:22] += 25
r = Detector().process(f, 0.0)
print([g.reason for g in r.regions])   # one burning_hotspot candidate
```

## Files

{table}

Honesty: everything the bundled simulator produces is SIMULATED; no real MLX90640 flight data exist (NOT MEASURED).
'''


def transform(src: str, name: str) -> str:
    out = REL.sub(lambda m: f"from .{m.group(1)} import", src)
    tree = ast.parse(out)
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            if node.level:
                if node.level != 1 or (node.module and f"{node.module}.py" not in MODULES):
                    raise SystemExit(f"{name}: relative import {'.' * node.level}{node.module} is not in the bundle")
            elif node.module.split(".")[0] not in ALLOWED_TOP:
                raise SystemExit(f"{name}: import from {node.module} is not allowed in the bundle")
        elif isinstance(node, ast.Import):
            for a in node.names:
                if a.name.split(".")[0] not in ALLOWED_TOP:
                    raise SystemExit(f"{name}: import {a.name} is not allowed in the bundle")
    return out


def git_commit() -> str:
    try:
        kw = {"creationflags": subprocess.CREATE_NO_WINDOW} if sys.platform == "win32" else {}
        sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, timeout=30,
                             **kw).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--", "src"], cwd=ROOT, capture_output=True,
                               text=True, timeout=30, **kw).stdout.strip()
        return sha + ("-dirty" if dirty else "")
    except Exception:  # noqa: BLE001
        return "unknown"


def build(out: Path = OUT, commit: str | None = None) -> dict:
    sys.path.insert(0, str(ROOT / "src"))
    from thermalanomaly import __version__

    commit = commit or git_commit()
    out.mkdir(parents=True, exist_ok=True)
    files = {}
    for dst, srcrel in MODULES.items():
        text = (PKG / srcrel).read_text(encoding="utf-8")
        (out / dst).write_bytes(transform(text, dst).encode("utf-8"))
    (out / "__init__.py").write_bytes(INIT.format(version=__version__, commit=commit).encode("utf-8"))
    (out / "_vendor_check.py").write_bytes(CHECK.encode("utf-8"))
    table = "\n".join(["| file | from |", "|---|---|"] +
                      [f"| `{d}` | `src/thermalanomaly/{s}` |" for d, s in MODULES.items()] +
                      ["| `__init__.py` | generated (exports) |", "| `_vendor_check.py` | generated (drift check) |"])
    (out / "README.md").write_bytes(README.format(version=__version__, commit=commit, table=table).encode("utf-8"))
    for p in sorted(out.iterdir()):
        if p.name == "VENDOR_MANIFEST.json" or p.is_dir():
            continue
        files[p.name] = {"sha256": hashlib.sha256(p.read_bytes()).hexdigest(), "bytes": p.stat().st_size,
                         "from": f"src/thermalanomaly/{MODULES[p.name]}" if p.name in MODULES else "generated"}
    man = {"schema": "thermal-vendor-v1", "name": "thermal_vendor", "version": __version__,
           "repo": "wsw-thermal-anomaly", "repo_commit": commit, "python": ">=3.11",
           "requires": ["numpy", "scipy", "PyYAML (optional, YAML config only)"],
           "consumer": "wsw-rgb-thermal-fusion -> src/rgbthermal/_thermal/", "files": files,
           "honesty": "simulator output is SIMULATED; real-field performance NOT MEASURED"}
    (out / "VENDOR_MANIFEST.json").write_text(json.dumps(man, indent=1, sort_keys=True) + "\n", encoding="utf-8",
                                              newline="\n")
    return man


def check(out: Path = OUT) -> list[str]:
    """Files whose content differs from a fresh transform of the current sources (ignores the commit stamp)."""
    bad = []
    for dst, srcrel in MODULES.items():
        want = transform((PKG / srcrel).read_text(encoding="utf-8"), dst).encode("utf-8")
        p = out / dst
        if not p.exists() or p.read_bytes().replace(b"\r\n", b"\n") != want.replace(b"\r\n", b"\n"):
            bad.append(dst)
    return bad


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    if a.check:
        bad = check(Path(a.out))
        print("bundle up to date" if not bad else f"bundle out of date: {bad}")
        return 1 if bad else 0
    man = build(Path(a.out))
    print(f"wrote {len(man['files'])} files to {a.out} (from {man['repo_commit']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
