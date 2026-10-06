"""12.12 vendor bundle: up to date with the sources, manifest hashes match, and it runs in isolation.

The isolation test copies dist/thermal_vendor/ into a temporary directory under a different package name and runs a
detect-on-synthetic-frames smoke test in a clean interpreter (``-I``: no PYTHONPATH, no user site, cwd = temp dir)
with an import hook that makes any import of ``thermalanomaly`` or ``satsim*`` fail, so the bundle cannot lean on
this repo.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / "dist" / "thermal_vendor"


def _load_export():
    spec = importlib.util.spec_from_file_location("export_thermal", ROOT / "scripts" / "export_thermal.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_bundle_matches_sources():
    assert BUNDLE.is_dir(), "run: python scripts/export_thermal.py"
    assert _load_export().check(BUNDLE) == [], "bundle out of date: run python scripts/export_thermal.py"


def test_manifest_hashes_and_fields():
    man = json.loads((BUNDLE / "VENDOR_MANIFEST.json").read_text(encoding="utf-8"))
    for k in ("version", "repo_commit", "files", "requires"):
        assert man[k]
    on_disk = {p.name for p in BUNDLE.iterdir() if p.is_file() and p.name != "VENDOR_MANIFEST.json"}
    assert set(man["files"]) == on_disk
    for name, info in man["files"].items():
        assert hashlib.sha256((BUNDLE / name).read_bytes()).hexdigest() == info["sha256"], name


def test_transform_rejects_foreign_imports():
    ex = _load_export()
    with pytest.raises(SystemExit):
        ex.transform("import thermalanomaly\n", "x.py")
    with pytest.raises(SystemExit):
        ex.transform("from satsim_client import kit\n", "x.py")
    assert ex.transform("from ..thermal.geometry import SensorModel\n", "x.py") == "from .geometry import SensorModel\n"


SMOKE = r'''
import sys, importlib.abc
class Block(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in ("thermalanomaly",) or name.startswith("satsim"):
            raise ImportError("blocked in isolation test: " + name)
sys.meta_path.insert(0, Block())
import os
sys.path.insert(0, os.getcwd())   # -I does not add the script directory
import numpy as np
import e13_thermal as tv
assert tv.verify_manifest() == [], tv.verify_manifest()
# single synthetic frame
f = 30 + np.random.default_rng(0).normal(0, 0.2, (24, 32)); f[8:10, 20:22] += 25
r = tv.detect(f)
assert len(r.regions) == 1 and r.regions[0].area_px >= 2, r.regions
# simulated sequence with a fire, scored against its truth
fire = tv.Fire(2.0, -1.0, radius_m=1.0, temp_c=600.0)
cfg = tv.SceneConfig(alt_m=40.0, seed=3, fires=[fire])
rec, infos, scene = tv.simulate_sequence(cfg, 6)
det = tv.Detector(tv.DetectorConfig.from_dict({"alt_m": 40.0}), source="SIMULATED")
res = [det.process(fr, t) for fr, t in zip(rec.frames, rec.t)]
alarms = [g for g in res[-1].regions if g.alarm]
assert alarms and alarms[0].cls == "burning_hotspot", [g.reason for g in res[-1].regions]
sc = tv.score_sequence(res, rec.truth_fire_fraction, cfg.sensor.frame_period_s, scene.px_m)
assert sc.tp >= 1, sc
assert not any(m.startswith(("thermalanomaly", "satsim")) for m in sys.modules)
print("SMOKE OK", alarms[0].reason)
'''


def test_bundle_runs_in_isolation(tmp_path):
    shutil.copytree(BUNDLE, tmp_path / "e13_thermal", ignore=shutil.ignore_patterns("__pycache__"))
    (tmp_path / "smoke.py").write_text(SMOKE, encoding="utf-8")
    kw = {"creationflags": subprocess.CREATE_NO_WINDOW} if sys.platform == "win32" else {}
    p = subprocess.run([sys.executable, "-I", "-B", "smoke.py"], cwd=tmp_path, capture_output=True, text=True,
                       timeout=90, **kw)
    assert p.returncode == 0, p.stdout + p.stderr
    assert "SMOKE OK" in p.stdout
