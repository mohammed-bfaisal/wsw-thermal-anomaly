"""Scenes derived from satsim's MLX90640 twin (label TWIN).

* :func:`twin_dataset_scene` reads a ``satsim dataset record`` directory (the committed golden one works without
  satsim) and returns frames plus the twin's per-pixel fire-fraction truth, for scoring.
* :func:`record_twin_dataset` runs ``satsim dataset record`` for a scenario/profile when satsim is installed
  (subprocess with a timeout; uses only satsim's public CLI; does not touch the shared running twin).
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from ..io.satsim_dataset import load_truth_fire_fraction, read_dataset

GOLDEN = Path(__file__).resolve().parents[3] / "data" / "golden_e12"
SATSIM_SCENARIO = "e12_thermal_field_fire.yaml"


def twin_dataset_scene(path: str | Path = GOLDEN):
    """(FrameRecording tagged TWIN, truth dict) from a satsim dataset directory."""
    rec = read_dataset(path)
    truth = load_truth_fire_fraction(path)
    rec.truth_fire_fraction = truth["fire_fraction"] if len(truth["fire_fraction"]) == len(rec) else None
    return rec, truth


def satsim_root() -> Path | None:
    try:
        import satsim
    except Exception:  # noqa: BLE001
        return None
    root = Path(satsim.__file__).resolve().parents[2]
    return root if (root / "scenarios").is_dir() else None


def record_twin_dataset(out_dir: str | Path, scenario: str | Path | None = None, profile: str | None = None,
                        seed: int | None = None, timeout_s: float = 600.0) -> Path:
    """Record a TWIN dataset with ``satsim dataset record`` (needs satsim). Returns the dataset directory."""
    root = satsim_root()
    if root is None:
        raise RuntimeError("satsim not installed")
    scen = Path(scenario) if scenario else root / "scenarios" / SATSIM_SCENARIO
    if seed is not None:                       # a seeded copy of the scenario (satsim's own file is not edited)
        import yaml

        doc = yaml.safe_load(scen.read_text())
        doc.setdefault("twin", {})["seed"] = int(seed)
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        scen = Path(out_dir).with_suffix(".scenario.yaml")
        scen.write_text(yaml.safe_dump(doc))
    cmd = [sys.executable, "-m", "satsim", "dataset", "record", "--scenario", str(scen), "--out", str(out_dir)]
    if profile:
        cmd += ["--profile", profile]
    kw = {"creationflags": subprocess.CREATE_NO_WINDOW} if sys.platform == "win32" else {}
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s, **kw)
    if r.returncode != 0:
        raise RuntimeError(f"satsim dataset record failed ({r.returncode}): {r.stderr[-800:]}")
    return Path(out_dir)
