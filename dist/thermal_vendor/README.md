# thermal_vendor (from wsw-thermal-anomaly, Experiment 12)

Self-contained thermal code for the MLX90640 (32 x 24): sensor geometry and footprint, frame artefacts, sub-pixel
fire mixing, rice-field scene / frame simulator, the E12 detector (local background, hysteresis, 8-connected
components, persistence, three classes with reasons), region metrics and frame readers. Needs only NumPy and SciPy
(PyYAML only to read a YAML detector config). No import of wsw-thermal-anomaly or satsim.

Built from `wsw-thermal-anomaly@cbe26fc7f4ffa6fc1208cf8ac99c9d2573deaff3-dirty` (version 0.1.0) by `scripts/export_thermal.py`.

## How the consumer (wsw-rgb-thermal-fusion) copies it

```powershell
Copy-Item -Recurse ..\wsw-thermal-anomaly\dist\thermal_vendor src\rgbthermal\_thermal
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

| file | from |
|---|---|
| `geometry.py` | `src/thermalanomaly/thermal/geometry.py` |
| `artefacts.py` | `src/thermalanomaly/thermal/artefacts.py` |
| `subpixel.py` | `src/thermalanomaly/sim/subpixel.py` |
| `scenes.py` | `src/thermalanomaly/sim/scenes.py` |
| `background.py` | `src/thermalanomaly/thermal/background.py` |
| `components.py` | `src/thermalanomaly/thermal/components.py` |
| `track.py` | `src/thermalanomaly/thermal/track.py` |
| `autothresh.py` | `src/thermalanomaly/thermal/autothresh.py` |
| `detect.py` | `src/thermalanomaly/thermal/detect.py` |
| `regions.py` | `src/thermalanomaly/metrics/regions.py` |
| `curves.py` | `src/thermalanomaly/metrics/curves.py` |
| `readers.py` | `src/thermalanomaly/io/readers.py` |
| `container.py` | `src/thermalanomaly/io/container.py` |
| `satsim_dataset.py` | `src/thermalanomaly/io/satsim_dataset.py` |
| `__init__.py` | generated (exports) |
| `_vendor_check.py` | generated (drift check) |

Honesty: everything the bundled simulator produces is SIMULATED; no real MLX90640 flight data exist (NOT MEASURED).
