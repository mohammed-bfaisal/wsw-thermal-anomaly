# wsw-thermal-anomaly — Experiment 12: MLX90640 thermal anomaly (burn / hotspot) detection

WSW RESOLVE 2026, Experiment 12 (Intermediate). Detect abnormal thermal regions in rice fields from the 32 x 24
MLX90640 thermal array flown at 40-50 m, and decide whether a region is consistent with a burn / hotspot.

Honesty: no real MLX90640 flight data exist yet. Every result in this repository is SIMULATED (our own simulator)
or TWIN (the wsw-satsim digital twin). Real-field performance is NOT MEASURED until a real recording is supplied;
the pipeline runs unchanged on one (`thermalanomaly run --source npz:<recording.npz>`).

## Layout

| Path | What |
|---|---|
| `src/thermalanomaly/io/` | readers: raw 768-float frames (CSV/NPY), NPZ record/replay container, satsim dataset dirs, optional satsim HAL path |
| `src/thermalanomaly/thermal/` | sensor geometry / footprint / artefacts, detector pipeline, components, background, tracking, auto-threshold |
| `src/thermalanomaly/sim/` | sub-pixel mixing physics, rice-field scene and frame simulator |
| `src/thermalanomaly/metrics/` | region matching, precision/recall/F1, false alarms, latency, ROC/PR with bootstrap CIs |
| `src/thermalanomaly/report/` | detection-limit study, figures, report builder |
| `scripts/export_thermal.py` | builds `dist/thermal_vendor/` (copied by wsw-rgb-thermal-fusion) |
| `config/` | detector thresholds, site file (twin / replay / real), satsim endpoints |
| `data/golden_e12/` | golden TWIN dataset (< 1 MB) recorded with `satsim dataset record` |

## Install (offline-friendly)

Run-time needs only NumPy, SciPy and PyYAML (no deep-learning dependency; Pi 5 friendly). Plots need matplotlib.

```powershell
python -m venv --system-site-packages .venv-nasaplan
.venv-nasaplan\Scripts\python.exe -m pip install --no-deps --no-build-isolation -e .
.venv-nasaplan\Scripts\python.exe -m pytest -q -p no:cacheprovider
```

Offline: copy a wheelhouse (`pip download -d wheels numpy scipy pyyaml matplotlib scikit-image`) and install with
`pip install --no-index --find-links wheels ...`.
