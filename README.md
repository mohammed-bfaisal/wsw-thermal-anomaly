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

## Run

```powershell
thermalanomaly run --source synthetic --out reports/e12/run_synthetic          # SIMULATED
thermalanomaly run --source dataset:data/golden_e12 --out reports/e12/run_twin # TWIN replay, no satsim needed
thermalanomaly run --source satsim:i2c-tcp --frames 10                         # live shared twin (Adafruit driver)
thermalanomaly run --source npz:<real.npz> --alt 40                            # a REAL recording, unchanged code
thermalanomaly run --source synthetic --demo                                   # ASCII anomaly map per frame, paced
thermalanomaly profile                                                         # ms per frame (Pi 5: NOT MEASURED)
```

## Results and studies (all SIMULATED or TWIN)

| Doc | Command |
|---|---|
| `docs/REPORT_E12.md` / `.pdf` (2-page report) | `python scripts/make_report.py` |
| `docs/DETECTION_LIMIT.md` (headline: minimum detectable burn area) | `python scripts/detection_limit.py` (~15 min, run in background) |
| `docs/THRESHOLD_COMPARISON.md` (fixed / robust / ROSCO gMET) | `python scripts/compare_thresholds.py` |
| `docs/TWIN_SENSITIVITY.md` (satsim profiles, worst-case thresholds) | `python scripts/twin_sensitivity.py` |
| `docs/FAULT_REHEARSAL.md` (satsim E12 faults) | `python scripts/fault_rehearsal.py` |
| `docs/HARDWARE_DAY_wsw-thermal-anomaly.md` | hardware-day steps, `scripts/twin_vs_real.py` |
| `docs/NASA_PROVENANCE.yaml`, `docs/ORACLE_FINDINGS.md` | NASA oracles: `pytest tests/oracle` |

## Vendor bundle for E13

`dist/thermal_vendor/` is committed (NumPy + SciPy only, sha256 manifest, README). Rebuild after changing a bundled
source: `python scripts/export_thermal.py`; `tests/test_vendor.py` fails while the bundle is stale and runs an
isolated smoke test of the bundle from a temporary directory.

## satsim

`thermalanomaly.satsim_seam.probe(twin)` is this repo's hook for satsim's all-repos check. satsim is optional: without
it the satsim tests skip with "satsim not installed" and everything else runs (the golden dataset replays offline).
