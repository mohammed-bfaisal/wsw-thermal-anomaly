# E12 thermal anomaly detection - report (2 pages)

**Honesty: no real MLX90640 flight data exist. Every number below is SIMULATED (this repo's frame simulator) or TWIN (satsim digital twin), labelled as such; real-field performance is NOT MEASURED until a real recording is supplied. The pipeline runs unchanged on a real recording (`thermalanomaly run --source npz:<real.npz>`, docs/HARDWARE_DAY_wsw-thermal-anomaly.md).**

## Page 1 - what the detector does and how well (SIMULATED)

Pipeline per 32 x 24 frame: clean (dead, stuck, stale-subpage and > 300 C saturated pixels), subpage offset removal, local background (median of clear pixels, LEDAPS-style grid option), excess thresholds with hysteresis, 8-connected components (tos2ca-style), overlap-linked persistence (min_olap 0.25), and three explainable classes (normal / warm_dry / burning_hotspot) with a reason string per region. An ALARM = burning class for 2 consecutive frames.

![anomaly examples](figures/anomaly_examples.png)

Example reasons (SIMULATED frame 5): excess 4.0 C over local background, 11 px, persists 1 frame; excess 5.7 C over local background, 11 px, persists 6 frames; excess 264.6 C over local background, 12 px, persists 3 frames, burning-class 3 frames. (TWIN frame 19): excess 28.6 C over local background, 29 px, persists 20 frames; large (29 px) but only 58 C: sun-heated surface, a fire this size would read >= 80 C; excess 10.5 C over local background, 5 px, persists 3 frames; excess 5.4 C over local background, 5 px, persists 6 frames.

| metric (40 seeded scenes, 40/50 m, 8-16 h, roofs, glint, 70 % with a 0.5-20 m^2 fire) | SIMULATED |
|---|---|
| region precision [95 % CI] | 1.000 [1.000, 1.000] |
| region recall [95 % CI] | 0.835 [0.809, 0.854] |
| false alarms per hour of flight | 0.0 |
| detection latency from fire onset (median) | 1.0 s (1 s frames at the 2 Hz subpage rate) |
| localisation error (median) | 0.26 m |
| fires never detected | 0 |
| detector time on this PC | 4.6 ms/frame median (Pi 5: NOT MEASURED) |

![ROC and PR](figures/roc_pr.png)

ROC / PR: every region of every frame scored by its peak z-score, no persistence (so recall here is per region-frame, while the table's recall counts alarms, which need 2 frames). On this scene set (fires of 0.5-20 m^2) fires and warm structures separate completely; small fires are the hard case: page 2.

## Page 2 - detection limits, robustness, limitations (SIMULATED / TWIN)

![detection limit](figures/detection_limit.png)

| altitude | flame excess | min burn area @90 % detection | @50 % | pixel area | FA / 10 min |
|---|---|---|---|---|---|
| 40 m | 100 K | 0.94 m^2 | 0.35 m^2 | 1.37 m^2 | 0.0 |
| 40 m | 400 K | 0.06 m^2 | 0.03 m^2 | 1.37 m^2 | 0.0 |
| 40 m | 700 K | 0.02 m^2 | 0.01 m^2 | 1.37 m^2 | 0.0 |
| 50 m | 100 K | 1.48 m^2 | 0.64 m^2 | 2.14 m^2 | 0.0 |
| 50 m | 400 K | 0.15 m^2 | 0.06 m^2 | 2.14 m^2 | 0.0 |
| 50 m | 700 K | 0.06 m^2 | 0.02 m^2 | 2.14 m^2 | 0.0 |

SIMULATED, NETD 0.1 K at 1 Hz (datasheet), alarm within 4 frames; full table, motion / sun / noise / checkerboard degradation and the analytic emissivity sensitivity: docs/DETECTION_LIMIT.md. Sun-heated scenes: FA / 10 min 40 m: 0.0, 50 m: 0.0.

TWIN (satsim e12 scenario, 4 noise profiles x 3 seeds; This result is from the digital twin; it has not been measured on hardware): hot-fire F1 median/worst nominal 0.97/0.97, quiet 0.97/0.97, harsh 0.97/0.97, worst 0.95/0.95; thresholds chosen by the worst case (docs/TWIN_SENSITIVITY.md).
TWIN fault rehearsal: thermal_noise PASS; thermal_subpage_loss PASS; thermal_stuck_pixels PASS; thermal_sun_glint_1s PASS; thermal_sun_glint_6s EXPECTED LIMITATION (alarm); thermal_stuck PASS (docs/FAULT_REHEARSAL.md).

**Limitations.** 32 x 24 pixels (1.3 x 1.05 m at 40 m): a fire smaller than a few percent of a pixel is invisible and positions are good to a fraction of a pixel only; the 300 C reading cap makes fire AREA a lower bound for hot fires (flame temperature unknown: 400-800 C changes the estimate x2.5); emissivity of paddy, stubble and roofs is assumed (a fire emissivity of 0.7 needs about 1.4x the area of a blackbody flame); sun-heated roofs and glints lasting several frames still alarm (thermal alone cannot tell; E13 adds RGB); no wind-driven fire spread or smoke model; real NETD, vignetting and fixed pattern of the actual unit are NOT MEASURED.

**Data provenance.** SIMULATED: `thermalanomaly.sim.scenes` (seeded rice-field scenes, Stefan-Boltzmann sub-pixel mixing, MLX90640 artefacts). TWIN: satsim 1.0.0 `e12_thermal_field_fire` (golden dataset `data/golden_e12`, satsim commit in its dataset.json). NASA sources (oracles / ported ideas): tos2ca-fortracc-module, ROSCO gMET, LEDAPS (espa-surface-reflectance); see docs/NASA_PROVENANCE.yaml. REAL: none (NOT MEASURED).
