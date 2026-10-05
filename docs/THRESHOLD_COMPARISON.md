# Threshold comparison (12.6) - SIMULATED

Command: `python scripts/compare_thresholds.py --scenes 40 --seed0 2000`. 40 seeded scenes (seeds 2000..2039), 10 frames each, 40/50 m, time of day 8-16 h, roofs, glint, 70 % with a fire of 0.5-20 m^2 at 300-800 C. Detections = alarms (burning class for 2 consecutive frames). 95 % CIs by bootstrap over scenes.

| NETD scale | mode | precision [95% CI] | recall [95% CI] | F1 | false alarms / h | median latency s |
|---|---|---|---|---|---|---|
| x1 | fixed | 1.000 [1.000, 1.000] | 0.832 [0.796, 0.860] | 0.909 | 0 | 1.0 |
| x1 | robust | 1.000 [1.000, 1.000] | 0.838 [0.809, 0.865] | 0.912 | 0 | 1.0 |
| x1 | auto (ROSCO gMET) | 1.000 [1.000, 1.000] | 0.838 [0.809, 0.865] | 0.912 | 0 | 1.0 |
| x4 | fixed | 1.000 [1.000, 1.000] | 0.796 [0.746, 0.844] | 0.886 | 0 | 1.0 |
| x4 | robust | 1.000 [1.000, 1.000] | 0.838 [0.804, 0.867] | 0.912 | 0 | 1.0 |
| x4 | auto (ROSCO gMET) | 1.000 [1.000, 1.000] | 0.838 [0.804, 0.867] | 0.912 | 0 | 1.0 |

All numbers SIMULATED (our simulator); no real MLX90640 flight data exist (NOT MEASURED).

## Why auto equals robust here (measured)

Instrumenting the detector over 12 scenes (120 frames, seeds 2000..2011, `threshold_mode: auto`): the raw gMET
threshold falls below the 2.0 C seed floor (`abs_high_c`) in 72 % of frames (median raw 1.15 C): with a hot class of
a few pixels among 768, Kapur's maximum-entropy split sits in the noise tail. In frames with a > 20 C excess the raw
gMET median is 4.7 C and the floor binds in 24 %. Alarms need a burning-class region (>= 30 C excess or 80 C reading)
for 2 frames, so the seed threshold (2.0 vs 4.7 C) does not change any alarm in this scene set; hence identical
alarm-level numbers. Conclusion: the automatic threshold is kept behind the flag (default `robust`); it adds no
measurable benefit on 32x24 frames with tiny hot classes. SIMULATED.
