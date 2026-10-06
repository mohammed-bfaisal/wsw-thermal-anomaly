# Twin sensitivity (12.13, Appendix T5) - TWIN

This result is from the digital twin; it has not been measured on hardware. Scenario `e12_thermal_field_fire` (drone hovering then yaw-sweeping at 40 m over a 320 C fire front of radius 4 m and a 60 C smouldering patch of radius 2 m), satsim profiles nominal, quiet, harsh, worst (MLX90640 noise x1, x0.5, x2, x4), seeds [1, 2, 3], 20 frames each, recorded in-process with `satsim dataset record` (event clock). Command: `python scripts/twin_sensitivity.py` (59.9 s).

Scoring (truth sidecar, after detection): hot-fire F1 = alarms matched to the largest truth region (the fire front) vs alarms anywhere else; smoulder recall = any anomaly region (warm_dry or burning) on the smaller truth region; the first 1-2 frames of every run cannot alarm (persistence), so hot recall is at most 0.9 (persist 2) or 0.85 (persist 3).

## Current configuration (z_high=5,burn_excess_c=16,persist_frames=2) per profile

| profile | hot-fire F1 median | worst | spread | smoulder recall median | false alarms median | worst |
|---|---|---|---|---|---|---|
| nominal | 0.974 | 0.974 | 0 | 1 | 0 | 0 |
| quiet | 0.974 | 0.974 | 0 | 1 | 0 | 0 |
| harsh | 0.974 | 0.974 | 0 | 1 | 0 | 0 |
| worst | 0.947 | 0.947 | 0.027 | 1 | 0 | 0 |

![twin sensitivity](figures/twin_sensitivity.png)

## Hyperparameters chosen by the worst case over all profiles and seeds

Grid: {'z_high': [4.0, 5.0, 6.0], 'burn_excess_c': [8.0, 12.0, 16.0], 'persist_frames': [2, 3]}. Choice = highest minimum hot-fire F1 over all 12 runs (median breaks ties): **z_high=5,burn_excess_c=16,persist_frames=2** (worst 0.947, median 0.974).

| candidate | worst F1 | median F1 |
|---|---|---|
| z_high=4,burn_excess_c=16,persist_frames=2 | 0.947 | 0.974 |
| z_high=5,burn_excess_c=16,persist_frames=2 | 0.947 | 0.974 |
| z_high=6,burn_excess_c=16,persist_frames=2 | 0.947 | 0.974 |
| z_high=4,burn_excess_c=12,persist_frames=2 | 0.905 | 0.974 |
| z_high=5,burn_excess_c=12,persist_frames=2 | 0.905 | 0.974 |
| z_high=6,burn_excess_c=12,persist_frames=2 | 0.905 | 0.974 |
| z_high=4,burn_excess_c=12,persist_frames=3 | 0.889 | 0.947 |
| z_high=4,burn_excess_c=16,persist_frames=3 | 0.889 | 0.947 |
| z_high=5,burn_excess_c=12,persist_frames=3 | 0.889 | 0.947 |
| z_high=5,burn_excess_c=16,persist_frames=3 | 0.889 | 0.947 |
| z_high=6,burn_excess_c=12,persist_frames=3 | 0.889 | 0.947 |
| z_high=6,burn_excess_c=16,persist_frames=3 | 0.889 | 0.947 |
| z_high=4,burn_excess_c=8,persist_frames=2 | 0.844 | 0.974 |
| z_high=5,burn_excess_c=8,persist_frames=2 | 0.844 | 0.974 |
| z_high=6,burn_excess_c=8,persist_frames=2 | 0.844 | 0.974 |
| z_high=4,burn_excess_c=8,persist_frames=3 | 0.837 | 0.947 |
| z_high=5,burn_excess_c=8,persist_frames=3 | 0.837 | 0.947 |
| z_high=6,burn_excess_c=8,persist_frames=3 | 0.837 | 0.947 |

## Profile mismatch

- tuned on `nominal` -> z_high=5,burn_excess_c=16,persist_frames=2; evaluated on `worst`: median 0.947, min 0.947
- tuned on `worst` -> z_high=5,burn_excess_c=16,persist_frames=2; on `worst`: median 0.947, min 0.947; on `nominal`: median 0.974, min 0.974

## What the headline is (not) sensitive to

- `z_high` over [4.0, 5.0, 6.0] (others at the current values): worst-case F1 0.947, 0.947, 0.947 -> not sensitive.
- `burn_excess_c` over [8.0, 12.0, 16.0] (others at the current values): worst-case F1 0.844, 0.905, 0.947 -> SENSITIVE.
- `persist_frames` over [2, 3] (others at the current values): worst-case F1 0.947, 0.889 -> SENSITIVE.
- noise profile (x0.5 .. x4 MLX90640 noise): median hot-fire F1 nominal 0.974, quiet 0.974, harsh 0.974, worst 0.947; the false alarms seen with burn_excess_c = 12 came from scene structure (a 12.5 C warm edge structure, identical under nominal, quiet and harsh), not from sensor noise; x4 noise drops the alarm in one extra frame on two of three seeds (hot recall 0.90 vs 0.95).
- The twin's fire is large (radius 4 m, 320 C, ~40 pixels): it says nothing about small-fire limits; those come from the SIMULATED study (docs/DETECTION_LIMIT.md).
