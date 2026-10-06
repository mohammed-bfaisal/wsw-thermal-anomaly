# Detection-limit study (12.8) - SIMULATED

Command: `python scripts/detection_limit.py` (seed0 12000; wall time 801.3 s). SIMULATED - frame simulator + E12 detector; no real MLX90640 flight data (NOT MEASURED).

Method: Monte Carlo over the frame simulator and the unchanged detector (`config/detector.yaml` defaults). For each fire area and flame excess, 24 trials, each a new scene (plot layout, artefact pattern) and a random sub-pixel fire position (pixel phase averaged over). Detection = an ALARM (burning class, persistent 2 frames) within 4 frames (1 s each at 2 Hz), matched within 2 px of the fire. False alarms: 40 fire-free sequences x 15 frames = 10 min per condition and altitude; Poisson 95 % upper bound given.

![detection probability](figures/detection_limit.png)

## Minimum detectable burn area at 90 % detection (and 50 %)

| alt m | condition | flame excess K | area @50 % m^2 | area @90 % m^2 | pixel area m^2 | FA / 10 min (95 % upper) | <= 1 FA / 10 min |
|---|---|---|---|---|---|---|---|
| 40 | baseline | 50 | 0.778 | not reached | 1.37 | 0.00 (3.00) | yes |
| 40 | baseline | 100 | 0.347 | 0.938 | 1.37 | 0.00 (3.00) | yes |
| 40 | baseline | 200 | 0.132 | 0.46 | 1.37 | 0.00 (3.00) | yes |
| 40 | baseline | 400 | 0.0321 | 0.0648 | 1.37 | 0.00 (3.00) | yes |
| 40 | baseline | 700 | 0.00501 | 0.0174 | 1.37 | 0.00 (3.00) | yes |
| 50 | baseline | 50 | 1.4 | not reached | 2.14 | 0.00 (3.00) | yes |
| 50 | baseline | 100 | 0.643 | 1.48 | 2.14 | 0.00 (3.00) | yes |
| 50 | baseline | 200 | 0.276 | 0.825 | 2.14 | 0.00 (3.00) | yes |
| 50 | baseline | 400 | 0.0606 | 0.151 | 2.14 | 0.00 (3.00) | yes |
| 50 | baseline | 700 | 0.0207 | 0.0567 | 2.14 | 0.00 (3.00) | yes |
| 40 | motion | 200 | 0.628 | not reached | 1.37 | 0.00 (3.00) | yes |
| 40 | motion | 400 | 0.182 | 1.01 | 1.37 | 0.00 (3.00) | yes |
| 50 | motion | 200 | 0.649 | 2.1 | 2.14 | 0.00 (3.00) | yes |
| 50 | motion | 400 | 0.16 | 3.17 | 2.14 | 0.00 (3.00) | yes |
| 40 | sun | 200 | 0.149 | 0.46 | 1.37 | 0.00 (3.00) | yes |
| 40 | sun | 400 | 0.0315 | 0.0912 | 1.37 | 0.00 (3.00) | yes |
| 50 | sun | 200 | 0.242 | 0.825 | 2.14 | 0.00 (3.00) | yes |
| 50 | sun | 400 | 0.0713 | 0.151 | 2.14 | 0.00 (3.00) | yes |
| 40 | netd_x4 | 200 | 0.142 | 0.368 | 1.37 | 0.00 (3.00) | yes |
| 40 | netd_x4 | 400 | 0.0424 | 0.135 | 1.37 | 0.00 (3.00) | yes |
| 50 | netd_x4 | 200 | 0.31 | 0.946 | 2.14 | 0.00 (3.00) | yes |
| 50 | netd_x4 | 400 | 0.107 | 0.198 | 2.14 | 0.00 (3.00) | yes |
| 40 | chess_x4 | 200 | 0.132 | 0.46 | 1.37 | 0.00 (3.00) | yes |
| 40 | chess_x4 | 400 | 0.0321 | 0.0648 | 1.37 | 0.00 (3.00) | yes |
| 50 | chess_x4 | 200 | 0.276 | 0.825 | 2.14 | 0.00 (3.00) | yes |
| 50 | chess_x4 | 400 | 0.0606 | 0.151 | 2.14 | 0.00 (3.00) | yes |

## Headline (baseline, SIMULATED)

- 40 m (pixel 1.37 m^2): minimum burn area at 90 % detection by flame excess - 50 K: not reached; 100 K: 0.938 m^2; 200 K: 0.46 m^2; 400 K: 0.0648 m^2; 700 K: 0.0174 m^2; false alarms 0.0 per 10 min.
- 50 m (pixel 2.14 m^2): minimum burn area at 90 % detection by flame excess - 50 K: not reached; 100 K: 1.48 m^2; 200 K: 0.825 m^2; 400 K: 0.151 m^2; 700 K: 0.0567 m^2; false alarms 0.0 per 10 min.

## Sensitivity to the burning threshold (burn_excess_c 12 C, the pre-12.13 default, vs 16 C)

| alt m | condition | flame excess K | area @90 % (12 C) | area @90 % (16 C) | FA / 10 min (12 C) | FA / 10 min (16 C) |
|---|---|---|---|---|---|---|
| 40 | baseline | 50 | not reached | not reached | 0.0 | 0.0 |
| 40 | baseline | 100 | 0.938 | 0.938 | 0.0 | 0.0 |
| 40 | baseline | 200 | 0.46 | 0.46 | 0.0 | 0.0 |
| 40 | baseline | 400 | 0.0648 | 0.0648 | 0.0 | 0.0 |
| 40 | baseline | 700 | 0.0174 | 0.0174 | 0.0 | 0.0 |
| 50 | baseline | 50 | not reached | not reached | 0.0 | 0.0 |
| 50 | baseline | 100 | 1.48 | 1.48 | 0.0 | 0.0 |
| 50 | baseline | 200 | 0.825 | 0.825 | 0.0 | 0.0 |
| 50 | baseline | 400 | 0.151 | 0.151 | 0.0 | 0.0 |
| 50 | baseline | 700 | 0.0567 | 0.0567 | 0.0 | 0.0 |
| 40 | motion | 200 | not reached | not reached | 0.0 | 0.0 |
| 40 | motion | 400 | 1.01 | 1.01 | 0.0 | 0.0 |
| 50 | motion | 200 | 2.1 | 2.1 | 0.0 | 0.0 |
| 50 | motion | 400 | 3.17 | 3.17 | 0.0 | 0.0 |
| 40 | sun | 200 | 0.46 | 0.46 | 0.0 | 0.0 |
| 40 | sun | 400 | 0.0912 | 0.0912 | 0.0 | 0.0 |
| 50 | sun | 200 | 0.825 | 0.825 | 28.0 | 0.0 |
| 50 | sun | 400 | 0.151 | 0.151 | 28.0 | 0.0 |
| 40 | netd_x4 | 200 | 0.368 | 0.368 | 0.0 | 0.0 |
| 40 | netd_x4 | 400 | 0.135 | 0.135 | 0.0 | 0.0 |
| 50 | netd_x4 | 200 | 0.946 | 0.946 | 0.0 | 0.0 |
| 50 | netd_x4 | 400 | 0.198 | 0.198 | 0.0 | 0.0 |
| 40 | chess_x4 | 200 | 0.46 | 0.46 | 0.0 | 0.0 |
| 40 | chess_x4 | 400 | 0.0648 | 0.0648 | 0.0 | 0.0 |
| 50 | chess_x4 | 200 | 0.825 | 0.825 | 0.0 | 0.0 |
| 50 | chess_x4 | 400 | 0.151 | 0.151 | 0.0 | 0.0 |

Same seeds for both runs: 41 of 364 detection-probability cells differ (max 0.21); 0 of the 90 % crossings in the table move.

Statistical resolution: 24 trials per cell, so a detection probability has a binomial standard error of up to 10 percentage points; differences of one grid step in the 90 % area between conditions (e.g. netd_x4 vs baseline) are within that noise. The motion and sun rows are not.


Areas are interpolated in log area on the grid 0.002..4 m^2 (14 points); a value equal to the first grid point means 'at most this'.

## Degradation (one factor at a time)

- `motion`: vibration 0.5 m RMS per subpage + 5 m/s ground speed (wind gusts / platform motion blur).
- `sun`: 13 h solar time, two sun-heated metal roofs, 20 % of frames with a sun glint.
- `netd_x4`: sensor noise x4 (satsim's `worst` profile scale).
- `chess_x4`: subpage (checkerboard) offset x4 (0.6 C RMS).

## Analytic sensitivity (mixing model, no noise): fraction / area needed for the 12 C burning excess

| alt m | flame excess K | fire emissivity | model | fraction | area best phase m^2 | area worst phase (4-pixel corner) m^2 |
|---|---|---|---|---|---|---|
| 40 | 100 | 1.0 | sb | 0.1074 | 0.1468 | 0.5873 |
| 40 | 100 | 1.0 | band | 0.1188 | 0.1625 | 0.6499 |
| 40 | 100 | 0.9 | sb | 0.1259 | 0.1721 | 0.6886 |
| 40 | 100 | 0.9 | band | 0.1391 | 0.1903 | 0.7613 |
| 40 | 100 | 0.7 | sb | 0.1920 | 0.2627 | 1.0507 |
| 40 | 100 | 0.7 | band | 0.2117 | 0.2896 | 1.1584 |
| 40 | 400 | 1.0 | sb | 0.0082 | 0.0112 | 0.0447 |
| 40 | 400 | 1.0 | band | 0.0172 | 0.0236 | 0.0943 |
| 40 | 400 | 0.9 | sb | 0.0091 | 0.0125 | 0.0499 |
| 40 | 400 | 0.9 | band | 0.0193 | 0.0264 | 0.1055 |
| 40 | 400 | 0.7 | sb | 0.0119 | 0.0162 | 0.0649 |
| 40 | 400 | 0.7 | band | 0.0253 | 0.0347 | 0.1387 |
| 50 | 100 | 1.0 | sb | 0.1074 | 0.2294 | 0.9177 |
| 50 | 100 | 1.0 | band | 0.1188 | 0.2539 | 1.0154 |
| 50 | 100 | 0.9 | sb | 0.1259 | 0.2690 | 1.0759 |
| 50 | 100 | 0.9 | band | 0.1391 | 0.2974 | 1.1895 |
| 50 | 100 | 0.7 | sb | 0.1920 | 0.4104 | 1.6417 |
| 50 | 100 | 0.7 | band | 0.2117 | 0.4525 | 1.8099 |
| 50 | 400 | 1.0 | sb | 0.0082 | 0.0175 | 0.0699 |
| 50 | 400 | 1.0 | band | 0.0172 | 0.0368 | 0.1473 |
| 50 | 400 | 0.9 | sb | 0.0091 | 0.0195 | 0.0780 |
| 50 | 400 | 0.9 | band | 0.0193 | 0.0412 | 0.1649 |
| 50 | 400 | 0.7 | sb | 0.0119 | 0.0253 | 0.1014 |
| 50 | 400 | 0.7 | band | 0.0253 | 0.0542 | 0.2167 |

Saturation (300 C reading cap) does not limit DETECTION (a saturated pixel is far above every threshold); it limits AREA estimation (lower bound only; see 12.7). Emissivity 0.7 needs ~1.4x the area of a blackbody flame; the 8-14 um band model needs more area than Stefan-Boltzmann for hot flames because the band captures a smaller share of the flame's radiance.

All numbers SIMULATED. No real MLX90640 flight data exist: real-field detection limits are NOT MEASURED.
