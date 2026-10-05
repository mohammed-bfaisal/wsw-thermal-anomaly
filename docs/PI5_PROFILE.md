# Pi 5 profile (12.10)

`thermalanomaly profile --frames 300` (detector only, default config, SIMULATED frames), 2026-10-05, measured
while a background Monte Carlo study was also running on the same PC (so slightly pessimistic):

| host | median ms / frame | p95 ms | max ms | real-time up to |
|---|---|---|---|---|
| this PC (Windows 11, Python 3.12, NumPy 2.5 / SciPy 1.18) | 4.6 | 6.9 | 8.6 | 64 Hz (31 ms budget) |
| Raspberry Pi 5 | NOT MEASURED | NOT MEASURED | NOT MEASURED | NOT MEASURED |

Budget per full frame (two subpages) = 2 / refresh rate: 1000 ms at 2 Hz (the default), 125 ms at 16 Hz.
The Pi 5 profile: run the same command on the Pi (NumPy + SciPy only, no scikit-image or ML dependency) and fill
the row; even a 20x slower Pi stays inside the 2-8 Hz budgets.
