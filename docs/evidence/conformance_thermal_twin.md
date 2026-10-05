# Conformance: mlx90640 via `twin` driver

Model: Melexis MLX90640 BAA. Run: 2026-10-05T13:52:39+00:00. Overall: **PASS**.

| Test | Dimension | Result | Detail |
|---|---|---|---|
| lifecycle is idempotent | protocol | pass | state running |
| caps() describes the device | protocol | pass | Melexis MLX90640 BAA |
| returns 24x32 ThermalFrame | protocol | pass | 4 frames |
| temperatures in sensor range (C, not K) | units | pass | 28.5..39.2 C |
| temporal noise is MLX-like (< 0.5 K) | statistics | pass | 0.087 K |
| frames change over time | statistics | pass | ok |
| spatial structure exists (not uniform) | physics | pass | std 4.02 K |

| Dimension | Score |
|---|---|
| protocol | 100 |
| units | 100 |
| statistics | 100 |
| timing | n/t |
| faults | n/t |
| physics | 100 |
