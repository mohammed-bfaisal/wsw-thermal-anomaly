# Fault rehearsal (12.13, Appendix T8) - TWIN

This result is from the digital twin; it has not been measured on hardware. Faults from satsim's catalogue (`docs/FAULTS_BY_EXPERIMENT.md`, row E12) injected into `e12_thermal_field_fire` (seed 121, 20 s, event clock); command `python scripts/fault_rehearsal.py` (32.1 s).

| fault | expected (catalogue) | frames | DEGRADED frames | max bad px | hot-fire alarm recall | false alarms | glint alarms | max frame gap s | verdict |
|---|---|---|---|---|---|---|---|---|---|
| none | baseline | 20 | 0 | 0 | 0.90 | 0 | 0 | 1.00 | baseline |
| thermal_noise | NETD rises; temporal noise visible | 20 | 0 | 0 | 0.95 | 0 | 0 | 1.00 | PASS |
| thermal_subpage_loss | stale chessboard half detected, not called a hot spot | 20 | 8 | 384 | 0.55 | 0 | 0 | 1.00 | PASS |
| thermal_stuck_pixels | dead/stuck pixels masked | 20 | 0 | 11 | 0.90 | 0 | 0 | 1.00 | PASS |
| thermal_sun_glint_1s | no fire alarm on one frame of a static glint | 20 | 0 | 0 | 0.90 | 0 | 0 | 1.00 | PASS |
| thermal_sun_glint_6s | (beyond the catalogue) a glint lasting several frames | 20 | 0 | 0 | 0.90 | 5 | 5 | 1.00 | EXPECTED LIMITATION (alarm) |
| thermal_stuck | driver times out cleanly | 15 | 0 | 0 | 0.93 | 0 | 0 | 5.75 | PASS |

I2C level (unchanged Adafruit driver over the in-process twin's bus, scaled clock, 10 reads with 1.5 s timeout and a 0.5 s back-off after an error; fault for 3 s):

| fault | reads ok | read errors | reads ok after the first error (recovery) | error types | wall s | crashed |
|---|---|---|---|---|---|---|
| none | 10 | 0 | 0 | - | 7.6 | False  |
| bus_nack | 3 | 7 | 3 | HalBusError | 5.9 | False  |
| thermal_stuck | 10 | 0 | 0 | - | 12.1 | False  |

Not rehearsed here: `satsim faultproxy mlx90640_i2c --delay-ms 50` (a network-level delay on the shared twin's I2C bridge; it changes only read timing, which the I2C rows above already exercise with timeouts).
