# Hardware day: wsw-thermal-anomaly (E12, MLX90640) - Appendix T6

Today every thermal number in this repo is SIMULATED (our simulator) or TWIN (satsim). Real MLX90640 frames are
NOT MEASURED. The code path below is the same one the twin exercises; only the driver line changes.

## Commands, in order

1. Wire the MLX90640 (3.3 V, SDA/SCL on the Pi's I2C bus 1, address 0x33). On the Pi: `i2cdetect -y 1` shows 33.
2. Select the real driver: in `config/site.yaml` change `thermal.driver: twin` to `driver: real` (one line).
3. Conformance against the real part (scorecard basis: datasheet-only until a real trace is calibrated):
   `satsim conformance thermal --driver real --site config/site.yaml --out reports/e12/conformance/real`
   (twin baseline for comparison: `satsim conformance thermal --driver twin --inproc`, PASS on 2026-10-05,
   `docs/evidence/conformance_thermal_twin.md`).
4. Capture a short real recording with the same recorder the twin path uses:
   `python -c "from thermalanomaly.io.satsim_io import record_twin; from thermalanomaly.io.container import save_recording; save_recording('data/real_e12.npz', record_twin(60, mode='site'))"`
   (mode `site` opens the device through `satsim_client.kit.connect('thermal', site_config='config/site.yaml')`;
   the recording is tagged REAL by the driver's provenance). Without satsim on the Pi, read frames with the
   unchanged Adafruit driver (`adafruit_mlx90640.MLX90640(board.I2C()).getFrame(buf)`) and save them with
   `save_recording(path, FrameRecording(frames, t, {"source": "REAL", "alt_m": <altitude>}))`.
5. Headline with `source: REAL`: `thermalanomaly run --source npz:data/real_e12.npz --alt <altitude> --out reports/e12/real`
   (the report prints "REAL sensor frames." and never mixes sources).
6. Twin vs real: `python scripts/twin_vs_real.py data/golden_e12 data/real_e12.npz` prints
   `quantity | twin | real | ratio | verdict` (NOT MEASURED where a column is missing).
7. Re-run the sensitivity sweep with a measured profile: `satsim calibrate-from-trace` (satsim's tool) on the real
   recording to make a profile, then `python scripts/twin_sensitivity.py` with that profile added to
   `twin_study.PROFILES`; keep the hyperparameters chosen by the WORST case (docs/TWIN_SENSITIVITY.md).
8. Pi 5 timing: `thermalanomaly profile` on the Pi; fill the Pi row of docs/PI5_PROFILE.md.

## The five things most likely to differ, and what to do

| # | difference | why it matters | what to do |
|---|---|---|---|
| 1 | Temporal noise / NETD at the chosen refresh rate (datasheet 0.1 K at 1 Hz; real modules often 0.2-0.5 K at 4-8 Hz) | sets sigma and the seed threshold | `twin_vs_real.py` noise row; if > 1.5x, re-run 12.8 with `netd_x4`-like scale and check the FA column |
| 2 | Subpage (checkerboard) offset and stale-subpage behaviour of the real I2C timing | DEGRADED frames suppress alarms | check the `subpage offset` row and how many frames are DEGRADED; keep `chess_correction` on |
| 3 | Emissivity of rice paddy, wet soil, stubble and metal roofs; sky reflection | biases excess and the 80 C absolute rule | measure a known blackbody/hot plate; set `emissivity` only if a field calibration supports it |
| 4 | Lens vignetting and fixed-pattern row/column offsets of the actual unit | false warm edges | record a flat (uniform) scene; if edge excess > 1 C, subtract a flat-field frame before detection |
| 5 | Sun heating and glint at the flight time of day | the dominant false-alarm source (12.8 `sun` row; glints lasting > 1 frame alarm) | fly morning/late afternoon first; pair with the RGB camera (E13 fusion) to reject glints |

## Circularity statement (Appendix T9)

satsim's MLX90640 model was verified against the Adafruit/Melexis driver (EEPROM + RAM fidelity), NOT against this
repo; and this repo's detector was not used to tune satsim. Agreement between the twin's frames and this repo's
simulator is therefore an independent consistency check of two models, but both are models: neither is a field
measurement. The detector's thresholds were chosen by the worst case over satsim's profiles, so twin results are
not independent of that choice (they are the tuning set); the SIMULATED detection-limit study (12.8) uses this
repo's own simulator and is the held-out check.
