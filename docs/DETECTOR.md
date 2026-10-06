# E12 detector (`thermalanomaly.thermal.detect`)

Pipeline per frame (24 x 32 deg C):

1. **Calibrate / clean**: NaN, readings outside -39.9 .. 300 C, pixels repeating the identical value for
   `stuck_frames` frames, and any supplied bad-pixel mask are interpolated from valid neighbours (median of 3x3).
   Optional graybody `emissivity` correction ((T^4 / eps)^(1/4), reflected radiance ignored).
   Readings ABOVE 300 C up to `hot_max_c` (1000 C) are a saturated hot core (the twin and the Melexis driver
   report them): clipped to 300 C and kept in the region, which is then flagged `area_lower_bound` (DEFECT-FIX
   12.10: they used to be interpolated away as dead pixels, leaving a hole in the fire).
2. **Subpage (chess) offset**: c = (median d[subpage 1] - median d[subpage 0]) / 2 with d = f - mean(4 neighbours);
   subtracted. |c| > `chess_flag_c` marks the frame DEGRADED (stale / lost subpage, satsim fault
   `thermal_subpage_loss`): regions are still reported but raise no alarm.
3. **Background, pass 1**: 9 x 9 median; robust sigma = 1.4826 MAD of the residual (floor `sigma_floor_c`);
   candidates = residual > max(z_low sigma, abs_low_c).
4. **Background, pass 2** from clear (non-candidate) pixels only: masked median (`background: median`) or the
   LEDAPS-style gridded clear-pixel mean with gap fill and bilinear interpolation (`background: grid`).
5. **Thresholds with hysteresis**: seed pixels excess >= max(z_high sigma, abs_high_c), grown through pixels
   >= max(z_low sigma, abs_low_c). `threshold_mode: fixed` uses the absolute values only; `auto` uses ROSCO's
   gamma maximum-entropy threshold on the excess map (floor abs_high_c).
6. **Components**: 8-connectivity, regions < `min_pixels` dropped (the PDF: tiny isolated patches are unrealistic).
7. **Region statistics**: centroid (pixels and metres from the image centre, nadir model), area in px and m^2 from
   the footprint at `alt_m`, max/mean excess, max temperature, score = peak excess / sigma, compactness.
8. **Persistence**: overlap linking (forward overlap >= `min_olap` 0.25, previous mask dilated by
   `link_dilate_px`) gives consecutive-frame persistence per track and a separate count of consecutive
   burning-class frames.
9. **Classes** (explicit rules, `config/detector.yaml`):
   - `burning_hotspot`: a pixel reads >= `burn_abs_c` (80 C), or peak excess >= `burn_excess_c` (16 C; was 12 C until 12.13, raised by the worst-case twin sweep, docs/TWIN_SENSITIVITY.md) and the
     region is not "large and cool" (> `burn_large_px` 12 px while no pixel reaches 80 C: a sun-heated road or soil
     plot; a fire covering that many whole pixels would read hundreds of C);
   - `warm_dry`: peak excess >= `warm_excess_c` (3 C);
   - `normal`: anything weaker that still passed the thresholds.
   An **alarm** = burning_hotspot for >= `persist_frames` (2) consecutive frames in a frame of quality OK, so a
   one-frame sun glint never alarms.

Each region carries a reason, e.g. `excess 261.3 C over local background, 14 px, persists 4 frames, burning-class 4
frames`. Known limitation: a very thin sub-pixel fire line longer than 12 px whose pixels read below 80 C is called
warm_dry. All performance numbers for these thresholds are SIMULATED or TWIN (see the report).
