# Oracle findings (wsw-thermal-anomaly, E12)

- E12-TOS2CA-COMPONENTS (DISCREPANCY, found by ROOT/tools/nasa_oracles; reproduced here):
  `FortraccRunner._get_overlap_map` (fortracc.py; same code in deprecated flow.py) double-counts when two events
  overlap in more than one disconnected piece (the forward map adds the previous area again per piece; the backward
  map adds each piece to `prev_area`). Single-piece overlaps are exact. Our tracker computes |prev & cur| / |prev|
  directly. Evidence: `tests/oracle/test_tos2ca_oracle.py::test_two_piece_overlap_discrepancy_reproduced` (tos2ca
  differs from the set-arithmetic reference, ours equals it) and `::test_overlap_map_matches_tos2ca_single_piece`
  (identical on 50 single-piece toy pairs).
- LEDAPS gap fill (NOTE, not a defect for our use): `fill_cld_diags` weights neighbouring cells by DISTANCE
  (sum(d v) / sum(d)), so farther cells count MORE than near ones, the opposite of inverse-distance weighting. We keep
  the rule so the port is exact (`tests/oracle/test_background_oracle.py`); the default detector uses the median
  background (`background: median`); the grid background is the opt-in LEDAPS variant.
- ROSCO gMET (NOTE): on 32 x 24 excess maps with a hot class of a few pixels the maximum-entropy split lands in the
  noise tail (raw threshold below the 2 C floor in 72 % of simulated frames); see docs/THRESHOLD_COMPARISON.md.
- Wildfire-Segmentation (AMS): the clone has no licence file -> CITED-ONLY; nothing copied or executed.
