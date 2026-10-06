"""wsw-thermal-anomaly: Experiment 12, MLX90640 thermal anomaly (burn / hotspot) detection over rice fields.

Every number produced from the built-in simulator is SIMULATED; numbers from the satsim twin are TWIN; numbers
from a recording are REPLAY (with the recording's own provenance) and only numbers from real hardware are REAL.
No real MLX90640 flight data exist yet: real-field performance is NOT MEASURED.
"""

__version__ = "0.1.0"
SOURCES = ("SIMULATED", "TWIN", "REPLAY", "REAL")
