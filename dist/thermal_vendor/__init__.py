"""thermal_vendor: E12 thermal code vendored from wsw-thermal-anomaly (see README.md, VENDOR_MANIFEST.json).

Do not edit these files in the consumer repo: fix upstream, rebuild with scripts/export_thermal.py, re-copy.
All results from the bundled simulator are SIMULATED; real-field performance is NOT MEASURED.
"""

from .detect import DEFAULT_CONFIG, CLASS_NAMES, Detector, DetectorConfig, FrameResult, Region, detect  # noqa: F401
from .geometry import SensorModel, frame_footprint_m, pixel_area_m2, pixel_size_nadir_m  # noqa: F401
from .readers import as_frame, as_frames, read_frames_csv, read_frames_npy, read_raw  # noqa: F401
from .container import FrameRecording, load_recording, save_recording  # noqa: F401
from .scenes import Fire, SceneConfig, make_scene, random_fire, simulate_sequence, world_to_pixel  # noqa: F401
from .subpixel import apparent_temperature_c, fraction_for_excess, min_detectable_area_m2  # noqa: F401
from .regions import aggregate, match_frame, score_sequence, truth_regions  # noqa: F401
from ._vendor_check import verify_manifest  # noqa: F401

__version__ = "0.1.0"
VENDORED_FROM = "wsw-thermal-anomaly@cbe26fc7f4ffa6fc1208cf8ac99c9d2573deaff3-dirty"
