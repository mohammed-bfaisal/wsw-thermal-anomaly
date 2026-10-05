"""R3 / convention 3: every generated result document carries its honesty label."""

from pathlib import Path

import pytest

DOCS = Path(__file__).resolve().parents[1] / "docs"
LABELS = {
    "REPORT_E12.md": ("SIMULATED", "TWIN", "NOT MEASURED", "This result is from the digital twin"),
    "DETECTION_LIMIT.md": ("SIMULATED", "NOT MEASURED"),
    "THRESHOLD_COMPARISON.md": ("SIMULATED", "NOT MEASURED"),
    "TWIN_SENSITIVITY.md": ("TWIN", "This result is from the digital twin"),
    "FAULT_REHEARSAL.md": ("TWIN", "This result is from the digital twin"),
    "PI5_PROFILE.md": ("NOT MEASURED",),
}


@pytest.mark.parametrize("name", sorted(LABELS))
def test_generated_doc_has_honesty_labels(name):
    txt = (DOCS / name).read_text(encoding="utf-8")
    for lab in LABELS[name]:
        assert lab in txt, f"{name} lacks {lab!r}"
    assert "REAL" not in txt.replace("REAL:", "").replace("REAL sensor", "").replace("source: REAL", "") or \
        "NOT MEASURED" in txt
