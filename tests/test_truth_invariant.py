"""Appendix T10: the algorithm never sees truth. The detector package and the pipeline must not import or read the
truth sidecar; scoring code reads it only after detection."""

import ast
from pathlib import Path

import pytest

from thermalanomaly.io import satsim_dataset
from thermalanomaly.io.satsim_dataset import read_dataset
from thermalanomaly.pipeline import run

ROOT = Path(__file__).resolve().parents[1]
ALGO = [*(ROOT / "src" / "thermalanomaly" / "thermal").glob("*.py"), ROOT / "src" / "thermalanomaly" / "pipeline.py"]


@pytest.mark.parametrize("path", ALGO, ids=lambda p: p.name)
def test_algorithm_modules_do_not_touch_truth(path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            names = {a.name for a in node.names}
            assert "load_truth_fire_fraction" not in names and not (node.module or "").endswith("regions")
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            assert "truth.json" not in node.value


def test_detection_on_a_dataset_never_reads_truth(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("truth read during detection")

    monkeypatch.setattr(satsim_dataset, "load_truth_fire_fraction", boom)
    real_read = Path.read_text

    def guarded(self, *a, **k):
        if self.name == "truth.json":
            raise AssertionError("truth.json opened during detection")
        return real_read(self, *a, **k)

    monkeypatch.setattr(Path, "read_text", guarded)
    s = run(read_dataset(ROOT / "data" / "golden_e12"), None)
    assert s["frames"] == 20
