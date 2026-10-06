"""Readers for raw 768-float frames (CSV/NPY) and the NPZ record/replay container."""

import numpy as np
import pytest

from thermalanomaly.io import FrameRecording, as_frames, load_recording, read_raw, save_recording
from thermalanomaly.io.readers import write_frames_csv


def _frames(n=3, seed=0):
    return 25 + np.random.default_rng(seed).normal(0, 1, (n, 24, 32))


def test_as_frames_shapes():
    f = _frames(2)
    assert as_frames(f.reshape(2, 768)).shape == (2, 24, 32)
    assert as_frames(f[0].ravel()).shape == (1, 24, 32)
    assert np.array_equal(as_frames(f.reshape(2, 768))[1], f[1])  # row-major, as getFrame fills it
    with pytest.raises(ValueError):
        as_frames(np.zeros(700))


def test_csv_roundtrip_768_per_line(tmp_path):
    f = _frames(3)
    p = tmp_path / "frames.csv"
    write_frames_csv(p, f)
    g = read_raw(p)
    assert g.shape == (3, 24, 32)
    assert np.allclose(g, f, atol=1e-3)


def test_csv_24_lines_per_frame_header_and_blank_cells(tmp_path):
    f = _frames(1)[0]
    lines = ["# MLX90640 dump", ",".join(f"c{i}" for i in range(32))]
    lines += [",".join(f"{v:.2f}" for v in row) for row in f]
    lines[2] = "," + lines[2].split(",", 1)[1]  # first cell empty -> NaN (dead pixel)
    p = tmp_path / "rows.csv"
    p.write_text("\n".join(lines))
    g = read_raw(p)
    assert g.shape == (1, 24, 32) and np.isnan(g[0, 0, 0])
    assert np.allclose(g[0, 1:], f[1:], atol=0.01)


def test_npy(tmp_path):
    f = _frames(2)
    p = tmp_path / "f.npy"
    np.save(p, f.reshape(2, 768))
    assert np.allclose(read_raw(p), f)


def test_npz_container_roundtrip_and_truth_hidden_by_default(tmp_path):
    f = _frames(4)
    ff = np.zeros_like(f)
    ff[:, 5, 5] = 0.5
    rec = FrameRecording(frames=f, t=np.arange(4) * 0.5, meta={"source": "simulated", "seed": 3},
                         pose=np.zeros((4, 7)), ambient_c=np.full(4, 30.0), truth_fire_fraction=ff)
    p = save_recording(tmp_path / "r.npz", rec)
    r = load_recording(p)
    assert r.source == "SIMULATED" and r.meta["seed"] == 3
    assert r.truth_fire_fraction is None                       # the algorithm never sees truth by default
    assert np.allclose(r.frames, f, atol=1e-4) and r.pose.shape == (4, 7)
    assert load_recording(p, with_truth=True).truth_fire_fraction[0, 5, 5] == 0.5


def test_container_rejects_unknown_source():
    with pytest.raises(ValueError):
        FrameRecording(frames=_frames(1), t=[0.0], meta={"source": "made-up"})
