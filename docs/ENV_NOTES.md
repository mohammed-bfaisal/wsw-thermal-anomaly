# Environment notes (PLAN_00 Appendix R0)

Detected 2026-10-05 by the Plan 12 worker.

- OS: Windows 11 Pro 10.0.26200. Shells: PowerShell 5.1 (no `&&`) and Git Bash.
- Python: global 3.12.10 (`python`).
- Repo venv: `.venv-nasaplan` created with `python -m venv --system-site-packages .venv-nasaplan` (excluded through
  `.git/info/exclude`). Added to it only: `scikit-image 0.26.0` (+ its deps imageio 2.38.0, lazy-loader 0.6,
  tifffile 2026.9.20) from PyPI, and this repo itself in editable mode
  (`pip install --no-deps --no-build-isolation -e .`). Nothing was installed globally.
- Key libraries (global, seen through the venv): numpy 2.5.2, scipy 1.18.1, scikit-learn 1.9.1, matplotlib 3.11.2,
  hypothesis 6.168.3, PyYAML 6.0.3, pytest 9.1.1, pyzmq 27.2.0, ruff 0.16.9.
- scikit-image is NOT installed globally: the detector uses `scipy.ndimage` (no skimage needed at run time, also on a
  Pi 5); skimage is used only by the oracle tests, which skip with a reason when it is absent.
- adafruit-circuitpython-mlx90640 is installed globally; it imports only through `satsim.hal.blinka_shim`.
- satsim: `../wsw-satsim/src` (editable install, branch
  nasa-plan-16-satsim, satsim 1.0.0, commit 33b1c46). Shared twin running (`twin_ctl.py status`: ready, all endpoints
  answer, including `mlx90640_i2c` 7712 and `thermal_frames` 7714).
- Tools: git 2.55, gcc (msys64 ucrt64), ffmpeg 9.0.1 present; octave, pandoc, cmake absent (not needed).
- Network: PyPI reachable (5 s probe, HTTP 200) on 2026-10-05.
- Environment variables used: `PYTHONUTF8=1`. The venv python resolves both `thermalanomaly` and `satsim`.

Run the suite: `.venv-nasaplan\Scripts\python.exe -m pytest -q -p no:cacheprovider --junitxml=reports/junit.xml`
