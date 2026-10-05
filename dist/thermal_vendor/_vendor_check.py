"""Drift check for the vendored copy: re-hash every file against VENDOR_MANIFEST.json."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


def verify_manifest(folder: str | Path | None = None) -> list[str]:
    """Return the list of files whose sha256 differs from the manifest (empty list = no drift)."""
    d = Path(folder) if folder else Path(__file__).resolve().parent
    man = json.loads((d / "VENDOR_MANIFEST.json").read_text())
    bad = []
    for name, info in man["files"].items():
        p = d / name
        if not p.exists() or hashlib.sha256(p.read_bytes()).hexdigest() != info["sha256"]:
            bad.append(name)
    return bad
