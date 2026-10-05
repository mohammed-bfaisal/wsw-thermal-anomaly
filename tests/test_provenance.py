"""docs/NASA_PROVENANCE.yaml follows the PLAN_00 schema; every cited test and source file exists; every module with
a NASA-INSPIRATION header is listed."""

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
KEYS = {"id", "experiment", "nasa_source", "licence", "role", "our_files", "summary", "adaptation", "verification",
        "status", "notes"}
ROLES = {"ORACLE", "DESIGN-REFERENCE", "PORTED-IDEA", "COPIED-WITH-NOTICE", "CITED-ONLY"}


def test_provenance_schema_and_references():
    entries = yaml.safe_load((ROOT / "docs" / "NASA_PROVENANCE.yaml").read_text(encoding="utf-8"))
    ids = [e["id"] for e in entries]
    assert len(ids) == len(set(ids))
    listed = set()
    for e in entries:
        assert set(e) == KEYS, e["id"]
        assert e["role"] in ROLES and e["status"] in {"used", "unavailable-locally", "rejected"}
        assert {"repo", "commit", "path", "symbol"} <= set(e["nasa_source"])
        for f in e["our_files"]:
            assert (ROOT / f).exists(), f
            listed.add(f)
        for v in e["verification"]:
            assert (ROOT / v.split("::")[0]).exists(), v
    headed = {str(p.relative_to(ROOT)).replace("\\", "/") for p in (ROOT / "src").rglob("*.py")
              if "NASA-INSPIRATION" in p.read_text(encoding="utf-8")}
    assert headed <= listed, headed - listed
