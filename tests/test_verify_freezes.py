"""scripts/verify_freezes.py (plan research/plans/2026-11-20-repo-split-and-fa-release.md, Task 4)."""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import verify_freezes as V  # noqa: E402


def test_verify_freezes_clean():
    assert V.verify_freezes(ROOT) == []


def test_pins_found():
    import json
    fz = json.loads((ROOT / "runs/fa_e7/freeze.json").read_text())
    paths = {p for p, _ in V.pins(fz)}
    assert "scripts/fa_e7.py" in paths and "scripts/fa_e5_judge.py" in paths


def test_verify_freezes_detects_edit(tmp_path):
    import json
    fz_rel = "runs/fa_e7/freeze.json"
    fz = json.loads((ROOT / fz_rel).read_text())
    pinned = [p for p, _ in V.pins(fz) if (ROOT / p).exists()]
    (tmp_path / "runs/fa_e7").mkdir(parents=True)
    shutil.copy(ROOT / fz_rel, tmp_path / fz_rel)
    if (ROOT / "REPIN.md").exists():                       # the release tree's re-pins
        shutil.copy(ROOT / "REPIN.md", tmp_path / "REPIN.md")
    for p in pinned:
        (tmp_path / p).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / p, tmp_path / p)
    assert V.verify_freezes(tmp_path) == []
    target = "scripts/fa_e7.py"
    with open(tmp_path / target, "a") as f:
        f.write("\n# edit\n")
    msgs = V.verify_freezes(tmp_path)
    assert len(msgs) == 1 and target in msgs[0]


def test_missing_code_is_error(tmp_path):
    (tmp_path / "runs/x").mkdir(parents=True)
    (tmp_path / "runs/x/freeze.json").write_text(
        '{"code": {"scripts/gone.py": "' + "0" * 64 + '", "runs/x/data.jsonl": "' + "1" * 64 + '"}}')
    msgs = V.verify_freezes(tmp_path)
    assert len(msgs) == 1 and "scripts/gone.py is missing" in msgs[0]


def test_spec_files_are_provenance(tmp_path):
    (tmp_path / "runs/x").mkdir(parents=True)
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs/plan.md").write_text("edited later")
    (tmp_path / "runs/x/freeze.json").write_text('{"spec_files": {"docs/plan.md": "' + "2" * 64 + '"}}')
    assert V.verify_freezes(tmp_path) == []
    assert len(V.provenance_changes(tmp_path)) == 1
