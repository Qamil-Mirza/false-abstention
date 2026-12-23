from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]


def _sha(p) -> str:
    """sha256 of a file."""
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


@pytest.fixture
def no_build(monkeypatch):
    """Block building or writing a held-out split."""
    import fa_e1_cases as EC

    def boom(*a, **k):
        raise AssertionError("a held-out split was built in a test")
    monkeypatch.setattr(EC, "build_heldout", boom)
    monkeypatch.setattr(EC, "write_split", boom)
    return EC


def test_e12_pod2_settings_name_the_committed_files():
    """E12 pod settings match the committed freeze and split."""
    env = dict(l.split("=", 1) for l in (ROOT / "scripts/fa_e12_pod2_plan.env").read_text().splitlines()
               if "=" in l and not l.startswith("#"))
    assert env["OUT"] == env["OUTREL"] == "runs/fa_e12/S66" and env["POD_SCRIPT"] == "scripts/fa_e12_pod2.sh"
    assert env["FREEZE_SHA"] == _sha(ROOT / "runs/fa_e12/freeze.json")
    assert env["SPLIT_SHA"] == _sha(ROOT / "runs/fa_e12/heldout.json")
    bundle = env["BUNDLE_EXTRA"].strip('"').split()
    for need in ("scripts", "analysis", "runs/fa_e12/freeze.json", "runs/fa_e12/heldout.json", "runs/fa_e1/rows66.jsonl",
                 "tests/test_fa_e12_heads.py", "tests/conftest.py", "pyproject.toml"):
        assert need in bundle, need
    sh = ROOT / "scripts/fa_e12_pod2.sh"
    assert subprocess.run(["bash", "-n", str(sh)]).returncode == 0
    text = sh.read_text()
    assert "for st in device:200 gen66:300 arms:300 report:90; do" in text and "exit 10" in text
    assert text.index("export E12_WEIGHTS") < text.index("-m pytest -q -m model") < text.index("for st in device:200")


def test_e13_seed63_is_never_rebuilt(no_build, monkeypatch, tmp_path):
    """Seed 63 needs a freeze and is built only once."""
    import fa_e13_transplant as T
    with pytest.raises(SystemExit):
        T.check_freeze(tmp_path / "none.json", committed=False)
    monkeypatch.setattr(T, "check_freeze", lambda *a, **k: ({}, "f" * 64))
    with pytest.raises(SystemExit, match="built once"):
        T.build63()


def test_e16_rebuild67_stops_on_any_difference(no_build, monkeypatch, tmp_path):
    """The seed-67 rebuild stops on any changed row or prompt."""
    import fa_e9 as E9
    import fa_e16_fp32 as F
    import fa_e16_heldout as H
    with pytest.raises(SystemExit, match="rev-2 freeze"):
        F.check_freeze2(committed=False, path=tmp_path / "none.json")
    w = sorted(E9.task_rows("W"), key=lambda r: r["case_id"])
    fake = [r for r in w if r["set"] == "ANS"][:3] + [r for r in w if r["set"] != "ANS"][:2]
    monkeypatch.setattr(F, "check_freeze2", lambda **k: ({}, "f" * 64))
    monkeypatch.setattr(no_build, "read_split", lambda s: [])
    monkeypatch.setattr(no_build, "build_heldout", lambda seed, prior, info: ([dict(r) for r in fake], []))
    rsha = hashlib.sha256(F.serialise(fake)).hexdigest()
    prompts = H.build_prompts(H.split_rows(fake), {"seed": 67, "freeze_sha256": "r1" * 32, "split_rows_sha256": rsha})
    pp, hp = tmp_path / "prompts.json", tmp_path / "heldout67.json"
    pp.write_text(json.dumps(prompts) + "\n")
    ho = {"seed": 67, "prior_seeds": [56, 57], "rows_sha256": rsha, "prompts_sha256": _sha(pp),
          "freeze_sha256": "r1" * 32}
    hp.write_text(json.dumps(ho))
    res = F.rebuild67(heldout_path=hp, prompts_path=pp)
    assert res["equal_to_heldout67"] and res["n"] == 5
    hp.write_text(json.dumps({**ho, "rows_sha256": "0" * 64}))
    with pytest.raises(SystemExit, match="rebuilt rows sha"):
        F.rebuild67(heldout_path=hp, prompts_path=pp)
    hp.write_text(json.dumps({**ho, "prompts_sha256": "0" * 64}))
    with pytest.raises(SystemExit, match="re-rendered prompts"):
        F.rebuild67(heldout_path=hp, prompts_path=pp)
