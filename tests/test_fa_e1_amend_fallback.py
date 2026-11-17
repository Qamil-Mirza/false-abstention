"""The pod-side fallback swap (scripts/fa_e1_amend_fallback.py) on the committed amendment 1, in a temp dir."""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import fa_e1 as E1  # noqa: E402
import fa_e1_amend_fallback as AF  # noqa: E402
import fa_screen as FS  # noqa: E402

AM1 = ROOT / "runs/fa_e1/freeze_amend1.json"


@pytest.fixture
def env(tmp_path, monkeypatch):
    summ = tmp_path / "stage0_summary.json"
    shutil.copy(ROOT / "runs/fa_e1/pod_stub/stage0_stub_summary.json", summ)
    monkeypatch.setattr(AF, "SUMMARY", summ)
    parent = tmp_path / "fz" / "freeze_amend1.json"
    parent.parent.mkdir()
    shutil.copy(AM1, parent)
    return tmp_path, summ, parent


def _records(out, key, hits):
    ids = FS.stage0_ids()
    for arm in E1.arms_for(key):
        for i, c in enumerate(ids):
            p = E1.b0_path(out / "stage0", key, arm, "W", c)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps({"marker": i < hits, "row_s": 1.0}))


def test_merge_and_swap(env):
    tmp, summ, parent = env
    out = tmp / "pod"
    _records(out, "qwen15b", 18)                                         # 0.90 >= 0.75
    assert AF.merge(out, "qwen15b") == "PASS"
    assert json.loads(summ.read_text())["gate"]["llama8b"] == "PASS"     # the stub's gates kept
    p = AF.amend(out, parent, "qwen7b", "qwen15b")
    fz = json.loads(p.read_text())
    assert p.name == "freeze_amend2.json" and fz["parent_sha256"] == E1.sha_file(parent)
    assert "qwen7b" not in fz["models"] and "qwen15b" in fz["models"] and "qwen15b" not in fz["fallbacks"]
    assert "qwen7b:P1" not in fz["drop_order"] and "qwen15b:P1" in fz["drop_order"]
    assert fz["models"]["qwen3b"]["arms"]["P1fs"]["layout"] == 32         # amendment 1 carried
    assert fz["stage0"]["status"]["qwen15b"]["gate"] == "PASS" and "pending" not in fz


def test_fail_then_drop(env):
    tmp, summ, parent = env
    out = tmp / "pod"
    _records(out, "qwen15b", 10)                                         # 0.50
    assert AF.merge(out, "qwen15b") == "not measurable"
    with pytest.raises(AssertionError):
        AF.amend(out, parent, "qwen7b", "qwen15b")
    fz = json.loads(AF.amend(out, parent, "qwen7b", "none").read_text())
    assert "qwen7b" not in fz["models"] and not any(x.startswith("qwen7b:") for x in fz["drop_order"])
    assert len(fz["drop_order"]) == 22


def test_refused_after_s56_output(env):
    tmp, summ, parent = env
    out = tmp / "pod"
    _records(out, "qwen15b", 20)
    AF.merge(out, "qwen15b")
    x = out / "run" / "qwen3b" / "P1" / "b0" / "S56" / "c.json"
    x.parent.mkdir(parents=True)
    x.write_text("{}")
    with pytest.raises(SystemExit, match="refused"):
        AF.amend(out, parent, "qwen7b", "qwen15b")
