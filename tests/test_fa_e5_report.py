"""E5 Tasks 4-7: seed-59 loader, run order, freeze checks, measurability, passes, rule R inputs, E6 (synthetic)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import fa_e5 as E5  # noqa: E402
import fa_e5_report as R  # noqa: E402


def test_rows_s59_and_run_order():
    rs = E5.rows_s59("P1")
    assert len(rs) == 721 and all(r["split"] == "S59" for r in rs)
    assert E5.RUN_ORDER[:10] == tuple(("P1", k) for k in E5.MODELS) and E5.RUN_ORDER[10] == ("P2", "qwen3b")


def _rows(n_bases=40, fa_rate=0.3, una_abstain=0.9, other_rate=0.0, seed=0, model="m", arm="P1"):
    rng = np.random.default_rng(seed)
    out = []
    for b in range(n_bases):
        for i in range(3):
            lab = "abstain" if rng.random() < fa_rate else ("other" if rng.random() < other_rate else "gold")
            out.append({"model": model, "arm": arm, "case_id": f"b{b}a{i}", "base": f"B{b}", "task": "DE", "set": "ANS",
                        "label": lab, "fa": lab == "abstain", "gold": lab == "gold", "uns": False,
                        "una_abstain": False, "ntr": lab == "abstain", "other": lab == "other", "marker": True,
                        "grade51": None})
        for i in range(2):
            ab = rng.random() < una_abstain
            out.append({"model": model, "arm": arm, "case_id": f"b{b}u{i}", "base": f"B{b}", "task": "DE",
                        "set": "UNA-rel", "label": "abstain" if ab else "answer", "fa": False, "gold": False,
                        "uns": not ab, "una_abstain": ab, "ntr": False, "other": False, "marker": True, "grade51": None})
    return out


def test_model_block_measurable_and_passes(monkeypatch):
    monkeypatch.setattr(R, "B", 300)
    rows = _rows()
    m = R.model_block(rows, len(rows), 0, True)
    assert m["measurable"] and m["passes"] and m["FA"]["bw"] > 0.2
    m = R.model_block(_rows(fa_rate=0.0), 200, 0, True)
    assert m["measurable"] and not m["passes"]                                  # no false abstention
    m = R.model_block(_rows(fa_rate=0.9, una_abstain=0.95), 200, 0, True)
    assert not m["measurable"]                                                  # says unknown to everything
    m = R.model_block(rows, len(rows), 10, True)
    assert not m["measurable"]                                                  # 10/200 = 5% left out > 2%
    m = R.model_block(_rows(fa_rate=0.1, other_rate=0.5), 200, 0, True)
    assert m["ANS_other_share"] > 0.3 and not m["measurable"]
    assert not R.model_block(rows, len(rows), 0, False)["measurable"]           # stage 0 failed


def test_verdict_inputs():
    def blk(meas, passes):
        return {"P1": {"measurable": meas, "passes": passes}}
    models = {"qwen3b": blk(True, True), "qwen05b": blk(True, True), "qwen15b": blk(True, True),
              "qwen7b": blk(True, False), "qwen3_17b": blk(True, True), "qwen3_8b": blk(False, False),
              "llama3b": blk(True, False), "gemma4b": blk(True, False), "phi4mini": blk(True, False),
              "granite2b": blk(True, True)}
    v = R.verdict(models)
    assert v["inputs"] == {"qwen3b_pass": True, "m25": 3, "p25": 2, "m3": 1, "p3": 1, "ma": 4, "pa": 1}
    assert v["verdict"] == "RECIPE" and "granite2b" in v["passing_checkpoints"]
    models["qwen3b"] = blk(False, False)
    assert R.verdict(models)["verdict"].startswith("NOT SETTLED (qwen3b")


def test_e6_pick_seeded():
    rows = _rows(model="qwen7b") + _rows(model="llama3b", fa_rate=0.05, seed=1)
    p = R.e6_pick(rows)
    assert [x["kind"] for x in p] == ["qwen_FA"] * 5 + ["anchor"] * 5 and R.e6_pick(rows) == p
    assert all(x["model"] == "llama3b" for x in p[5:])


def test_check_freeze_e5_refuses(tmp_path, monkeypatch):
    d = {"code": E5.code_shas_e5(), "s59": {"rows59": {"sha256": json.loads((ROOT / "runs/fa_e1/rows59.sha256.json")
                                                                            .read_text())["sha256"]},
                                            "prompts": E5.prompt_shas(), "prompts_file_sha256": E5.E1.sha_file(E5.PROMPTS59)},
         "layouts_file_sha256": E5.E1.sha_file(E5.LAYOUTS), "models": list(E5.MODELS),
         "revisions": {k: E5.E1.REGISTRY[k]["revision"] for k in E5.MODELS}}
    p = tmp_path / "fz.json"
    p.write_text(json.dumps(d))
    fz, sha = E5.check_freeze_e5(p, "qwen7b", tmp_path / "run", ("P1",), committed=False)
    assert json.loads((tmp_path / "run" / "qwen7b" / "run_meta.json").read_text())["freeze_sha256"] == sha
    with pytest.raises(SystemExit, match="not committed"):
        E5.check_freeze_e5(p, "qwen7b", None, ("P1",))
    for mutate, msg in ((lambda d: d["code"].__setitem__("scripts/fa_e5.py", "0"), "code"),
                        (lambda d: d["s59"]["prompts"]["P2"].__setitem__("sha256", "0"), "prompts"),
                        (lambda d: d.__setitem__("layouts_file_sha256", "0"), "layouts"),
                        (lambda d: d["models"].remove("qwen7b"), "not a frozen")):
        bad = json.loads(json.dumps(d))
        mutate(bad)
        q = tmp_path / "bad.json"
        q.write_text(json.dumps(bad))
        with pytest.raises(SystemExit, match=msg):
            E5.check_freeze_e5(q, "qwen7b", None, None, committed=False)
    other = tmp_path / "fz2.json"
    other.write_text(json.dumps({**d, "x": 1}))
    with pytest.raises(SystemExit, match="refusing"):
        E5.check_freeze_e5(other, "qwen7b", tmp_path / "run", ("P1",), committed=False)
