"""E5 Task 1: registry additions, Qwen 3 template, the no-system route, stage 0 rules (scripts/fa_e5.py). Tokenizers only.
Plan research/plans/2026-11-19-fa-e5-qwen-family-freeform.md rev 2 (5b4c2dc).

    HF_HUB_OFFLINE=1 PYTHONPATH=$PWD:$PWD/scripts .venv/bin/python -m pytest tests/test_fa_e5.py -q
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]


def _shas(import_e5: bool) -> dict:
    code = ("import sys, json; sys.path[:0] = ['scripts', '.']\n"
            + ("import fa_e5\n" if import_e5 else "") + "import fa_e1; print(json.dumps(fa_e1.code_shas()))")
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, check=True)
    return json.loads(out.stdout.strip().splitlines()[-1])


def test_e1_code_unchanged_by_import():
    before, after = _shas(False), _shas(True)
    assert before == after
    fz = json.loads((ROOT / "runs/fa_e1/freeze_amend2.json").read_text())
    assert after == fz["code"]                                   # E1's frozen code shas


import fa_e1 as E1  # noqa: E402
import fa_e5 as E5  # noqa: E402


def test_new_keys_inserted_without_overwrite():
    for k in ("qwen05b", "qwen3_17b", "qwen3_8b", "qwen3b_nosys"):
        assert k in E1.REGISTRY
    assert E1.REGISTRY["qwen15b"]["revision"] == "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"   # E1's entries as they are
    assert E1.REGISTRY["qwen7b"]["revision"] == "a09a35458c702b33eeacc393d103063234e8bc28"
    with pytest.raises(KeyError, match="already"):
        E5.insert("qwen7b", E5.NEW["qwen05b"])
    with pytest.raises(KeyError, match="already"):
        E5.insert("qwen05b", E5.NEW["qwen05b"])
    E5.register()                                                 # idempotent for its own entries
    assert E5.MODELS[0] == "qwen3b" and len(E5.MODELS) == 10


@pytest.mark.parametrize("key", ["qwen3_17b", "qwen3_8b"])
def test_qwen3_prompt_ends_with_empty_think_block(key):
    tok = E1.load_tokenizer(key)
    p = E1.rows("W", "P1")[0]["prompt"]
    txt = E5.prompt_text(tok, key, p, "P1")
    assert txt.endswith(E5.THINK_PROMPT_END)
    assert txt.count("<think>") == 1 and "<|im_start|>system" not in txt
    assert tok.decode([9788]) == " unknown" and tok.decode([21693]) == " Unknown"


def test_think_leak_flag():
    assert E5.think_leak("<think>\nhmm</think> Answer: Leeds")
    assert not E5.think_leak("Facts: x.\nAnswer: Leeds")


def test_nosys_route_drops_the_default_system_text():
    tok = E1.load_tokenizer("qwen3b")
    p = E1.rows("W", "P1")[0]["prompt"]
    std = E5.prompt_text(tok, "qwen3b", p, "P1")
    nos = E5.prompt_text(tok, "qwen3b_nosys", p, "P1")
    assert "You are Qwen" in std and "You are Qwen" not in nos
    assert nos.startswith("<|im_start|>system\n<|im_end|>\n<|im_start|>user\n")
    assert std.split("<|im_start|>user\n", 1)[1] == nos.split("<|im_start|>user\n", 1)[1]   # same user turn


def _rec(text, stop="eos", n=10):
    return {"text": text, "stop": stop, "gen_ids": list(range(n))}


def test_stage0_pass_rule():
    good = [_rec("Facts: A lives in Leeds.\nAnswer: Leeds")] * 18
    bad = [_rec(""), _rec("x", "max_new", E1.MAXNEW)]
    s = E5.stage0_pass(good + bad)
    assert s["pass"] and s["n_ok"] == 18 and s["empty"] == 1 and s["cut"] == 1 and s["marker_rate"] == 0.9
    rep = [_rec("Leeds Leeds Leeds Leeds Leeds")] * 3
    assert not E5.stage0_pass(good[:17] + rep)["pass"]
    assert not E5.stage0_pass(good)["pass"]                        # 18 rows, not 20


def test_pool_and_nosys_draws():
    import fa_screen as FS
    p, n = E5.pool_ids(), E5.nosys_ids()
    rows = {r["case_id"]: r for r in E1.rows("W", "P1")}
    assert len(p) == 60 and sum(rows[c]["set"] == "ANS" for c in p) == 36
    assert len(n) == 150 and sum(rows[c]["set"] == "ANS" for c in n) == 90
    assert not (set(p) | set(n)) & set(FS.stage0_ids())
    assert E5.pool_ids() == p and E5.nosys_ids() == n


@pytest.mark.parametrize("key", ["qwen05b", "qwen15b", "qwen7b", "qwen3_17b", "qwen3_8b", "qwen3b_nosys"])
def test_stop_ids_cover_generation_eos(key):
    """E1's engine requires the generation config's eos ids among the stop ids (checked from the cached config)."""
    import glob
    from memctl.analysis import families as F
    cfg = E1.REGISTRY[key]["cfg"]
    snap = glob.glob(str(Path.home() / f".cache/huggingface/hub/models--{cfg.model_id.replace('/', '--')}/snapshots/"
                         f"{E1.REGISTRY[key]['revision']}/"))
    assert snap, key
    gen = json.loads((Path(snap[0]) / "generation_config.json").read_text()).get("eos_token_id")
    assert set(gen) <= F.stop_ids(E1.load_tokenizer(key), cfg, gen)


def test_merge_reports_cut_counts(tmp_path):
    arm = {"pass": False, "cut": 3, "empty": 0, "think_leak": 0}
    d = {"model": "qwen3_8b", "arms": {"P1:stage0": arm, "P2:stage0": {**arm, "pass": True, "cut": 1}}}
    (tmp_path / "qwen3_8b").mkdir()
    (tmp_path / "qwen3_8b" / "stub_summary.json").write_text(json.dumps(d))
    s = E5.merge_summaries(tmp_path)
    assert s["gate"]["qwen3_8b"] == "not measurable" and s["stage0"]["qwen3_8b"] == {"P1": "FAIL", "P2": "PASS"}
    assert s["stage0_cuts"]["qwen3_8b"] == {"P1": {"cut": 3, "empty": 0, "think_leak": 0},
                                           "P2": {"cut": 1, "empty": 0, "think_leak": 0}}



def test_stage0_repetition_on_final_span_and_p1_gate(tmp_path):
    note = "Paul lives in Leeds. Kate lives in York. Alice lives in Derby. "
    ok20 = [_rec(note + "Answer: Leeds")] * 20                          # 'lives in' x 3 in the note only
    assert E5.stage0_pass(ok20)["pass"]
    assert not E5.stage0_pass([_rec(note + "Answer: Leeds Leeds Leeds Leeds")] * 20)["pass"]
    good = {"pass": True, "cut": 0, "empty": 0, "think_leak": 0}
    d = {"model": "qwen15b", "arms": {"P1:stage0": good, "P2:stage0": {**good, "pass": False}}}
    (tmp_path / "qwen15b").mkdir()
    (tmp_path / "qwen15b" / "stub_summary.json").write_text(json.dumps(d))
    s = E5.merge_summaries(tmp_path)
    assert s["gate"]["qwen15b"] == "PASS" and s["p2_flagged"] == ["qwen15b"]
