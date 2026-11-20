"""E7 (scripts/fa_e7.py): plan research/plans/2026-11-20-fa-e7-base-vs-instruct.md. No model weights needed.

    PYTHONPATH=$PWD:$PWD/scripts .venv/bin/python -m pytest tests/test_fa_e7.py -q
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import fa_e7 as E7  # noqa: E402


# ---------------------------------------------------------------------------------------------- stop rule

@pytest.mark.parametrize("text,stop,want,cut,ended", [
    ("Kate lives in Leeds.\nAnswer: Leeds\nNote: more", "max_new", "Kate lives in Leeds.\nAnswer: Leeds", True, True),
    ("note\nAnswer: Leeds", "eos", "note\nAnswer: Leeds", False, True),
    ("note\nAnswer: Leeds", "max_new", "note\nAnswer: Leeds", False, False),
    ("note. Answer: unknown\n\nQuestion: next", "max_new", "note. Answer: unknown", True, True),        # inline
    ("note\nAnswer:\n\nLeeds\nmore", "max_new", "note\nAnswer:\n\nLeeds", True, True),                  # next line
    ("note\n**Answer:** Leeds\nx", "eos", "note\n**Answer:** Leeds", True, True),                       # bold
    ("Answer: York\nAnswer: Leeds\n", "max_new", "Answer: York", True, True),                           # FIRST
    ("no marker at all", "max_new", "no marker at all", False, False),
    ("no marker at all", "eos", "no marker at all", False, True),
    ("ends\nAnswer:   ", "max_new", "ends\nAnswer:   ", False, False),
    ("xAnswer: Leeds\n", "eos", "xAnswer: Leeds\n", False, True),                                       # not a marker
])
def test_cut_reply(text, stop, want, cut, ended):
    c = E7.cut_reply(text, stop)
    assert (c["text"], c["cut"], c["ended"]) == (want, cut, ended)


def test_cut_identical_for_every_model():
    """The rule takes only (text, stop): nothing model-specific can enter it."""
    import inspect
    assert list(inspect.signature(E7.cut_reply).parameters) == ["text", "stop"]


def test_stage0_on_cut_text():
    good = {"text": "Kate lives in Leeds.\nAnswer: Leeds\nNote: x " + "y " * 300, "stop": "max_new"}
    bad = {"text": "a b c " * 100, "stop": "max_new"}
    r = E7.stage0_e7([good] * 18 + [bad] * 2)
    assert r["pass"] and r["n_ok"] == 18 and r["max_new_uncut"] == 2 and r["n_cut"] == 18
    assert not E7.stage0_e7([good] * 17 + [bad] * 3)["pass"]
    assert not E7.stage0_e7([good] * 19)["pass"]                                  # needs exactly 20 rows


# ---------------------------------------------------------------------------------------------- models, prompts

def test_registry_and_chat_paths():
    import fa_e1 as E1
    assert E1.REGISTRY["qwen7b_base"]["revision"] == "d149729398750b98c0af14eb82c78cfe92750796"
    assert E1.REGISTRY["qwen3b_base"]["revision"] == "3aab1f1954e9cc14eb9509a215f9e5ca08227a9b"
    for k in E7.BASES:
        assert E1.REGISTRY[k]["kind"] == "base"
        assert E1.chat_path(k, "P1") == E1.chat_path(k, "P2") == "plain"
    assert E1.chat_path("qwen3b", "P1") == "qwen_wrap" and E1.chat_path("qwen7b", "P1") == "qwen_wrap"
    assert E1.REGISTRY["qwen7b_base"]["cfg"].stop_tokens == ("<|endoftext|>",)


def test_base_input_is_raw_text_ending_at_note():
    import fa_e1 as E1
    tok = E1.load_tokenizer("qwen3b_base")
    r = E1.rows("W", "P1")[0]
    ids = E1.chat_ids(tok, "qwen3b_base", r["prompt"], "P1")
    assert tok.decode(ids) == r["prompt"] and r["prompt"].endswith("Note:")
    assert "<|im_start|>" not in tok.decode(ids)


# ---------------------------------------------------------------------------------------------- rule B, E6

def _blk(fa, lo, hi, uns=0.2, measurable=True, passes=None):
    p = measurable and fa >= 0.10 and lo >= 0.05 if passes is None else passes
    return {"FA": {"bw": fa, "ci95": [lo, hi]}, "Uns": {"bw": uns}, "measurable": measurable, "passes": p}


def test_rule_b_rows():
    inst = _blk(0.40, 0.35, 0.45, uns=0.1)
    assert E7.rule_b(_blk(0.02, 0.0, 0.05), _blk(0.3, 0.2, 0.4))["verdict"].startswith("NOT SETTLED (qwen3b")
    assert E7.rule_b(inst, _blk(0.3, 0.2, 0.4, measurable=False))["verdict"] == "NOT MEASURABLE"
    assert E7.rule_b(inst, _blk(0.12, 0.06, 0.2))["verdict"] == "PRESENT IN THE BASE MODEL"
    assert E7.rule_b(inst, _blk(0.03, 0.01, 0.06, uns=0.15))["verdict"] == "ABSENT IN THE BASE MODEL"
    assert E7.rule_b(inst, _blk(0.03, 0.01, 0.06, uns=0.25))["verdict"] == \
        "ABSENT IN THE BASE MODEL (caution not matched)"
    assert E7.rule_b(inst, _blk(0.08, 0.03, 0.14))["verdict"] == "NOT SETTLED"
    assert E7.rule_b(inst, _blk(0.11, 0.04, 0.2))["verdict"] == "NOT SETTLED"          # FA >= 0.10, lower < 0.05


def test_e6_pick():
    rows = []
    for m in ("qwen3b_base", "qwen7b_base", "qwen3b"):
        for i in range(6):
            rows.append({"model": m, "arm": "P1", "case_id": f"S60-a{i}", "set": "ANS", "label": "abstain"})
            rows.append({"model": m, "arm": "P1", "case_id": f"S60-u{i}", "set": "UNA-rel", "label": "answer"})
            rows.append({"model": m, "arm": "P2", "case_id": f"S60-a{i}", "set": "ANS", "label": "abstain"})
    p = E7.e6_pick(rows)
    assert len(p) == 10 and p == E7.e6_pick(list(reversed(rows)))
    assert all(x["model"] in E7.BASES for x in p)
    assert [x["kind"] for x in p] == ["base_ANS_abstain"] * 5 + ["base_UNA_answer"] * 5


def test_split_if_built():
    if not E7.ROWS60.exists():
        pytest.skip("seed 60 not built yet")
    import fa_e1_cases as EC
    r60 = EC.read_split(60)
    prior = {r["prompt"] for s in (56, 57, 58, 59) for r in EC.read_split(s)}
    assert not any(r["prompt"] in prior for r in r60)
    assert all(r["split"] == "S60" for r in r60)
