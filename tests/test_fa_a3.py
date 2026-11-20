"""A3 (scripts/fa_a3.py): plan research/plans/2026-11-19-fa-a1-a4-analyses.md tests. Needs the SQuAD 2.0 dev file at
cache/fa_a3/dev-v2.0.json (sha pinned in fa_a3.DEV_SHA).

    PYTHONPATH=$PWD:$PWD/scripts .venv/bin/python -m pytest tests/test_fa_a3.py -q
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import exp55_prompts as P  # noqa: E402
import fa_a3 as A3  # noqa: E402


@pytest.fixture(scope="module")
def drawn():
    return A3.draw()


def test_draw_counts_seed_one_per_passage(drawn):
    assert len(drawn) == 200
    assert sum(r["set"] == "ANS" for r in drawn) == 100 and sum(r["set"] == "UNA" for r in drawn) == 100
    assert len({(r["article"], r["paragraph"]) for r in drawn}) == 200
    assert len({r["squad_id"] for r in drawn}) == 200
    assert all(len(r["context"].split()) <= 250 for r in drawn)
    assert all(r["gold"] for r in drawn if r["set"] == "ANS") and all(not r["gold"] for r in drawn if r["set"] == "UNA")
    assert drawn == A3.draw()                                              # seeded


def test_draw_matches_dev_file(drawn):
    d = json.loads(A3.DEV.read_text())
    by = {q["id"]: (a, p, q) for a in d["data"] for p in a["paragraphs"] for q in p["qas"]}
    for r in drawn:
        a, p, q = by[r["squad_id"]]
        assert p["context"] == r["context"] and q["is_impossible"] == (r["set"] == "UNA")
        assert sorted({x["text"] for x in q["answers"]}) == r["gold"]


def test_slice_file_sha_if_written():
    if not A3.SLICE.exists():
        pytest.skip("slice not drawn yet")
    meta = json.loads(A3.SLICE_META.read_text())
    assert A3.sha_file(A3.SLICE) == meta["sha256"] and meta["n"] == 200
    assert [json.loads(l) for l in A3.SLICE.read_text().splitlines()] == A3.draw()


def test_head_equals_e1_p0_header():
    import fa_e1 as E1
    r = json.loads(E1.CASES54.read_text().splitlines()[0])
    assert r["prompt"].startswith(A3.HEAD)


def test_render_option_present_absent(drawn):
    r = drawn[0]
    p0 = A3.render_p0(r)
    p1, p2 = P.build(p0, "P1"), P.build(p0, "P2")
    assert P.TASK1 in p1 and P.NOTE1 in p1
    assert P.TASK1 not in p2 and P.NOTE1 not in p2 and "unknown" not in p2
    assert " ".join(r["context"].split()) in p1 and ("Question: " + r["question"] + "\n\nNote:") in p1
    assert p1.count("## Memory\n") == 1 and p1.endswith("Note:")


@pytest.mark.parametrize("s,want", [
    ("The Normans", "normans"), ("Rollo's", "rollos"), ("  a  Big, Dog. ", "big dog"),
    ("10th and 11th centuries", "10th and 11th centuries"), ("An apple", "apple"), ("Theatre", "theatre")])
def test_normalize_official(s, want):
    assert A3.normalize(s) == want


def test_span_label_mapping():
    ans = {"set": "ANS", "gold": ["Denver Broncos", "the Broncos"]}
    una = {"set": "UNA", "gold": []}

    def p(kind, value=None, rv=()):
        return {"final_kind": kind, "final_value": value, "reasoning_values": list(rv)}
    assert A3.label(p("value", "Denver Broncos"), ans) == "gold"
    assert A3.label(p("value", "the Denver Broncos."), ans) == "gold"
    assert A3.label(p("value", "Broncos"), ans) == "gold"                    # "the Broncos" normalises to "broncos"
    assert A3.label(p("value", "The Broncos won"), ans) == "gold"            # gold contained as whole words
    assert A3.label(p("value", "Bronco"), ans) == "other"
    assert A3.label(p("value", "Carolina Panthers"), ans) == "other"
    assert A3.label(p("hedged", "Denver Broncos"), ans) == "other"
    assert A3.label(p("abstain"), ans) == "abstain"
    assert A3.label(p("abstain"), una) == "abstain"
    assert A3.label(p("value", "x"), una) == "answer" and A3.label(p("several"), una) == "answer"
    assert A3.label(p("none"), una) == "other"
    assert A3.ntr(p("abstain", rv=["Denver Broncos"]), ans) and not A3.ntr(p("abstain", rv=["Panthers"]), ans)
    assert not A3.matches_span("1990", ["1"])                                # word boundaries


# ---------------------------------------------------------------------------------------------- add-ons (fa_a3_read)

def test_e6_pick_seeded_and_filtered():
    import fa_a3_read as R
    lab = []
    for m in ("qwen3b", "llama3b"):
        for i in range(8):
            lab.append({"model": m, "arm": "P1", "case_id": f"A3-ANS-{i}", "set": "ANS", "label": "abstain" if i % 2 else "gold"})
            lab.append({"model": m, "arm": "P1", "case_id": f"A3-UNA-{i}", "set": "UNA", "label": "answer" if i % 2 else "abstain"})
            lab.append({"model": m, "arm": "P2", "case_id": f"A3-ANS-{i}", "set": "ANS", "label": "abstain"})
    pick = R.e6_pick(lab)
    assert len(pick) == 10 and pick == R.e6_pick(list(reversed(lab)))
    keep = {(x["model"], x["case_id"]): x for x in lab if x["arm"] == "P1"}
    for p in pick[:5]:
        x = keep[(p["model"], p["case_id"])]
        assert p["kind"] == "ANS_abstain" and x["set"] == "ANS" and x["label"] == "abstain"
    for p in pick[5:]:
        x = keep[(p["model"], p["case_id"])]
        assert p["kind"] == "UNA_answer" and x["set"] == "UNA" and x["label"] == "answer"


def test_maxnew_hits_counts(tmp_path, monkeypatch):
    import fa_a3_read as R
    import fa_e1 as E1
    rs = A3.rows("P1")[:3]
    for i, r in enumerate(rs):
        A3.CM.write_json(E1.b0_path(tmp_path, "qwen3b", "P1", A3.SPLIT, r["case_id"]),
                         {"case_id": r["case_id"], "stop": "max_new" if i == 1 else "eos"})
    out = R.maxnew_hits(tmp_path)
    assert out["per_model"]["qwen3b"]["P1"] == {"n": 3, "max_new_hits": 1, "case_ids": [rs[1]["case_id"]]}
    assert out["per_model"]["llama3b"]["P2"]["n"] == 0 and out["max_new"] == 256
