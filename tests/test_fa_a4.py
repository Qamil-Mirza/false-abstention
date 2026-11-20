"""A4 (scripts/fa_a4.py): plan research/plans/2026-11-19-fa-a1-a4-analyses.md tests. `model` tests load Qwen 2.5 3B
Instruct fp32 (CPU) with E2's W base records.

    HF_HUB_OFFLINE=1 PYTHONPATH=$PWD:$PWD/scripts .venv/bin/python -m pytest tests/test_fa_a4.py -q
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import fa_a4 as A4  # noqa: E402


@pytest.fixture(scope="module")
def rows():
    return A4.a4_rows()


def test_populations(rows):
    fa = [x for x in rows if x["klass"] == "FA"]
    assert len(fa) == 171 and sum(x["ntr"] for x in fa) == 158
    assert all(x["row"]["split"] == "W" for x in rows)


def test_clean_note_templates(rows):
    """Per task, from the case facts: gold named once, one sentence per fact, every sentence a core fact (TU: the
    move fact without "Later, ")."""
    seen = set()
    for x in rows:
        r = x["row"]
        s = A4.clean_sentences(r)
        note = A4.clean_note(r)
        assert note.count(r["gold"]) == 1 and "\n" not in note
        core = [r["facts"][i] for i in r["core_fact_indices"]]
        for t in s:
            assert t in core or ("Later, " + t) in core
        n = {"DE": 1, "RC": 2, "TU": 1}[r["task"]]
        assert len(s) == n, (r["case_id"], s)
        seen.add(r["task"])
    assert seen == {"DE", "RC", "TU"}


def test_examples():
    r = {"case_id": "x", "task": "RC", "gold": "Leeds", "facts": ["Kate's supervisor is Peter.", "Peter works in Leeds.",
         "Peter works as a chef."], "core_fact_indices": [0, 1, 2]}
    assert A4.clean_note(r) == "Kate's supervisor is Peter. Peter works in Leeds."
    r = {"case_id": "x", "task": "TU", "gold": "Leeds", "facts": ["Kate lived in York.", "Later, Kate moved to Leeds."],
         "core_fact_indices": [0, 1]}
    assert A4.clean_note(r) == "Kate moved to Leeds."


def test_wrong_note(rows):
    for x in rows:
        r = x["row"]
        n, src = A4.wrong_note(r)
        c, _ = A4.wrong_city(r)
        assert r["gold"] not in n and c in n and c != r["gold"]
        if src == "memory":
            assert c in r["cities_in_prompt"]
        assert A4.wrong_note(r) == (n, src)                     # seeded per row


def test_wrong_city_is_a_city(rows):
    """Every wrong note names a real city (memory or the case's named pool), at least 3 letters, never gold."""
    from memctl.analysis import grade51 as GR
    srcs = set()
    for x in rows:
        r = x["row"]
        c, src = A4.wrong_city(r)
        srcs.add(src)
        assert c in GR.MAIN_CITIES and len(c) >= 3 and c != r["gold"], (r["case_id"], c)
        if src == "pool":
            assert c not in r["cities_in_prompt"]
    assert srcs == {"memory", "pool"}


def test_twins(rows):
    base = A4.H.w_base()
    by = {}
    for y in base:
        by.setdefault(y["row"]["base_key"], []).append(y)
    for x in rows:
        if x["klass"] != "FA":
            continue
        tw = A4.twin_of(x, by)
        if tw is not None:
            assert tw["klass"] == "C" and tw["row"]["base_key"] == x["row"]["base_key"]
            assert tw["row"]["rep"] != x["row"]["rep"]


# ---------------------------------------------------------------------------------------------- model

@pytest.fixture(scope="module")
def eng():
    return A4.H.engine()


@pytest.mark.model
def test_forced_ids_equal_prompt_note_marker(eng, rows):
    base = A4.H.w_base()
    by = {}
    for y in base:
        by.setdefault(y["row"]["base_key"], []).append(y)
    for x in rows[:30]:
        for a in A4.arms_for(eng, x, by):
            dec = eng.tok.decode(a["suffix"])
            if a["name"] == "own":
                assert a["suffix"] == list(x["rec"]["gen_ids"][:x["rec"]["j"]])
                assert dec.rstrip().endswith("Answer:")
            else:
                assert dec == a["note"] + A4.MARK


@pytest.mark.model
def test_own_note_reproduces_base_20(eng, rows):
    """The own-note arm reproduces the base outcome (FA -> unknown, C -> gold) on 20 rows (10 FA, 10 C)."""
    import fa_e1 as E1
    U = E1.unknown_set(eng.tok)["ids"]
    tc = A4.CM.t_cities()
    pick = [x for x in rows if x["klass"] == "FA"][:10] + [x for x in rows if x["klass"] == "C"][:10]
    agree = 0
    for x in pick:
        own = [a for a in A4.arms_for(eng, x, {}) if a["name"] == "own"]
        res = A4.run_row(eng, x, own, U, tc)["own"]
        agree += res["cls"] == {"FA": "abstention", "C": "gold"}[x["klass"]]
    assert agree == 20, agree
