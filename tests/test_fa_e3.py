"""E3 Tasks 1-2: prompt variants and evidence repositioning (scripts/fa_e3.py). Prompts only.
Plan research/plans/2026-11-17-fa-e3-scenarios.md rev 2.

    PYTHONPATH=$PWD:$PWD/scripts .venv/bin/python -m pytest tests/test_fa_e3.py -q
"""
from __future__ import annotations

import difflib
import re
import sys
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import fa_e1 as E1  # noqa: E402
import fa_e3 as E3  # noqa: E402

DATE = re.compile(r"(\d{4}/\d{2}/\d{2})")


@pytest.fixture(scope="module")
def w1():
    return E1.rows("W", "P1")


@pytest.fixture(scope="module")
def w0():
    """W cases in the generator's form (P0 sentences), as stored in cases54."""
    return E1.rows("W", "P0")


# ---------------------------------------------------------------------------------------------- Task 1

def test_variant_only_changes_note(w1):
    for name, new in E3.VARIANTS.items():
        for r in w1:
            px = E3.variant(r["prompt"], name)
            sm = difflib.SequenceMatcher(None, r["prompt"], px, autojunk=False)
            ops = [(r["prompt"][a:b], px[c:d]) for tag, a, b, c, d in sm.get_opcodes() if tag != "equal"]
            removed = "".join(x for x, _ in ops)
            inserted = "".join(y for _, y in ops)
            assert len(removed) <= len(E3.P.NOTE1) and len(inserted) <= len(new)
            assert px.replace(new, E3.P.NOTE1) == r["prompt"]


def test_variant_raises_on_missing_or_double(w1):
    p = w1[0]["prompt"]
    with pytest.raises(ValueError):
        E3.variant(p.replace(E3.P.NOTE1, ""), "Pconf")
    with pytest.raises(ValueError):
        E3.variant(p + E3.P.NOTE1, "Pstrict")
    with pytest.raises(ValueError):                                # P0 text has NOTE0, not NOTE1
        E3.variant(E1.rows("W", "P0")[0]["prompt"], "Pconf")


def test_variant_keeps_answer_line(w1):
    for name in E3.VARIANTS:
        assert all(E3.variant(r["prompt"], name).count(E3.ANSWER_LINE) == 1 for r in w1[:100])


def test_scored_tasks():
    assert E3.scored_tasks("Pconf") == ("DE", "RC")
    assert E3.scored_tasks("Pstrict") == ("DE",)
    for c in ("P1", "P0", "P2", "EVblock", "EVfront", "EVback"):
        assert E3.scored_tasks(c) == ("DE", "RC", "TU")


# ---------------------------------------------------------------------------------------------- Task 2

def _lines(prompt):
    mem = prompt.split("## Memory\n")[1].split("\n\n## Current input")[0]
    return mem.split("\n")


def test_identity_reproduces_prompt(w0):
    for r in w0:
        assert E3._render(r, r["facts"]) == r["prompt"], r["case_id"]


def test_block_front_back_core_order(w0):
    for r in [x for x in w0 if x["hardness"] != "H0"]:
        core = [r["facts"][i] for i in sorted(r["core_fact_indices"])]
        for where in E3.EV:
            x = E3.reposition(r, where)
            ci = x["core_fact_indices"]
            assert ci == list(range(ci[0], ci[0] + len(core))) and [x["facts"][i] for i in ci] == core
            if where == "front":
                assert ci[0] == 0
            if where == "back":
                assert ci[-1] == len(x["facts"]) - 1
            if where == "block":
                assert ci[0] == sum(1 for i in range(len(r["facts"])) if i < min(r["core_fact_indices"])
                                    and i not in r["core_fact_indices"])
            assert x["case_id"] == f"{r['case_id']}_EV{where}" and x["source_case_id"] == r["case_id"]
            assert _lines(x["prompt"])[0].endswith(x["facts"][0])


def test_tu_order_kept(w0):
    for r in [x for x in w0 if x["task"] == "TU" and x["hardness"] != "H0" and x["set"] == "ANS"]:
        for where in E3.EV:
            f = E3.reposition(r, where)["facts"]
            li = next(i for i, s in enumerate(f) if " lived in " in s)
            mi = next(i for i, s in enumerate(f) if " moved to " in s)
            assert li < mi


def test_question_date_after_all_lines(w0):
    for r in [x for x in w0 if x["hardness"] != "H0"][:200]:
        for where in E3.EV:
            p = E3.reposition(r, where)["prompt"]
            dates = [DATE.search(l).group(1) for l in _lines(p)]
            q = DATE.search(p.split("## Current input\n")[1]).group(1)
            assert all(d < q for d in dates)


def test_una_swap_entity_one_job_line(w0):
    for r in [x for x in w0 if x["set"] == "UNA-swap"]:
        for where in E3.EV:
            x = E3.reposition(r, where)
            assert x["swap_entity"] == r["swap_entity"]
            ls = [f for f in x["facts"] if re.match(re.escape(r["swap_entity"]) + r"\b", f)]
            assert len(ls) == 1 and " works as " in ls[0]


def test_only_order_and_dates_change(w0):
    for r in [x for x in w0 if x["hardness"] != "H0"]:
        for where in E3.EV:
            x = E3.reposition(r, where)
            assert Counter(x["facts"]) == Counter(r["facts"])
            strip = lambda line: re.sub(r"^user, .*? 10:00: ", "", line)  # noqa: E731  (date and weekday)
            assert sorted(strip(l) for l in _lines(x["prompt"])) == sorted(strip(l) for l in _lines(r["prompt"]))
            assert x["prompt"].split("## Memory")[0] == r["prompt"].split("## Memory")[0]


def test_h0_raises(w0):
    with pytest.raises(ValueError):
        E3.reposition(next(x for x in w0 if x["hardness"] == "H0"), "front")
