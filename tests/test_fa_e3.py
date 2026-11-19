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


# ---------------------------------------------------------------------------------------------- Task 3

def test_e1_freeze_and_code_untouched(tmp_path, monkeypatch):
    """Building E3 rows and layouts (a dry run of the E3 plan) changes neither E1's freeze nor E1's code."""
    import json
    fz = json.loads(E3.E1_FREEZE.read_text())
    before = E1.sha_file(E3.E1_FREEZE)
    monkeypatch.setattr(E3, "OUT", tmp_path)
    for cond in E3.CONDITIONS:
        assert E3.rows_e3("W", cond)
    assert E1.sha_file(E3.E1_FREEZE) == before
    for f in ("scripts/fa_e1.py", "scripts/fa_e1_report.py", "scripts/fa_e1_cases.py"):
        assert E1.sha_file(ROOT / f) == fz["code"][f], f


def test_paths_under_fa_e3():
    r = E3.rows_e3("W", "Pconf")[0]
    p = E1.b0_path(E3.root_e3("W"), "qwen3b", "Pconf", r["split"], r["case_id"])
    assert p.is_relative_to(ROOT / "runs/fa_e3") and not p.is_relative_to(E1.OUT)


def test_layout_memory_estimate():
    for k in E3.gated_models():
        for cond in E3.CONDITIONS:
            L = E3.max_len_e3(k, cond)
            assert E1.mem_bytes(k, L, E3.layout_e3(k, cond)) <= E1.A40_BUDGET


def test_only_gated_models():
    g = E3.gated_models()
    assert set(g) == {"qwen3b", "llama3b", "gemma4b", "phi4mini", "granite2b"}
    assert E3.arms_e3("qwen3b", "W") == E3.CONDITIONS
    for k in ("smol3b", "olmo1b", "falcon3b", "qwen3b_base"):
        with pytest.raises(SystemExit):
            E3.arms_e3(k, "W")


def test_ev_rows_and_variants_counts():
    w = E3.rows_e3("W", "P1")
    assert len(w) == 750
    for c in ("EVblock", "EVfront", "EVback"):
        ev = E3.rows_e3("W", c)
        assert len(ev) == sum(r["hardness"] != "H0" for r in w)
        assert all(r["case_id"].endswith("_" + c) for r in ev)
    assert all(E3.NOTE_CONF in r["prompt"] for r in E3.rows_e3("W", "Pconf"))


def test_baselines_same_device(tmp_path):
    """Each model's W P1 / P0 baselines and its E3 arms carry one engine fingerprint (one device)."""
    import json as _json
    import fa_e3 as E3
    for arm, eng in (("P1", {"device": "cuda"}), ("P0", {"device": "cuda"}), ("Pconf", {"device": "cuda"})):
        f = tmp_path / "qwen3b" / arm / "b0" / "W" / "x.json"
        f.parent.mkdir(parents=True)
        f.write_text(_json.dumps({"engine": eng}))
    tags = E3.device_tags(tmp_path, "qwen3b")
    assert set(tags) == {"P1", "P0", "Pconf"} and len(set().union(*tags.values())) == 1
    (tmp_path / "qwen3b" / "P0" / "b0" / "W" / "y.json").write_text(_json.dumps({"engine": {"device": "cpu"}}))
    assert len(set().union(*E3.device_tags(tmp_path, "qwen3b").values())) == 2
