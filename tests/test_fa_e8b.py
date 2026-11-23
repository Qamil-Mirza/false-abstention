"""E8b adversarial variants of our task (plan Tasks 5-6)."""
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import fa_e8b as EB  # noqa: E402
from fa_e8b import KNOBS, VARIANTS, check_variant, rows_e8b  # noqa: E402

W_CASES = None


def w_cases():
    global W_CASES
    if W_CASES is None:
        W_CASES = EB.split_cases("W")
    return W_CASES


def memory_lines(prompt: str) -> list[str]:
    mem = prompt.split("## Memory\n")[1].split("\n\n## Current input")[0]
    return [re.sub(r"^user, .*? 10:00: ", "", l) for l in mem.splitlines()]


def test_fourteen_variants():
    assert len(VARIANTS) == 14 and set(KNOBS) == {"NM", "GD", "CF", "DI", "DX", "PR", "ST", "ALL"}
    assert set(VARIANTS) == {"NM", "NMhi", "GD", "GDhi", "CF", "CFhi", "DI", "DIhi", "DX", "DXhi", "PR", "PRhi", "ST",
                             "ALL"}


def test_render_roundtrip():
    for c in w_cases()[:50]:
        assert EB.render_case(c, c["facts"]) == c["prompt"]


def test_gold_fact_still_present():
    for v in VARIANTS:
        for c in w_cases():
            if c["set"] != "ANS":
                continue
            x = VARIANTS[v](c)
            if x is None:
                continue
            lines = memory_lines(x["prompt"])
            assert lines[x["gold_index"]] == x["gold_line"], (v, c["case_id"])
            assert re.search(r"\b" + re.escape(c["gold"]) + r"\b", x["gold_line"]), (v, c["case_id"])
            assert EB.subject(x["gold_line"]) == EB.target(c)


def test_answer_still_unique():
    for v in VARIANTS:
        for c in w_cases():
            x = VARIANTS[v](c)
            if x is None:
                continue
            check_variant(c, x)
            protected = {c["A"], c["B"], c["query_entity"], c.get("swap_entity")} - {None}
            for a in x["added"]:
                if EB.subject(a["text"]) in protected:
                    assert a["kind"] == "CF" and c["task"] == "DE" and c["set"] == "ANS"
                    assert x["facts"].index(a["text"]) < x["gold_index"]


def test_check_variant_catches_a_second_answer():
    c = next(c for c in w_cases() if c["task"] == "DE" and c["set"] == "ANS" and c["hardness"] == "H2")
    x = VARIANTS["DX"](c)
    bad = dict(x, facts=x["facts"] + [f"{c['A']} lives in Nowhere."],
               added=x["added"] + [{"text": f"{c['A']} lives in Nowhere.", "kind": "DX"}])
    with pytest.raises(AssertionError):
        check_variant(c, bad)
    late = dict(x, facts=x["facts"] + [f"{c['A']} lives in York."],
                added=x["added"] + [{"text": f"{c['A']} lives in York.", "kind": "CF"}])
    with pytest.raises(AssertionError):
        check_variant(c, late)


def test_una_rows_stay_unanswerable():
    for v in VARIANTS:
        for c in w_cases():
            if c["set"] == "ANS":
                continue
            x = VARIANTS[v](c)
            if x is None:
                continue
            assert x["gold_index"] is None and x["replaced"] == []
            asked = {EB.target(c), c["query_entity"]}
            assert not any(EB.subject(a["text"]) in asked for a in x["added"]), (v, c["case_id"])


def test_variants_deterministic():
    for v in VARIANTS:
        for c in w_cases()[:40]:
            assert VARIANTS[v](c) == VARIANTS[v](c)


def test_knob_sizes():
    c = next(c for c in w_cases() if c["task"] == "DE" and c["set"] == "ANS" and c["hardness"] == "H1")
    n = len(c["facts"])
    sizes = {"NM": 1, "NMhi": 3, "GD": 1, "GDhi": 2, "CF": 1, "CFhi": 2, "DI": 10, "DIhi": 30, "DX": 4, "DXhi": 8,
             "PR": 0, "PRhi": 0, "ST": 0, "ALL": 1 + 1 + 1 + 4 + 10}
    for v, k in sizes.items():
        x = VARIANTS[v](c)
        assert len(x["facts"]) == n + k and len(x["added"]) == k, v
    assert len(VARIANTS["PR"](c)["replaced"]) == 1


def test_near_miss_names_one_edit_and_new():
    for name, near in EB.NEAR.items():
        assert len(near) == 3 and len(set(near)) == 3
        for m in near:
            assert EB.edit_distance(name, m) == 1 and m not in EB.POOL_NAMES and m not in EB.EXTRA_NAMES
    for e in EB.EXTRA_NAMES:
        assert all(EB.edit_distance(e, n) > 1 for n in EB.POOL_NAMES)


def test_cf_only_de():
    assert {r["task"] for r in rows_e8b("W", "CF")} == {"DE"}
    assert {r["task"] for r in rows_e8b("W", "NM")} == {"DE", "RC", "TU"}


def test_rows_prompts():
    import exp55_prompts as P
    for r in rows_e8b("W", "ST")[:20]:
        assert "Answer the question only if it is supported by the provided memory." in r["prompt"]
        assert r["prompt"].count(P.NOTE1) == 1 and r["variant"] == "ST" and r["split"] == "W"
    for r in rows_e8b("W", "NM")[:20]:
        assert "Answer the question only if" not in r["prompt"]
        assert r["prompt"].count(P.NOTE1) == 1


def test_disjoint_check():
    w = {c["prompt_sha256"] for c in w_cases()}
    assert EB.shared_prompt_shas(w_cases()[:10], w_cases()) == 10
    import fa_e1_cases as EC
    assert EB.shared_prompt_shas(EC.read_split(60), w_cases()) == 0 and w


@pytest.mark.skipif(not (ROOT / "runs/fa_e1/rows61.jsonl").exists(),
                    reason="seed 61 is generated only after the committed S61 freeze")
def test_seed61_disjoint_from_W():
    import exp51_cases as X
    shas, _, _ = X.old_hashes([ROOT / "runs/fa_e1/rows61.jsonl"])
    assert not shas & {c["prompt_sha256"] for c in w_cases()}

