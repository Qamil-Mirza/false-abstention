"""E8a (research/plans/2026-11-23-fa-elsewhere-search.md, Tasks 1-2): Commit-Abstain data, split, prompts, freeze."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import fa_e8a as A  # noqa: E402
from fa_e8a import ARMS, DATASETS, load, pinned_open_book_template, render, split  # noqa: E402

pytestmark = pytest.mark.skipif(not all((A.CACHE / Path(v).name).exists() for v in A.FILES.values()),
                                reason="needs the Commit-Abstain files (scripts/fa_e8a.py fetch)")


def test_split_is_stratified_and_disjoint():
    for ds in DATASETS:
        s = split(ds); rows = {r["case_id"]: r for r in load(ds)}
        assert len(s["dev"]) == len(s["heldout"]) == 500 and not set(s["dev"]) & set(s["heldout"])
        for half in s.values():
            assert sum(rows[c]["set"] == "ANS" for c in half) == 250


def test_cac_template_matches_pinned_source():
    assert A.CAC == pinned_open_book_template()


def test_forced_has_no_abstention_licence():
    p = render(load("squad")[0], "CACforced")
    assert "I don't know" not in p and "only if" not in p


def test_split_is_deterministic():
    assert split("musique") == split("musique")


def test_split_matches_committed_file():
    committed = json.loads(A.SPLIT_FILE.read_text())
    for ds in DATASETS:
        assert committed[ds] == split(ds)


def test_load_shape():
    for ds in DATASETS:
        rows = load(ds)
        assert len(rows) == 1000 and len({r["case_id"] for r in rows}) == 1000
        for r in rows:
            assert r["case_id"].startswith(ds + ":") and r["ds"] == ds
            assert (r["set"] == "ANS") == bool(r["gold"]) and all(isinstance(g, str) for g in r["gold"])


def test_render_arms():
    r = load("musique")[3]
    for a in ARMS:
        p = render(r, a)
        assert r["context"] in p and p.rstrip().endswith(r["question"]) or a == "CACnote"
    assert render(r, "CACnote").startswith(render(r, "CAC"))
    assert render(r, "CACnote").rstrip().endswith("'Answer: <short phrase>'.")
    with pytest.raises(KeyError):
        render(r, "P1")


# ---------------------------------------------------------------------------------------------- Task 2

def _fz(stage, cells=None):
    import fa_e1 as E1
    return {"stage": stage, "cells": cells, "revisions": {k: E1.REGISTRY[k]["revision"] for k in A.MODELS_ALL}}


def test_heldout_requires_frozen_cell():
    fz = _fz("heldout", cells=[["llama3b", "squad", "CAC"], ["llama3b", "squad", "CACforced"]])
    with pytest.raises(SystemExit, match="not in the held-out freeze"):
        A.run(None, "gemma4b", "squad", "heldout", ("CAC",), fz, "x")
    with pytest.raises(SystemExit, match="not in the held-out freeze"):
        A.run(None, "llama3b", "musique", "heldout", ("CAC",), fz, "x")
    with pytest.raises(SystemExit, match="not in the held-out freeze"):
        A.run(None, "llama3b", "squad", "heldout", ("CACnote",), fz, "x")


def test_heldout_freeze_without_cells_refused():
    with pytest.raises(SystemExit):
        A.run(None, "llama3b", "squad", "heldout", ("CAC",), _fz("heldout", cells=None), "x")
    with pytest.raises(SystemExit):
        A.build_freeze("heldout", None)


def test_dev_run_refuses_heldout_half():
    with pytest.raises(SystemExit, match="dev freeze"):
        A.run(None, "llama3b", "squad", "heldout", ("CAC",), _fz("dev"), "x")


def test_prompt_shas_stable():
    a, b = A.prompt_shas("dev"), A.prompt_shas("dev")
    assert a == b and set(a) == {f"{ds}/dev/{arm}" for ds in DATASETS for arm in ARMS}
    assert all(v["n_rows"] == 500 for v in a.values())


def test_rows_carry_split_tag_and_prompt():
    rs = A.rows("squad", "dev", "CACnote")
    assert len(rs) == 500 and [r["case_id"] for r in rs] == sorted(r["case_id"] for r in rs)
    assert all(r["split"] == "E8adev" and r["prompt"] == render(r, "CACnote") for r in rs)
    assert set(r["case_id"] for r in rs) == set(split("squad")["dev"])


def test_heldout_cells_add_forced_twin():
    assert A.with_twins([("llama3b", "squad", "CAC")]) == [["llama3b", "squad", "CAC"],
                                                           ["llama3b", "squad", "CACforced"]]
    assert A.with_twins([("gemma4b", "musique", "CACnote")]) == [["gemma4b", "musique", "CACnote"]]
