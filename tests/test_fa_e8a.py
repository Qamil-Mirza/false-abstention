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
