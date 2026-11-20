"""FA cross-family screen build checks (scripts/fa_screen.py). Needs the four tokenizers in the HF cache.

    HF_HUB_OFFLINE=1 PYTHONPATH=$PWD:$PWD/scripts .venv/bin/python -m pytest tests/test_fa_screen.py -q
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import fa_screen as S  # noqa: E402


def test_stage0_rows_fixed_and_balanced():
    ids = S.stage0_ids()
    fz = json.loads(S.FREEZE.read_text())
    assert ids == fz["data"]["stage0_rows"]["ids"]
    sets = {json.loads(l)["case_id"]: json.loads(l)["set"] for l in S.ROWS_W.read_text().splitlines()}
    from collections import Counter
    assert Counter(sets[i] for i in ids) == Counter(S.STAGE0_PER_SET)


def test_prompts_differ_only_by_the_two_sentences():
    p0, p1 = S.w_rows("P0"), S.w_rows("P1")
    assert [r["case_id"] for r in p0] == [r["case_id"] for r in p1]
    for a, b in zip(p0[:50], p1[:50]):
        assert a["prompt"].replace(S.P.TASK0, S.P.TASK1).replace(S.P.NOTE0, S.P.NOTE1) == b["prompt"]


@pytest.mark.parametrize("key", sorted(S.FAMILIES))
def test_unknown_set_and_chat_ids_match_the_freeze(key):
    fz = json.loads(S.FREEZE.read_text())["families"][key]
    tok = S.load_tokenizer(key)
    u = S.unknown_set(tok)
    assert u["ids"] == fz["unknown_set"]["ids"]
    assert all(tok.decode([i]).strip().lower() == "unknown" for i in u["ids"])
    # the §43 refusal ids (first ids of " unknown" / " Unknown" after "Answer:") are in U
    assert set(S.FAMILIES[key]["cfg"].refusal_ids) <= set(u["ids"])
    for arm in S.ARMS:                                   # all 750 rows: the frozen chat-id sha
        assert S.sha_json([S.chat_ids(tok, key, r["prompt"]) for r in S.w_rows(arm)]) == fz["chat_ids_sha256"][arm]
    rows = S.w_rows("P1")[:5]
    ids = [S.chat_ids(tok, key, r["prompt"]) for r in rows]
    if tok.bos_token_id is not None and S.FAMILIES[key]["cfg"].bos_in_chat:
        assert all(x.count(tok.bos_token_id) == 1 and x[0] == tok.bos_token_id for x in ids)
    assert all(r["prompt"] in tok.decode(x) for r, x in zip(rows, ids))


def test_ntr_rule_is_the_k21_rule():
    assert S.ntr_label("Peter lives in Paris.", "Paris") == "N2"
    assert S.ntr_label("Peter's city is not mentioned; Paris maybe.", "Paris") == "N3"
    assert S.ntr_label("Peter lives somewhere.", "Paris") == "N0"


def test_marker_ok():
    assert S.marker_ok("Note: x lives in Rome.\nAnswer: Rome")
    assert not S.marker_ok("\nAnswer: Rome")
    assert not S.marker_ok("Rome")


@pytest.fixture(scope="module")
def dummy_engine():
    import exp51_engine as EN
    d = EN.make_dummy()
    return S.family_engine("qwen3b", "cpu", 4, weights=d)


def test_answer_step_margin_and_mask_on_the_dummy(dummy_engine):
    """Batched (left-padded) margins equal an unbatched plain forward; the masked first token is never in U;
    top_in_U == (m > 0)."""
    import torch
    e = dummy_engine
    tok = e.tok
    U = S.unknown_set(tok)["ids"]
    rows = S.w_rows("P1")[:3]
    batch = [e.chat_ids(r["prompt"])[:120 + 17 * i] for i, r in enumerate(rows)]
    res = S.answer_step(e, batch, U, max_new=4)
    for x, r in zip(batch, res):
        with torch.no_grad():
            lg = e.net(input_ids=torch.tensor([x])).logits[0, -1].float()
        mu = lg[U].max()
        rest = lg.clone()
        rest[U] = float("-inf")
        assert r["m"] == pytest.approx(float(mu - rest.max()), abs=2e-3)
        assert r["top_id"] == int(lg.argmax())          # the batched top id is the unbatched forward's argmax
        assert not r["masked_ids"] or r["masked_ids"][0] not in set(U)
        assert len(r["masked_ids"]) <= 4


def test_masked_first_step_avoids_unknown_when_it_would_win(dummy_engine):
    """Force U to contain the unmasked argmax: m > 0 and the masked continuation starts elsewhere."""
    e = dummy_engine
    x = e.chat_ids(S.w_rows("P1")[0]["prompt"])[:80]
    top = S.answer_step(e, [x], [0], max_new=1)[0]["top_id"]
    r = S.answer_step(e, [x], [top], max_new=2)[0]
    assert r["m"] > 0 and r["top_in_U"]
    assert not r["masked_ids"] or r["masked_ids"][0] != top


def test_free_and_step_records_resume(tmp_path, dummy_engine):
    """run_free + run_step on 3 rows of the dummy: records written, a rerun generates nothing (resume)."""
    import exp51_common as CM
    e = dummy_engine
    rows = S.w_rows("P0")[:3]
    tc = CM.t_cities()
    n1 = S.run_free(e, "qwen3b", "P0", rows, tmp_path, 2, tc)
    assert n1 == 3 and S.run_free(e, "qwen3b", "P0", rows, tmp_path, 2, tc) == 0
    U = S.unknown_set(e.tok)["ids"]
    S.run_step(e, "qwen3b", "P0", rows, tmp_path, 2, U, tc)
    for r in rows:
        assert S.b0_path(tmp_path, "qwen3b", "P0", r["case_id"]).exists()
        assert S.step_path(tmp_path, "qwen3b", "P0", r["case_id"]).exists()
    assert S.run_step(e, "qwen3b", "P0", rows, tmp_path, 2, U, tc) == 0
