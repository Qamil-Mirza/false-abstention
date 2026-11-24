"""E9 mechanism tools (plan Task 6), CPU only, mocks and tokenizers."""
import math
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import fa_e9_mech as M  # noqa: E402


def test_margin2_two_strings(monkeypatch):
    lp = {" Paris": -1.0, " unknown": -2.0, " I don't know": -3.0}
    monkeypatch.setattr(M, "cont_logprob", lambda e, prefix, s: lp[s])
    rec = {"prompt_ids": [1, 2], "gen_ids": [3, 4, 5], "j": 2}
    want = -1.0 - math.log(math.exp(-2.0) + math.exp(-3.0))
    assert abs(M.margin2(None, rec, "Paris") - want) < 1e-12
    assert M.ABSTAIN_STRINGS == ("unknown", "I don't know")


def _w_rec():
    import fa_e1 as E1
    import fa_e9 as E9
    tok = E1.load_tokenizer("qwen3b")
    r = E9.rows("task", "W", "P1")[5]
    return tok, {**r, "prompt_ids": E1.chat_ids(tok, "qwen3b", r["prompt"], "P1")}


def test_trigger_positions_cover_piece_text():
    tok, rec = _w_rec()
    pos = M.trigger_positions(tok, rec, ["OPT"])
    txt = tok.decode([rec["prompt_ids"][i] for i in pos])
    assert "unknown" in txt and "Paris" not in txt and pos == sorted(pos)
    allp = M.trigger_positions(tok, rec, "ALL")
    assert set(pos) < set(allp)
    mem = tok.decode([rec["prompt_ids"][i] for i in allp])
    assert "10:00:" not in mem and rec["question"] not in mem


def test_random_blocks_exclude_trigger():
    arms = M.block_arms({"case_id": "W-DE00_ANSa_H2", "prompt_ids": list(range(300))}, [10, 11, 12, 40])
    assert [a["name"] for a in arms[:2]] == ["base", "block_trigger"] and len(arms) == 22
    for a in arms[2:]:
        assert len(a["ko"]) == 4 and not set(a["ko"]) & {10, 11, 12, 40} and max(a["ko"]) < 300
    assert arms == M.block_arms({"case_id": "W-DE00_ANSa_H2", "prompt_ids": list(range(300))}, [10, 11, 12, 40])


def test_rank_last_20pct_only():
    shares = {(l, h): float(l * 10 + h) for l in range(36) for h in range(16)}
    shares[(5, 3)] = 1e9                                     # an early head with a huge share is never picked
    top = M.rank_from_shares(shares, n_layers=36, frac=0.2, k=2)
    assert top == [(35, 15), (35, 14)] and all(l >= 36 - 8 for l, _ in top)
    assert M.late_layers(36, 0.2) == list(range(29, 36))


def test_scale_arms_same_alpha_for_random():
    arms = M.scale_arms([(33, 10), (28, 2)], 4.0, seed=6903, n_heads=16)
    assert arms[0]["name"] == "base" and arms[1]["heads"] == [(33, 10), (28, 2)] and len(arms) == 22
    assert all(a["mode"] == "scale" and a["scale"] == 4.0 for a in arms[1:])
    for a in arms[2:]:
        assert sorted(l for l, _ in a["heads"]) == [28, 33] and not set(a["heads"]) & {(33, 10), (28, 2)}


def test_qwen_random_pairs_are_e2s():
    import fa_e2_heads as H
    found = [(33, 10), (28, 2)]
    assert [a["heads"] for a in M.zero_arms(found)[2:]] == H.random_sets(found)
    assert M.random_pairs(found, 16, 20, H.SEED_SETS) == H.random_sets(found)
