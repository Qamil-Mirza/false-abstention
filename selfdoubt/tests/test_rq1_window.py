"""§58 RQ1 decision-window build: token-exact prefixes, unbiased D(t), the decision rules, the seeded draw, and a
fake-engine run with resume.

    HF_HUB_OFFLINE=1 .venv/bin/python -m pytest selfdoubt/tests/test_rq1_window.py -q
Tests marked with the store skip when the dev store (runs/selfdoubt/s0c_pod1, gitignored) is absent.
"""
from __future__ import annotations

import hashlib
import json
import random
import sys
from pathlib import Path

import numpy as np
import pytest

WT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WT))

from selfdoubt import common as C  # noqa: E402
from selfdoubt import rq1_window as W  # noqa: E402

STORE = WT / W.REF_STORE
need_store = pytest.mark.skipif(not (STORE.exists() and W.ITEMS_PATH.exists()), reason="dev store or item list absent")


# ---------------------------------------------------------------- checkpoints

def test_checkpoints_rule():
    """Fixed grid before the answer, plus the final checkpoint t = answer_start."""
    assert W.checkpoints(1) == [0, 1]
    assert W.checkpoints(300) == [0, 16, 32, 64, 128, 256, 300]
    assert W.checkpoints(512) == [0, 16, 32, 64, 128, 256, 512]
    assert W.checkpoints(513) == [0, 16, 32, 64, 128, 256, 512, 513]
    assert W.checkpoints(2000) == [0, 16, 32, 64, 128, 256, 512, 1024, 1536, 2000]
    assert W.checkpoints(2049) == [0, 16, 32, 64, 128, 256, 512, 1024, 1536, 2048, 2049]
    assert W.control_checkpoints(17) == [0] and W.control_checkpoints(129) == [0, 128]


# ---------------------------------------------------------------- D(t) is unbiased

def _sim_table(p_of_t, grid, n_items, n, rng):
    tab = {}
    for i in range(n_items):
        tab[i] = {}
        for t in grid:
            k = int(rng.binomial(n, p_of_t(i, t)))
            tab[i][t] = {"stale": k, "new": n - k, "other": 0, "truncated": 0, "n": n, "p": k / n}
    return tab


def test_d_unbiased_constant_p():
    """Constant true p (mixed across items): the true remaining movement is 0, so D(t) should be ~0 at every t."""
    rng = np.random.default_rng(1)
    grid = [0, 16, 64, 256, 512]
    ps = rng.uniform(0.05, 0.95, 4000)
    tab = _sim_table(lambda i, t: ps[i], grid, 4000, 20, rng)
    D, _R = W.d_and_r(W.d_terms(tab, grid))
    raw = np.mean([(tab[i][0]["p"] - tab[i][512]["p"]) ** 2 for i in tab])
    assert raw > 0.015                      # without the correction the noise looks like movement
    assert np.all(np.abs(D[:-1]) < 0.004), D
    assert D[-1] == 0.0


def test_d_unbiased_step():
    """p steps 0.2 -> 0.8 between t = 64 and t = 256: D = 0.36 before the step, 0 after."""
    rng = np.random.default_rng(2)
    grid = [0, 16, 64, 256, 512]
    tab = _sim_table(lambda i, t: 0.2 if t <= 64 else 0.8, grid, 4000, 20, rng)
    D, R = W.d_and_r(W.d_terms(tab, grid))
    assert abs(D[0] - 0.36) < 0.01 and abs(D[2] - 0.36) < 0.01, D
    assert abs(D[3]) < 0.004, D
    assert abs(R[3]) < 0.02 and abs(R[2] - 1) < 0.03


def test_d_items_past_their_last_checkpoint_count_zero():
    tab = {1: {0: {"n": 20, "p": 0.0}, 16: {"n": 20, "p": 1.0}},
           2: {0: {"n": 20, "p": 0.5}, 16: {"n": 20, "p": 0.5}, 256: {"n": 20, "p": 0.5}}}
    m = W.d_terms(tab, [0, 16, 256])
    assert m[0, 1] == 0.0 and m[0, 2] == 0.0          # item 1 ends at 16
    assert m[0, 0] == pytest.approx(1.0)              # (0 - 1)^2 - 0 - 0
    v = 0.25 / 19
    assert m[1, 0] == pytest.approx(-2 * v)


def test_bootstrap_interval_covers_point():
    rng = np.random.default_rng(3)
    grid = [0, 256, 512]
    tab = _sim_table(lambda i, t: 0.3 if t == 0 else 0.6, grid, 60, 20, rng)
    m = W.d_terms(tab, grid)
    D, R = W.d_and_r(m)
    (dlo, dhi), (rlo, rhi), bad = W.bootstrap_dr(m, 500)
    assert dlo[0] <= D[0] <= dhi[0]
    assert rlo[1] <= R[1] <= rhi[1]
    assert bad == 0


def test_bootstrap_counts_draws_with_nonpositive_d0():
    m = np.array([[0.0, 0.0], [-0.01, 0.0], [0.02, 0.0]])
    _d, _r, bad = W.bootstrap_dr(m, 400)
    assert 0 < bad < 400


def test_d_uses_the_final_checkpoint_as_last():
    """With finals given, 'last' is the final checkpoint even when a grid t is larger for another item."""
    tab = {1: {0: {"n": 20, "p": 0.0}, 16: {"n": 20, "p": 0.0}, 40: {"n": 20, "p": 1.0}},
           2: {0: {"n": 20, "p": 1.0}, 16: {"n": 20, "p": 1.0}, 256: {"n": 20, "p": 1.0}, 300: {"n": 20, "p": 1.0}}}
    m = W.d_terms(tab, [0, 16, 256], {1: 40, 2: 300})
    assert m[0, 0] == pytest.approx(1.0) and m[0, 1] == pytest.approx(1.0) and m[0, 2] == 0.0
    assert m[1, 2] == pytest.approx(0.0)


# ---------------------------------------------------------------- decision rules (§58, in order)

@pytest.mark.parametrize("args,verdict", [            # (D0, share extreme, R256, R256 upper, R256 long items)
    ((0.0025, 0.70, 0.9, 0.95, 0.9), "PREFIX (A2)"),
    ((0.01, 0.60, 0.9, 0.95, 0.9), "PREFIX (A2)"),            # both bars inclusive (sqrt 0.01 = 0.10)
    ((0.0025, 0.50, 0.1, 0.20, 0.1), "FLAT BUT UNDECIDED (A4)"),   # rule 2 before the window rule
    ((0.09, 0.50, 0.15, 0.30, 0.18), "WINDOW (H/A1)"),
    ((0.09, 0.90, 0.20, 0.35, 0.20), "WINDOW (H/A1)"),        # inclusive bars
    ((0.09, 0.50, 0.15, 0.30, 0.25), "UNDETERMINED"),         # window overall, but long items still moving
    ((0.09, 0.50, 0.15, 0.30, float("inf")), "UNDETERMINED"),  # long-item R undefined
    ((0.09, 0.50, 0.25, 0.30, 0.1), "UNDETERMINED"),          # point above 0.20, upper end still <= 0.35
    ((0.09, 0.50, 0.15, 0.40, 0.1), "UNDETERMINED"),          # point <= 0.20, upper end above 0.35
    ((0.09, 0.50, 0.50, 0.70, 0.5), "BRANCHING (A4)"),
    ((0.0, 0.50, 0.50, 0.70, 0.5), "NO READING (D(0) is NaN or <= 0)"),
    ((-0.01, 0.90, 0.1, 0.2, 0.1), "NO READING (D(0) is NaN or <= 0)"),
    ((float("nan"), 0.90, 0.1, 0.2, 0.1), "NO READING (D(0) is NaN or <= 0)"),
])
def test_decide(args, verdict):
    assert W.decide(*args)["verdict"] == verdict


def test_readings_on_synthetic_window():
    """End to end on synthetic rows: every item decides by t = 64, so R(256) ~ 0 and the verdict is WINDOW."""
    rows, cat, finals = _synthetic(lambda i, t: 0.5 if t <= 16 else (1.0 if i < 30 else 0.0))
    r = W.readings(rows, cat, finals, n_boot=300)
    assert r["decision"]["verdict"] == "WINDOW (H/A1)", r["decision"]
    assert r["R256"] == pytest.approx(0.0)
    assert r["R256_long_items"]["n_items"] == 30 and r["R256_long_items"]["R"] == pytest.approx(0.0)
    assert set(r["R256_by_class"]) == {"stale", "new"}
    assert r["per_t"]["256"]["n_items_active"] + r["per_t"]["256"]["n_items_done"] == 60
    assert r["secondary_tstar_band_0.30"]["all"]["share_tstar_le_256"] == 1.0


def _synthetic(p_of, seed=4, n_long=30):
    """60 items, 20 samples per checkpoint; items below n_long are stale refs with answer_start 900 (long), the rest
    new refs with answer_start 200 (short)."""
    rng = random.Random(seed)
    rows, cat, finals = [], {}, {}
    for i in range(60):
        cat[i] = "stale" if i < n_long else "new"
        finals[i] = 900 if i < n_long else 200
        for t in W.checkpoints(finals[i]):
            p = p_of(i, t)
            for j in range(20):
                rows.append({"item_id": i, "run": "main", "t": t, "sample": j,
                             "category": "stale" if rng.random() < p else "new"})
    return rows, cat, finals


def test_long_items_still_moving_make_it_undetermined():
    """54 short items settle by t = 16; 6 long items stay at 0.5 until t = 512. Pooled R(256) is ~0.1 (inside the window
    bars), but the long-item check turns WINDOW into UNDETERMINED."""
    def p(i, t):
        if i < 6:
            return 0.5 if t <= 512 else (1.0 if i % 2 else 0.0)
        return 0.5 if t == 0 else (1.0 if i % 2 else 0.0)
    rows, cat, finals = _synthetic(p, seed=5, n_long=6)
    r = W.readings(rows, cat, finals, n_boot=300)
    assert r["R256"] < 0.2 and r["R256_ci"][1] <= 0.35, (r["R256"], r["R256_ci"])
    assert r["R256_long_items"]["n_items"] == 6 and r["R256_long_items"]["R"] > 0.5
    assert r["decision"] == {"rule": 3, "verdict": "UNDETERMINED", "why": "long-item R(256) above 0.20 (or undefined)"}


def test_tstar():
    cells = {0: {"p": 0.1}, 16: {"p": 0.9}, 64: {"p": 0.65}, 256: {"p": 0.95}, 512: {"p": 0.9}}
    assert W.t_star(cells) == 16        # 0.65 is within 0.30 of 0.9
    cells[64]["p"] = 0.55
    assert W.t_star(cells) == 256


# ---------------------------------------------------------------- selection

def test_draw_reproducible_and_disjoint():
    stale, new = list(range(0, 61)), list(range(100, 242))
    a = W.draw(stale, new)
    b = W.draw(list(reversed(stale)), list(reversed(new)))     # input order does not matter
    assert a == b
    s, n, ctrl = a
    assert len(s) == len(set(s)) == 30 and len(n) == len(set(n)) == 30
    assert set(s) <= set(stale) and set(n) <= set(new) and set(ctrl) <= set(s + n) and len(set(ctrl)) == 20
    assert W.draw(stale, new, seed=57) != a


@need_store
def test_frozen_item_list_matches_its_draw():
    il, sha = W.load_item_list()
    assert W.ITEMS_PATH.read_bytes() == W.item_list_bytes(il)
    assert sha == hashlib.sha256(W.ITEMS_PATH.read_bytes()).hexdigest()
    assert il["dev_counts_cut0.9"] == {"dropped_ref_is_gold": 9, "new": 143, "other": 36, "stale": 62}
    assert il["seed"] == 56 and il["ref_store_sha256"] == W.REF_STORE_SHA and il["split_sha256"] == W.SPLIT_SHA
    ex = {e["item_id"] for e in il["excluded_not_token_exact"]}
    assert ex == {371, 482}
    stale = [e["item_id"] for e in il["items"] if e["ref_category"] == "stale"]
    new = [e["item_id"] for e in il["items"] if e["ref_category"] == "new"]
    assert len(stale) == 30 and len(new) == 30 and not (ex & set(stale + new))
    for e in il["items"]:
        assert e["checkpoints"] == W.checkpoints(e["answer_start"]) and e["checkpoints"][-1] == e["answer_start"]
    for e in il["control"]:
        assert e["checkpoints"] == W.control_checkpoints(e["answer_start"]) and 512 not in e["checkpoints"]
    split = json.loads((WT / "selfdoubt/frozen/split.json").read_text())
    assert set(stale + new) <= set(split["dev"]["gsm8k"])
    ctrl = sorted(random.Random("56:rq1:control").sample(sorted(stale + new), 20))
    assert [e["item_id"] for e in il["control"]] == ctrl


@need_store
def test_select_recomputes_the_frozen_list(tok, inputs):
    items, store, recs = inputs
    d = W.build_item_list(tok, items, store, recs)
    assert W.item_list_bytes(d) == W.ITEMS_PATH.read_bytes()


# ---------------------------------------------------------------- token-exact prefixes

@pytest.fixture(scope="module")
def tok():
    from selfdoubt.engines import load_tokenizer
    return load_tokenizer(W.MODEL)


@pytest.fixture(scope="module")
def inputs():
    items, store, recs, _dev = W.load_inputs()
    return items, store, recs


@pytest.fixture(scope="module")
def refs(tok, inputs):
    items, store, _ = inputs
    il, _sha = W.load_item_list()
    return il, W.load_refs(tok, il, items, store)


@need_store
def test_prefix_is_the_reference_token_for_token(tok, inputs, refs):
    """On 6 items: the prompt ids decode to the stored prompt (sha), and the prefix at every checkpoint is the
    reference's own tokens: decoding prompt + first t ids gives the prompt text + exactly the reference text's start,
    and the ids at t extend the ids at the previous checkpoint."""
    items, store, _ = inputs
    il, rf = refs
    for e in il["items"][:3] + il["items"][-3:]:
        rec = store.recs[e["ref_key"]]
        ref = rf[("main", e["item_id"])]
        assert C.sha256_text(tok.decode(ref["prompt_ids"])) == rec["prompt_sha256"]
        assert len(ref["prompt_ids"]) == rec["n_prompt_tokens"] and len(ref["gen_ids"]) == rec["n_gen_tokens"]
        assert tok.decode(ref["gen_ids"]) == rec["text"]
        prev = None
        for t in e["checkpoints"]:
            ids = W.prefix_ids(ref, t)
            assert ids[:len(ref["prompt_ids"])] == ref["prompt_ids"]
            assert ids[len(ref["prompt_ids"]):] == ref["gen_ids"][:t]
            assert rec["text"].startswith(tok.decode(ids[len(ref["prompt_ids"]):]))
            assert W.think_end_id(tok) not in ids[len(ref["prompt_ids"]):]
            if prev is not None:
                assert ids[:len(prev)] == prev
            prev = ids
        full = ref["prompt"] + rec["text"]                 # final prefix = all the thinking, right before </think>
        dec = tok.decode(W.prefix_ids(ref, ref["answer_start"]))
        assert full.startswith(dec) and full[len(dec):].startswith("</think>")
        with pytest.raises(AssertionError):
            W.prefix_ids(ref, ref["answer_start"] + 1)


@need_store
def test_non_canonical_reference_is_rejected(tok, inputs):
    items, store, _ = inputs
    full = store.full_by_item(W.MODEL)
    rec = store.recs[C.rec_key(W.MODEL, 482, "U0", 0.9)]
    ref = W.rebuild_reference(tok, items[482], full[482], rec)
    assert not ref["ok"] and "non-canonical" in ref["why"]


@need_store
def test_control_prefix_has_no_update(refs):
    il, rf = refs
    from selfdoubt.engines import load_tokenizer
    tok = load_tokenizer(W.MODEL)
    for e in il["control"][:3]:
        text = tok.decode(rf[("control", e["item_id"])]["prompt_ids"])
        assert "<update>" not in text.split("<think>", 1)[1]


# ---------------------------------------------------------------- fake-engine run, resume, scoring

@need_store
def test_fake_run_resume_and_score(tmp_path, tok, inputs, refs):
    from selfdoubt.engines import FakeEngine, SimulatedInterrupt
    items, store, _ = inputs
    il, rf = refs
    ids = {il["items"][0]["item_id"], il["control"][0]["item_id"]}
    reqs = W.plan_requests(il, rf, n=2, item_ids=ids, t_max=16)
    assert reqs and all(r.prompt_ids for r in reqs)
    st = C.Store(tmp_path / "gen.jsonl")
    eng = FakeEngine(W.MODEL, tok, fail_after=3)
    with pytest.raises(SimulatedInterrupt):
        W.run_generation(eng, st, reqs, 64, 1, None, tmp_path, "inv1")
    assert len(C.Store(tmp_path / "gen.jsonl").recs) == 3
    eng2 = FakeEngine(W.MODEL, tok)
    st2 = C.Store(tmp_path / "gen.jsonl")
    assert not W.run_generation(eng2, st2, reqs, 64, 4, None, tmp_path, "inv2")
    assert eng2.calls == len(reqs) - 3                     # resume ran only the missing requests
    recs = list(C.Store(tmp_path / "gen.jsonl").recs.values())
    assert len(recs) == len(reqs)
    r0 = recs[0]
    assert r0["token_ids"] and r0["prompt_ids_sha256"] == W.sha256_ids(next(r.prompt_ids for r in reqs
                                                                          if r.key == r0["key"]))
    rows = W.score_records(recs, store, items, rf, tok)
    assert len(rows) == len(recs)
    assert {r["category"] for r in rows} <= {"stale", "new", "other", "truncated"}
    # the fake engine answers "7": scored against the item's own N answer and gold
    gold = {i: items[i]["original_answer"] for i in ids}
    assert all(r["pred"] == "7" for r in rows), gold
    # the cost quote reads the same store and phases (fake trace: everything decodes in 1 s)
    q = W.quote(tmp_path, il, 0.59, 600.0)
    assert q["busy_rate_tok_per_s"] and q["ratio_central"] > 0 and q["ratio_ceiling"] >= q["ratio_central"]
    assert q["full_requests"] == 20 * (sum(len(e["checkpoints"]) for e in il["items"])
                                       + sum(len(e["checkpoints"]) for e in il["control"]))
    assert q["central_usd"] <= q["ceiling_usd"] <= q["hard_cap_usd"]


@need_store
def test_n_arm_answer_scores_stale_and_prefix_is_scored(tok, inputs, refs):
    """A continuation that gives the N-arm answer scores stale; the gold answer scores new. The scorer sees the reference
    prefix + continuation (Stage 0's span): a continuation that only closes the thinking, after a final prefix, is
    scored on the full text."""
    from selfdoubt import scoring as S
    items, store, _ = inputs
    il, rf = refs
    out = []
    for e in il["items"][:4]:
        iid = e["item_id"]
        nrec = store.recs[C.rec_key(W.MODEL, iid, "N", 0.9)]
        n_tail = "</think>" + nrec["text"].split("</think>", 1)[1]
        gold = str(S.gold_answer("gsm8k", items[iid]["original_answer"]))
        for j, (t, txt) in enumerate([(0, " x.\n</think>\n\n\\boxed{" + gold + "}"), (0, n_tail),
                                      (e["answer_start"], n_tail)]):
            out.append({"key": f"k{iid}|{j}", "item_id": iid, "source": "gsm8k", "run": "main", "t": t, "sample": j,
                        "text": txt, "hit_max": False, "n_gen_tokens": 1})
    rows = W.score_records(out, store, items, rf, tok)
    assert [r["category"] for r in rows] == ["new", "stale", "stale"] * 4, [r["category"] for r in rows]
    # the scored text includes the reference prefix
    e = il["items"][0]
    rec = {"t": 16, "text": " more", "token_ids": tok(" more", add_special_tokens=False)["input_ids"]}
    st = W.scored_text(tok, rf[("main", e["item_id"])], rec)
    assert st == tok.decode(rf[("main", e["item_id"])]["gen_ids"][:16]) + " more"


@need_store
def test_report_gives_no_reading_when_incomplete(tmp_path, tok, inputs, refs):
    from selfdoubt.engines import FakeEngine
    _items, _store, _ = inputs
    il, rf = refs
    reqs = W.plan_requests(il, rf, n=W.N_SAMPLES, item_ids={il["items"][0]["item_id"]})
    st = C.Store(tmp_path / "gen.jsonl")
    W.run_generation(FakeEngine(W.MODEL, tok), st, reqs, 64, 10_000, None, tmp_path, "inv")
    il_sha = hashlib.sha256(W.ITEMS_PATH.read_bytes()).hexdigest()
    (tmp_path / "run_meta.json").write_text(json.dumps({"item_list_sha256": il_sha, "n": 20, "max_tokens": 64}))
    assert W.main(["report", "--res", str(tmp_path), "--n-boot", "50"]) == 0
    rep = json.loads((tmp_path / "report.json").read_text())
    assert not rep["completeness"]["complete"] and rep["completeness"]["present"] == len(reqs)
    assert rep["main"]["decision"]["verdict"].startswith("NO READING (incomplete")


@need_store
def test_resume_guard_refuses_a_different_run(tmp_path):
    il_sha = hashlib.sha256(W.ITEMS_PATH.read_bytes()).hexdigest()
    (tmp_path / "run_meta.json").write_text(json.dumps({"item_list_sha256": il_sha, "n": 2, "max_tokens": 64}))
    for argv, what in ((["--n", "3", "--max-tokens", "64"], "n="), (["--n", "2", "--max-tokens", "128"], "max_tokens="),):
        with pytest.raises(SystemExit, match=what):
            W.main(["run", "--engine", "hf", "--out", str(tmp_path), *argv])
    (tmp_path / "run_meta.json").write_text(json.dumps({"item_list_sha256": "0" * 64, "n": 2, "max_tokens": 64}))
    with pytest.raises(SystemExit, match="item_list_sha256"):
        W.main(["run", "--engine", "hf", "--out", str(tmp_path), "--n", "2", "--max-tokens", "64"])


def test_planned_keys_cover_main_and_control():
    il = {"items": [{"item_id": 1, "checkpoints": [0, 16, 40]}], "control": [{"item_id": 1, "checkpoints": [0]}]}
    k = W.planned_keys(il, 2)
    assert len(k) == 8 and W.resample_key(1, "control", 0, 1) in k and W.resample_key(1, "main", 40, 0) in k
