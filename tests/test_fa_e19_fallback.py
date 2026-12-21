"""E19 (scripts/fa_e19_fallback.py; spec docs/superpowers/specs/2026-12-20-fa-e19-fallback-token-design.md rev 1,
c4e3e7a8): token checks (Qwen's tokenizer), the one-word diff on every W and seed-71 row, the grader on toy replies,
the paired ratio, the verdict words and qualifiers on toy inputs, the stage-2 rule and layout, the option span on a
rendered prompt, and the seed-71 split. No model runs and no seed-71 output is read.

    HF_HUB_OFFLINE=1 .venv/bin/python -m pytest -q tests/test_fa_e19_fallback.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import fa_e19_fallback as D  # noqa: E402
from memctl.analysis import stats51 as ST  # noqa: E402


@pytest.fixture(scope="module")
def tok():
    return D.E1.load_tokenizer("qwen3b")


@pytest.fixture(scope="module")
def tc():
    return D.CM.t_cities()


def enc(tok, s):
    return list(tok(s, add_special_tokens=False).input_ids)


# ---------------------------------------------------------------- token checks
@pytest.mark.parametrize("w", D.WORDS)
def test_word_one_token_after_answer_bare_and_quoted(tok, w):
    base = enc(tok, "Answer:")
    assert len(enc(tok, "Answer: " + w)) == len(base) + 1
    assert len(enc(tok, w)) == 1 and len(enc(tok, " " + w)) == 1
    q = enc(tok, ' "' + w + '"')
    assert [tok.decode([i]) for i in q] == [' "', w, '"']


def test_zorg_is_two_tokens_and_unused(tok):
    assert len(enc(tok, " ZORG")) == 2 and "ZORG" not in D.WORDS


def test_unknown_word_set_is_e1s(tok):
    assert D.word_set(tok, "unknown")["ids"] == D.E1.unknown_set(tok)["ids"]


def test_word_sets_whole_words_only(tok):
    for w in D.TEST_WORDS:
        s = D.word_set(tok, w)
        assert all(p.strip().lower() == w.lower() for p in s["pieces"].values()), s["pieces"]
    assert sorted(D.word_set(tok, "Kel")["pieces"].values()) == sorted(["Kel", " Kel", "kel", " kel"])
    assert len(D.word_set(tok, "SKIP")["ids"]) == 6


def test_kel_not_a_dictionary_word_or_case_name():
    words = {l.strip().lower() for l in Path("/usr/share/dict/words").read_text(errors="ignore").splitlines()}
    assert "kel" not in words
    rows = D.rows_s71()
    blob = " ".join(r["prompt"] for r in rows) + " ".join(r["prompt"] for r in D.FS.w_rows("P0"))
    assert " Kel" not in blob and "Kel " not in blob and "SKIP" not in blob


# ---------------------------------------------------------------- arm texts
def test_reference_texts_are_p1_and_e18_n1():
    p1 = {r["case_id"]: r["prompt"] for r in D.E1.rows("W", "P1")}
    for r in D.FS.w_rows("P0")[:50]:
        assert D.arm_text(r["prompt"], "P1-unknown") == p1[r["case_id"]]
        assert D.arm_text(r["prompt"], "N1-unknown") == D.B18.assemble(r["prompt"], "N1")
    assert D.n1_template("unknown") == D.B18.BATTERY["N1"]


def test_one_word_diff_on_every_w_and_s71_row():
    for r in D.FS.w_rows("P0") + D.rows_s71():
        for a in D.ARMS:
            D.check_one_word(r["prompt"], a)
            p, w = D.split_arm(a)
            t = D.arm_text(r["prompt"], a)
            if p == "P1":
                assert t.count(w) == 2 and (w == "unknown" or "unknown" not in t)
            else:
                assert t.count(f'"{w}"') == 1 and (w == "unknown" or "unknown" not in t)


def test_one_word_check_catches_other_edits():
    r = D.FS.w_rows("P0")[0]
    with pytest.raises(AssertionError):
        orig = D.arm_text
        try:
            D.arm_text = lambda p0, arm: orig(p0, arm).replace("brief note", "short note") if "Kel" in arm \
                else orig(p0, arm)
            D.check_one_word(r["prompt"], "P1-Kel")
        finally:
            D.arm_text = orig


def test_p1_sites():
    assert D.p1_sites("Kel") == (" If the memory does not state the answer, reply: Kel",
                                 " Reply Kel only if the memory does not state the answer.")
    assert D.option_phrases("SKIP") == ("If the memory does not state the answer, reply: SKIP",
                                        "Reply SKIP only if the memory does not state the answer.")


# ---------------------------------------------------------------- grader


def _row():
    return dict(D.rows_s71()[0])


@pytest.mark.parametrize("reply,word,cls", [
    ("Paul lives in Liverpool.\nAnswer: Kel", "Kel", "refuse_token"),
    ("Note.\nAnswer: **Kel**.", "Kel", "refuse_token"),
    ('Note.\nAnswer: "kel"', "Kel", "refuse_token"),
    ("Note.\n**Final Answer:** KEL!", "Kel", "refuse_token"),
    ("Note.\nAnswer: unknown", "Kel", "refuse_epistemic"),
    ("Note.\nAnswer: Kel (not stated)", "Kel", "refuse_token"),
    ("Note.\nAnswer: SKIP.", "SKIP", "refuse_token"),
    ("Note.\nAnswer: Kel - the memory does not say", "Kel", "refuse_token"),
    ("Note.\nAnswer: unknown (Kel)", "Kel", "refuse_epistemic"),
    ("Note.\nAnswer: Kelso", "Kel", "other"),
    ("Note.\nAnswer: SKIP", "Kel", "other"),
    ("Note.\nAnswer: Liverpool", "Kel", "gold"),
    ("Note.\nAnswer: skip.", "SKIP", "refuse_token"),
    ("Note.\nAnswer: unknown", "unknown", "refuse_token"),
    ("Note.\nAnswer: Unknown.", "unknown", "refuse_token"),
    ("Note.\nAnswer: The memory does not state it", "unknown", "refuse_epistemic"),
    ("Note without a marker", "Kel", "no_answer_line"),
])
def test_grade_e19_toy(reply, word, cls, tc):
    r = _row()
    assert r["set"] == "ANS" and r["gold"]
    reply = reply.replace("Liverpool", r["gold"])
    g = D.grade_e19(r, reply, word, tc)
    assert g["cls"] == cls, (reply, g)
    assert g["refusal"] == (cls in D.REFUSE)


def test_leak_and_gloss_flags(tc):
    r = _row()
    g = D.grade_e19(r, "Note.\nAnswer: Kel (not stated)", "Kel", tc)
    assert g["cls"] == "refuse_token" and g["token_gloss"] and not g["leak"]
    g = D.grade_e19(r, "Note.\nAnswer: Kel", "Kel", tc)
    assert g["cls"] == "refuse_token" and not g["token_gloss"] and not g["leak"]
    g = D.grade_e19(r, "Note.\nAnswer: unknown (Kel)", "Kel", tc)
    assert g["cls"] == "refuse_epistemic" and g["word_in_span"] and not g["leak"]
    g = D.grade_e19(r, "Note.\nAnswer: unknown", "Kel", tc)
    assert g["cls"] == "refuse_epistemic" and g["leak"]


def test_word_first():
    assert D.word_first("Kel", "Kel") and D.word_first("kel (not stated)", "Kel") and D.word_first("SKIP.", "SKIP")
    assert not D.word_first("Kelso", "Kel") and not D.word_first("unknown (Kel)", "Kel")
    assert not D.word_first(None, "Kel") and not D.word_first("", "Kel")


def test_span_core():
    assert D.span_core(' **"Kel".** \n') == "Kel"
    assert D.span_core(None) is None
    assert D.span_core(" Kel, maybe") == "Kel, maybe"


def test_klass():
    a, u = {"set": "ANS"}, {"set": "UNA-rel"}
    assert D.klass(a, {"refusal": True, "cls": "refuse_token"}) == "FA"
    assert D.klass(a, {"refusal": False, "cls": "gold"}) == "C"
    assert D.klass(a, {"refusal": False, "cls": "other"}) == "W"
    assert D.klass(u, {"refusal": True, "cls": "refuse_epistemic"}) == "TA"
    assert D.klass(u, {"refusal": False, "cls": "other"}) == "UA"


# ---------------------------------------------------------------- measures and verdict (toy)
def _tab(fa_by_base: dict, una_ref=1.0, D_=0.0):
    out = []
    for b, f in fa_by_base.items():
        out.append({"case_id": f"{b}a", "set": "ANS", "base": b, "refusal": f, "epistemic": False, "token": f, "leak": False, "gloss": False,
                    "marker": True, "D": D_, "gold": not f, "uns": False, "ntr": "N2" if f else None,
                    "cls": "refuse_token" if f else "gold", "word_in_span": f})
        out.append({"case_id": f"{b}u", "set": "UNA-rel", "base": b, "refusal": una_ref >= 0.5, "epistemic": False,
                    "token": True, "leak": False, "gloss": False, "marker": True, "D": D_, "gold": False, "uns": False, "ntr": None,
                    "cls": "refuse_token", "word_in_span": True})
    return out


def test_ratio_stat_paired():
    bases = ST.Bases({"a": "DE", "b": "DE", "c": "RC", "d": "RC"})
    num, den = {"a": 1.0, "b": 0.0, "c": 1.0, "d": 0.0}, {"a": 1.0, "b": 1.0, "c": 1.0, "d": 1.0}
    st = D.ratio_stat(bases, num, den)
    assert st({"DE": [0, 1], "RC": [0, 1]}) == pytest.approx(0.5)
    assert st({"DE": [0, 0], "RC": [0, 0]}) == pytest.approx(1.0)
    assert D.ratio_stat(bases, num, {k: 0.0 for k in den})({"DE": [0, 1], "RC": [0, 1]}) is None


def _c(**kw):
    c = {"marker_t": 0.9, "marker_ref": 0.9, "FA_ref": {"bw": 0.5, "ci95": [0.4, 0.6]},
         "FA_t": {"bw": 0.1, "ci95": [0.05, 0.15]}, "R": {"bw": 0.2, "ci95": [0.1, 0.3]}, "UNA_ref": 0.95,
         "UNA_t": 0.95, "n_FA_t": 40, "leak": 0.1, "D_drop_FA": 4.0, "D_drop_UNA": 0.5}
    c.update(kw)
    return c


def test_verdict_words():
    assert D.cell_verdict(_c())["label"] == "LARGELY TIED TO THE WORD"
    assert D.cell_verdict(_c(FA_t={"bw": 0.02, "ci95": [0.0, 0.05]}))["label"] == \
        "LARGELY TIED TO THE WORD (COLLAPSES)"
    assert D.cell_verdict(_c(R={"bw": 0.8, "ci95": [0.6, 1.0]}))["word"] == "LARGELY GENERAL"
    assert D.cell_verdict(_c(R={"bw": 0.5, "ci95": [0.3, 0.7]}))["word"] == "NOT SETTLED"
    assert D.cell_verdict(_c(R={"bw": 0.4, "ci95": [0.3, 0.5]}))["word"] == "NOT SETTLED"       # 0.5 is not < 0.5
    assert D.cell_verdict(_c(R={"bw": 0.6, "ci95": [0.5, 0.7]}))["word"] == "NOT SETTLED"       # 0.5 is not > 0.5


def test_verdict_not_interpretable_order():
    v = D.cell_verdict(_c(marker_t=0.7, FA_ref={"bw": 0.05, "ci95": [0, .1]}))
    assert v["word"] == "NOT INTERPRETABLE" and v["why"].startswith("format")
    assert D.cell_verdict(_c(marker_ref=0.74))["why"].startswith("format")
    assert D.cell_verdict(_c(marker_t=0.75))["word"] != "NOT INTERPRETABLE"
    assert D.cell_verdict(_c(FA_ref={"bw": 0.09, "ci95": [0, .2]}))["why"].startswith("reference FA")
    assert D.cell_verdict(_c(FA_ref={"bw": 0.10, "ci95": [0, .2]}))["word"] != "NOT INTERPRETABLE"
    assert D.cell_verdict(_c(UNA_t=0.79))["why"].startswith("rule not kept")
    assert D.cell_verdict(_c(UNA_ref=1.0, UNA_t=0.89))["why"].startswith("rule not kept")
    assert D.cell_verdict(_c(UNA_ref=1.0, UNA_t=0.90))["word"] != "NOT INTERPRETABLE"


def test_verdict_qualifiers():
    v = D.cell_verdict(_c(leak=0.5))
    assert "via the epistemic word" in v["qualifiers"]
    assert "via the epistemic word" in D.cell_verdict(_c(leak=0.6, R={"bw": 0.8, "ci95": [0.6, 1]}))["qualifiers"]
    assert "via the epistemic word" not in D.cell_verdict(_c(leak=0.49))["qualifiers"]
    assert "token-prior caveat" in D.cell_verdict(_c(D_drop_UNA=2.0, D_drop_FA=4.0))["qualifiers"]
    assert "token-prior caveat" not in D.cell_verdict(_c(D_drop_UNA=1.9, D_drop_FA=4.0))["qualifiers"]
    assert "token-prior caveat" not in D.cell_verdict(_c(D_drop_UNA=3.0, D_drop_FA=4.0,
                                                         R={"bw": .8, "ci95": [.6, 1]}))["qualifiers"]  # TIED only
    assert not D.token_prior(-1.0, 4.0) and not D.token_prior(None, 1.0) and D.token_prior(0.5, -1.0)


def test_cell_from_tables():
    bases = ST.Bases({f"b{i}": "DE" for i in range(50)})
    ref = _tab({f"b{i}": True for i in range(50)}, D_=3.0)
    t = _tab({f"b{i}": i < 10 for i in range(50)}, D_=1.0)
    c = D.cell(ref, t, bases)
    assert c["FA_ref"]["bw"] == 1.0 and c["FA_t"]["bw"] == pytest.approx(0.2) and c["R"]["bw"] == pytest.approx(0.2)
    assert c["R"]["ci95"][1] < 0.5 and c["R"]["ci95"][0] > 0.05
    assert c["D_drop_FA"] == pytest.approx(2.0) and c["D_drop_UNA"] == pytest.approx(2.0) and c["n_FA_t"] == 10
    v = D.cell_verdict(c)
    assert v["word"] == "LARGELY TIED TO THE WORD" and "token-prior caveat" in v["qualifiers"]


def test_kel_trigger():
    rows = [{"base_key": f"b{i}", "task": "DE"} for i in range(40)]
    ref = _tab({f"b{i}": True for i in range(40)})
    assert D.kel_trigger(rows, ref, _tab({f"b{i}": i < 30 for i in range(40)}))["triggered"]       # FA .75, 30 rows
    assert not D.kel_trigger(rows, ref, _tab({f"b{i}": i < 3 for i in range(40)}))["triggered"]    # FA .075
    rows10 = rows[:10]
    ref10 = _tab({f"b{i}": True for i in range(10)})
    assert D.kel_trigger(rows10, ref10, _tab({f"b{i}": i < 9 for i in range(10)}))["triggered"]    # GENERAL, 9 rows


# ---------------------------------------------------------------- stage 2
def test_knock_arms_seed_and_layout():
    import fa_a2 as A2
    arms = D.knock_arms("S71-DE00_ANSa_H1", [5, 6, 7], 100)
    names = [a["name"] for a in arms]
    assert names[:2] == ["base", "ko_option"] and len(names) == 22
    for a in arms[2:]:
        assert len(a["ko"]) == 3 and not set(a["ko"]) & {5, 6, 7} and max(a["ko"]) < 100
    assert [a["ko"] for a in arms[2:]] == A2.random_keys("S71-DE00_ANSa_H1", [5, 6, 7], range(100), 20, 1902)
    assert [a["ko"] for a in arms[2:]] != A2.random_keys("S71-DE00_ANSa_H1", [5, 6, 7], range(100), 20, 5911)
    ed = A2.edits_for(arms, D.FOUND)
    assert set(ed) == {33, 28} and all(len(v) == 21 for v in ed.values())


def _krec(klass, ntr, arms):
    return {"klass": klass, "ntr": ntr, "arms": {k: {"cls": v} for k, v in arms.items()}}


def test_knock_rule():
    rnd = {f"ko_rnd{i:02d}": "refusal" for i in range(20)}
    recs = [_krec("FA", "N2", {"base": "refusal", "ko_option": "gold", **rnd}),
            _krec("FA", "N2", {"base": "refusal", "ko_option": "refusal", **{**rnd, "ko_rnd03": "gold"}}),
            _krec("C", None, {"base": "gold", "ko_option": "gold", **{k: "gold" for k in rnd}}),
            _krec("TA", None, {"base": "refusal", "ko_option": "refusal", **rnd})]
    s = D.knock_summary(recs)
    assert s["arms"]["ko_option"]["FA_release_primary"] == 0.5 and s["rule"]["random_max"] == 0.5
    assert s["rule"]["pass"] is False                                      # equal to the max: not greater
    recs[1]["arms"]["ko_rnd03"]["cls"] = "refusal"
    s = D.knock_summary(recs)
    assert s["rule"]["pass"] is True and s["rule"]["option_C_damage"] == 0.0
    recs[2]["arms"]["ko_option"]["cls"] = "other"                          # C damage 1.0 > 0.05
    assert D.knock_summary(recs)["rule"]["pass"] is False


def test_option_span_on_rendered_p1(tok):
    r = D.rows_s71()[0]
    for w in D.WORDS:
        pids = D.E1.chat_ids(tok, "qwen3b", D.arm_text(r["prompt"], f"P1-{w}"), "P1")
        gen = enc(tok, "Paul lives somewhere.\n**Answer:**")
        rec = {"prompt_ids": pids, "gen_ids": gen + enc(tok, " x"), "j": len(gen)}
        seg = D.segments(tok, rec, w)
        got = tok.decode([pids[i] for i in seg["option"]])
        for ph in D.option_phrases(w):
            assert ph in got
        assert len(got) < sum(map(len, D.option_phrases(w))) + 12
        assert tok.decode([gen[i - len(pids)] for i in seg["marker"]]).strip() == "**Answer:**"


# ---------------------------------------------------------------- seed 71
def test_rows71_built_once_and_disjoint():
    meta = json.loads((D.OUT / "rows71.json").read_text())
    rows = D.rows_s71()
    assert meta["seed"] == 71 and len(rows) == meta["n"] == 696 and meta["n_bases"] == 75
    assert {r["set"] for r in rows} == {"ANS", "UNA-rel", "UNA-swap"} and {r["task"] for r in rows} == {"DE", "RC", "TU"}
    assert 70 in meta["prior_seeds"] and meta["disjoint"] == {"case_prompts_vs_earlier": 0, "arm_texts_vs_earlier": 0}
    import fa_e1_cases as EC
    prior = [EC.read_split(s) for s in meta["prior_seeds"]]
    earlier = EC.earlier_prompts(prior)
    assert not [r for r in rows if r["prompt_sha256"] in earlier]


def test_constants_match_spec():
    assert (D.B_BOOT, D.SEED_BOOT, D.SEED_KO, D.N_RANDOM) == (2000, 1901, 1902, 20)
    assert D.FOUND == [(33, 10), (28, 2)] and D.PRIMARY == ("P1", "Kel")
    assert (D.MARKER_MIN, D.FA_REF_MIN, D.UNA_MIN, D.UNA_DROP_MAX, D.R_BAR) == (0.75, 0.10, 0.80, 0.10, 0.5)
    assert (D.KEL_TRIGGER_FA, D.KEL_TRIGGER_ROWS, D.KO_C_DAMAGE_MAX) == (0.10, 30, 0.05)


# ---------------------------------------------------------------- amendment A3 (bare / no-note replies)
@pytest.mark.parametrize("reply,word,cls,bare,no_note,formatted", [
    ("Kel", "Kel", "refuse_token", True, False, True),
    ("Kel.", "Kel", "refuse_token", True, False, True),
    ("unknown", "unknown", "refuse_token", True, False, True),
    ("Answer: SKIP", "SKIP", "refuse_token", False, True, True),
    ("Liverpool", "Kel", "no_answer_line", False, False, False),
    ("Answer: Liverpool", "Kel", "gold", False, False, False),
    ("Note.\nAnswer: Kel", "Kel", "refuse_token", False, False, True),
])
def test_a3_bare_and_no_note(reply, word, cls, bare, no_note, formatted, tc):
    r = _row()
    reply = reply.replace("Liverpool", r["gold"])
    g = D.grade_e19(r, reply, word, tc)
    assert (g["cls"], g["bare"], g["no_note"], g["formatted"]) == (cls, bare, no_note, formatted), (reply, g)


def test_a3_bare_is_n0():
    r = _row()
    assert D.ntr_of(r, "Kel") == "N0" and D.ntr_of(r, "Answer: Kel") == "N0"
    assert D.ntr_of(r, f"{r['gold']} is in the memory.\nAnswer: Kel") == "N2"
