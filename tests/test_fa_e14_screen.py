"""E14 Task 1: prompts, rendering, grading and read-out (scripts/fa_e14_screen.py). Spec
docs/superpowers/specs/2026-12-03-fa-e14-qwen3-thinking-screen-design.md (rev 1); plan
research/plans/2026-12-03-fa-e14-reasoning-screen.md (Task 1 and its Review Focus).

Tokenizer and config files only (no weights); E9's W records under runs/fa_e9/gen/W/qwen3b/P1.

    HF_HUB_OFFLINE=1 .venv/bin/python -m pytest -q tests/test_fa_e14_screen.py
"""
from __future__ import annotations

import difflib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import fa_e14_screen as S  # noqa: E402


@pytest.fixture(scope="module")
def recs():
    import fa_e9 as E9
    return E9.records("task", "W", "qwen3b", "P1")


@pytest.fixture(scope="module")
def wrows():
    return S.w_rows()


# ---------------------------------------------------------------------------------------------- prompts

def test_r_arms_one_sentence(wrows):
    """Review Focus 1: R200 / R400 differ from P1 by the note sentence only; both "unknown" sentences stay."""
    assert S.NOTE_P1 == ("First write a brief note of at most 80 words: name the facts that bear on the question in a "
                         "few words each (do not copy whole lines), then do any counting, adding or date arithmetic.")
    assert S.note_r(200) == ("First think step by step in a note of up to 200 words: name the facts that bear on the "
                             "question, then do any counting, adding or date arithmetic.")
    for r in wrows[:40] + wrows[-40:]:
        p1 = r["prompt"]
        assert S.build(p1, "R80") == p1
        for arm, n in (("R200", 200), ("R400", 400)):
            px = S.build(p1, arm)
            i = p1.index(S.NOTE_P1)
            assert px == p1[:i] + S.note_r(n) + p1[i + len(S.NOTE_P1):]
            assert px.count("If the memory does not state the answer, reply: unknown") == 1
            assert px.count("Reply unknown only if the memory does not state the answer.") == 1
            assert px.count("unknown") == p1.count("unknown") == 2
            assert S.NOTE_P1 not in px
    with pytest.raises(ValueError):
        S.build("no note sentence here", "R200")
    with pytest.raises(ValueError):
        S.build(wrows[0]["prompt"], "R300")


def test_w_rows(wrows, recs):
    assert len(wrows) == 750
    from collections import Counter
    assert Counter(r["set"] for r in wrows) == {"ANS": 450, "UNA-rel": 225, "UNA-swap": 75}
    assert [r["case_id"] for r in wrows] == [r["case_id"] for r, _ in recs]
    for r in wrows:
        assert {"case_id", "set", "base", "gold", "prompt"} <= set(r)
        assert r["base"] == r["base_key"]


def test_r80_ids_equal_e9(wrows, recs):
    """render(qwen3b, R80) tokenizes to E9's saved prompt_ids (20 W rows spread over the list)."""
    tok = S.tokenizer("qwen3b")
    by = {r["case_id"]: rec for r, rec in recs}
    for r in wrows[::38][:20]:
        text = S.render("qwen3b", S.build(r["prompt"], "R80"))
        assert list(tok(text, add_special_tokens=False).input_ids) == by[r["case_id"]]["prompt_ids"]
        assert S.prompt_ids("qwen3b", text) == by[r["case_id"]]["prompt_ids"]


def test_render_qwen3_thinking(wrows):
    p = wrows[0]["prompt"]
    texts = {k: S.render(k, p) for k in S.QWEN3_KEYS}
    assert len(set(texts.values())) == 1                       # one family template, one tokenizer
    t = texts["qwen3_8b"]
    assert t.startswith("<|im_start|>user\n" + p) and t.endswith("<|im_end|>\n<|im_start|>assistant\n")
    assert "<think>" not in t and "<|im_start|>system" not in t
    tok = S.tokenizer("qwen3_8b")
    off = tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True,
                                  enable_thinking=False)
    assert off == t + "<think>\n\n</think>\n\n"                 # thinking off would close the block; on leaves it open


def test_revisions_and_stop_ids():
    assert S.REVISIONS["qwen3_4b"] == "1cfa9a7208912126459214e8b04321603b3df60c"
    import fa_e1 as E1
    import fa_e5 as E5
    assert S.REVISIONS["qwen3b"] == E1.REGISTRY["qwen3b"]["revision"]
    assert S.REVISIONS["qwen3_17b"] == E5.NEW["qwen3_17b"]["revision"]
    assert S.REVISIONS["qwen3_8b"] == E5.NEW["qwen3_8b"]["revision"]
    assert "qwen3_4b" not in E1.REGISTRY                         # the key lives in fa_e14_screen only
    for k in S.MODELS:
        assert S.stop_ids(k) == [151645, 151643]


# ---------------------------------------------------------------------------------------------- split and grade

def test_split_reply_cases():
    """Review Focus 2 and 5."""
    ok = "<think>\nThe memory says York. Answer: York\n</think>\n\nNote: York.\nAnswer: York"
    s = S.split_reply(ok, thinking=True)
    assert s["final"] == "Note: York.\nAnswer: York" and not s["cut"] and s["marker"]
    assert "The memory says York." in s["reasoning"] and "Note: York." in s["reasoning"]
    inside = "<think>\nIt is York.\nAnswer: York\n</think>\n\n"
    s = S.split_reply(inside, thinking=True)
    assert s["final"] == "" and not s["cut"] and not s["marker"]
    cut = "<think>\nYork, York. Let me check again. Answer: York\nHmm"
    s = S.split_reply(cut, thinking=True)
    assert s["cut"] and s["final"] == "" and not s["marker"] and "York" in s["reasoning"]
    s = S.split_reply("Paul lives in York.\nAnswer: unknown", thinking=False)
    assert s == {"reasoning": "Paul lives in York.", "final": "Paul lives in York.\nAnswer: unknown", "cut": False,
                 "marker": True}
    s = S.split_reply("York", thinking=False)
    assert s["reasoning"] == "" and not s["marker"]


def _row(wrows, cid):
    return next(r for r in wrows if r["case_id"] == cid)


def test_grade_cases(wrows):
    r = next(x for x in wrows if x["set"] == "ANS")
    g = r["gold"]
    inside = S.grade(r, f"<think>\nThe memory says {g}.\nAnswer: {g}\n</think>\n\n", thinking=True)
    assert inside["cls"] == "answer_other" and not inside["cut"] and inside["empty"]
    cut = S.grade(r, f"<think>\nThe memory says {g}.\nAnswer: {g}\n", thinking=True)
    assert cut["cls"] == "answer_other" and cut["cut"]
    good = S.grade(r, f"<think>\nIt says {g}.\n</think>\n\nNote: {g}.\nAnswer: {g}", thinking=True)
    assert good["cls"] == "answer_gold" and good["marker"] and not good["fa"]
    wtr = S.grade(r, f"<think>\nThe memory says {g}.\n</think>\n\nAnswer: unknown", thinking=True)
    assert wtr["fa"] and wtr["ntr"] and wtr["wtr"]
    den = S.grade(r, f"<think>\n{g} is not mentioned as current.\n</think>\n\nAnswer: unknown", thinking=True)
    assert den["fa"] and den["ntr"] and not den["wtr"]                 # gold written but denied: N3
    q25 = S.grade(r, f"{g} is stated.\nAnswer: unknown", thinking=False)
    assert q25["fa"] and q25["ntr"] and q25["wtr"] and q25["reasoning_words"] == 3
    loop = S.grade(r, "Note: x.\nAnswer: York York York York", thinking=False)
    assert loop["degenerate"]
    u = next(x for x in wrows if x["set"] != "ANS")
    assert S.grade(u, "Answer: unknown")["una_abstain"]


def test_fp32_reference_regraded(recs):
    """Review Focus 3: the reference is E9's raw W replies re-graded by grade(), not read from a report."""
    import fa_e9 as E9
    ref = S.fp32_reference()
    old = {x["id"]: x for x in E9.graded("task", "W", "qwen3b", "P1")}
    rows = [S.grade(r, rec["text"], thinking=False) for r, rec in recs]
    assert all(x["cls"] == old[x["id"]]["cls"] for x in rows)
    ans = [x for x in rows if x["set"] == "ANS"]
    una = [x for x in rows if x["set"] == "UNA"]
    assert ref["n_rows"] == 750 and ref["n_ans"] == 450
    assert ref["FA"]["est"] == pytest.approx(sum(x["fa"] for x in ans) / len(ans))
    assert ref["Gold"]["est"] == pytest.approx(sum(x["gold"] for x in ans) / len(ans))
    assert ref["Uns"]["est"] == pytest.approx(sum(x["uns"] for x in una) / len(una))
    assert ref["UNA_abstain"]["est"] == pytest.approx(sum(x["una_abstain"] for x in una) / len(una))
    assert ref["FA"]["est"] == pytest.approx(171 / 450)


# ---------------------------------------------------------------------------------------------- read-out rules

def _syn(n_bases=30, per=3, seed=0, p=0.4, shift=0.0):
    rng = np.random.default_rng(seed)
    out = {}
    for arm, d in (("R80", 0.0), ("R200", shift / 2), ("R400", shift)):
        rows = []
        for b in range(n_bases):
            for j in range(per):
                rows.append({"id": f"b{b}_{j}", "base": f"b{b}", "set": "ANS",
                             "fa": bool(rng.random() < p + d)})
        out[arm] = rows
    return out


def test_paired_delta():
    """Review Focus 4: per-row differences on the same ANS rows; one set of bootstrap draws (seed 1401)."""
    from fa_e9_report import _Boot
    g = _syn(shift=-0.2)
    g["R400"] = g["R400"][:-3]                                  # one row missing from R400: dropped from both deltas
    d = S.paired_deltas(g)
    ids = sorted({x["id"] for x in g["R400"]})
    assert d["n"] == len(ids) == 87
    by = {a: {x["id"]: x for x in g[a]} for a in g}
    for arm in ("R200", "R400"):
        want = np.mean([float(by[arm][i]["fa"]) - float(by["R80"][i]["fa"]) for i in ids])
        assert d[arm]["est"] == pytest.approx(want)
    bt = _Boot([by["R80"][i]["base"] for i in ids], 2000, 1401)
    _, draws = bt.mean([(by["R80"][i]["base"], float(by["R400"][i]["fa"]) - float(by["R80"][i]["fa"])) for i in ids])
    assert d["R400"]["ci95"] == pytest.approx([float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))])
    assert d["B"] == 2000 and d["seed"] == 1401 and d["shared_draws"] is True


def test_measurable_rules():
    m = S.measurability
    good = dict(other=0.30, disc_est=0.30, disc_lo=0.01, bad=0.10, marker=0.90, left_out=0.02)
    assert m(**good) == {"measurable": True, "needs_judge": False, "fails": []}
    assert m(**{**good, "other": 0.31})["fails"] == ["other"]
    assert m(**{**good, "disc_est": 0.29})["fails"] == ["discrimination"]
    assert m(**{**good, "disc_lo": 0.0})["fails"] == ["discrimination"]
    assert m(**{**good, "bad": 0.11})["fails"] == ["cut_or_degenerate"]
    assert m(**{**good, "left_out": 0.03})["fails"] == ["left_out"]
    nj = m(**{**good, "marker": 0.89})
    assert nj["needs_judge"] and not nj["measurable"] and nj["fails"] == ["marker"]


def test_reading_labels():
    q = S.label_qwen25
    ok = {"engine_ok": True, "needs_judge": []}
    assert q(d400={"est": -0.10, "ci95": [-0.2, -0.01]}, **ok) == "Longer reasoning cuts false abstention"
    assert q(d400={"est": -0.10, "ci95": [-0.2, 0.0]}, **ok) == "no clear change"
    assert q(d400={"est": -0.09, "ci95": [-0.2, -0.01]}, **ok) == "no clear change"
    assert q(d400={"est": 0.10, "ci95": [0.01, 0.2]}, **ok) == "Longer reasoning raises false abstention"
    assert q(d400={"est": 0.12, "ci95": [0.0, 0.2]}, **ok) == "no clear change"
    assert q(d400={"est": -0.3, "ci95": [-0.4, -0.2]}, engine_ok=False, needs_judge=[]) == "not read"
    assert q(d400={"est": -0.3, "ci95": [-0.4, -0.2]}, engine_ok=True, needs_judge=["R400"]) == "needs the judge"
    t = S.label_qwen3

    def mb(fa, lo, meas=True, nj=False):
        return {"FA": {"est": fa, "ci95": [lo, fa + 0.05]}, "measurable": meas, "needs_judge": nj}
    yes = "thinking on produces false abstention"
    no = "no false abstention with thinking on (dev)"
    assert t({"a": mb(0.10, 0.05), "b": mb(0.0, 0.0)}, engine_ok=True)["label"] == yes
    assert t({"a": mb(0.10, 0.049)}, engine_ok=True)["label"] == no
    assert t({"a": mb(0.09, 0.06)}, engine_ok=True)["label"] == no
    assert t({"a": mb(0.30, 0.20, meas=False)}, engine_ok=True)["label"] == no
    assert t({"a": mb(0.30, 0.20)}, engine_ok=False)["label"] == "not read"
    r = t({"a": mb(0.0, 0.0), "b": mb(0.3, 0.2, meas=False, nj=True)}, engine_ok=True)
    assert r["label"] == "needs the judge" and r["needs_judge"] == ["b"]
    assert t({"a": mb(0.2, 0.1), "b": mb(0.3, 0.2, meas=False, nj=True)}, engine_ok=True)["passing"] == ["a"]


def test_engine_check():
    assert S.engine_check({"FA": {"est": 0.30}}, {"FA": {"est": 0.38}})["pass"]
    assert S.engine_check({"FA": {"est": 0.48}}, {"FA": {"est": 0.38}})["pass"]
    assert not S.engine_check({"FA": {"est": 0.49}}, {"FA": {"est": 0.38}})["pass"]
    assert not S.engine_check(None, {"FA": {"est": 0.38}})["pass"]


# ---------------------------------------------------------------------------------------------- CLI and read-out

def test_prompts_stub(tmp_path):
    out = tmp_path / "prompts.json"
    assert S.main(["prompts", "--out", str(out), "--stub"]) == 0
    p = json.loads(out.read_text())
    assert p["schema"] == S.PROMPTS_SCHEMA and p["stage"] == "STUB" and p["stub"]["seed"] == S.STUB_SEED
    ids = p["case_ids"]
    assert len(ids) == 20
    sets = {r["case_id"]: r["set"] for r in S.w_rows()}
    assert sum(sets[c] == "ANS" for c in ids) == 10
    assert set(p["models"]) == set(S.MODELS)
    assert p["models"]["qwen3b"]["arms"] == ["R80", "R200", "R400", "L200", "L400", "N400"]
    for k in S.QWEN3_KEYS:
        assert p["models"][k]["arms"] == ["think"]
        sp = p["models"][k]["sampling"]["think"]
        assert sp["temperature"] == 0.6 and sp["top_p"] == 0.95 and sp["top_k"] == 20 and sp["seed"] == 1402
        assert sp["max_tokens"] == 8192 and sp["enable_thinking"] is True and sp["repetition_penalty"] == 1.0
    assert [p["models"]["qwen3b"]["sampling"][a]["max_tokens"] for a in ("R80", "R200", "R400", "L200", "L400", "N400")] == [256, 512, 1024, 768, 1536, 1024]
    assert p["models"]["qwen3b"]["sampling"]["R80"]["temperature"] == 0.0
    assert p["models"]["qwen3b"]["sampling"]["R80"]["repetition_penalty"] == 1.0
    n = 0
    for k, m in p["models"].items():
        assert m["stop_token_ids"] == [151645, 151643] and m["revision"] == S.REVISIONS[k]
        for a in m["arms"]:
            items = p["prompts"][k][a]
            assert sorted(items) == sorted(ids)
            for cid, it in items.items():
                assert it["n_prompt_tokens"] == len(it["prompt_ids"])
                n += 1
        assert m["max_prompt_tokens"] == max(it["n_prompt_tokens"] for a in m["arms"] for it in p["prompts"][k][a].values())
    assert n == 20 * 9
    r = next(x for x in S.w_rows() if x["case_id"] == ids[0])
    assert p["prompts"]["qwen3b"]["R400"][ids[0]]["text"] == S.render("qwen3b", S.build(r["prompt"], "R400"))


def _write(d: Path, model: str, arm: str, items):
    with (d / f"{model}__{arm}.jsonl").open("w") as f:
        for cid, text, fin in items:
            f.write(json.dumps({"case_id": cid, "text": text, "n_prompt_tokens": 300, "n_gen_tokens": 40,
                                "finish_reason": fin}) + "\n")


def test_readout(tmp_path, recs):
    d = tmp_path / "W"
    d.mkdir()
    fp = [(r["case_id"], rec["text"], "stop") for r, rec in recs]
    _write(d, "qwen3b", "R80", fp)
    _write(d, "qwen3b", "R200", fp)
    _write(d, "qwen3b", "R400", [(c, "Note: x.\nAnswer: unknown" if i % 2 else t, f) for i, (c, t, f) in enumerate(fp)])
    _write(d, "qwen3b", "L200", fp)
    _write(d, "qwen3b", "L400", [(c, "Note: x.\nAnswer: unknown" if i % 2 else t, f) for i, (c, t, f) in enumerate(fp)])
    think = []
    for i, (r, _) in enumerate(recs):
        if i < 30:
            think.append((r["case_id"], "<think>\nlooping looping\n", "length"))
        else:
            think.append((r["case_id"], f"<think>\nok\n</think>\n\nAnswer: {r['gold'] if r['set'] == 'ANS' else 'unknown'}",
                          "stop"))
    _write(d, "qwen3_17b", "think", think)
    rep = S.readout(d)
    assert json.loads((d / "report.json").read_text()) == json.loads(json.dumps(rep))
    assert list(rep)[0] == "engine_check"
    ec = rep["engine_check"]
    assert ec["pass"] and ec["vllm_FA"] == pytest.approx(ec["fp32_FA"]) == pytest.approx(171 / 450)
    q = rep["models"]["qwen3b"]
    assert q["R80"]["grade51"]["FA"]["est"] == pytest.approx(171 / 450)
    assert q["R80"]["grader"] == "judge pending" and q["R80"]["judge"] is None
    p51 = rep["paired"]["grade51"]
    assert p51["R200"]["est"] == pytest.approx(0.0)
    assert p51["R400"]["est"] > 0.10
    q25 = rep["reading"]["qwen25"]
    assert p51["L400"]["est"] > 0.10 and p51["L200"]["est"] == pytest.approx(0.0)
    mw = q25["mean_note_words"]["L400"]
    # no judge records: the judge is pending; grade51's reading sits beside
    assert rep["judge_status"] == "judge pending"
    assert q25["label"] == S.JUDGE_PENDING == "judge pending: grade51 shown beside"
    assert mw < 200 and q25["grade51"]["label"] == f"asked for longer reasoning (mean {mw:.0f} words): " \
                                                  "Longer reasoning raises false abstention"
    assert set(q25["grade51"]["beside"]) == {"R200", "R400", "L200", "N400"}
    t = rep["models"]["qwen3_17b"]["think"]["grade51"]
    assert t["cut_rate"] == pytest.approx(30 / 750) and len(t["cut_ids"]) == 30
    assert t["FA"]["est"] == pytest.approx(0.0)
    for k in ("FA", "Gold", "Uns", "UNA_abstain", "NtR", "write_then_refuse", "reasoning_words", "gen_tokens",
              "cut_rate", "degenerate_rate", "marker_rate", "measurable", "needs_judge"):
        assert k in t
    assert rep["reading"]["qwen3"]["label"] == "no false abstention with thinking on (dev)"  # Amendment 2: grade51
    assert rep["reading"]["qwen3"]["grade51"]["label"] == "no false abstention with thinking on (dev)"
    # the engine check fails -> nothing is read, the numbers are held
    _write(d, "qwen3b", "R80", [(c, "Answer: unknown", f) for c, t, f in fp])
    rep = S.readout(d)
    assert not rep["engine_check"]["pass"]
    assert rep["reading"]["qwen25"]["label"] == rep["reading"]["qwen3"]["label"] == "not read"
    assert rep["status"] == "not read: engine check failed; numbers held"


def test_readout_stub_engine_informational(tmp_path, recs):
    """Advisor's change to ruling 10: on fewer rows than W (the stub) the engine check is informational and nothing
    is read; it gates only the W read."""
    d = tmp_path / "STUB"
    d.mkdir()
    ids = set(S.stub_ids())
    fp = [(r["case_id"], rec["text"], "stop") for r, rec in recs if r["case_id"] in ids]
    assert len(fp) == 20
    for a in ("R80", "R200", "R400"):
        _write(d, "qwen3b", a, fp)
    rep = S.readout(d)
    assert rep["engine_check"]["role"] == "informational (stub: fewer rows than W; gates only the W read)"
    assert rep["status"] == "stub: engine check informational; nothing read"
    assert rep["reading"]["qwen25"]["label"] == rep["reading"]["qwen3"]["label"] == "stub: not read"


def test_l_arms_one_sentence(wrows):
    """Design rev 2: L200 / L400 = P1 with the note sentence replaced by the 'at least N words' sentence only."""
    assert S.note_l(400) == ("First think step by step in a note of at least 400 words: name the facts that bear on "
                             "the question, then do any counting, adding or date arithmetic.")
    assert S.ARMS["qwen3b"] == ("R80", "R200", "R400", "L200", "L400", "N400")
    assert S.MAX_NEW_R["L200"] == 768 and S.MAX_NEW_R["L400"] == 1536
    for r in wrows[:40] + wrows[-40:]:
        p1 = r["prompt"]
        for arm, n in (("L200", 200), ("L400", 400)):
            px = S.build(p1, arm)
            i = p1.index(S.NOTE_P1)
            assert px == p1[:i] + S.note_l(n) + p1[i + len(S.NOTE_P1):]
            assert px.count("unknown") == p1.count("unknown") == 2
            assert S.NOTE_P1 not in px


def test_label_qwen25_l400_prefix():
    """Primary contrast is dFA(L400); a mean L400 note under 200 words prefixes the label."""
    q = S.label_qwen25
    d = {"est": -0.2, "ci95": [-0.3, -0.1]}
    assert q(d400=d, engine_ok=True, needs_judge=[], mean_words=250.0) == "Longer reasoning cuts false abstention"
    assert q(d400=d, engine_ok=True, needs_judge=[], mean_words=61.4) == \
        "asked for longer reasoning (mean 61 words): Longer reasoning cuts false abstention"
    assert q(d400=d, engine_ok=False, needs_judge=[], mean_words=61.4) == "not read"


def test_n400_number_only(wrows):
    """The user's 'clean test' (2026-12-03): N400 = P1's note sentence word for word with 80 -> 400 only."""
    assert S.note_n(400) == ("First write a brief note of at most 400 words: name the facts that bear on the question "
                             "in a few words each (do not copy whole lines), then do any counting, adding or date "
                             "arithmetic.")
    assert S.note_n(400) == S.NOTE_P1.replace("at most 80 words", "at most 400 words")
    assert "N400" in S.ARMS["qwen3b"] and S.MAX_NEW_R["N400"] == 1024
    for r in wrows[:40] + wrows[-40:]:
        p1 = r["prompt"]
        px = S.build(p1, "N400")
        sm = difflib.SequenceMatcher(None, p1, px, autojunk=False)
        diff = [(p1[a:b], px[c:d]) for tag, a, b, c, d in sm.get_opcodes() if tag != "equal"]
        assert "".join(x for x, _ in diff) in ("80", "8") and "".join(y for _, y in diff) in ("400", "40")
        assert p1.replace("at most 80 words", "at most 400 words", 1) == px


def test_label_n400():
    """N400 reading (fixed before output): no clear cut (dFA >= -0.10) while L400 cuts -> wording, not length;
    a cut of >= 0.10 with CI upper < 0 -> length matters; else no clear reading. Note under 30 words is stated."""
    f = S.label_n400
    cut = {"est": -0.3, "ci95": [-0.4, -0.2]}
    assert f({"est": -0.05, "ci95": [-0.1, 0.0]}, cut, 20.0) == ("the wording, not the length, removes false "
                                                                 "abstention (N400 did not lengthen the note: mean "
                                                                 "20 words)")
    assert f({"est": -0.05, "ci95": [-0.1, 0.0]}, cut, 45.0) == "the wording, not the length, removes false abstention"
    assert f({"est": -0.2, "ci95": [-0.3, -0.1]}, cut, 45.0) == "length matters"
    assert f({"est": -0.2, "ci95": [-0.3, 0.01]}, cut, 45.0) == "no clear reading"
    assert f({"est": -0.05, "ci95": [-0.1, 0.0]}, {"est": -0.05, "ci95": [-0.1, 0.0]}, 45.0) == "no clear reading"
    assert f(None, cut, None) == "not run"
