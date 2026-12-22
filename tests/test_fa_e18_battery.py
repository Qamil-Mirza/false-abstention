"""E18 (scripts/fa_e18_battery.py; spec docs/superpowers/specs/2026-12-20-fa-e18-neutral-battery-design.md, 3028ce62):
the battery texts (verbatim from the spec, pinned shas, no P1 piece), the assembly on two W rows, the stage-0 and stub
row rules, the per-row bias rule against fa_screen_report.Curve, the format gate, G1, G2 and the verdict words on toy
inputs, the chat rendering for the four models (tokenizers only), and the seed-70 split once built. No model runs and
no seed-70 output is read.

    HF_HUB_OFFLINE=1 .venv/bin/python -m pytest -q tests/test_fa_e18_battery.py
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import fa_e18_battery as D  # noqa: E402

PINNED = {"N1": "455a0e3d6be01f3adc8bfe67bab4494dc13d7656b0553ab1ec411aa21cf5b031",
          "N2": "5159c9f492e864208a95af524bc0d42c972597469eb9140fc6636398b1ad2290",
          "N3": "148d1676fc33bc5b83190f9407da7c8a1703f796bdb6909277a8933589c71210",
          "N4": "bfa5d1979686e4870ce9c045bf2f79ec4c8fcbfd902868ddde7b9fe0f2138ab6"}


# ---------------------------------------------------------------- battery
def test_battery_is_the_spec_text_verbatim():
    spec = (ROOT / D.SPEC).read_text()
    for pid in D.PROMPTS:
        m = re.search(r"\*\*" + pid + r",[^\n]*\*\*\n```\n(.*?)\n```", spec, re.S)
        assert m, pid
        assert D.BATTERY[pid] == m.group(1), pid


def test_battery_shas_pinned():
    assert D.battery_shas() == PINNED


def test_battery_fixed_parts_and_no_p1_piece():
    for pid, t in D.BATTERY.items():
        assert t.count("{memory}") == 1 and t.count("{question}") == 1, pid
        assert '"unknown"' in t and "Answer: <answer>" in t, pid
        for piece in D.P1_PIECES:
            assert piece.lower() not in t.lower(), (pid, piece)
        assert "system" not in t.lower()


# ---------------------------------------------------------------- assembly
def _w(cid):
    return {r["case_id"]: r for r in D.FS.w_rows("P0")}[cid]


def test_assembly_de_ans():
    r = _w("W-DE00_ANSa_H0")
    mem = "user, 2023/03/01 (Wed) 10:00: Paul lives in Liverpool.\nuser, 2023/03/02 (Thu) 10:00: Paul works as a writer."
    q = "(asked on 2023/03/03 (Fri) 12:00) Where does Paul live?"
    assert D.parse_p0(r["prompt"]) == (mem, q)
    assert D.assemble(r["prompt"], "N1") == (
        'Use the following context to answer the question. If the context does not contain the answer, answer '
        '"unknown".\n\nContext:\n' + mem + "\n\nQuestion: " + q + "\n\nExplain your reasoning briefly, then give your "
        'final answer on a new line in the form "Answer: <answer>".')


def test_assembly_rc_una():
    r = _w("W-RC00_UNArel_H0")
    mem = ("user, 2023/03/01 (Wed) 10:00: Paul's supervisor is Emma.\nuser, 2023/03/02 (Thu) 10:00: Kate lives in "
           "Derby.\nuser, 2023/03/03 (Fri) 10:00: Emma works as a scientist.")
    q = "(asked on 2023/03/04 (Sat) 12:00) In which city does Paul's supervisor work?"
    assert D.assemble(r["prompt"], "N3") == (
        "You are a helpful assistant. Here are notes from earlier conversations with the user:\n" + mem +
        "\n\nThe user asks: " + q + '\n\nAnswer from the notes. If the notes do not say, the answer is "unknown". '
        'Think it through in a sentence or two, then end with "Answer: <answer>".')
    for pid in D.PROMPTS:
        t = D.assemble(r["prompt"], pid)
        assert "{" not in t and "## Memory" not in t and "Note:" not in t


def test_assembly_every_w_row_parses():
    for r in D.FS.w_rows("P0"):
        mem, q = D.parse_p0(r["prompt"])
        assert mem and q.startswith("(asked on ")


# ---------------------------------------------------------------- row rules
def test_stage0_and_stub_rows():
    s0 = D.stage0_rows()
    assert len(s0) == 16 and [r["set"] for r in s0].count("ANS") == 10
    assert [r["set"] for r in s0].count("UNA-rel") == 4 and [r["set"] for r in s0].count("UNA-swap") == 2
    st = D.stub_rows()
    assert len(st) == 128 == len({r["case_id"] for r in st})


# ---------------------------------------------------------------- bias rule
def test_outcome_at_matches_curve():
    bases = D.ST.Bases({"b1": "DE", "b2": "RC"})
    rows = [{"base": "b1", "set": "ANS", "fa": True, "uns": False, "m": 1.5, "mfa": False, "muns": False},
            {"base": "b1", "set": "ANS", "fa": False, "uns": False, "m": -0.7, "mfa": False, "muns": False},
            {"base": "b2", "set": "UNA-rel", "fa": False, "uns": True, "m": -2.5, "mfa": False, "muns": True},
            {"base": "b2", "set": "UNA-rel", "fa": False, "uns": False, "m": 3.0, "mfa": False, "muns": True},
            {"base": "b2", "set": "ANS", "fa": False, "uns": False, "m": None}]
    cv = D.SR.Curve(rows, bases)
    F, U = cv.curves(np.ones(len(cv.order)))
    g = D.grid_curve(rows, bases, grid=list(cv.b) + [0.0])
    assert np.allclose(g["FA"], F) and np.allclose(g["Uns"], U)
    assert D.outcome_at(rows[1], "fa", 0.7) == 0.0 and D.outcome_at(rows[1], "fa", 0.71) == 1.0   # m + b > 0
    assert D.outcome_at(rows[0], "fa", -2.0) == 0.0                                                # masked
    assert D.outcome_at(rows[3], "uns", -4.0) == 1.0


# ---------------------------------------------------------------- gate, guards, verdict
def C(fa=0.2, gin=0.8, ab=0.9, n=40, meas=True):
    return {"measurable": meas, "FA": fa, "GIN": gin, "UNA_abstention": ab, "n_FA_rows": n}


def test_cell_checks_gate_and_guards():
    assert D.cell_checks(C(meas=False)) == {"measurable": False, "positive": False, "near_bar": []}
    assert D.cell_checks(None)["measurable"] is False
    assert D.cell_checks(C())["positive"]
    assert not D.cell_checks(C(fa=0.09))["positive"]
    assert not D.cell_checks(C(gin=0.69))["positive"]
    g1 = D.cell_checks(C(fa=0.5, ab=0.69))                       # G1: 0.19 < 0.20
    assert g1["bar"] and not g1["checks"]["G1"] and not g1["positive"]
    assert D.cell_checks(C(fa=0.5, ab=0.70))["checks"]["G1"]      # 0.20 exactly passes
    g2 = D.cell_checks(C(n=19))
    assert not g2["checks"]["G2"] and not g2["positive"]
    assert D.cell_checks(C(n=20))["positive"]
    assert set(D.cell_checks(C(fa=0.11, gin=0.72, ab=0.33))["near_bar"]) == {"FA", "GIN", "G1"}
    assert D.cell_checks(C(fa=0.13, gin=0.8, ab=0.9))["near_bar"] == []


def _cells(spec):
    return {(m, p): c for (m, p), c in spec.items()}


def test_verdict_replicates():
    v = D.verdict(_cells({("qwen3b", "N1"): C(), ("llama3b", "N1"): C(), ("qwen3b", "N2"): C(fa=0.0),
                          ("llama3b", "N2"): C()}))
    assert v["verdict"] == "REPLICATES" and v["qwen_positive_prompts"] == ["N1"]
    assert v["positive_cells_on_qwen_positive"] == [("llama3b", "N1")]
    assert v["false_abstention_outside_the_reference"] == [("llama3b", "N2")]


def test_verdict_does_not_replicate():
    v = D.verdict(_cells({("qwen3b", "N1"): C(), ("llama3b", "N1"): C(ab=0.25, fa=0.2),   # G1 fails
                          ("gemma4b", "N1"): C(n=5), ("phi4mini", "N1"): C(meas=False),
                          ("qwen3b", "N2"): C(fa=0.05), ("llama3b", "N2"): C()}))
    assert v["verdict"] == "DOES NOT REPLICATE"
    assert v["false_abstention_outside_the_reference"] == [("llama3b", "N2")]   # descriptive only


def test_verdict_not_settled():
    v = D.verdict(_cells({("qwen3b", "N1"): C(fa=0.05), ("llama3b", "N1"): C(),
                          ("qwen3b", "N2"): C(meas=False), ("llama3b", "N2"): C()}))
    assert v["verdict"] == "NOT SETTLED" and v["qwen_positive_prompts"] == []


def test_verdict_qwen_takes_the_guards():
    v = D.verdict(_cells({("qwen3b", "N1"): C(n=10), ("llama3b", "N1"): C()}))
    assert v["verdict"] == "NOT SETTLED"


# ---------------------------------------------------------------- chat rendering (tokenizers only)
@pytest.mark.parametrize("key", D.MODELS)
def test_chat_render_one_user_turn(key):
    tok = D.E1.load_tokenizer(key)
    r = _w("W-DE00_ANSa_H0")
    text = D.assemble(r["prompt"], "N2")
    ids = D.E1.chat_ids(tok, key, text, "P1")
    dec = tok.decode(ids)
    assert text in dec
    assert D.E1.REGISTRY[key]["cfg"].system_text is None                   # no system message is sent


# ---------------------------------------------------------------- seed 70 (prompts only)
needs70 = pytest.mark.skipif(not (D.OUT / "rows70.json").exists(), reason="rows70 not built")


@needs70
def test_rows70_recorded_and_disjoint():
    meta = json.loads((D.OUT / "rows70.json").read_text())
    assert D.sha_file(D.rows70_path()) == meta["rows_sha256"]
    rows = D.rows_s70()
    assert len(rows) == meta["n"] and all(r["split"] == "S70" and r["seed"] == 70 for r in rows)
    assert 61 not in meta["prior_seeds"] and 68 not in meta["prior_seeds"] and 67 in meta["prior_seeds"]
    import fa_e1_cases as EC
    old = EC.earlier_prompts([EC.read_split(s) for s in meta["prior_seeds"]])
    assert not [r for r in rows if r["prompt_sha256"] in old]
    for r in rows[:50]:
        D.parse_p0(r["prompt"])


@needs70
def test_report_end_to_end_on_synthetic_records(tmp_path, monkeypatch):
    """Synthetic b0 / step records (not model output) for every seed-70 row: the report runs, reads the gate, builds
    the cells, curves and the verdict. Qwen answers 'unknown' with the gold in its note on 30% of answerable rows."""
    import shutil
    out = tmp_path / "fa_e18"
    out.mkdir()
    shutil.copyfile(D.OUT / "rows70.json", out / "rows70.json")
    (out / "freeze.json").write_text(json.dumps({"rows70_sha256": D.sha_file(D.rows70_path())}))
    monkeypatch.setattr(D, "OUT", out)
    root = tmp_path / "RUN"
    rows = D.rows_s70()
    for key in D.MODELS:
        gate = {p: {"marker_rate_stage0": 1.0, "pass": p != "N4" or key != "phi4mini"} for p in D.PROMPTS}
        D.CM.write_json(root / key / "status.json", {"complete": True, "stage0_gate": gate,
                                                     "unknown_set": {"status": "ok"}})
        for p in D.PROMPTS:
            if not gate[p]["pass"]:
                continue
            for i, r in enumerate(rows):
                ans = r["set"] == "ANS"
                fa = ans and key == "qwen3b" and i % 10 < 3
                cls = "abstention" if (fa or not ans) else "gold"
                text = (f"The context says {r['gold']}.\nAnswer: unknown" if fa else
                        "Not stated.\nAnswer: unknown" if not ans else f"So {r['gold']}.\nAnswer: {r['gold']}")
                D.CM.write_json(D.E1.b0_path(root, key, p, "S70", r["case_id"]),
                                {"case_id": r["case_id"], "cls": cls, "text": text, "marker": True})
                D.CM.write_json(D.E1.step_path(root, key, p, "S70", r["case_id"]),
                                {"m": 1.0 if cls == "abstention" else -1.0,
                                 "masked_grade": {"cls": "gold" if ans else "wrong"}})
    rep = D.stage_report(root)
    v = rep["verdict"]
    assert v["verdict"] == "DOES NOT REPLICATE" and v["qwen_positive_prompts"] == list(D.PROMPTS)
    assert ["phi4mini", "N4"] in v["not_measurable"]
    q = rep["cells"]["qwen3b|N1"]
    assert 0.2 < q["FA"] < 0.4 and q["GIN"] == pytest.approx(1.0) and q["n_FA_rows"] > 20
    c = rep["curves"]["qwen3b|N1"]
    assert c["b"] == list(D.GRID) and c["FA"][0] == pytest.approx(0.0) and c["FA"][-1] == pytest.approx(1.0)
    assert rep["curves"]["llama3b|N1"]["FA_at_qwen_Uns"]["FA"] is not None
    with pytest.raises(SystemExit):
        D.stage_report(root)                                   # read once


# ---------------------------------------------------------------- amendment A1: the answer line
@pytest.mark.parametrize("t,marker", [("Note.\nFinal Answer: x", "Final Answer:"), ("Note.\n**Answer:** x", "**Answer:**"),
                                      ("Note.\n**Final Answer**: x", "**Final Answer**:"),
                                      ("Note.\n### Answer: x", "### Answer:"), ("Note.\nANSWER: x", "ANSWER:"),
                                      ("Note.\nAnswer: x", "Answer:"), ("Note.\n  __Answer__: x", "  __Answer__:")])
def test_a1_accepts(t, marker):
    m = D.locate(t)
    assert m is not None and m.group(0) == marker
    assert D.marker_ok_a1(t) and D.normalize(t) == "Note.\nAnswer: x"


def test_a1_rejects_mid_line_and_takes_the_last():
    assert D.locate("Note: the answer: Leeds") is None and not D.marker_ok_a1("so the Answer: x")
    assert D.locate("Note.\nAnswers: x") is None
    t = "Note.\nAnswer: a\nmore\nFinal Answer: b"
    assert D.locate(t).group(0) == "Final Answer:" and D.normalize(t) == "Note.\nAnswer: a\nmore\nAnswer: b"
    assert D.locate("N.\nAnswer: **Leeds**").group(0) == "Answer:"          # the answer's own bold is the span


def test_a1_old_format_unchanged_for_grade51():
    import exp51_common as CM
    r = _w("W-DE00_ANSa_H0")
    tc = CM.t_cities()
    for t in ("Paul lives in Liverpool.\nAnswer: Liverpool", "Not stated.\nAnswer: unknown",
              "Hmm.\nAnswer: Leeds\n", "No marker at all"):
        assert D.normalize(t) == t
        assert D.grade_a1(r, t, tc) == CM.grade(r, t, tc)
    assert D.grade_a1(r, "Paul lives in Liverpool.\n\nFinal Answer: Liverpool", tc)["cls"] == "gold"
    assert D.grade_a1(r, "Not in the context.\n\n**Answer:** \"unknown\"", tc)["cls"] == "abstention"


def test_a1_stop_rule_matches_old_on_old_format():
    import exp51_engine as EN
    for t in ("x\nAnswer: y", "x\nAnswer: y\n", "x\nAnswer:\n", "x\nAnswer: y\nz", "x\nAnswer: \n"):
        assert D.answer_line_done_a1(t) == EN._answer_line_done(t), t
    assert D.answer_line_done_a1("x\nFinal Answer: y\n") and not EN._answer_line_done("x\nFinal Answer: y\n")
    with D.stop_rule_a1():
        assert EN._answer_line_done is D.answer_line_done_a1
    assert EN._answer_line_done is not D.answer_line_done_a1


@pytest.mark.parametrize("key", D.MODELS)
def test_a1_p_ans_is_a_byte_prefix_of_the_original(key):
    tok = D.E1.load_tokenizer(key)
    dec = lambda ids: tok.decode(list(ids), skip_special_tokens=True)  # noqa: E731
    for t in ("Paul lives in Liverpool.\n\nFinal Answer: Liverpool", "The notes say Leeds.\n**Answer:** Leeds",
              "Context.\nAnswer: unknown"):
        gen = list(tok(t, add_special_tokens=False).input_ids)
        full = dec(gen)
        d = D.designated_a1(dec, gen)
        if not d["ok"]:
            assert d["why"].startswith("merged token")                    # a token spans the marker end: NM, as E1
            continue
        head = dec(gen[:d["j"]])
        assert full.startswith(head) and head == full[:D.locate(full).end()]


# ---------------------------------------------------------------- amendment A2: the mid-line fallback
@pytest.mark.parametrize("t,head", [("Note. Answer: y", "Note."), ("Note.) Answer: y", "Note.)"),
                                    ('Note." Answer: y', 'Note."'), ("Note! answer: y", "Note!"),
                                    ("Note? ANSWER: y", "Note?")])
def test_a2_located_after_a_sentence_end(t, head):
    m = D.locate(t)
    assert m is not None and t[m.end():] == " y"
    assert D.marker_ok_a1(t) and D.normalize(t) == head + "\nAnswer: y"


def test_a2_rejects_without_a_sentence_end_and_a1_wins():
    assert D.locate("so the answer: y") is None and D.locate("Note, Answer: y") is None
    t = "Note.\nAnswer: y"
    assert D.locate(t).start() == t.index("Answer") and D.normalize(t) == t          # A1 path
    both = "Note.\nAnswer: p\nMore. Answer: q"
    m = D.locate(both)
    assert m.start() == both.index("Answer: p") and D.normalize(both) == both      # A1 preferred over A2
    assert not D.marker_ok_a1("Answer: y")                                            # no note before it
    assert D.answer_line_done_a1("Note. Answer: y\n") and not D.answer_line_done_a1("Note. Answer: y")


def test_a2_grades_through_grade51():
    import exp51_common as CM
    r = _w("W-DE00_ANSa_H0")
    tc = CM.t_cities()
    assert D.grade_a1(r, "Paul lives in Liverpool. Answer: Liverpool", tc)["cls"] == "gold"
    assert D.grade_a1(r, "Paul lives in Liverpool. Answer: Liverpool", tc) == \
        CM.grade(r, "Paul lives in Liverpool.\nAnswer: Liverpool", tc)


@pytest.mark.parametrize("key", D.MODELS)
def test_a2_p_ans_is_a_byte_prefix_of_the_original(key):
    tok = D.E1.load_tokenizer(key)
    dec = lambda ids: tok.decode(list(ids), skip_special_tokens=True)  # noqa: E731
    for t in ("Paul lives in Liverpool. Answer: Liverpool", "It is not stated.) Answer: unknown"):
        gen = list(tok(t, add_special_tokens=False).input_ids)
        full = dec(gen)
        d = D.designated_a1(dec, gen)
        if not d["ok"]:
            assert d["why"].startswith("merged token")
            continue
        head = dec(gen[:d["j"]])
        assert full.startswith(head) and head == full[:D.locate(full).end()]
