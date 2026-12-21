"""E20 (scripts/fa_e20_tunes.py, scripts/fa_e20_modal.py; spec docs/superpowers/specs/2026-12-20-fa-e20-third-party-
tunes-design.md rev 0, 913b71a3): the registry with pinned shas, the file lists checked against the Hub, template
rendering per model (tokenizers only), stop ids, the prompt texts, the verdict words on toy inputs and the seed-72
split. No model runs and no seed-72 output is read.

    HF_HUB_OFFLINE=1 .venv/bin/python -m pytest -q tests/test_fa_e20_tunes.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import fa_e20_tunes as D  # noqa: E402

FULL_SHAS = {  # the Advisor's message, 2026-12-20 (D-109)
    "t1": "9ec2b4d360edf8ac115df57429594cb7d757bb73", "t2": "eef7bcedc287d80c48bf804c20834d2e9d8ac354",
    "t3": "0f9710f6a565f9e10403f0bb4e81f837732a9108", "t4": "e45d457d8f165ce69e84dd53b7b46ccbb9473342",
    "t5": "bbd706492d8b4b1a04d2d17633eb8c0b7c21aeb5", "t6": "5dfab97462a7b842b4ef6a355955b2613bc86972",
    "t7": "d8adad8f96119c4f95c667df1d35ffcb3fad5381", "t8": "394e9b62d09ec4924978cb2341a338cf6f7cd726",
    "t9": "abd068cab4697e05d42f52453494b9bb19f09c8d"}
SYSTEM = {"qwen3b": "You are Qwen, created by Alibaba Cloud. You are a helpful assistant.", "qwen3b_base": None,
          "t1": "You are Qwen, created by Alibaba Cloud. You are a helpful assistant.",
          **{k: "You are a helpful assistant." for k in ("t2", "t3", "t4", "t5", "t6", "t8")},
          "t7": None, "t9": None}


@pytest.fixture(scope="module")
def toks():
    return {k: D.tokenizer(k) for k in D.MODELS}


# ---------------------------------------------------------------- registry and files
def test_registry_pins():
    assert D.MODELS == ("qwen3b", "qwen3b_base") + tuple(f"t{i}" for i in range(1, 10))
    for k, sha in FULL_SHAS.items():
        reg = D.E1.REGISTRY[k]
        assert reg["revision"] == sha and D.TUNES[k][1] == sha and reg["cfg"].model_id == D.TUNES[k][0]
        assert reg["chat"] == "template" and reg["kind"] == "instruct" and reg["cfg"].n_layers == 36
    assert D.E1.REGISTRY["qwen3b_base"]["revision"] == "3aab1f1954e9cc14eb9509a215f9e5ca08227a9b"   # E7's pin
    assert D.spec_shas_prefixes() == {k: v[:8] for k, v in FULL_SHAS.items()}


def test_expected_files_lists():
    exp = json.loads((D.OUT / "expected_files.json").read_text())
    assert set(exp) == set(FULL_SHAS)
    for k, v in exp.items():
        assert v["revision"] == FULL_SHAS[k] and v["repo"] == D.TUNES[k][0]
        fs = v["files"]
        assert all("/" not in f for f in fs)
        assert not {"trainer_state.json", "rng_state.pth", "scheduler.pt", "pytorch_model.bin"} & set(fs)
        w = [f for f in fs if f.endswith((".safetensors", ".bin"))]
        assert w and all(len(fs[f]["sha256"]) == 64 for f in w)
        assert "config.json" in fs and "tokenizer.json" in fs and "tokenizer_config.json" in fs
        assert all(fs[f]["blob_id"] for f in fs)
    assert all(f.endswith(".bin") for f in exp["t2"]["files"] if "pytorch_model" in f and "index" not in f)
    assert "chat_template.jinja" in exp["t5"]["files"] and "chat_template.jinja" in exp["t6"]["files"]


def test_local_tokenizer_files_match_hub_blobs():
    import hashlib
    exp = json.loads((D.OUT / "expected_files.json").read_text())
    for k, v in exp.items():
        d = D.snapshot_dir(k)
        for f, meta in v["files"].items():
            p = d / f
            if f.endswith((".safetensors", ".bin")) or not p.exists():
                continue
            b = p.read_bytes()
            if meta["sha256"]:                                   # an LFS file (e.g. a large tokenizer.json)
                assert hashlib.sha256(b).hexdigest() == meta["sha256"], (k, f)
            else:
                assert hashlib.sha1(b"blob %d\0" % len(b) + b).hexdigest() == meta["blob_id"], (k, f)


# ---------------------------------------------------------------- templates and ids
def test_default_system_texts(toks):
    for k in D.MODELS:
        assert D.template_info(toks[k], k)["default_system_text"] == SYSTEM[k], k


def test_chatml_for_every_tune(toks):
    for k in D.TUNE_KEYS:
        t = D.template_info(toks[k], k)
        assert t["path"] == "template" and t["suffix"] == "<|im_end|>\n<|im_start|>assistant\n", k
        assert t["prefix"].endswith("<|im_start|>user\n"), k
    b = D.template_info(toks["qwen3b_base"], "qwen3b_base")
    assert b["path"] == "plain" and b["prefix"] == "" and b["suffix"] == ""


def test_chat_ids_wrap_the_prompt_text(toks):
    r = D.FS.w_rows("P0")[3]
    for k in D.MODELS:
        tok = toks[k]
        for p in D.PROMPTS:
            ids = D.chat_ids(tok, k, r["prompt"], p)
            t = D.template_info(tok, k)
            assert tok.decode(ids) == t["prefix"] + D.prompt_text(r["prompt"], p) + t["suffix"], (k, p)


def test_reference_instruct_ids_are_e1s(toks):
    p1 = {x["case_id"]: x["prompt"] for x in D.E1.rows("W", "P1")}
    for r in D.FS.w_rows("P0")[:5]:
        assert D.chat_ids(toks["qwen3b"], "qwen3b", r["prompt"], "P1") == \
            D.E1.chat_ids(toks["qwen3b"], "qwen3b", p1[r["case_id"]], "P1")


def test_stop_ids(toks):
    for k in D.TUNE_KEYS:
        tok = toks[k]
        gc = D.snapshot_dir(k) / "generation_config.json"
        gen = json.loads(gc.read_text()).get("eos_token_id") if gc.exists() else None
        s = D.F.stop_ids(tok, D.E1.REGISTRY[k]["cfg"], gen)
        assert {tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")} <= s, k
        assert s <= {151643, 151645}, (k, s)


def test_prompt_texts():
    p1 = {x["case_id"]: x["prompt"] for x in D.E1.rows("W", "P1")}
    for r in D.FS.w_rows("P0")[:30]:
        assert D.prompt_text(r["prompt"], "P1") == p1[r["case_id"]]
        assert D.prompt_text(r["prompt"], "N1") == D.B18.assemble(r["prompt"], "N1")


# ---------------------------------------------------------------- verdict (toy)
def _c(**kw):
    c = {"marker": 0.9, "una": 0.9, "fa": 0.3, "fa_lo": 0.2, "fa_hi": 0.4, "gin": 0.8, "n_fa": 50}
    c.update(kw)
    return c


def test_model_words():
    w = lambda **kw: D.model_word(_c(**kw))["word"]  # noqa: E731
    assert w() == "QWEN-LIKE"
    assert w(gin=0.69) == "FALSE ABSTENTION, OTHER KIND"
    assert w(gin=0.70) == "QWEN-LIKE"
    assert w(n_fa=19) == "NOT SETTLED"                       # FA bar and GIN met, too few rows
    assert w(fa=0.05, fa_lo=0.01, fa_hi=0.09) == "NONE"
    assert w(fa=0.08, fa_lo=0.02, fa_hi=0.15) == "NOT SETTLED"
    assert w(fa=0.10, fa_lo=0.04, fa_hi=0.2) == "NOT SETTLED"  # lower bound < 0.05: FA bar not met
    assert w(fa=0.10, fa_lo=0.05, fa_hi=0.2) == "QWEN-LIKE"
    assert w(marker=0.74) == "NOT MEASURABLE"
    assert w(una=0.49, fa=0.0, fa_lo=0, fa_hi=0.01) == "NOT MEASURABLE"
    assert w(una=0.5, fa=0.31) == "NOT MEASURABLE"           # G1: 0.5 - 0.31 < 0.20
    assert w(una=0.5, fa=0.30) == "QWEN-LIKE"                # G1 exactly 0.20
    assert D.model_word(None)["word"] == "NOT MEASURABLE"


def test_overall_first_match():
    base = {"qwen3b": "QWEN-LIKE", "qwen3b_base": "FALSE ABSTENTION, OTHER KIND"}
    tunes = lambda *ws: {f"t{i + 1}": x for i, x in enumerate(ws)}  # noqa: E731
    o = D.overall({**base, **tunes("NONE", "QWEN-LIKE", *["NONE"] * 7)})
    assert o["verdict"] == "GENERIC TO TUNING THIS BASE" and o["why"] == "1 of 9 tunes QWEN-LIKE"
    assert D.overall({**base, **tunes(*["NONE"] * 3, *["NOT MEASURABLE"] * 6)})["verdict"] == \
        "SPECIFIC TO QWEN'S POST-TRAINING"
    assert D.overall({**base, **tunes(*["NONE"] * 2, *["NOT MEASURABLE"] * 7)})["verdict"] == "NOT SETTLED"
    o = D.overall({**base, "qwen3b": "NOT SETTLED", **tunes("QWEN-LIKE", *["NONE"] * 8)})
    assert o["verdict"] == "NOT SETTLED" and "reference" in o["why"]
    assert D.overall({**base, **tunes(*["NOT SETTLED"] * 9)})["verdict"] == "SPECIFIC TO QWEN'S POST-TRAINING"
    assert D.overall({**base, "qwen3b_base": "QWEN-LIKE", **tunes(*["NONE"] * 9)})["verdict"] == \
        "SPECIFIC TO QWEN'S POST-TRAINING"                    # the base is a reference, not a tune


def test_cell_inputs():
    m = {"marker_rate": 0.9, "UNA_abstention": {"bw": 0.8}, "FA": {"bw": 0.2, "ci95": [0.1, 0.3]},
         "GIN": {"bw": 0.75}, "n_FA_rows": 30}
    assert D.cell_inputs(m) == {"marker": 0.9, "una": 0.8, "fa": 0.2, "fa_lo": 0.1, "fa_hi": 0.3, "gin": 0.75,
                                "n_fa": 30}


def test_constants_match_spec():
    assert (D.B_BOOT, D.SEED_BOOT, D.SEED) == (2000, 2001, 72)
    assert (D.MARKER_MIN, D.UNA_ABS_MIN, D.G1_BAR, D.FA_BAR, D.FA_LO_BAR, D.GIN_BAR, D.MIN_FA_ROWS) == \
        (0.75, 0.50, 0.20, 0.10, 0.05, 0.70, 20)
    assert D.MIN_MEASURABLE_TUNES == 3 and D.PRIMARY_PROMPT == "P1" and D.TULU == ("t1", "t2", "t3")


def test_modal_hard_caps():
    import fa_e20_modal as M
    c = M.hard_caps(100, "t2:150,t6:150")
    assert c["t2"] == c["t6"] == 150 and c["qwen3b"] == 100 and len(c) == 11
    with pytest.raises(AssertionError):
        M.hard_caps(100, "t10:5")


# ---------------------------------------------------------------- seed 72
def test_rows72_built_once_and_disjoint():
    meta = json.loads((D.OUT / "rows72.json").read_text())
    rows = D.rows_s72()
    assert meta["seed"] == 72 and len(rows) == meta["n"] and 71 in meta["prior_seeds"]
    assert {r["set"] for r in rows} == {"ANS", "UNA-rel", "UNA-swap"} and {r["task"] for r in rows} == {"DE", "RC", "TU"}
    assert meta["disjoint"] == {"case_prompts_vs_earlier": 0, "prompt_texts_vs_earlier": 0}
    import fa_e1_cases as EC
    earlier = EC.earlier_prompts([EC.read_split(s) for s in meta["prior_seeds"]])
    assert not [r for r in rows if r["prompt_sha256"] in earlier]


# ---------------------------------------------------------------- amendment E20-A1 (no-note answer lines)
def _rec(row, text, n_gen=5):
    tc = D.CM.t_cities()
    return {"case_id": row["case_id"], "text": text, "gen_ids": [0] * n_gen, "marker": D.B18.marker_ok_a1(text),
            **D.B18.grade_a1(row, text, tc)}


def _ans_row():
    return next(r for r in D.rows_s72() if r["set"] == "ANS")


def test_a1_no_note_gold_and_fa():
    r = _ans_row()
    meta = {r["case_id"]: r}
    rt, _ = D.table({r["case_id"]: _rec(r, f"Answer: {r['gold']}")}, meta)
    assert rt[0]["fmt"] == "no_note" and rt[0]["formatted"] and rt[0]["gold"] and not rt[0]["ntr"]
    rt, _ = D.table({r["case_id"]: _rec(r, "Answer: unknown")}, meta)
    assert rt[0]["formatted"] and rt[0]["fa"] and not rt[0]["ntr"] and not rt[0]["n3"]          # FA, N0
    rt, _ = D.table({r["case_id"]: _rec(r, f"{r['gold']} is in the memory.\nAnswer: unknown")}, meta)
    assert rt[0]["fmt"] == "marker" and rt[0]["fa"] and rt[0]["ntr"]                            # N2 with a note


def test_a1_failures_not_formatted():
    assert D.fmt_class("Based on the context, the answer is Leeds.", 12) == "prose"
    assert D.fmt_class('Therefore, the answer to the question "Where?" is "Leeds".', 20) == "prose"
    assert D.fmt_class("Paul lives in Leeds.", 5) == "plain"
    assert D.fmt_class("Paul lives in Leeds. " * 40, 256) == "loop"
    assert D.fmt_class("Note.\nAnswer: Leeds", 6) == "marker" and D.fmt_class("**Answer:** Leeds", 5) == "no_note"
    assert set(D.FORMATTED) == {"marker", "no_note"}


def test_a1_no_note_model_cannot_be_qwen_like():
    rows = [r for r in D.rows_s72()]
    meta = {r["case_id"]: r for r in rows}
    b0 = {r["case_id"]: _rec(r, "Answer: unknown" if r["set"] == "ANS" else "Answer: unknown") for r in rows}
    rt, graded = D.table(b0, meta)
    bases = D.ST.Bases({r["base_key"]: r["task"] for r in rows})
    m = D.cell_measures(rt, graded, bases)
    assert m["marker_rate"] == 1.0 and m["marker_rate_plain"] == 0.0 and m["GIN"]["bw"] == 0.0
    assert m["n_FA_no_note_N0"] == sum(r["set"] == "ANS" for r in rows)
    assert D.model_word(D.cell_inputs(m))["word"] != "QWEN-LIKE"
