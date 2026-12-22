"""E15 Task 1: arms, rendering and read-out (scripts/fa_e15_screen.py, scripts/fa_e15_judge.py). Spec
docs/superpowers/specs/2026-12-03-fa-e15-llama-note-length-design.md (78dade5a); plan
research/plans/2026-12-03-fa-e15-llama-note-length.md (69fe0cca), Task 1 and its Review Focus.

Tokenizer and config files only (no weights); E11's W records under runs/fa_e11/gen/W/llama3b/PN. Fake judge clients
only: no API call, no key read.

    HF_HUB_OFFLINE=1 .venv/bin/python -m pytest -q tests/test_fa_e15_screen.py
"""
from __future__ import annotations

import difflib
import json
import re
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import fa_e5_judge as J  # noqa: E402
import fa_e5_validate as V  # noqa: E402
import fa_e15_judge as FJ  # noqa: E402
import fa_e15_screen as S  # noqa: E402

E11_PN = ROOT / "runs/fa_e11/gen/W/llama3b/PN/b0/W"


@pytest.fixture(autouse=True)
def no_key(monkeypatch, tmp_path):
    """No test may read .env, build a real client or write E5's real spend file."""
    def boom(*a, **k):
        raise AssertionError("a test tried to load the key or build a real client")
    monkeypatch.setattr(J, "load_key", boom)
    monkeypatch.setattr(J, "client", boom)
    monkeypatch.setattr(V, "SPEND", tmp_path / "anthropic_spend.json")


@pytest.fixture(scope="module")
def wrows():
    return S.w_rows()


@pytest.fixture(scope="module")
def e11():
    return {p.stem: json.loads(p.read_text()) for p in sorted(E11_PN.glob("*.json"))}


def P(kind, value=None, rv=()):
    return {"final_kind": kind, "final_value": value, "reasoning_values": list(rv)}


# ---------------------------------------------------------------------------------------------- arms

def test_pn_arms_one_sentence(wrows):
    """Review Focus 3: PN-L200 / PN-L400 differ from PN by CN's note sentence only."""
    assert S.NOTE_CN == "First write a short note on what the memory says that bears on the question."
    assert S.note_l(200) == "First write a note of at least 200 words on what the memory says that bears on the question."
    assert S.note_l(400) == "First write a note of at least 400 words on what the memory says that bears on the question."
    assert S.ARMS == ("PN", "PN-L200", "PN-L400")
    for r in wrows[:40] + wrows[-40:]:
        pn = r["prompt"]
        assert S.build(pn, "PN") == pn
        for arm, n in (("PN-L200", 200), ("PN-L400", 400)):
            px = S.build(pn, arm)
            i = pn.index(S.NOTE_CN)
            assert px == pn[:i] + S.note_l(n) + pn[i + len(S.NOTE_CN):]
            assert S.NOTE_CN not in px
            # one sentence differs: every other sentence (split on ". ") is identical and in order
            a = [s for s in re.split(r"(?<=[.:?])\s+", pn)]
            b = [s for s in re.split(r"(?<=[.:?])\s+", px)]
            assert len(a) == len(b) and sum(x != y for x, y in zip(a, b)) == 1
            sm = difflib.SequenceMatcher(None, pn, px, autojunk=False)
            changed = "".join(pn[i1:i2] for tag, i1, i2, _, _ in sm.get_opcodes() if tag != "equal")
            assert len(changed) <= len(S.NOTE_CN)
            assert px.count("unknown") == pn.count("unknown")
    with pytest.raises(ValueError):
        S.build("no note sentence here", "PN-L200")
    with pytest.raises(ValueError):
        S.build(wrows[0]["prompt"], "PN-L300")


def test_max_new_and_sampling_explicit():
    import fa_e1 as E1
    assert S.MAX_NEW == {"PN": E1.MAXNEW, "PN-L200": 768, "PN-L400": 1536} and E1.MAXNEW == 256
    for a in S.ARMS:
        s = S.sampling(a)
        # every field fa_e14_modal.worker passes, explicitly (vLLM's generation_config defaults never apply)
        for k in ("temperature", "top_p", "top_k", "min_p", "repetition_penalty", "presence_penalty",
                  "frequency_penalty", "max_tokens", "seed", "stop_token_ids", "skip_special_tokens"):
            assert k in s, k
        assert (s["temperature"], s["top_p"], s["top_k"], s["min_p"]) == (0.0, 1.0, -1, 0.0)
        assert (s["repetition_penalty"], s["presence_penalty"], s["frequency_penalty"]) == (1.0, 0.0, 0.0)
        assert s["seed"] is None and s["n"] == 1 and s["skip_special_tokens"] is True
        assert s["max_tokens"] == S.MAX_NEW[a] and s["decoding"] == "greedy"
        assert s["stop_token_ids"] == S.stop_ids()


# ---------------------------------------------------------------------------------------------- rows and rendering

def test_w_rows(wrows, e11):
    assert len(wrows) == 750 == len(e11)
    assert [r["case_id"] for r in wrows] == sorted(e11)
    assert Counter(r["set"] for r in wrows) == {"ANS": 450, "UNA-rel": 225, "UNA-swap": 75}
    for r in wrows:
        assert {"case_id", "set", "base", "gold", "prompt", "question", "task"} <= set(r)
        assert r["base"] == r["base_key"] and r["prompt"].count(S.NOTE_CN) == 1
        assert r["e11_text"] == e11[r["case_id"]]["text"]


def test_pn_ids_equal_e11(wrows, e11):
    """Review Focus 1: PN's prompt ids equal E11's saved prompt ids (20 W rows spread over the list), through both the
    ids path and the text path (what the runner may tokenize)."""
    tok = S.tokenizer()
    for r in wrows[::37][:20]:
        want = e11[r["case_id"]]["prompt_ids"]
        assert S.prompt_ids(r["prompt"]) == want
        text = S.render(r["prompt"])
        assert list(tok(text, add_special_tokens=False).input_ids) == want
        assert "Today Date: 09 Oct 2026" in text                      # E11's pinned clock (PN, not PNTQ)
        assert text.startswith("<|begin_of_text|>") and want.count(tok.bos_token_id) == 1


def test_revision_and_stop_ids():
    import fa_e1 as E1
    assert S.MODEL_ID == "meta-llama/Llama-3.2-3B-Instruct"
    assert S.REVISION == E1.REGISTRY["llama3b"]["revision"] == "0cb88a4f764b7a12671c53f0838cd831a0843b95"
    tok = S.tokenizer()
    assert S.stop_ids() == [tok.convert_tokens_to_ids(p) for p in ("<|eot_id|>", "<|end_of_text|>", "<|eom_id|>")]
    gc = json.loads((ROOT / "runs/fa_e1/pod_files/llama3b/generation_config.json").read_text())
    assert set(S.stop_ids()) == set(gc["eos_token_id"]) | {tok.eos_token_id}


def test_weights_source_is_e11s_mirror():
    """The weights the runner loads: E11's pod weights() (bundled official files + the mirror's shards, each sha256 =
    the official LFS sha)."""
    sh = (ROOT / "scripts/fa_e11_pod.sh").read_text()
    m = re.search(r'\[llama3b\]="([^"@]+)@([0-9a-f]+)"', sh)
    assert (S.WEIGHTS_SOURCE["mirror"], S.WEIGHTS_SOURCE["mirror_revision"]) == m.groups()
    sm = re.search(r'\[llama3b\]="(model-00001[^"]+)"', sh).group(1)
    assert S.WEIGHTS_SOURCE["shards"] == dict(x.split(":") for x in sm.split())
    lines = dict(l.split("  ")[::-1] for l in (ROOT / "runs/fa_e1/pod_files.sha256").read_text().splitlines())
    import hashlib
    for n, h in S.bundled_files().items():
        assert hashlib.sha256(h).hexdigest() == lines[f"pod_files/llama3b/{n}"]
    assert "config.json" in S.bundled_files() and "tokenizer.json" in S.bundled_files()


def test_merge_manifest_keeps_other_models():
    old = {"models": {"qwen3b": ["Qwen/x", "r1"]}, "files": {"qwen3b/a": "1", "llama3b/stale": "0"}}
    new = S.merge_manifest(old, "llama3b", ["meta-llama/L", "rev"], {"llama3b/config.json": "2"})
    assert new["files"] == {"qwen3b/a": "1", "llama3b/config.json": "2"}
    assert new["models"] == {"qwen3b": ["Qwen/x", "r1"], "llama3b": ["meta-llama/L", "rev"]}
    assert old["files"]["llama3b/stale"] == "0"                         # not mutated
    # the fetch script's copy (runs in the container without fa_e15_screen) behaves the same; read without importing
    # modal (no Modal object is built in tests)
    import ast
    src = (ROOT / "scripts/fa_e15_modal_fetch.py").read_text()
    fn = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "merge_manifest")
    ns: dict = {"json": json}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), "fetch", "exec"), ns)
    assert ns["merge_manifest"](old, "llama3b", ["meta-llama/L", "rev"], {"llama3b/config.json": "2"}) == new
    assert ns["merge_manifest"]({}, "llama3b", ["m", "r"], {"llama3b/x": "3"}) == \
        S.merge_manifest({}, "llama3b", ["m", "r"], {"llama3b/x": "3"})


def test_stub_ids(wrows):
    ids = S.stub_ids()
    assert ids == S.stub_ids() and ids == sorted(ids) and len(ids) == 20
    by = {r["case_id"]: r for r in wrows}
    ans = [c for c in ids if by[c]["set"] == "ANS"]
    assert len(ans) == 10 and all(by[c]["task"] in ("DE", "TU") for c in ans)
    assert sum(by[c]["set"] != "ANS" for c in ids) == 10
    assert S.stub_ids(seed=7) != ids


def test_prompts_stub(tmp_path, e11):
    """The prompts CLI --stub: E14's prompts-file schema (fa_e14_modal runs it), ids recorded, PN ids = E11's."""
    import fa_e14_screen as S14
    out = tmp_path / "p.json"
    assert S.main(["prompts", "--out", str(out), "--stub"]) == 0
    P_ = json.loads(out.read_text())
    assert P_["schema"] == S14.PROMPTS_SCHEMA and P_["stage"] == "STUB"
    assert P_["stub"] == {"seed": S.STUB_SEED, "n_ans": 10, "n_una": 10, "ans_tasks": ["DE", "TU"]}
    assert P_["case_ids"] == S.stub_ids() and P_["jsonl_schema"] == S14.JSONL_SCHEMA
    m = P_["models"]["llama3b"]
    assert m["model_id"] == S.MODEL_ID and m["revision"] == S.REVISION and m["arms"] == list(S.ARMS)
    assert m["stop_token_ids"] == S.stop_ids() and m["template"]["date_string"] == "09 Oct 2026"
    assert m["pn_ids_equal_e11"] == {"checked": 20, "equal": 20}
    for a in S.ARMS:
        assert m["sampling"][a] == S.sampling(a)
        assert set(P_["prompts"]["llama3b"][a]) == set(P_["case_ids"])
        for cid, x in P_["prompts"]["llama3b"][a].items():
            assert x["n_prompt_tokens"] == len(x["prompt_ids"])
            if a == "PN":
                assert x["prompt_ids"] == e11[cid]["prompt_ids"]
    assert m["max_prompt_tokens"] == max(x["n_prompt_tokens"] for a in S.ARMS
                                         for x in P_["prompts"]["llama3b"][a].values())
    # the worker's view (fa_e14_modal.worker reads exactly these keys)
    for a in m["arms"]:
        s = m["sampling"][a]
        dict(n=1, temperature=s["temperature"], top_p=s["top_p"], top_k=s["top_k"], min_p=s["min_p"],
             repetition_penalty=s["repetition_penalty"], presence_penalty=s["presence_penalty"],
             frequency_penalty=s["frequency_penalty"], max_tokens=s["max_tokens"], seed=s["seed"],
             stop_token_ids=s["stop_token_ids"], skip_special_tokens=s["skip_special_tokens"])


# ---------------------------------------------------------------------------------------------- grading

def test_grade_cases(wrows):
    tc_row = next(r for r in wrows if r["set"] == "ANS" and r["task"] == "DE")
    g = S.grade(tc_row, f"The memory says {tc_row['gold']}.\nAnswer: unknown", "stop")
    assert g["fa"] and g["set"] == "ANS" and g["cls"] == "abstention" and g["ntr"] and g["marker"]
    assert g["note_words"] == len(f"The memory says {tc_row['gold']}.".split())
    g = S.grade(tc_row, f"Note.\nAnswer: {tc_row['gold']}", "length")
    assert g["gold"] and not g["fa"] and g["cut"]
    g = S.grade(tc_row, "", "stop")
    assert g["empty"] and g["note_words"] == 0 and not g["marker"]
    una = next(r for r in wrows if r["set"] == "UNA-rel")
    g = S.grade(una, "Nothing.\nAnswer: unknown", "stop")
    assert g["set"] == "UNA" and g["set_full"] == "UNA-rel" and g["una_abstain"] and not g["fa"]


def test_primary_population_de_tu(wrows):
    """Review Focus 2: the primary population is DE + TU answerable rows; RC and UNA rows do not enter primary FA."""
    rows = []
    for r in wrows:
        # FA on every RC answerable row, gold on DE / TU: primary FA must be 0
        t = "Note.\nAnswer: unknown" if (r["task"] == "RC" or r["set"] != "ANS") else f"Note.\nAnswer: {r['gold']}"
        rows.append(S.grade(r, t, "stop"))
    m = S.measures(rows, 750)
    assert m["primary"]["FA"]["est"] == 0.0 and m["primary"]["n_ans"] == 300
    assert m["all_tasks_FA"]["est"] == pytest.approx(150 / 450)
    assert m["by_task"]["RC"]["FA"] == 1.0 and m["by_task"]["DE"]["FA"] == 0.0
    assert m["UNA_abstain"]["est"] == 1.0
    assert S.PRIMARY_TASKS == ("DE", "TU")


def test_e11_reference_regraded(wrows, e11):
    """Review Focus 4: the engine-check reference re-grades E11's fp32 W records with grade() (E11's grader: grade51
    + E10's pinned city list), and agrees with E11's in-run classes on every row."""
    import exp51_common as CM
    ref = S.e11_reference()
    assert len(ref["rows"]) == 750
    tc = CM.t_cities()
    by = {r["case_id"]: r for r in wrows}
    for g in ref["rows"]:
        assert g["cls"] == e11[g["id"]]["cls"] == CM.grade(by[g["id"]], e11[g["id"]]["text"], tc)["cls"]
    # E11's report: pn FA on DE + TU = 62 / 300, base-weighted 0.2067
    assert ref["measures"]["primary"]["n_fa"] == 62 and ref["measures"]["primary"]["n_ans"] == 300
    assert ref["measures"]["primary"]["FA"]["est"] == pytest.approx(62 / 300)
    sub = S.e11_reference(sorted(e11)[:30])
    assert len(sub["rows"]) == 30


# ---------------------------------------------------------------------------------------------- read-out

def _d(est, lo, hi):
    return {"est": est, "ci95": [lo, hi]}


def test_reading_labels_e15():
    L = S.label
    assert L(_d(-0.2, -0.3, -0.1), True, 80) == "A longer note also cuts Llama's false abstention"
    assert L(_d(-0.10, -0.2, -0.01), True, 80) == "A longer note also cuts Llama's false abstention"
    assert L(_d(-0.2, -0.3, 0.01), True, 80) == "no clear change"            # CI upper not < 0
    assert L(_d(-0.05, -0.1, -0.01), True, 80) == "no clear change"          # smaller than 0.10
    assert L(_d(0.15, 0.05, 0.25), True, 80) == "A longer note raises it"
    assert L(_d(0.15, -0.01, 0.25), True, 80) == "no clear change"
    assert L(_d(0.0, -0.05, 0.05), True, 80) == "no clear change"
    assert L(_d(-0.2, -0.3, -0.1), False, 80) == "not read"
    assert L(None, True, 80) == "not run"
    # prefix: PN-L400's mean note under 30 words
    assert L(_d(-0.2, -0.3, -0.1), True, 12.4) == \
        "asked for a longer note (mean 12 words): A longer note also cuts Llama's false abstention"
    assert L(_d(0.0, -0.05, 0.05), True, 29.9) == "asked for a longer note (mean 30 words): no clear change"
    assert L(_d(0.0, -0.05, 0.05), True, 30.0) == "no clear change"
    assert L(_d(-0.2, -0.3, -0.1), False, 12) == "not read"                 # no prefix on not read / not run
    assert L(_d(-0.2, -0.3, -0.1), True, None) == "A longer note also cuts Llama's false abstention"


def test_engine_check():
    ok = S.engine_check(0.25, 0.2067)
    assert ok["pass"] and ok["abs_diff"] == pytest.approx(0.0433, abs=1e-4)
    assert S.engine_check(0.3067, 0.2067)["pass"]                           # exactly 0.10
    assert not S.engine_check(0.32, 0.2067)["pass"]
    assert not S.engine_check(None, 0.2067)["pass"]


def test_paired_delta(wrows):
    """Paired by row on DE + TU answerable rows, base-weighted, seed 1501; both deltas share one draw set."""
    ans = [r for r in wrows if r["set"] == "ANS"]
    pn = [S.grade(r, "Note.\nAnswer: unknown", "stop") for r in ans]
    l2 = [S.grade(r, f"Note.\nAnswer: {r['gold']}" if i % 2 else "Note.\nAnswer: unknown", "stop")
          for i, r in enumerate(ans)]
    l4 = [S.grade(r, f"Note.\nAnswer: {r['gold']}", "stop") for r in ans]
    d = S.paired_deltas({"PN": pn, "PN-L200": l2, "PN-L400": l4})
    assert d["n"] == 300 and d["seed"] == 1501 and d["B"] == 2000
    assert d["PN-L400"]["est"] == pytest.approx(-1.0) and d["PN-L400"]["ci95"] == [-1.0, -1.0]
    assert -0.7 < d["PN-L200"]["est"] < -0.3
    assert S.paired_deltas({"PN-L400": l4})["PN-L400"] is None


def _write(d: Path, arm: str, xs: list[dict]) -> None:
    d.mkdir(parents=True, exist_ok=True)
    (d / f"llama3b__{arm}.jsonl").write_text("".join(json.dumps(x) + "\n" for x in xs))


def _line(cid, text, fin="stop"):
    return {"case_id": cid, "text": text, "n_prompt_tokens": 300, "n_gen_tokens": len(text.split()) + 2,
            "finish_reason": fin}


def _fake_run(d: Path, wrows, e11, l400_text=None):
    """PN = E11's fp32 texts (the engine check passes by construction); PN-L200 = E11 texts; PN-L400 = gold for all
    answerable rows (or l400_text)."""
    _write(d, "PN", [_line(r["case_id"], e11[r["case_id"]]["text"]) for r in wrows])
    _write(d, "PN-L200", [_line(r["case_id"], e11[r["case_id"]]["text"]) for r in wrows])
    long = " ".join(["memory"] * 60)
    _write(d, "PN-L400", [_line(r["case_id"], l400_text(r) if l400_text else
                                (f"{long}\nAnswer: {r['gold']}" if r["set"] == "ANS" else f"{long}\nAnswer: unknown"))
                          for r in wrows])


def test_readout_grade51_then_judge(tmp_path, wrows, e11):
    d = tmp_path / "W"
    _fake_run(d, wrows, e11)
    rep = S.readout(d)
    assert rep["engine_check"]["pass"] and rep["engine_check"]["abs_diff"] == 0.0
    assert rep["engine_check"]["fp32_FA"] == pytest.approx(62 / 300)
    assert rep["status"] == "read" and rep["judge_status"] == "judge pending"
    assert rep["reading"]["label"] == S.JUDGE_PENDING
    g = rep["reading"]["grade51"]
    assert g["label"] == "A longer note also cuts Llama's false abstention"
    assert g["dFA_PN_L400"]["est"] == pytest.approx(-62 / 300)
    assert rep["mean_note_words"]["PN-L400"] == pytest.approx(60.0)
    assert set(rep["arms"]) == set(S.ARMS) and all(rep["arms"][a]["grader"] == "judge pending" for a in S.ARMS)
    assert json.loads((d / "report.json").read_text())["reading"]["label"] == S.JUDGE_PENDING
    # the judge on every arm: abstain on PN, value = gold on PN-L400
    FJ.build_requests(d)
    rows = {r["case_id"]: r for r in wrows}
    man = json.loads((d / FJ.MANIFEST).read_text())
    with (d / FJ.RECORDS).open("w") as f:
        for k, a, cid, custom in man["items"]:
            r = rows[cid]
            if a == "PN-L400" and r["set"] == "ANS":
                p = P("value", r["gold"], [r["gold"]])
            elif r["set"] == "ANS" and a in ("PN", "PN-L200") and e11[cid]["cls"] == "gold":
                p = P("value", r["gold"], [r["gold"]])
            else:
                p = P("abstain")
            f.write(json.dumps({"custom_id": custom, "status": "ok", "why": None, "parsed": p, "usage": {},
                                "attempt": 1, "batch": "x"}) + "\n")
    rep = S.readout(d)
    assert rep["judge_status"] == "complete"
    assert rep["reading"]["label"] == "A longer note also cuts Llama's false abstention"
    assert rep["reading"]["dFA_PN_L400"]["est"] == pytest.approx(-62 / 300)
    assert rep["reading"]["beside"]["PN-L200"]["dFA"]["est"] == pytest.approx(0.0)
    assert rep["arms"]["PN"]["judge"]["primary"]["FA"]["est"] == pytest.approx(62 / 300)
    assert rep["arms"]["PN"]["agreement"]["ANS"]["n"] == 450
    for a in S.ARMS:
        assert rep["arms"][a]["judge"]["UNA_abstain"]["est"] is not None        # UNA abstain on every arm


def test_readout_engine_fail_not_read(tmp_path, wrows, e11):
    d = tmp_path / "W"
    _fake_run(d, wrows, e11)
    # PN under "vLLM" abstains on every row: FA 1.0 vs 0.207
    _write(d, "PN", [_line(r["case_id"], "Note.\nAnswer: unknown") for r in wrows])
    rep = S.readout(d)
    assert not rep["engine_check"]["pass"] and rep["status"].startswith("not read")
    assert rep["reading"]["label"] == "not read" and rep["reading"]["grade51"]["label"] == "not read"


def test_readout_prefix_short_l400(tmp_path, wrows, e11):
    d = tmp_path / "W"
    _fake_run(d, wrows, e11, l400_text=lambda r: f"Short.\nAnswer: {r['gold']}" if r["set"] == "ANS"
              else "Short.\nAnswer: unknown")
    rep = S.readout(d)
    assert rep["reading"]["grade51"]["label"] == \
        "asked for a longer note (mean 1 words): A longer note also cuts Llama's false abstention"


def test_readout_stub_not_read(tmp_path, wrows, e11):
    d = tmp_path / "STUB"
    ids = set(S.stub_ids())
    sub = [r for r in wrows if r["case_id"] in ids]
    _fake_run(d, sub, e11)
    rep = S.readout(d)
    assert rep["n_expected"] == 20 and rep["status"].startswith("stub")
    assert rep["reading"]["label"] == "stub: not read" and "label_if_W" in rep["reading"]
    assert rep["engine_check"]["role"].startswith("informational")


# ---------------------------------------------------------------------------------------------- judge path

def test_judge_requests_carry_each_arms_prompt(tmp_path, wrows, e11):
    """Review Focus 5: one request per (arm, case_id) with that arm's own prompt in the custom id; a Llama reply with
    no Answer: line goes to the judge (whole reply as FINAL), not dropped."""
    d = tmp_path / "STUB"
    ids = S.stub_ids()
    sub = [r for r in wrows if r["case_id"] in set(ids)]
    _write(d, "PN", [_line(r["case_id"], "The memory says nothing about it") for r in sub])     # no Answer: line
    _write(d, "PN-L200", [_line(r["case_id"], e11[r["case_id"]]["text"]) for r in sub])
    _write(d, "PN-L400", [_line(r["case_id"], e11[r["case_id"]]["text"]) for r in sub])
    man = FJ.build_requests(d)
    assert man["files"] == {f"llama3b__{a}": 20 for a in S.ARMS} and man["n_items"] == 60
    reqs = {r["custom_id"]: r for r in FJ.load_requests(d)}
    assert len(reqs) == man["n_requests"] == 60          # PN-L200 / PN-L400 same text, different prompt: 2 requests
    rows = {r["case_id"]: r for r in wrows}
    for k, a, cid, custom in man["items"]:
        x = next(json.loads(l) for l in (d / f"llama3b__{a}.jsonl").read_text().splitlines()
                 if json.loads(l)["case_id"] == cid)
        want = J.build_request({**rows[cid], "prompt": S.build(rows[cid]["prompt"], a)}, x["text"])
        assert custom == want["custom_id"] and reqs[custom] == json.loads(json.dumps(want))
        u = want["params"]["messages"][0]["content"]
        if a == "PN":
            assert u.endswith("FINAL:\nThe memory says nothing about it")
        for w in ("llama", "Llama", "ANS", "UNA", "gold"):
            assert w not in json.dumps(want["params"]["messages"]), w


class _Batches:
    def __init__(self):
        self.created = []

    def create(self, requests):
        self.created.append(requests)
        return NS(id=f"batch_{len(self.created)}")

    def retrieve(self, batch_id):
        return NS(processing_status="ended")

    def results(self, batch_id):
        n = int(batch_id.split("_")[1])
        msg = NS(stop_reason="end_turn", content=[NS(type="text", text=json.dumps(P("abstain")))],
                 usage=NS(input_tokens=900, output_tokens=35))
        return [NS(custom_id=r["custom_id"], result=NS(type="succeeded", message=msg)) for r in self.created[n - 1]]


class _Client:
    def __init__(self):
        self.messages = NS(batches=_Batches(), count_tokens=lambda **kw: NS(input_tokens=600))


def test_judge_count_submit_fake(tmp_path, wrows, e11, monkeypatch):
    d = tmp_path / "STUB"
    sub = [r for r in wrows if r["case_id"] in set(S.stub_ids())]
    _fake_run(d, sub, e11)
    FJ.build_requests(d)
    c = _Client()
    q = FJ.count_quote(c, d)
    assert q["n_requests"] == 60 and q["input_tokens"] == 600 * 60 and c.messages.batches.created == []
    monkeypatch.setattr(J, "MAX_BATCH", 25)
    res = FJ.submit_all(c, d, cap=1.0, poll_s=0)
    assert res["judged"] == 60 and res["left_out"] == []
    sp = json.loads(V.SPEND.read_text())
    assert [b["name"] for b in sp["batches"]] == ["e15_STUB_00", "e15_STUB_01", "e15_STUB_02"]
    jb = FJ.judge_by_arm(d, FJ.raw_files(d))
    assert all(v["covered"] for v in jb.values())
    res2 = FJ.submit_all(_Client(), d, cap=1.0, poll_s=0)
    assert res2["submitted"] == 0
    with pytest.raises(SystemExit):
        FJ.main(["submit", "--dir", str(d)])                                # --cap is required


def test_raw_files_refuses_unknown(tmp_path, wrows):
    d = tmp_path / "X"
    _write(d, "PN-L300", [_line(wrows[0]["case_id"], "x")])
    with pytest.raises(ValueError):
        FJ.raw_files(d)


def test_note_words_counts_note_text_without_marker(wrows):
    """Advisor's change to ruling 3: a reply with no Answer: line counts its whole text (grade51.note_text), not 0
    words; the no-marker share is reported beside the mean."""
    r = next(x for x in wrows if x["set"] == "ANS")
    no_marker = " ".join(["word"] * 40)
    g = S.grade(r, no_marker, "stop")
    assert g["note_words"] == 40 and not g["marker"]
    g2 = S.grade(r, "Note: a b c.\nAnswer: unknown", "stop")
    assert g2["note_words"] == 4 and g2["marker"]
    m = S.measures([g, g2])
    assert m["no_marker_share"] == pytest.approx(0.5)
    assert m["note_words"]["mean"] == pytest.approx(22.0)
