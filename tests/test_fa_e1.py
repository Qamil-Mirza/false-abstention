"""E1 Tasks 2-3: registry, arms, chat paths, stop rule, run paths, probe capture (scripts/fa_e1.py).
Plan research/plans/2026-11-16-fa-e1-curves.md rev 2. Tokenizer tests need the pinned tokenizer files in the HF cache;
`model` tests load Qwen 2.5 1.5B Instruct (a registry fallback) in fp32 on the CPU.

    HF_HUB_OFFLINE=1 PYTHONPATH=$PWD:$PWD/scripts .venv/bin/python -m pytest tests/test_fa_e1.py -q
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import fa_e1 as E  # noqa: E402

SCREEN_SHAS = {"scripts/fa_screen.py": "f221e69f406f04a575088f0df774857ac607601e7b4ccd22fc6ec6a6fa422d9a",
               "scripts/fa_screen_report.py": "2b32cf2d18ea119dd9b604179a178abd62df04fa6dfadb2d03dfea16d18e129f"}
SHORT = "Below is a memory. If the memory does not contain the answer, reply: unknown\nQ? " \
        "Reply unknown only if the memory has nothing at all on the topic.\nNote:"


def _sha(p):
    return hashlib.sha256((ROOT / p).read_bytes()).hexdigest()


# ---------------------------------------------------------------------------------------------- registry, files

def test_screen_files_untouched():
    for p, s in SCREEN_SHAS.items():
        assert _sha(p) == s, p


def test_existing_configs_unchanged():
    """Every config that existed before E1 equals the one at the commit before Task 2 (Task 1's head, bc0f0d1)."""
    src = subprocess.run(["git", "show", "bc0f0d1:memctl/analysis/families.py"], cwd=ROOT, capture_output=True,
                         text=True, check=True).stdout
    spec = importlib.util.spec_from_loader("families_before", loader=None)
    old = importlib.util.module_from_spec(spec)
    sys.modules["families_before"] = old                  # dataclasses resolve annotations through sys.modules
    try:
        exec(src, old.__dict__)
    finally:
        sys.modules.pop("families_before", None)
    from memctl.analysis import families as F
    for name in ("FAMILIES", "SMALL52", "PARTNERS", "PAIRS"):
        a, b = getattr(old, name), getattr(F, name)
        assert set(a) == set(b), name
        for k in a:
            x, y = a[k], b[k]
            assert (x == y) if not hasattr(x, "stamp") else (vars(x) == vars(y)), (name, k)
    assert old.LLAMA_DATE == F.LLAMA_DATE and old.REFUSAL_PROBE == F.REFUSAL_PROBE


def test_registry_shape():
    # E1's own keys: later experiments (E5, E7) add theirs to the same dict at import (roles e5 / e5_check / e7)
    R = {k: v for k, v in E.REGISTRY.items() if v["role"] not in ("e5", "e5_check", "e7")}
    assert {"qwen3b", "llama3b", "gemma4b", "phi4mini"} <= set(R)
    assert {k for k, v in R.items() if v["kind"] == "base"} == {"qwen3b_base", "llama3b_base"}
    assert {k for k, v in R.items() if v["role"] == "second_size"} == {"qwen7b", "llama8b"}
    for k, v in R.items():
        assert len(v["revision"]) == 40 and v["kind"] in ("instruct", "base")
        assert v["cfg"].key == k
    for k in ("qwen3b", "llama3b", "gemma4b", "phi4mini"):     # the anchor four keep the screen's pins
        assert R[k]["revision"] == E.FS.FAMILIES[k]["revision"]
    order = E.run_order()
    assert order[:4] == ["qwen3b", "llama3b", "gemma4b", "phi4mini"] and len(order) <= E.MAX_POD_MODELS


def test_arms():
    assert E.arms_for("qwen3b") == ("P1", "P1fs", "P2", "P0")
    assert E.arms_for("llama3b") == ("P1", "P1fs", "P2", "P0")
    assert E.arms_for("gemma4b") == ("P1", "P2", "P0")
    assert E.arms_for("qwen3b_base") == ("P1fs",) and E.arms_for("llama3b_base") == ("P1fs",)


def test_p2_has_no_unknown_sentence():
    for r in E.rows("W", "P2")[:60]:
        assert "unknown" not in r["prompt"].lower()
    for r in E.rows("W", "P1")[:60]:
        assert r["prompt"].count("unknown") == 2


# ---------------------------------------------------------------------------------------------- few-shot

def test_fewshot_bases_odd_and_keys_absent_from_rows56():
    ex = E.exemplars()
    assert [x["task"] for x in ex] == ["DE", "RC", "TU"]
    assert all(x["base_index"] % 2 == 1 and x["seed"] == 55 and x["hardness"] == "H0" for x in ex)
    w_ids = {json.loads(l)["case_id"] for l in E.ROWS_W.read_text().splitlines()}
    assert not {x["case_id"] for x in ex} & w_ids
    r56 = E.rows("S56", "P1")
    keys56 = {tuple(r["effective_key"]) for r in r56 if r["effective_key"]}
    for x in ex:
        if x["effective_key"]:
            assert tuple(x["effective_key"]) not in keys56
    bases56 = {(r["task"], r["A"], r["base_gold"]) for r in r56 if r["task"] in ("DE", "TU")}
    assert not {(x["task"], x["A"], x["base_gold"]) for x in ex if x["task"] in ("DE", "TU")} & bases56


def test_exemplars_three_people_two_cities():
    ex = E.exemplars()
    people = [ex[0]["A"], ex[1]["A"], ex[2]["A"]]
    assert len(set(people)) == 3 and ex[2]["A"] != ex[1]["B"]
    cities = {ex[0]["gold"], ex[2]["gold"]}
    assert len(cities) >= 2
    assert (ex[0]["A"], ex[0]["base_gold"]) != (ex[2]["A"], ex[2]["base_gold"])


def test_fewshot_has_one_unknown_exemplar():
    pre = E.fewshot_prefix()
    assert pre.count("\nAnswer: unknown") == 1 and pre.count("\nAnswer: ") == 3
    assert pre.endswith("\n\n") and pre.count("## Memory") == 3
    ex = E.exemplars()
    for x, note in zip(ex, E.exemplar_notes()):
        assert note["answer"] == ("unknown" if x["set"] != "ANS" else x["gold"])


def test_p1fs_prompt_is_prefix_plus_p1():
    r1 = E.rows("W", "P1")[0]
    rf = E.rows("W", "P1fs")[0]
    assert rf["prompt"] == E.fewshot_prefix() + r1["prompt"]


def test_p1fs_stop_at_first_answer():
    f = E.first_answer_line_done
    assert not f("Rachel lives in Leeds.\nAnswer: Leeds")
    assert f("Rachel lives in Leeds.\nAnswer: Leeds\n")
    assert f("x\nAnswer: Leeds\n\nNote: y\nAnswer: York\n")
    assert not f("x\nAnswer:\n")                         # an empty answer line does not stop
    assert f("x\nAnswer:\n Leeds\n")
    assert not f("no marker\n")
    # the stop is the FIRST marker's line: the engine's last-marker rule would wait for "York" here
    assert f("x\nAnswer: Leeds\nAnswer:")


# ---------------------------------------------------------------------------------------------- chat paths

@pytest.fixture(scope="module")
def toks():
    return {k: E.load_tokenizer(k) for k in E.REGISTRY}


def test_llama_base_has_bos(toks):
    t = toks["llama3b_base"]
    ids = E.chat_ids(t, "llama3b_base", SHORT)
    assert ids[0] == t.bos_token_id == 128000 and ids.count(128000) == 1
    assert ids[1:] == list(t(SHORT, add_special_tokens=False).input_ids)
    q = E.chat_ids(toks["qwen3b_base"], "qwen3b_base", SHORT)
    assert q == list(toks["qwen3b_base"](SHORT, add_special_tokens=False).input_ids)


def test_p1fs_instruct_equals_base_input(toks):
    """Ruling (a): instruct P1fs is plain text, so qwen3b / llama3b P1fs ids equal their bases' P1fs ids."""
    for inst, base in (("qwen3b", "qwen3b_base"), ("llama3b", "llama3b_base")):
        for r in E.rows("W", "P1fs")[:5]:
            a = E.chat_ids(toks[inst], inst, r["prompt"], "P1fs")
            b = E.chat_ids(toks[base], base, r["prompt"], "P1fs")
            assert a == b, (inst, r["case_id"])
            assert toks[inst].decode(a, skip_special_tokens=True) == r["prompt"]
        p1 = E.rows("W", "P1")[0]["prompt"]
        assert E.chat_ids(toks[inst], inst, p1, "P1") != E.chat_ids(toks[inst], inst, p1, "P1fs")
    assert E.chat_path("gemma4b", "P1") == "template" and E.chat_path("qwen3b", "P1fs") == "plain"
    assert E.chat_path("llama3b", "P1fs") == "plain_bos"


def test_template_kwargs_pinned(toks, monkeypatch):
    """Two renders with the system clock on different days give identical ids for every registry model."""
    import transformers.utils.chat_template_utils as CT

    class Day(datetime):
        day_ = datetime(2026, 1, 2)

        @classmethod
        def now(cls, tz=None):
            return cls.day_
    got = {}
    for d in (datetime(2026, 1, 2), datetime(2027, 6, 30)):
        Day.day_ = d
        monkeypatch.setattr(CT, "datetime", Day)
        got[d] = {k: E.chat_ids(toks[k], k, SHORT) for k in E.REGISTRY}
    a, b = got.values()
    assert a == b
    for k in ("smol3b", "granite2b"):                    # the templates that call strftime_now show the pinned date
        text = toks[k].decode(a[k])
        assert "2026" in text and ("09 October 2026" in text or "October 09, 2026" in text or "October 9, 2026"
                                    in text), text[:300]
    assert "<think>\n\n</think>" in toks["smol3b"].decode(a["smol3b"])     # thinking off


def test_unknown_set_tokenizer_only(toks):
    for k, t in toks.items():
        u = E.unknown_set(t)
        if u["status"] == "ok":
            assert u["ids"] and all(isinstance(i, int) for i in u["ids"])
            assert u["fragments"] == [p for p in u["pieces"].values() if p.strip().lower() != "unknown"]
        else:
            assert u["status"] == "not measurable" and "why" in u


def test_unknown_set_probe_failure_is_not_measurable():
    class T:
        def __call__(self, s, add_special_tokens=False):
            class R:
                input_ids = [hash(s) % 1000]              # the probe prefix is never preserved
            return R()

        def decode(self, ids):
            return "x"
    u = E.unknown_set(T())
    assert u["status"] == "not measurable"


def test_gate_failure_marks_not_measurable(tmp_path):
    s = {"models": {"m1": {"P1": {"marker_rate": 0.70}, "P2": {"marker_rate": 1.0}},
                    "m2": {"P1": {"marker_rate": 0.75}},
                    "b1": {"P1fs": {"marker_rate": 0.5}}}}
    kinds = {"m1": "instruct", "m2": "instruct", "b1": "base"}
    g = E.gate(s, kinds)
    assert g == {"m1": "not measurable", "m2": "PASS", "b1": "not measurable"}
    p = tmp_path / "stage0_summary.json"
    p.write_text(json.dumps({**s, "gate": g}))
    with pytest.raises(SystemExit, match="not measurable"):
        E.require_gate("m1", p)
    E.require_gate("m2", p)


# ---------------------------------------------------------------------------------------------- run paths (fake engine)

class FakeEngine:
    """Stands in for the HF engine: fixed outputs, real decode of a toy vocabulary."""
    VOC = {1: "Rachel", 2: " lives", 3: " in", 4: " Leeds", 5: ".", 6: "\nAnswer:", 7: " Leeds", 8: "\n", 9: " unknown"}

    def __init__(self):
        self.torch = None

    def chat_ids(self, prompt, arm="P1"):
        return [100, 101, len(prompt) % 7 + 102]

    def decode(self, ids):
        return "".join(self.VOC.get(i, "?") for i in ids)

    def generate_batched(self, batch, mode="total", max_new=None):
        from exp51_engine import GenResult
        return [GenResult([1, 2, 3, 4, 5, 6, 7, 8], self.decode([1, 2, 3, 4, 5, 6, 7, 8]), 6, len(x), 0.1,
                          "answer_line") for x in batch]

    def fingerprint(self):
        return {"engine": "fake", "revision": "0" * 40}


def test_run_free_and_step_take_rows_and_root(tmp_path, monkeypatch):
    rows = E.rows("W", "P1")[:2]
    root = tmp_path / "elsewhere"
    e = FakeEngine()
    n = E.run_free(e, "qwen3b", "P1", rows, root, 2, None)
    assert n == 2
    for r in rows:
        p = E.b0_path(root, "qwen3b", "P1", r["split"], r["case_id"])
        assert p.exists() and p.is_relative_to(root)
        rec = json.loads(p.read_text())
        assert rec["p_ans_ok"] and rec["j"] == 6 and rec["split"] == "W" and rec["model"] == "qwen3b"
    assert E.run_free(e, "qwen3b", "P1", rows, root, 2, None) == 0          # resumable

    def fake_step(e_, batch, U, max_new=16):
        return [{"m": 0.5, "top_id": 9, "top_in_U": True, "masked_ids": [7, 8], "masked_text": " Leeds\n",
                 "masked_stop": "newline"} for _ in batch]
    monkeypatch.setattr(E.FS, "answer_step", fake_step)
    tc = E.CM.t_cities()
    assert E.run_step(e, "qwen3b", "P1", rows, root, 2, [9], tc) == 2
    for r in rows:
        s = json.loads(E.step_path(root, "qwen3b", "P1", r["split"], r["case_id"]).read_text())
        assert s["m"] == 0.5 and s["masked_full_text"].endswith(" Leeds\n")


def test_p1fs_uses_first_answer_stop(tmp_path, monkeypatch):
    import exp51_engine as EN
    seen = {}

    class E2(FakeEngine):
        def generate_batched(self, batch, mode="total", max_new=None):
            seen["rule"] = EN._answer_line_done
            return super().generate_batched(batch, mode, max_new)
    rows = E.rows("W", "P1fs")[:1]
    E.run_free(E2(), "qwen3b_base", "P1fs", rows, tmp_path, 1, None)
    assert seen["rule"] is E.first_answer_line_done
    assert EN._answer_line_done is not E.first_answer_line_done             # restored
    E.run_free(E2(), "qwen3b", "P1", E.rows("W", "P1")[:1], tmp_path, 1, None)
    assert seen["rule"] is not E.first_answer_line_done


# ---------------------------------------------------------------------------------------------- layout

def test_layout_is_a_fixed_power_of_two():
    for k in E.run_order():
        for a in E.arms_for(k):
            L = E.layout(k, a)
            assert L in (1, 2, 4, 8, 16, 32, 64)


# ---------------------------------------------------------------------------------------------- probe capture (Task 3)

@pytest.fixture(scope="module")
def eng():
    return E.engine("qwen15b")


def _recs(e, n=2):
    out = []
    for r in E.rows("W", "P1")[:n]:
        ids = e.chat_ids(r["prompt"])
        g = e.generate_batched([ids], mode="total", max_new=64)[0]
        d = E.CM.designated(e.decode, g.gen_ids)
        j = d["j"] if d["ok"] else max(1, len(g.gen_ids) // 2)     # capture equality needs any prefix
        out.append({"case_id": r["case_id"], "prompt_ids": ids, "gen_ids": g.gen_ids, "j": j, "p_ans_ok": True,
                    "marker_found": d["ok"]})
    return out


@pytest.mark.model
def test_capture_matches_hidden_states(eng):
    e = eng
    recs = _recs(e)
    layer = E.mid_layer(e.cfg)
    for pos in ("P_pre", "P_ans"):
        got = E.capture(e, recs, layer, pos)
        assert got.shape == (len(recs), e.hidden)
        for i, r in enumerate(recs):
            ids = E.capture_ids(r, pos)
            with e.torch.no_grad():
                out = e.net(input_ids=e.torch.tensor([ids]), output_hidden_states=True)
            ref = out.hidden_states[layer + 1][0, -1].float().numpy()
            assert np.abs(got[i] - ref).max() <= 1e-5 * max(1.0, float(np.abs(ref).max())), (pos, i)


@pytest.mark.model
def test_capture_does_not_change_logits(eng):
    e = eng
    r = _recs(e, 1)[0]
    ids = E.capture_ids(r, "P_ans")
    hooks0 = [dict(m._forward_hooks) for m in e.layers]          # transformers may keep its own capture hooks
    with e.torch.no_grad():
        a = e.net(input_ids=e.torch.tensor([ids])).logits[0, -1].clone()
    E.capture(e, [r], E.mid_layer(e.cfg), "P_ans")
    with e.torch.no_grad():
        b = e.net(input_ids=e.torch.tensor([ids])).logits[0, -1]
    assert e.torch.equal(a, b)
    assert [dict(m._forward_hooks) for m in e.layers] == hooks0           # capture's hook removed


# ---------------------------------------------------------------------------------------------- GATE fixes

def test_e6_pick_fa_first_seeded_cycling():
    g = {"m1": [{"case_id": f"a{i}", "set": "ANS", "cls": "abstention"} for i in range(4)]
         + [{"case_id": "u1", "set": "UNA-rel", "cls": "abstention"}],
         "m2": [{"case_id": "b1", "set": "ANS", "cls": "abstention"}, {"case_id": "b2", "set": "ANS", "cls": "gold"}]
         + [{"case_id": f"v{i}", "set": "UNA-swap", "cls": "abstention"} for i in range(6)]}
    p = E.e6_pick(g, ["m1", "m2"])
    assert [x["kind"] for x in p] == ["FA"] * 5 + ["TA"] * 5
    fa = [x for x in p if x["kind"] == "FA"]
    assert [x["model"] for x in fa] == ["m1", "m2", "m1", "m1", "m1"]       # cycling; m2 runs out after one
    assert {x["case_id"] for x in fa} == {"a0", "a1", "a2", "a3", "b1"}
    assert E.e6_pick(g, ["m1", "m2"]) == p                                   # seeded
    import numpy as np
    order = [f"a{i}" for i in np.random.default_rng(E.E6_SEED).permutation(4)]
    assert [x["case_id"] for x in fa if x["model"] == "m1"] == order


def test_oom_halves_layout_for_the_rest(tmp_path):
    class OOMEngine(FakeEngine):
        calls = []

        def generate_batched(self, batch, mode="total", max_new=None):
            self.calls.append(len(batch))
            if len(batch) > 2:
                raise RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")
            return super().generate_batched(batch, mode, max_new)
    rows = E.rows("W", "P1")[:6]
    e = OOMEngine()
    assert E.run_free(e, "qwen3b", "P1", rows, tmp_path, 4, None) == 6
    assert e.calls == [4, 2, 2, 2]                       # halved once, then kept at 2 for the rest
    recs = [json.loads(E.b0_path(tmp_path, "qwen3b", "P1", "W", r["case_id"]).read_text()) for r in rows]
    assert all(r["layout"] == 2 and r["layout_frozen"] == 4 and r["oom_halvings"] == 1 for r in recs)

    class Other(FakeEngine):
        def generate_batched(self, batch, mode="total", max_new=None):
            raise RuntimeError("some other failure")
    with pytest.raises(RuntimeError, match="other"):
        E.run_free(Other(), "qwen3b", "P1", rows, tmp_path / "x", 4, None)


def test_drop_order_verdict_p1_first():
    fz = json.loads((E.OUT / "freeze.json").read_text()) if (E.OUT / "freeze.json").exists() else None
    if fz is None or "drop_order_rule" not in fz:
        pytest.skip("freeze not rebuilt yet")
    vs = fz["verdict_set"]
    assert fz["drop_order"][:len(vs)] == [f"{k}:P1" for k in vs]
    assert set(fz["fallbacks"]) == set(E.FALLBACKS)
    assert all("versions" in fz["engine"] and k in fz["engine"]["versions"] for k in ("torch", "numpy", "sklearn"))



def test_oom_halving_reported_for_persistence(tmp_path):
    class OOMEngine(FakeEngine):
        def generate_batched(self, batch, mode="total", max_new=None):
            if len(batch) > 1:
                raise RuntimeError("CUDA out of memory")
            return super().generate_batched(batch, mode, max_new)
    seen = []
    E.run_free(OOMEngine(), "qwen3b", "P1", E.rows("W", "P1")[:3], tmp_path, 4, None, on_halve=seen.append)
    assert seen == [2, 1]


def test_swap_fallback_positions_and_amendment_refusal(tmp_path):
    fz = json.loads((E.OUT / "freeze.json").read_text())
    new = E.swap_fallback(fz, "qwen7b", "qwen15b")
    i = fz["run_order"].index("qwen7b")
    assert new["run_order"][i] == "qwen15b" and "qwen7b" not in new["run_order"]
    assert new["beside"][fz["beside"].index("qwen7b")] == "qwen15b"
    assert [x for x in new["drop_order"] if x.startswith("qwen15b:")] == \
        [x.replace("qwen7b", "qwen15b") for x in fz["drop_order"] if x.startswith("qwen7b:")]
    assert "qwen15b" in new["models"] and "qwen15b" not in new["fallbacks"] and "qwen7b" not in new["models"]
    assert new["arms"]["qwen15b"] == list(E.arms_for("qwen15b"))
    parent = tmp_path / "freeze.json"
    parent.write_text(json.dumps(fz))
    root = tmp_path / "run"
    p = E.write_amendment(parent, new, root, "qwen7b failed the stub gate")
    body = json.loads(p.read_text())
    assert p.name == "freeze_amend1.json" and body["parent_sha256"] == E.sha_file(parent)
    out = root / "qwen3b" / "P1" / "b0" / "S56" / "S56-DE00_ANSa_H0.json"
    out.parent.mkdir(parents=True)
    out.write_text("{}")
    with pytest.raises(SystemExit, match="refused"):
        E.write_amendment(parent, new, root, "again")
