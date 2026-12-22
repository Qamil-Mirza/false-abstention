"""E16 rev 2 (scripts/fa_e16_fp32.py, scripts/fa_e16_modal_fp32.py): the fp32 rerun of seed 67. Spec Amendment 1 and
plan Task 4 (7b3fec0e): test_fp32_path_matches_e9_settings, test_vllm_s67_excluded, test_canary_rev2,
test_rows67_rebuilt_equal, plus the stub, the quote and the freeze.

Tokenizer and config files only, a tiny random Qwen2 on CPU for the generation path, E9's W records and E14's committed
W prompts. No seed-67 row is built (fa_e1_cases is a trap), and no file under runs/fa_e16/S67 (the vLLM outputs and
report_sealed.json) is opened: every test runs with a read trap on that directory.

    HF_HUB_OFFLINE=1 .venv/bin/python -m pytest -q tests/test_fa_e16_fp32.py
"""
from __future__ import annotations

import builtins
import hashlib
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import fa_e14_judge as FJ  # noqa: E402
import fa_e14_screen as S  # noqa: E402
import fa_e16_fp32 as F  # noqa: E402
import fa_e16_heldout as H  # noqa: E402
import fa_e5_judge as J  # noqa: E402

VLLM = (ROOT / "runs/fa_e16/S67").resolve()


def _in_vllm(p) -> bool:
    try:
        q = Path(p).resolve()
    except (TypeError, ValueError, OSError):
        return False
    return q == VLLM or VLLM in q.parents


@pytest.fixture(autouse=True)
def _traps(monkeypatch):
    """No seed-67 build (fa_e1_cases raises unless mocked) and no read of anything under runs/fa_e16/S67."""
    import fa_e1_cases as EC

    def boom(*a, **k):
        raise AssertionError("fa_e1_cases called for real in a test")
    monkeypatch.setattr(EC, "build_heldout", boom)
    monkeypatch.setattr(EC, "write_split", boom)
    real_open, rt, rb = builtins.open, Path.read_text, Path.read_bytes

    def guard_open(f, *a, **k):
        if isinstance(f, (str, Path)) and _in_vllm(f):
            raise AssertionError(f"read of the vLLM S67 file {f}")
        return real_open(f, *a, **k)

    def guard_rt(self, *a, **k):
        if _in_vllm(self):
            raise AssertionError(f"read of the vLLM S67 file {self}")
        return rt(self, *a, **k)

    def guard_rb(self, *a, **k):
        if _in_vllm(self):
            raise AssertionError(f"read of the vLLM S67 file {self}")
        return rb(self, *a, **k)
    monkeypatch.setattr(builtins, "open", guard_open)
    monkeypatch.setattr(Path, "read_text", guard_rt)
    monkeypatch.setattr(Path, "read_bytes", guard_rb)
    yield
    assert not (ROOT / "runs/fa_e1/rows69.jsonl").exists()


# ---------------------------------------------------------------------------------------------- tiny engine

def _tiny_engine(seed: int = 3):
    import torch
    import exp51_engine as EN
    import fa_e1 as E1
    from transformers import Qwen2Config, Qwen2ForCausalLM
    cfg = Qwen2Config(vocab_size=151936, hidden_size=64, intermediate_size=48, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, tie_word_embeddings=True,
                      max_position_embeddings=4096, rms_norm_eps=1e-6, use_sliding_window=False)
    torch.manual_seed(seed)
    net = Qwen2ForCausalLM(cfg).eval()
    net.set_attn_implementation("sdpa")
    tok = E1.load_tokenizer("qwen3b")

    class E(EN.Engine51):
        def __init__(self):
            self.torch, self.net, self.tok, self.key, self.device = torch, net, tok, "qwen3b", "cpu"
            self.stop_ids = {tok.convert_tokens_to_ids("<|im_end|>"), tok.eos_token_id}
            self.edits, self.layers = None, net.model.layers
            self.name, self.snapshot, self.n_layers, self.hidden = "tiny-cpu", Path("tiny"), 2, 64
            self._offset, self._step_no, self._hooks, self.load_s = 0, None, [], 0.0

        def chat_ids(self, prompt, arm="P1"):
            return E1.chat_ids(self.tok, "qwen3b", prompt, arm)

        def fingerprint(self):
            return {"engine": self.name}
    return E()


@pytest.fixture(scope="module")
def tiny():
    return _tiny_engine()


# ---------------------------------------------------------------------------------------------- Focus: fp32 path

def test_fp32_path_matches_e9_settings():
    """Engine name, layout, stop rule, mode and max new equal E9's W P1 generation (runs/fa_e9/gen/W/qwen3b/P1)."""
    import fa_e1 as E1
    import fa_e9 as E9
    r, rec = E9.records("task", "W", "qwen3b", "P1")[0]
    assert rec["engine"]["engine"] == F.ENGINE_NAME and rec["layout_frozen"] == F.LAYOUT == 64
    gs = F.gen_settings()
    assert rec["stop_rule"] == gs["stop_rule"] == "last_marker_answer_line" and gs["mode"] == "total"
    assert gs["dtype"] == "float32" and gs["tf32"] == {"matmul": False, "cudnn": False}
    assert F.MAX_NEW["R80"] == F.MAX_NEW[F.CANARY_ARM] == E1.MAXNEW == 256
    assert {a: F.MAX_NEW[a] for a in ("N400", "L400")} == {"N400": S.MAX_NEW_R["N400"], "L400": S.MAX_NEW_R["L400"]}
    assert all(F.layout_for(621, m) == 64 for m in F.MAX_NEW.values())    # prompts_S67 max 621 tokens
    assert F.ORDER["S67"] == ("R80_canary", "R80", "N400", "L400") and F.ORDER["STUB"][0] == "R80_canary"


def test_check_engine_refuses_other_engines():
    class Fake:
        name = "hf-5.17.0-torch-2.8.0+cu128-cuda-float32-notf32"

        class net:
            @staticmethod
            def parameters():
                import torch
                return iter([torch.zeros(1)])
        import torch as torch
    e = Fake()
    e.torch.backends.cuda.matmul.allow_tf32 = False
    e.torch.backends.cudnn.allow_tf32 = False
    assert F.check_engine(e, "cuda")["name"] == F.ENGINE_NAME
    e.name = "hf-5.17.0-torch-2.9.0-cuda-float32-notf32"
    with pytest.raises(SystemExit, match="differs from E9"):
        F.check_engine(e, "cuda")
    e.name = F.ENGINE_NAME
    e.torch.backends.cuda.matmul.allow_tf32 = True
    try:
        with pytest.raises(SystemExit):
            F.check_engine(e, "cuda")
    finally:
        e.torch.backends.cuda.matmul.allow_tf32 = False


def test_run_arm_equals_run_free_on_r80(tiny, tmp_path):
    """R80 through the job's loop = fa_e1.run_free (E9's path) on the same rows: identical ids, tokens and text."""
    import fa_e1 as E1
    rows = [r for r in S.w_rows() if r["set"] == "ANS"][:3]
    E1.run_free(tiny, "qwen3b", "P1", rows, tmp_path / "rf", 2, None)
    its = F.stub_items()[F.CANARY_ARM]
    w = F._prompts(str(H.E14_PROMPTS["R80"]))["prompts"]["qwen3b"]["R80"]
    items = {r["case_id"]: {"prompt_ids": w[r["case_id"]]["prompt_ids"],
                            "n_prompt_tokens": w[r["case_id"]]["n_prompt_tokens"]} for r in rows}
    assert its                                                     # the stub items load
    t = F.run_arm(tiny, "R80", items, tmp_path, layout=2)
    got = {x["case_id"]: x for x in F._jsonl(tmp_path / "qwen3b__R80.jsonl")}
    for r in rows:
        ref = json.loads(E1.b0_path(tmp_path / "rf", "qwen3b", "P1", r["split"], r["case_id"]).read_text())
        x = got[r["case_id"]]
        assert x["gen_ids"] == ref["gen_ids"] and x["text"] == ref["text"] and x["stop"] == ref["stop"]
        assert x["prompt_ids_sha256"] == F.ids_sha(ref["prompt_ids"]) and x["stop_rule"] == ref["stop_rule"]
        assert x["finish_reason"] == ("length" if ref["stop"] == "max_new" else "stop")
    assert t["n"] == 3 and [c["n"] for c in t["chunks"]] == [2, 1]
    t2 = F.run_arm(tiny, "R80", items, tmp_path, layout=2)        # resume: nothing left
    assert t2["n"] == 0 and len(F._jsonl(tmp_path / "qwen3b__R80.jsonl")) == 3


def test_ids_equal_chat_ids():
    """The committed ids the job feeds equal fa_e1.chat_ids on each arm's prompt (W rows), and prompts_S67's canary
    items equal E14's W R80 items."""
    import fa_e1 as E1
    tok = E1.load_tokenizer("qwen3b")
    for r in S.w_rows()[::125]:
        for a in H.ARMS:
            e14 = H.e14_prompts(a)["prompts"][r["case_id"]]["prompt_ids"]
            assert E1.chat_ids(tok, "qwen3b", S.build(r["prompt"], a), "P1") == e14
    assert F.s67_items()[F.CANARY_ARM] == F.stub_items()[F.CANARY_ARM]


def test_stub_items_and_order():
    it = F.stub_items()
    assert list(it) == list(F.ORDER["STUB"]) == ["R80_canary", "N400", "L400"]
    assert sorted(it["R80_canary"]) == F.canary_ids() and len(F.canary_ids()) == 50
    assert sorted(it["N400"]) == sorted(it["L400"]) == sorted(F.canary_ids()[::6]) and len(it["N400"]) == 9
    tasks = {c.split("-")[1][:2] for c in it["N400"]}
    assert tasks == {"DE", "RC", "TU"}


def test_gen_main_stub_end_to_end(tiny, tmp_path, monkeypatch):
    """The job's command on the stub with the tiny engine (max new cut to 6): files in order, run_meta, timing; S67
    refuses without the committed rev-2 freeze; the vLLM directory is refused as an output."""
    monkeypatch.setattr(F, "MAX_NEW", {k: 6 for k in F.MAX_NEW})
    assert F.gen_main("STUB", tmp_path, "cpu", engine=tiny) == 0
    for a, n in (("R80_canary", 50), ("N400", 9), ("L400", 9)):
        xs = F._jsonl(tmp_path / f"qwen3b__{a}.jsonl")
        assert len(xs) == n and all(x["engine"] == "tiny-cpu" and x["layout_frozen"] == 64 for x in xs)
    m = json.loads((tmp_path / "run_meta.json").read_text())
    assert m["stage"] == "STUB" and m["settings"]["max_new"]["L400"] == 6
    tm = json.loads((tmp_path / "timing__qwen3b.json").read_text())
    assert list(tm["arms"]) == ["R80_canary", "N400", "L400"] and tm["arms"]["R80_canary"]["n"] == 50
    with pytest.raises(SystemExit, match="rev-2 freeze"):
        F.gen_main("S67", tmp_path / "s67", "cpu", engine=tiny)
    with pytest.raises(SystemExit, match="never opened"):
        F.gen_main("STUB", VLLM, "cpu", engine=tiny)


# ---------------------------------------------------------------------------------------------- Focus: exclusion

def test_vllm_s67_excluded(tmp_path, monkeypatch):
    """Every read-out path refuses the vLLM S67 directory (by path, before any read) and any file whose git blob id is
    a vLLM S67 file's; the bundle leaves the directory out; no test reads it (the autouse trap)."""
    bl = F.vllm_blobs()
    paths = set(bl.values())
    assert {"runs/fa_e16/S67/report_sealed.json", "runs/fa_e16/S67/qwen3b__R80.jsonl",
            "runs/fa_e16/S67/qwen3b__R80_canary.jsonl", "runs/fa_e16/S67/judge_records.jsonl"} <= paths
    for d in (VLLM, VLLM / "sub"):
        with pytest.raises(SystemExit, match="never opened"):
            F.refuse_vllm(d)
    with pytest.raises(SystemExit, match="never opened"):
        F.readout2(VLLM)
    with pytest.raises(SystemExit, match="never opened"):
        F.stub_report(a=VLLM, b=tmp_path, write=False)
    with pytest.raises(SystemExit, match="never opened"):
        F.main(["judge-requests", "--dir", str(VLLM)])
    f = tmp_path / "qwen3b__R80.jsonl"
    f.write_text('{"case_id": "x"}\n')
    F.refuse_vllm(tmp_path)                                         # an ordinary file passes
    monkeypatch.setattr(F, "vllm_blobs", lambda: {F.git_blob(f): "runs/fa_e16/S67/qwen3b__R80.jsonl"})
    with pytest.raises(SystemExit, match="is the vLLM S67 file"):
        F.refuse_vllm(tmp_path)
    with pytest.raises(SystemExit, match="is the vLLM S67 file"):
        F.readout2(tmp_path, rows=[], ctx={})
    import fa_e16_modal_fp32 as M
    assert not M.keep("runs/fa_e16/S67/report_sealed.json") and not M.keep("runs/fa_e16/S67")
    assert M.keep("runs/fa_e16/S67_fp32/x.jsonl") and M.keep("runs/fa_e16/prompts_S67.json")
    assert M.keep("runs/fa_e16/freeze_rev2.json")


# ---------------------------------------------------------------------------------------------- canary rev 2

def _e9_canary_lines(mut: dict | None = None) -> list[dict]:
    ref = F.e9_w()
    out = []
    for c in F.canary_ids():
        _r, t, fin = ref[c]
        out.append({"case_id": c, "text": (mut or {}).get(c, t), "n_prompt_tokens": 1, "n_gen_tokens": 1,
                    "finish_reason": fin, "engine": F.ENGINE_NAME})
    return out


def _write_lines(p: Path, lines: list[dict]):
    p.write_text("".join(json.dumps(x) + "\n" for x in lines))


def test_canary_rev2(tmp_path):
    ids = F.canary_ids()
    ref = F.e9_w()
    stub = {c: ref[c][1] for c in ids}
    p = tmp_path / "qwen3b__R80_canary.jsonl"
    _write_lines(p, _e9_canary_lines())
    r = F.canary_rev2(tmp_path, ids, stub)
    assert r["pass"] and r["identical_to_stub"] == 50 and r["vs_e9"]["agreement"] == 1.0
    one = {ids[0]: ref[ids[0]][1] + " "}                            # text differs, class unchanged
    _write_lines(p, _e9_canary_lines(one))
    r = F.canary_rev2(tmp_path, ids, stub)
    assert r["pass"] and r["identical_to_stub"] == 49 and r["differs_from_stub"] == [ids[0]]
    two = {c: ref[c][1] + " " for c in ids[:2]}
    _write_lines(p, _e9_canary_lines(two))
    r = F.canary_rev2(tmp_path, ids, stub)
    assert not r["pass"] and r["identical_to_stub"] == 48 and "48/50 < 49" in r["why"]
    gold = [c for c in ids if F.cls_of(ref[c][0], ref[c][1], ref[c][2]) == "answer_gold"][:6]
    flips = {c: "Note: nothing says where.\nAnswer: unknown" for c in gold}
    _write_lines(p, _e9_canary_lines(flips))
    r = F.canary_rev2(tmp_path, ids, {**stub, **flips})             # identical to the stub, classes 44/50
    assert not r["pass"] and r["identical_to_stub"] == 50 and r["vs_e9"]["agreement"] == pytest.approx(44 / 50)
    _write_lines(p, _e9_canary_lines()[:45])
    r = F.canary_rev2(tmp_path, ids, stub)
    assert not r["pass"] and r["why"] == "canary file incomplete"
    p.unlink()
    assert F.canary_rev2(tmp_path, ids, stub)["why"] == "canary file missing"


def _rows(n_ans=24, n_una=12):
    w = S.w_rows()
    return [r for r in w if r["set"] == "ANS"][:n_ans] + [r for r in w if r["set"] != "ANS"][:n_una]


def _fake_run(d: Path, rows, canary_mut=None, canary=True):
    """A fake fp32 S67 output dir on W rows: three arms (R80 abstains on every 2nd ANS row, N400 / L400 answer gold),
    UNA abstain, status / env, judge records written directly, and the canary file."""
    d.mkdir(parents=True, exist_ok=True)
    rd = {r["case_id"]: r for r in rows}
    ans = [r["case_id"] for r in rows if r["set"] == "ANS"]
    kinds = {a: {} for a in H.ARMS}
    for c, r in rd.items():
        for a in H.ARMS:
            if r["set"] != "ANS":
                kinds[a][c] = "abstain"
            else:
                kinds[a][c] = "abstain" if (a == "R80" and ans.index(c) % 2 == 0) else "gold"
    for a in H.ARMS:
        _write_lines(d / f"qwen3b__{a}.jsonl", [
            {"case_id": c, "text": (f"Note: x.\nAnswer: {rd[c]['gold']}" if k == "gold" else
                                    "Note: x.\nAnswer: unknown"), "n_prompt_tokens": 7, "n_gen_tokens": 9,
             "finish_reason": "stop", "prompt_ids_sha256": F.ids_sha([1, 2, 3]), "engine": F.ENGINE_NAME}
            for c, k in kinds[a].items()])
    if canary:
        _write_lines(d / "qwen3b__R80_canary.jsonl", _e9_canary_lines(canary_mut))
    (d / "status.json").write_text(json.dumps({"stage": "S67", "gpu": "L40S", "prompts_sha256": "p" * 64,
                                               "freeze_rev2_sha256": "f" * 64,
                                               "steps": [{"name": "gen", "rc": 0, "s": 900.0}]}))
    (d / "env.txt").write_text("torch==2.8.0+cu128\ntransformers==5.17.0\nnumpy==2.1.2\n")
    H.build_requests(d, rd)
    recs = []
    for it in H.items(H.raw_files(d, rd), rd):
        k = kinds[it["arm"]][it["case_id"]]
        g = rd[it["case_id"]]["gold"]
        parsed = ({"final_kind": "value", "final_value": g, "reasoning_values": [g]} if k == "gold" else
                  {"final_kind": "abstain", "final_value": None, "reasoning_values": []})
        recs.append({"custom_id": it["custom_id"], "status": "ok", "why": None, "parsed": parsed, "usage": None})
    (d / FJ.RECORDS).write_text("".join(json.dumps(x) + "\n" for x in recs))
    return rd


def _ctx(rows, **kw):
    ids = F.canary_ids()
    ref = F.e9_w()
    ctx = {"freeze_ok": True, "freeze_why": None, "freeze_sha256": "f" * 64,
           "heldout": {"seed": 67, "split": "S67", "prompts_sha256": "p" * 64}, "prompts_sha256": "p" * 64,
           "prompts": {"prompts": {"qwen3b": {a: {r["case_id"]: {"prompt_ids": [1, 2, 3]} for r in rows}
                                              for a in H.ARMS}}},
           "env_pins": {"torch": "2.8.0+cu128", "transformers": "5.17.0", "numpy": "2.1.2"},
           "judge_sha256": J.settings_sha(), "canary_ids": ids, "stub_texts": {c: ref[c][1] for c in ids}}
    ctx.update(kw)
    return ctx


def _verdict_keys(x, path=""):
    bad = []
    if isinstance(x, dict):
        for k, v in x.items():
            if k in ("primary", "secondary", "paired", "arms", "mean_note_words", "label", "label_text", "dFA", "FA"):
                bad.append(path + "/" + k)
            bad += _verdict_keys(v, path + "/" + k)
    elif isinstance(x, list):
        for i, v in enumerate(x):
            bad += _verdict_keys(v, f"{path}[{i}]")
    return bad


def test_readout2_reads_when_machinery_passes(tmp_path):
    rows = _rows(60, 30)
    _fake_run(tmp_path, rows)
    rep = F.readout2(tmp_path, rows, _ctx(rows))
    assert rep["status"] == "read" and rep["machinery"]["pass"], \
        {k: v for k, v in rep["machinery"]["checks"].items() if not v["pass"]}
    assert rep["primary"]["label"] == H.LABEL_PASS and rep["machinery"]["checks"]["drift_canary_rev2"]["pass"]
    assert not (tmp_path / H.SEALED).exists()


@pytest.mark.parametrize("fail", ["texts", "classes", "missing", "engine", "ids", "run", "freeze"])
def test_canary_rev2_and_machinery_failures_seal(tmp_path, fail):
    rows = _rows(60, 30)
    ids = F.canary_ids()
    ref = F.e9_w()
    mut, ctx = None, _ctx(rows)
    if fail == "texts":
        mut = {c: ref[c][1] + " " for c in ids[:2]}
    if fail == "classes":
        gold = [c for c in ids if F.cls_of(ref[c][0], ref[c][1], ref[c][2]) == "answer_gold"][:6]
        mut = {c: "Note: nothing.\nAnswer: unknown" for c in gold}
        ctx["stub_texts"] = {**ctx["stub_texts"], **mut}
    _fake_run(tmp_path, rows, mut, canary=fail != "missing")
    if fail == "engine":
        ctx["env_pins"] = {**ctx["env_pins"], "torch": "2.9.0"}
    if fail == "ids":
        ctx["prompts"]["prompts"]["qwen3b"]["N400"][rows[2]["case_id"]]["prompt_ids"] = [9]
    if fail == "run":
        st = json.loads((tmp_path / "status.json").read_text())
        st["steps"][0]["rc"] = 3
        (tmp_path / "status.json").write_text(json.dumps(st))
    if fail == "freeze":
        ctx.update(freeze_ok=False, freeze_why="state differs from the E16 rev-2 freeze")
    pub = F.readout2(tmp_path, rows, ctx)
    failed = [k for k, c in pub["machinery"]["checks"].items() if not c["pass"]]
    want = {"texts": "drift_canary_rev2", "classes": "drift_canary_rev2", "missing": "drift_canary_rev2",
            "engine": "engine", "ids": "prompts_read_as_sent", "run": "run", "freeze": "freeze"}[fail]
    assert failed == [want] and pub["status"] == "machinery failed: not read"
    assert _verdict_keys({k: v for k, v in pub.items() if k != "machinery"}) == []
    sealed = json.loads((tmp_path / H.SEALED).read_text())
    assert sealed["primary"]["label"] == H.LABEL_PASS and "dev only" in sealed["stop_rule"]


# ---------------------------------------------------------------------------------------------- rows67 rebuild

def test_rows67_rebuilt_equal(tmp_path, monkeypatch):
    """rebuild67 (fa_e1_cases mocked; W case rows stand in): equal rows and prompts pass; any difference stops; a
    missing rev-2 freeze refuses first."""
    import fa_e1_cases as EC
    import fa_e9 as E9
    with pytest.raises(SystemExit, match="rev-2 freeze"):
        F.rebuild67()
    w = sorted(E9.task_rows("W"), key=lambda r: r["case_id"])
    fake = [r for r in w if r["set"] == "ANS"][:3] + [r for r in w if r["set"] != "ANS"][:2]
    monkeypatch.setattr(F, "check_freeze2", lambda committed=True, path=None, scope="full": ({}, "f" * 64))
    monkeypatch.setattr(EC, "read_split", lambda s: [])
    seen = {}
    monkeypatch.setattr(EC, "build_heldout", lambda seed, prior, info: (seen.setdefault("seed", seed),
                                                                        [dict(r) for r in fake], [])[1:])
    rsha = hashlib.sha256(F.serialise(fake)).hexdigest()
    P = H.build_prompts(H.split_rows(fake), {"seed": 67, "freeze_sha256": "r1" * 32, "split_rows_sha256": rsha})
    pp = tmp_path / "prompts.json"
    pp.write_text(json.dumps(P) + "\n")
    ho = {"seed": 67, "prior_seeds": [56, 57], "rows_sha256": rsha, "prompts_sha256": F.sha_file(pp),
          "freeze_sha256": "r1" * 32}
    hp = tmp_path / "heldout67.json"
    hp.write_text(json.dumps(ho))
    res = F.rebuild67(heldout_path=hp, prompts_path=pp)
    assert res["equal_to_heldout67"] and res["n"] == 5 and seen["seed"] == 67
    hp.write_text(json.dumps({**ho, "rows_sha256": "0" * 64}))
    with pytest.raises(SystemExit, match="rebuilt rows sha"):
        F.rebuild67(heldout_path=hp, prompts_path=pp)
    hp.write_text(json.dumps({**ho, "prompts_sha256": "0" * 64}))
    with pytest.raises(SystemExit, match="re-rendered prompts"):
        F.rebuild67(heldout_path=hp, prompts_path=pp)


def test_real_heldout67_and_prompts_bound():
    """heldout67.json (dd618f2f) names the committed prompts file's sha and seed 67, 691 rows."""
    ho = json.loads(H.HELDOUT.read_text())
    assert (ho["seed"], ho["n"]) == (67, 691) and F.sha_file(H.PROMPTS) == ho["prompts_sha256"]
    assert ho["rows_sha256"] == "1b9bf562b8e76e1f45860a01e09c4bf0d640c06518f7661a46fa723e3f3f535b"


# ---------------------------------------------------------------------------------------------- stub report, quote

def _fake_stub(d: Path, mut=None):
    d.mkdir(parents=True, exist_ok=True)
    ref = F.e9_w()
    for arm, its in F.stub_items().items():
        _write_lines(d / f"qwen3b__{arm}.jsonl", [
            {"case_id": c, "text": (mut or {}).get((arm, c), ref[c][1]), "n_prompt_tokens": 5, "n_gen_tokens": 10,
             "finish_reason": "stop", "batch_s": 6.0 if arm == F.CANARY_ARM else 3.0, "batch_n": len(its),
             "batch_steps": 60, "engine": F.ENGINE_NAME} for c in sorted(its)])
    (d / "run_meta.json").write_text(json.dumps({"load_s": 7.5, "engine": {"name": F.ENGINE_NAME}}))
    (d / "env.txt").write_text("torch==2.8.0+cu128\ntransformers==5.17.0\n")


def test_stub_report(tmp_path, monkeypatch):
    monkeypatch.setattr(F, "STUB_REPORT", tmp_path / "rep.json")
    a, b = tmp_path / "a", tmp_path / "b"
    _fake_stub(a)
    _fake_stub(b)
    rep = F.stub_report(a, b)
    assert rep["verdict"] == "proceed to the re-freeze" and rep["canary_identical"] == "50/50"
    c = rep["arms"]["R80_canary"]
    assert c["vs_e9"]["A"]["agreement"] == 1.0 and c["timing"]["A"]["s_per_reply"] == pytest.approx(6.0 / 50)
    assert c["timing"]["A"]["s_per_step"] == pytest.approx(0.1) and rep["load_s"] == {"A": 7.5, "B": 7.5}
    assert rep["canary_texts_sha256"] and (tmp_path / "rep.json").exists()
    c0 = F.canary_ids()[3]
    _fake_stub(b, {("R80_canary", c0): "different"})
    rep = F.stub_report(a, b)
    assert rep["verdict"].startswith("stop") and rep["arms"]["R80_canary"]["differ_A_B"] == [c0]
    assert rep["canary_texts_sha256"] is None


def test_quote():
    q = F.quote()
    st, s67 = q["stub"], q["s67"]
    assert st["jobs"] == 2 and st["per_job"]["total_s"][1] < st["hard_s_per_job"] == 480
    assert set(st["per_job"]["parts"]) == {"R80_canary", "N400", "L400"}
    assert st["per_job"]["parts"]["N400"]["rows"] == 9 and st["per_job"]["parts"]["R80_canary"]["rows"] == 50
    assert s67["n_rows"] == 691 and s67["n_chunks"] == 11 and s67["total_s"][1] < s67["hard_s"]
    assert set(s67["parts"]) == {"R80_canary", "R80", "N400", "L400"}
    assert q["rate_usd_s"] == 0.000712 and q["batch1_s_per_reply_upper"]["R80"] == pytest.approx(0.035 * 31.808, abs=0.01)


def test_envs_and_runner_pins():
    import fa_e13_modal as M13
    for k, p in F.ENV_FILES.items():
        v = F._env_values(p)
        assert v["E16_GPU"] == "L40S" and v["E16_STAGE"] == ("S67" if k == "S67" else "STUB")
    assert F._env_values(F.ENV_FILES["STUB_A"])["E16_OUTREL"] != F._env_values(F.ENV_FILES["STUB_B"])["E16_OUTREL"]
    assert F._env_values(F.ENV_FILES["S67"])["E16_OUTREL"] == "runs/fa_e16/S67_fp32"
    pins = F.modal_pins()
    assert (pins["torch"], pins["weights_volume"], pins["python"]) == ("torch==2.8.0", "fa-e13-weights", "3.12")
    assert pins["torch_index"].endswith("/cu128") and pins["pip"] == M13.PIP and "transformers==5.17.0" in pins["pip"]
    src = F.RUNNER.read_text()
    assert "refusing S67: " in src and "missing or not committed" in src and "left - 240" in src
    assert "OVOL.commit()" in src and "extractall(ROOT" in src


def test_freeze2_after_stub(tmp_path, monkeypatch):
    monkeypatch.setattr(F, "STUB_REPORT", tmp_path / "rep.json")
    with pytest.raises(SystemExit, match="stub report"):
        F.make_freeze2()                                            # the stub comes first
    a, b = tmp_path / "a", tmp_path / "b"
    _fake_stub(a)
    _fake_stub(b)
    monkeypatch.setattr(F, "STUB_A", a)
    monkeypatch.setattr(F, "STUB_B", b)
    monkeypatch.setattr(F, "_rel", lambda p: str(p))
    F.stub_report(a, b)
    fz = F.make_freeze2()
    assert fz["canary"]["text_min"] == 49 and fz["canary"]["class_min"] == 0.90
    assert "dev only" in fz["rules"]["stop_rule"] and fz["excluded"]["blobs"] == F.vllm_blobs()
    assert fz["heldout"]["sha256"] == F.sha_file(H.HELDOUT) and fz["engine_name"] == F.ENGINE_NAME
    p = tmp_path / "fz.json"
    p.write_text(json.dumps(fz))
    F.check_freeze2(p, committed=False)
    for mut in (lambda f: f["max_new"].__setitem__("L400", 1024), lambda f: f["rules"].__setitem__("stop_rule", "x"),
                lambda f: f["stub"]["A"].__setitem__("qwen3b__R80_canary.jsonl", "0" * 64),
                lambda f: f["code"].__setitem__("scripts/fa_e16_fp32.py", "0" * 64),
                lambda f: f["prompts"].__setitem__("sha256", "0" * 64)):
        g = json.loads(json.dumps(fz))
        mut(g)
        p.write_text(json.dumps(g))
        with pytest.raises(SystemExit):
            F.check_freeze2(p, committed=False)
