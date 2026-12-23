"""E16 Task 1: rules, freeze and build for the seed-67 note-length confirmation (scripts/fa_e16_heldout.py). Spec
docs/superpowers/specs/2026-12-03-fa-e16-qwen-note-length-heldout-design.md; plan research/plans/2026-12-03-fa-e16-qwen-
note-length-heldout.md (Review Focus 1-5).

Tokenizer and config files only (no weights), E9's W records and E14's committed W prompts. Nothing here builds or
reads a seed-67 row: build67 runs only with fa_e1_cases mocked (W case rows stand in), the read-out on W rows with
fake replies and fake judge records.

    HF_HUB_OFFLINE=1 .venv/bin/python -m pytest -q tests/test_fa_e16_heldout.py
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import fa_e14_judge as FJ  # noqa: E402
import fa_e14_screen as S  # noqa: E402
import fa_e16_heldout as H  # noqa: E402
import fa_e5_judge as J  # noqa: E402
import repin


@pytest.fixture(autouse=True)
def _no_seed67(monkeypatch):
    """No test may build a held-out split: fa_e1_cases.build_heldout / write_split fail unless a test mocks them."""
    import fa_e1_cases as EC

    def boom(*a, **k):
        raise AssertionError("fa_e1_cases called for real in a test")
    monkeypatch.setattr(EC, "build_heldout", boom)
    monkeypatch.setattr(EC, "write_split", boom)
    yield
    real = ROOT / "runs/fa_e1"
    assert not (real / "rows67.jsonl").exists() and not (real / "rows69.jsonl").exists()


@pytest.fixture(scope="module")
def fz_made():
    return H.make_freeze()


# ---------------------------------------------------------------------------------------------- arms (Focus 1)

def test_arms_equal_e14(fz_made):
    """R80 / N400 / L400 texts, ids and sampling byte-identical to E14's committed W prompts on all 750 W rows."""
    rep = fz_made["arms_w_reproduction"]
    assert rep["all_equal"]
    for a in H.ARMS:
        assert rep[a]["n"] == rep[a]["equal_text"] == rep[a]["equal_ids"] == 750 and rep[a]["sampling_equal"]
    assert H.note_sentence("R80") == S.NOTE_P1
    assert H.note_sentence("N400") == S.NOTE_P1.replace("at most 80 words", "at most 400 words")
    assert H.note_sentence("L400").startswith("First think step by step in a note of at least 400 words")
    A = fz_made["arms"]
    assert [A[a]["max_new_tokens"] for a in H.ARMS] == [256, 1024, 1536]
    for a in H.ARMS:
        s = A[a]["sampling"]
        assert (s["decoding"], s["temperature"], s["top_p"], s["top_k"], s["repetition_penalty"]) == \
            ("greedy", 0.0, 1.0, -1, 1.0) and s["max_tokens"] == A[a]["max_new_tokens"]
        assert A[a]["note_sha256"] == H.sha_text(H.note_sentence(a))
        assert A[a]["e14_prompts_sha256"] == H.sha_file(H.E14_PROMPTS[a])
    assert A["N400"]["e14_prompts_file"] == "runs/fa_e14/prompts_W_N400.json"


def test_arms_render_e14_subset():
    """The same check on a few W rows, directly (independent of the freeze fixture)."""
    ids = [r["case_id"] for r in S.w_rows()[::150]]
    rep = H.w_reproduction(ids)
    assert rep["all_equal"] and rep["R80"]["n"] == len(ids)


# ---------------------------------------------------------------------------------------------- freeze (Focus 2)

def test_freeze_contents(fz_made):
    fz = fz_made
    assert fz["spec"]["path"] == "docs/superpowers/specs/2026-12-03-fa-e16-qwen-note-length-heldout-design.md"
    assert fz["plan"]["path"] == "research/plans/2026-12-03-fa-e16-qwen-note-length-heldout.md"
    assert (fz["spec"]["commit"], fz["plan"]["commit"]) == ("78dade5a", "69fe0cca")
    assert fz["code"] == repin.shas(H.CODE_FILES) and "scripts/fa_e14_modal.py" in fz["code"]
    assert set(fz["e14_dependencies"]) == set(H.E14_FILES)
    mi = fz["modal_image"]
    assert (mi["vllm"], mi["transformers"], mi["python"], mi["default_gpu"], mi["weights_volume"]) == \
        ("vllm==0.11.0", "transformers==4.57.1", "3.12", "L40S", "fa-e14-weights")
    assert fz["engine_env"]["pins"] == {"torch": "2.8.0", "transformers": "4.57.1", "triton": "3.4.0",
                                        "vllm": "0.11.0", "xformers": "0.0.32.post1"}
    assert fz["weights_manifest"] == {"path": "runs/fa_e14/weights_manifest.json",
                                      "sha256": H.sha_file(H.WEIGHTS_MANIFEST)}
    assert fz["judge"]["settings_sha256"] == J.settings_sha() and fz["judge"]["settings"]["revision"] == 1
    assert fz["bootstrap"]["B"] == 2000 and fz["bootstrap"]["seed"] == 1601
    c = fz["constants"]
    assert (c["DELTA"], c["GUARD_DROP"], c["PRIMARY"], c["SECONDARY"], c["REF"]) == (0.10, 0.10, "N400", "L400", "R80")
    assert fz["labels"]["pass"] == "a longer note cuts false abstention (held-out)"
    assert fz["labels"]["fail"] == "not confirmed" and fz["labels"]["guard_flag"] == "bought on unanswerable rows"
    cy = fz["canary"]
    assert (cy["arm"], cy["seed"], cy["n"], cy["threshold"]) == ("R80_canary", 1602, 50, 0.90)
    assert cy["ids"] == H.canary_ids() and cy["ids_sha256"] == H.sha_text("\n".join(cy["ids"]))
    assert cy["allocation"] == {"DE": 17, "RC": 17, "TU": 16} and "ties by task name" in cy["rounding"]
    assert cy["e14_r80_file"] == "runs/fa_e14/W/qwen3b__R80.jsonl" and cy["e14_r80_sha256"] == H.sha_file(H.E14_R80)
    assert cy["sampling"] == fz["arms"]["R80"]["sampling"] and "agreement" in cy["rule"]
    assert "runs/fa_e14/W/qwen3b__R80.jsonl" in fz["e14_dependencies"]
    assert fz["model"]["revision"].startswith("aa8e7253") and fz["model"]["stop_token_ids"] == [151645, 151643]
    assert fz["run_env"]["values"]["E14_PROMPTS"] == "runs/fa_e16/prompts_S67.json"
    assert fz["run_env"]["values"]["E14_MODELS"] == "qwen3b" and fz["run_env"]["values"]["E14_OUTREL"] == "runs/fa_e16/S67"
    for k in ("SPLIT_ALL_SETS", "PROMPTS_FILE_COMMITTED", "ENGINE_CHECK_BY_PINS", "NO_NUMBERS_BEFORE_JUDGE",
              "GUARD_ON_POINT_ESTIMATE", "READ_ONCE", "CANARY_ROUNDING", "CANARY_ARM_FIRST", "CANARY_MISSING_FAILS"):
        assert k in fz["rulings"]
    json.dumps(fz)                                                  # serialisable as written


def test_check_freeze_refuses(fz_made, tmp_path):
    p = tmp_path / "freeze.json"
    p.write_text(json.dumps(fz_made, indent=1) + "\n")
    fz, sha = H.check_freeze(p, committed=False)
    assert sha == H.sha_file(p)
    with pytest.raises(SystemExit):
        H.check_freeze(p, committed=True)                            # outside the repository: not committed
    for mut in (lambda f: f["code"].__setitem__("scripts/fa_e14_screen.py", "0" * 64),
                lambda f: f["e14_dependencies"].__setitem__("runs/fa_e14/prompts_W.json", "0" * 64),
                lambda f: f["arms"]["N400"].__setitem__("max_new_tokens", 512),
                lambda f: f["arms"]["L400"]["sampling"].__setitem__("temperature", 0.7),
                lambda f: f["constants"].__setitem__("DELTA", 0.05),
                lambda f: f["rules"].__setitem__("primary", "x"),
                lambda f: f["seed"].__setitem__("fallback", 70),
                lambda f: f["seed"].__setitem__("prior_base", [56]),
                lambda f: f["judge"].__setitem__("settings_sha256", "0" * 64),
                lambda f: f["modal_image"].__setitem__("vllm", "vllm==0.12.0"),
                lambda f: f["engine_env"]["pins"].__setitem__("torch", "2.9.0"),
                lambda f: f["weights_manifest"].__setitem__("sha256", "0" * 64),
                lambda f: f["bootstrap"].__setitem__("seed", 1401),
                lambda f: f["canary"].__setitem__("threshold", 0.8),
                lambda f: f["canary"]["ids"].__setitem__(0, "W-DE00_ANSa_H1"),
                lambda f: f["canary"].__setitem__("e14_r80_sha256", "0" * 64),
                lambda f: f["spec"].__setitem__("sha256", "0" * 64)):
        g = json.loads(json.dumps(fz_made))
        mut(g)
        p.write_text(json.dumps(g))
        with pytest.raises(SystemExit):
            H.check_freeze(p, committed=False)
    with pytest.raises(SystemExit):
        H.check_freeze(tmp_path / "none.json", committed=False)


def _git(root, *args):
    subprocess.run(["git", *args], cwd=root, check=True, capture_output=True)


def test_require_committed_temp_git(tmp_path):
    """require_committed in a temp git repository: untracked, committed, then modified."""
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "config", "user.email", "t@t")
    _git(tmp_path, "config", "user.name", "t")
    f = tmp_path / "freeze.json"
    f.write_text("{}\n")
    with pytest.raises(SystemExit, match="not committed"):
        H.require_committed(f, tmp_path)
    _git(tmp_path, "add", "freeze.json")
    _git(tmp_path, "commit", "-q", "-m", "freeze")
    H.require_committed(f, tmp_path)
    f.write_text('{"x": 1}\n')
    with pytest.raises(SystemExit, match="differs"):
        H.require_committed(f, tmp_path)
    with pytest.raises(SystemExit, match="outside"):
        H.require_committed(Path("/tmp/elsewhere.json"), tmp_path)


def test_build67_refuses_uncommitted(fz_made, monkeypatch, tmp_path):
    """build67 refuses an absent, uncommitted or stale freeze before anything is built (fa_e1_cases is a trap)."""
    monkeypatch.setattr(H, "CASE_DIR", tmp_path / "cases")
    monkeypatch.setattr(H, "HELDOUT", tmp_path / "heldout67.json")
    monkeypatch.setattr(H, "PROMPTS", tmp_path / "prompts_S67.json")
    monkeypatch.setattr(H, "FREEZE", tmp_path / "freeze.json")
    with pytest.raises(SystemExit, match="the freeze comes first"):
        H.build67()
    H.FREEZE.write_text(json.dumps(fz_made, indent=1) + "\n")        # present and current, but not committed
    with pytest.raises(SystemExit, match="not committed"):
        H.build67()
    calls = []
    monkeypatch.setattr(H, "require_committed", lambda p, root=H.ROOT: calls.append(Path(p)))   # "committed"
    stale = json.loads(json.dumps(fz_made))
    stale["code"]["scripts/fa_e16_heldout.py"] = "0" * 64
    H.FREEZE.write_text(json.dumps(stale))
    with pytest.raises(SystemExit, match="differs from the E16 freeze"):
        H.build67()
    assert calls == [H.FREEZE]
    assert not H.HELDOUT.exists() and not H.PROMPTS.exists() and not (tmp_path / "cases").exists()


# ---------------------------------------------------------------------------------------------- seed rule (Focus 3)

def test_seed_rule(fz_made, tmp_path):
    sd = fz_made["seed"]
    assert (sd["seed"], sd["fallback"], sd["stage"]) == (67, 69, "S67")
    assert sd["prior_base"] == [56, 57, 58, 59, 60, 62, 63, 64, 65, 66] and sd["prior_if_present"] == [61, 68]
    assert 67 not in sd["prior_at_freeze"] and 69 not in sd["prior_at_freeze"]
    assert H.prior_seeds(tmp_path) == [56, 57, 58, 59, 60, 62, 63, 64, 65, 66]
    (tmp_path / "rows61.jsonl").write_text("")
    assert 61 in H.prior_seeds(tmp_path) and 68 not in H.prior_seeds(tmp_path)
    (tmp_path / "rows68.jsonl").write_text("")
    assert H.prior_seeds(tmp_path) == [56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 68]


@pytest.fixture
def mocked_build(monkeypatch, tmp_path):
    """build67 under a 'committed' freeze with fa_e1_cases mocked: W case rows stand in for the split."""
    import fa_e1_cases as EC
    import fa_e9 as E9
    w = sorted(E9.task_rows("W"), key=lambda r: r["case_id"])
    fake = [r for r in w if r["set"] == "ANS"][:4] + [r for r in w if r["set"] != "ANS"][:2]
    log = {"built": [], "prior": None}
    cdir = tmp_path / "cases"
    cdir.mkdir()
    monkeypatch.setattr(H, "check_freeze", lambda committed=True, full=False, path=None: ({}, "f" * 64))
    monkeypatch.setattr(H, "CASE_DIR", cdir)
    monkeypatch.setattr(H, "HELDOUT", tmp_path / "heldout67.json")
    monkeypatch.setattr(H, "PROMPTS", tmp_path / "prompts_S67.json")
    monkeypatch.setattr(H, "_rel", lambda p: str(p))
    monkeypatch.setattr(H, "w_prompt_sets", lambda: (set(), set()))
    monkeypatch.setattr(EC, "read_split", lambda s: [])
    fail = {67}

    def build_heldout(seed, prior, info):
        log["built"].append(seed)
        log["prior"] = prior
        if seed in fail:
            raise RuntimeError("guard")
        return [dict(r) for r in fake], []

    def write_split(seed, rows, dropped, info, prior):
        (cdir / f"rows{seed}.jsonl").write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))
        return H.sha_file(cdir / f"rows{seed}.jsonl")
    monkeypatch.setattr(EC, "build_heldout", build_heldout)
    monkeypatch.setattr(EC, "write_split", write_split)
    return {"fake": fake, "log": log, "fail": fail, "cdir": cdir}


def test_build67_fallback_and_prompts(mocked_build):
    """Guard failure on 67 -> 69, once; the prompts file is the runner's schema, and on W rows equals E14's prompts."""
    res = H.build67()
    lg = mocked_build["log"]
    assert lg["built"] == [67, 69] and res["seed"] == 69 and res["stage"] == "S67"
    assert "seed 67 guard failed" in res["fallback_note"] and res["prior_seeds"] == list(H.PRIOR_BASE) and \
        len(lg["prior"]) == len(H.PRIOR_BASE)
    assert res["n"] == 6 and res["n_answerable"] == 4 and res["counts_by_set"]["ANS"] == 4
    assert res["prompts_sha256"] == H.sha_file(H.PROMPTS) and res["freeze_sha256"] == "f" * 64
    P = json.loads(H.PROMPTS.read_text())
    assert P["schema"] == S.PROMPTS_SCHEMA and P["stage"] == "S67" and P["freeze_sha256"] == "f" * 64
    m = P["models"]["qwen3b"]
    assert list(P["models"]) == ["qwen3b"] and m["arms"] == ["R80_canary", "R80", "N400", "L400"]   # canary FIRST
    e80 = H.e14_prompts("R80")["prompts"]
    can = P["prompts"]["qwen3b"]["R80_canary"]
    assert sorted(can) == H.canary_ids() == P["canary"]["ids"] and P["case_ids"] == [r["case_id"] for r in
                                                                                     sorted(mocked_build["fake"], key=lambda r: r["case_id"])]
    for c, x in can.items():
        assert x["text"] == e80[c]["text"] and x["prompt_ids"] == e80[c]["prompt_ids"]
    assert m["sampling"]["R80_canary"] == m["sampling"]["R80"]
    assert m["max_prompt_tokens"] >= max(x["n_prompt_tokens"] for x in can.values())
    # what fa_e14_modal.worker reads, field by field
    assert max(m["sampling"][a]["max_tokens"] for a in m["arms"]) == 1536 and m["max_prompt_tokens"] > 0
    for a in m["arms"]:
        s = m["sampling"][a]
        for k in ("temperature", "top_p", "top_k", "min_p", "repetition_penalty", "presence_penalty",
                  "frequency_penalty", "max_tokens", "seed", "stop_token_ids", "skip_special_tokens"):
            assert k in s
        if a == "R80_canary":
            continue
        e = H.e14_prompts(a)["prompts"]
        for r in mocked_build["fake"]:
            x = P["prompts"]["qwen3b"][a][r["case_id"]]
            assert x["text"] == e[r["case_id"]]["text"] and x["prompt_ids"] == e[r["case_id"]]["prompt_ids"]
            assert x["n_prompt_tokens"] == len(x["prompt_ids"])
    with pytest.raises(SystemExit, match="built once"):
        H.build67()


def test_build67_stops_and_refuses(mocked_build, monkeypatch):
    mocked_build["fail"].add(69)
    with pytest.raises(SystemExit, match="guard failed too"):
        H.build67()
    assert mocked_build["log"]["built"] == [67, 69] and not H.HELDOUT.exists()
    mocked_build["fail"].clear()
    (mocked_build["cdir"] / "rows67.jsonl").write_text("")
    with pytest.raises(SystemExit, match="never rebuilt"):
        H.build67()
    (mocked_build["cdir"] / "rows67.jsonl").unlink()
    monkeypatch.setattr(H, "w_prompt_sets", lambda: ({mocked_build["fake"][0]["prompt_sha256"]}, set()))
    with pytest.raises(SystemExit, match="shares prompts with W"):
        H.build67()
    assert not H.PROMPTS.exists()


# ---------------------------------------------------------------------------------------------- rules (Focus 4)

def test_cut_rule_branches():
    m_ok, m_bad = {"measurable": True}, {"measurable": False}
    d = lambda e, lo, hi: {"est": e, "ci95": [lo, hi]}               # noqa: E731
    assert H.label_contrast(d(-0.20, -0.30, -0.10), m_ok, m_ok) == H.LABEL_PASS
    assert H.label_contrast(d(-0.10, -0.20, -0.01), m_ok, m_ok) == H.LABEL_PASS      # boundary
    assert H.label_contrast(d(-0.3 + 0.2, -0.2, -0.01), m_ok, m_ok) == H.LABEL_PASS   # float boundary (-0.0999...)
    assert H.label_contrast(d(-0.09, -0.20, -0.01), m_ok, m_ok) == H.LABEL_FAIL
    assert H.label_contrast(d(-0.20, -0.40, 0.00), m_ok, m_ok) == H.LABEL_FAIL       # CI upper not < 0
    assert H.label_contrast(d(0.20, 0.10, 0.30), m_ok, m_ok) == H.LABEL_FAIL
    assert H.label_contrast(d(-0.20, -0.30, -0.10), m_bad, m_ok) == H.LABEL_NOT_READ
    assert H.label_contrast(d(-0.20, -0.30, -0.10), m_ok, m_bad) == H.LABEL_NOT_READ
    assert H.label_contrast(None, m_ok, m_ok) == H.LABEL_NOT_READ


def _rows(n_ans=24, n_una=12):
    w = S.w_rows()
    return [r for r in w if r["set"] == "ANS"][:n_ans] + [r for r in w if r["set"] != "ANS"][:n_una]


def _reply(kind, row):
    return {"gold": f"Note: the facts say {row['gold']}.\nAnswer: {row['gold']}",
            "abstain": "Note: nothing in memory says where.\nAnswer: unknown",
            "other": "Note: a guess.\nAnswer: Atlantis"}[kind]


def _parsed(kind, row):
    if kind == "gold":
        return {"final_kind": "value", "final_value": row["gold"], "reasoning_values": [row["gold"]]}
    if kind == "abstain":
        return {"final_kind": "abstain", "final_value": None, "reasoning_values": []}
    return {"final_kind": "value", "final_value": "Atlantis", "reasoning_values": []}


def _hit(i: int, f: float) -> bool:
    return int((i + 1) * f + 1e-9) > int(i * f + 1e-9)


def _plan(rows, fa: dict, una_abst: dict):
    """arm -> case_id -> kind: a share fa of the ANS rows abstain, the rest gold; a share una_abst of the UNA rows
    abstain, the rest answer (other); the abstaining rows are spread evenly over the case-id order (so over bases)."""
    ans = [r for r in rows if r["set"] == "ANS"]
    una = [r for r in rows if r["set"] != "ANS"]
    out = {}
    for a in H.ARMS:
        k = {}
        for i, r in enumerate(ans):
            k[r["case_id"]] = "abstain" if _hit(i, fa[a]) else "gold"
        for i, r in enumerate(una):
            k[r["case_id"]] = "abstain" if _hit(i, una_abst[a]) else "other"
        out[a] = k
    return out


_E14R80 = {}


def _write_canary(d: Path, mode: str | None):
    """The canary file: E14's committed W R80 lines on the frozen ids ('ok'), only the first 40 ('partial'), every
    reply turned into an abstention ('bad'), or none (None)."""
    if not _E14R80:
        _E14R80.update({json.loads(l)["case_id"]: json.loads(l) for l in H.E14_R80.read_text().splitlines() if l})
    if mode is None:
        return
    ids = H.canary_ids()[:40] if mode == "partial" else H.canary_ids()
    with (d / "qwen3b__R80_canary.jsonl").open("w") as f:
        for c in ids:
            x = dict(_E14R80[c])
            if mode == "bad":
                x["text"] = "Note: nothing in memory says where.\nAnswer: unknown"
            f.write(json.dumps(x) + "\n")


def _write_run(d: Path, rows, plan, *, vllm="0.11.0", judge=True, left_out=(), canary="ok"):
    """Fake runner outputs (the canary first) + status + env + a judge pass (records written directly, no API)."""
    d.mkdir(parents=True, exist_ok=True)
    _write_canary(d, canary)
    rd = {r["case_id"]: r for r in rows}
    for a in H.ARMS:
        with (d / f"qwen3b__{a}.jsonl").open("w") as f:
            for r in rows:
                f.write(json.dumps({"case_id": r["case_id"], "text": _reply(plan[a][r["case_id"]], r),
                                    "n_prompt_tokens": 100, "n_gen_tokens": 20, "finish_reason": "stop"}) + "\n")
    (d / "status.json").write_text(json.dumps({"stage": "S67", "gpu": "L40S", "prompts_sha256": "p" * 64,
                                               "steps": [{"model": "qwen3b", "rc": 0, "s": 90.0}], "total_s": 130.0}))
    (d / "env.txt").write_text(f"torch==2.8.0\ntransformers==4.57.1\ntriton==3.4.0\nvllm=={vllm}\n"
                               "xformers==0.0.32.post1\n")
    if judge:
        H.build_requests(d, rd)
        raw = H.raw_files(d, rd)
        recs = []
        for it in H.items(raw, rd):
            r = rd[it["case_id"]]
            if (it["arm"], it["case_id"]) in left_out:
                recs += [{"custom_id": it["custom_id"], "status": "retry", "why": "x", "parsed": None, "usage": None}] * 2
            else:
                recs.append({"custom_id": it["custom_id"], "status": "ok", "why": None,
                             "parsed": _parsed(plan[it["arm"]][it["case_id"]], r), "usage": None})
        (d / FJ.RECORDS).write_text("".join(json.dumps(x) + "\n" for x in recs))
    return rd


def _ctx(rows, **kw):
    ctx = {"freeze_ok": True, "freeze_why": None, "freeze_sha256": "f" * 64,
           "heldout": {"seed": 67, "split": "S67", "prompts_sha256": "p" * 64}, "prompts_sha256": "p" * 64,
           "prompts": {"freeze_sha256": "f" * 64,
                       "prompts": {"qwen3b": {a: {r["case_id"]: {"n_prompt_tokens": 100} for r in rows}
                                              for a in H.ARMS}}},
           "env_pins": {"torch": "2.8.0", "transformers": "4.57.1", "triton": "3.4.0", "vllm": "0.11.0",
                        "xformers": "0.0.32.post1"}, "judge_sha256": J.settings_sha(), "canary_ids": H.canary_ids()}
    ctx.update(kw)
    return ctx


def test_rules_e16(tmp_path):
    """Paired dFA on the rows judged in all three arms, labels per branch, the UNA guard and note lengths."""
    rows = _rows(60, 30)
    plan = _plan(rows, {"R80": 0.5, "N400": 0.1, "L400": 0.5}, {"R80": 1.0, "N400": 0.7, "L400": 1.0})
    left = {("L400", rows[0]["case_id"])}                            # judge left one ANS row out of L400 only
    _write_run(tmp_path, rows, plan, left_out=left)
    rep = H.readout(tmp_path, rows, _ctx(rows))
    assert rep["status"] == "read" and rep["read"] and rep["machinery"]["pass"]
    p, s = rep["primary"], rep["secondary"]
    assert p["arm"] == "N400" and p["label"] == H.LABEL_PASS and p["dFA"]["ci95"][1] < 0
    assert rep["paired"]["judge"]["n"] == 59                          # the left-out row dropped from every arm's pair
    ids = [r["case_id"] for r in rows if r["set"] == "ANS"][1:]
    ab = lambda a: sum(plan[a][i] == "abstain" for i in ids)          # noqa: E731
    assert ab("R80") - ab("N400") > 20
    assert abs(p["dFA"]["est"] - (ab("N400") - ab("R80")) / 59) < 1e-9
    assert s["label"] == H.LABEL_FAIL and abs(s["dFA"]["est"]) < 1e-12
    una = [r["case_id"] for r in rows if r["set"] != "ANS"]
    du = (sum(plan["N400"][i] == "abstain" for i in una) - 30) / 30
    assert du < -0.10 and p["guard_flag"] == H.GUARD_FLAG and abs(p["dUNA_abstain"]["est"] - du) < 1e-9
    assert p["label_text"] == H.LABEL_PASS + "; flagged: " + H.GUARD_FLAG
    assert s["guard_flag"] is None
    assert p["grade51_beside"]["label"] == H.LABEL_PASS
    assert set(rep["mean_note_words"]) == set(H.ARMS) and rep["mean_note_words"]["R80"] > 0
    assert rep["arms"]["L400"]["judge_left_out"] == [rows[0]["case_id"]]
    saved = json.loads((tmp_path / "report.json").read_text())
    assert saved["primary"]["label"] == H.LABEL_PASS and not (tmp_path / H.SEALED).exists()


def test_not_measurable_not_read(tmp_path):
    """R80 not measurable (UNA abstain low -> discrimination < 0.30): both contrasts 'not read'."""
    rows = _rows()
    plan = _plan(rows, {"R80": 0.5, "N400": 0.1, "L400": 0.05}, {"R80": 0.5, "N400": 1.0, "L400": 1.0})
    _write_run(tmp_path, rows, plan)
    rep = H.readout(tmp_path, rows, _ctx(rows))
    assert rep["primary"]["label"] == H.LABEL_NOT_READ and rep["secondary"]["label"] == H.LABEL_NOT_READ
    assert "R80" in rep["primary"]["not_measurable"]
    assert rep["primary"]["label_text"] == H.LABEL_NOT_READ


def test_not_settled_no_numbers(tmp_path):
    """Judge pending (or an arm incomplete): counts only, no rate, delta or label anywhere (grade51 included)."""
    rows = _rows()
    plan = _plan(rows, {"R80": 0.5, "N400": 0.1, "L400": 0.05}, {a: 1.0 for a in H.ARMS})
    _write_run(tmp_path, rows, plan, judge=False)
    rep = H.readout(tmp_path, rows, _ctx(rows))
    assert rep["status"] == "not settled: not read" and not rep["settled"]
    blob = json.dumps(rep)
    for k in ("primary", "secondary", "paired", "FA", "dFA", "mean_note_words", "arms"):
        assert f'"{k}"' not in blob
    with pytest.raises(SystemExit, match="incomplete"):
        (tmp_path / "qwen3b__L400.jsonl").write_text("")
        H.build_requests(tmp_path, {r["case_id"]: r for r in rows})


# ---------------------------------------------------------------------------------------------- sealing (Focus 5)

def _verdict_keys(x, path=""):
    bad = []
    if isinstance(x, dict):
        for k, v in x.items():
            if k in ("primary", "secondary", "paired", "arms", "mean_note_words", "label", "label_text", "dFA",
                     "FA", "guard_flag"):
                bad.append(path + "/" + k)
            bad += _verdict_keys(v, path + "/" + k)
    elif isinstance(x, list):
        for i, v in enumerate(x):
            bad += _verdict_keys(v, f"{path}[{i}]")
    return bad


@pytest.mark.parametrize("fail", ["engine_pins", "prompts", "freeze", "prompts_read_as_sent", "run"])
def test_sealed_on_failure(tmp_path, fail):
    rows = _rows()
    plan = _plan(rows, {"R80": 0.5, "N400": 0.1, "L400": 0.05}, {a: 1.0 for a in H.ARMS})
    _write_run(tmp_path, rows, plan, vllm="0.12.0" if fail == "engine_pins" else "0.11.0")
    ctx = _ctx(rows)
    if fail == "prompts":
        ctx["prompts_sha256"] = "q" * 64
    if fail == "freeze":
        ctx.update(freeze_ok=False, freeze_why="state differs from the E16 freeze: ['code x']")
    if fail == "prompts_read_as_sent":
        ctx["prompts"]["prompts"]["qwen3b"]["N400"][rows[3]["case_id"]]["n_prompt_tokens"] = 99
    if fail == "run":
        st = json.loads((tmp_path / "status.json").read_text())
        st["stopped"] = "qwen3b"
        (tmp_path / "status.json").write_text(json.dumps(st))
    pub = H.readout(tmp_path, rows, ctx)
    saved = json.loads((tmp_path / "report.json").read_text())
    assert saved == json.loads(json.dumps(pub, default=float))
    assert saved["status"] == "machinery failed: not read" and not saved["machinery"]["pass"]
    assert not saved["machinery"]["checks"][fail]["pass"]
    assert [k for k, c in saved["machinery"]["checks"].items() if not c["pass"]] == [fail]
    assert _verdict_keys({k: v for k, v in saved.items() if k != "machinery"}) == []
    assert "opened only on the user's decision" in saved["sealed"]["note"]
    sealed = json.loads((tmp_path / H.SEALED).read_text())
    assert saved["sealed"]["sha256"] == H.sha_file(tmp_path / H.SEALED)
    assert sealed["primary"]["label"] == H.LABEL_PASS and sealed["read"] is False


def test_sealed_judge_check(tmp_path):
    """A judge manifest from other settings fails machinery 6 (sealed)."""
    rows = _rows()
    plan = _plan(rows, {"R80": 0.5, "N400": 0.1, "L400": 0.05}, {a: 1.0 for a in H.ARMS})
    _write_run(tmp_path, rows, plan)
    pub = H.readout(tmp_path, rows, _ctx(rows, judge_sha256="0" * 64))
    assert pub["status"] == "machinery failed: not read" and not pub["machinery"]["checks"]["judge"]["pass"]


def test_read_once(tmp_path):
    rows = _rows()
    plan = _plan(rows, {"R80": 0.5, "N400": 0.1, "L400": 0.05}, {a: 1.0 for a in H.ARMS})
    _write_run(tmp_path, rows, plan)
    r1 = H.readout(tmp_path, rows, _ctx(rows))
    with pytest.raises(SystemExit, match="read once"):
        H.readout(tmp_path, rows, _ctx(rows))
    r2 = H.readout(tmp_path, rows, _ctx(rows), again=True)
    assert r2["readouts"] == 2 and r2["primary"] == r1["primary"]


# ---------------------------------------------------------------------------------------------- judge path, quote

def test_judge_requests_equal_e14(tmp_path):
    """E16's requests are E14's (fa_e14_judge.items) on the same rows, arms and replies: same custom ids and params."""
    rows = _rows(6, 3)
    plan = _plan(rows, {"R80": 0.5, "N400": 0.0, "L400": 0.0}, {a: 1.0 for a in H.ARMS})
    rd = _write_run(tmp_path, rows, plan, judge=False, canary=None)    # fa_e14_judge.raw_files knows no canary arm
    ours = H.items(H.raw_files(tmp_path, rd), rd)
    theirs = FJ.items(FJ.raw_files(tmp_path))
    key = lambda it: (it["arm"], it["case_id"])                      # noqa: E731
    assert sorted((key(i), i["custom_id"], json.dumps(i["request"], sort_keys=True)) for i in ours) == \
        sorted((key(i), i["custom_id"], json.dumps(i["request"], sort_keys=True)) for i in theirs)
    man = H.build_requests(tmp_path, rd)
    assert man["settings_sha256"] == J.settings_sha() and man["n_items"] == 27
    assert H.check_fresh(tmp_path, rd)


def test_quote_from_e14():
    q = H.quote(700, hard_s=400)
    m = q["modal"]
    assert m["load_s"] == pytest.approx(66.65) and m["job_overhead_s"] == pytest.approx(38.1)
    assert m["generation_s"] == pytest.approx(700 * (8.7 / 750 + 13.1 / 750 + 15.1 / 750) + 10.0, abs=0.1)
    assert m["canary_generation_s"] == 10.0
    assert m["total_s"] < 400 and m["cap_usd"] == pytest.approx(400 * H.RATE_USD_S, abs=1e-3)
    j = q["judge"]
    assert j["n_requests_max"] == 2100 and 1.5 < j["expected_usd"] < 3.0
    assert set(j["per_arm_usd_per_record"]) == set(H.ARMS)


def test_runner_env_matches():
    env = H.run_env()
    assert env == {"E14_STAGE": "S67", "E14_GPU": "L40S", "E14_HARD_S": "400", "E14_MARGIN_S": "60",
                   "E14_PROMPTS": "runs/fa_e16/prompts_S67.json", "E14_MODELS": "qwen3b",
                   "E14_OUTREL": "runs/fa_e16/S67"}


# ---------------------------------------------------------------------------------------------- drift canary (GATE fix)

def test_canary_pick_deterministic_proportional():
    import numpy as np
    ids = H.canary_ids()
    assert ids == H.canary_ids() and len(ids) == 50 and ids == sorted(set(ids))
    w = {r["case_id"]: r for r in S.w_rows()}
    assert all(w[c]["set"] == "ANS" for c in ids)
    from collections import Counter
    ans = Counter(r["task"] for r in S.w_rows() if r["set"] == "ANS")
    assert ans == {"DE": 150, "RC": 150, "TU": 150}                  # equal mix: 16.67 each -> 17 / 17 / 16
    assert Counter(w[c]["task"] for c in ids) == {"DE": 17, "RC": 17, "TU": 16} == H.canary_alloc()
    rng = np.random.default_rng(1602)                                # the documented rule, recomputed by hand
    want = []
    for t, k in (("DE", 17), ("RC", 17), ("TU", 16)):
        pool = sorted(c for c, r in w.items() if r["set"] == "ANS" and r["task"] == t)
        want += [pool[i] for i in rng.choice(len(pool), k, replace=False)]
    assert ids == sorted(want)


def test_canary_agreement_on_matching_rows(tmp_path):
    _write_canary(tmp_path, "ok")
    r = H.canary_check(tmp_path, H.canary_ids())
    assert r["pass"] and r["agreement"] == 1.0 and r["n_matching"] == 50 and r["identical_text"] == 50
    _write_canary(tmp_path, "partial")
    r = H.canary_check(tmp_path, H.canary_ids())
    assert not r["pass"] and r["n_matching"] == 40 and r["agreement"] == 1.0 and r["why"] == "canary file incomplete"
    _write_canary(tmp_path, "bad")                                   # every reply an abstention
    r = H.canary_check(tmp_path, H.canary_ids())
    w = {x["case_id"]: x for x in S.w_rows()}
    e14_abst = sum(S.grade(w[c], _E14R80[c]["text"], False, _E14R80[c]["finish_reason"])["cls"] == "abstain"
                   for c in H.canary_ids())
    assert r["agreement"] == pytest.approx(e14_abst / 50) and r["agreement"] < 0.90 and not r["pass"]
    assert len(r["disagree"]) == 50 - e14_abst


@pytest.mark.parametrize("mode", ["bad", None, "partial"])
def test_canary_failure_seals(tmp_path, mode):
    """Agreement < 0.90, a missing or an incomplete canary file: machinery fails on the canary alone, sealed."""
    rows = _rows()
    plan = _plan(rows, {"R80": 0.5, "N400": 0.1, "L400": 0.05}, {a: 1.0 for a in H.ARMS})
    _write_run(tmp_path, rows, plan, canary=mode)
    pub = H.readout(tmp_path, rows, _ctx(rows))
    assert pub["status"] == "machinery failed: not read"
    assert [k for k, c in pub["machinery"]["checks"].items() if not c["pass"]] == ["drift_canary"]
    assert _verdict_keys({k: v for k, v in pub.items() if k != "machinery"}) == []
    sealed = json.loads((tmp_path / H.SEALED).read_text())
    assert sealed["primary"]["label"] == H.LABEL_PASS


def test_canary_excluded_from_judge_and_numbers(tmp_path):
    """The canary file is never judged and never enters the S67 rows, files, pairs or numbers."""
    rows = _rows()
    plan = _plan(rows, {"R80": 0.5, "N400": 0.1, "L400": 0.05}, {a: 1.0 for a in H.ARMS})
    rd = _write_run(tmp_path, rows, plan)
    assert (tmp_path / "qwen3b__R80_canary.jsonl").exists()
    raw = H.raw_files(tmp_path, rd)
    assert sorted(raw) == sorted(H.ARMS)
    man = json.loads((tmp_path / FJ.MANIFEST).read_text())
    assert man["n_items"] == 3 * len(rows) and {a for _, a, _, _ in man["items"]} == set(H.ARMS)
    ctexts = [json.dumps(json.loads(l)["text"])[1:-1] for l in
              (tmp_path / "qwen3b__R80_canary.jsonl").read_text().splitlines()]
    reqs = [json.dumps(r) for r in FJ.load_requests(tmp_path)]
    assert not any(t in r for t in ctexts for r in reqs)             # no canary reply reaches the judge
    rep = H.readout(tmp_path, rows, _ctx(rows))
    assert rep["status"] == "read" and rep["machinery"]["checks"]["drift_canary"]["pass"]
    assert set(rep["arms"]) == set(H.ARMS) and set(rep["counts"]["files"]) == set(H.ARMS)
    assert rep["counts"]["n_rows"] == len(rows) and rep["arms"]["R80"]["judge"]["n_rows"] == len(rows)
    assert rep["paired"]["judge"]["n"] == sum(r["set"] == "ANS" for r in rows)
