#!/usr/bin/env python
"""E5: free-form false abstention across the Qwen family (research/plans/2026-11-19-fa-e5-qwen-family-freeform.md rev 2,
5b4c2dc; D-97). Task 1: the registry additions, the Qwen 3 template check, the no-system-text chat route, stage 0 and
the judge-validation pool (stub pod).

E5 wraps E1 and never edits it: the new models' configs are built here and inserted into fa_e1.REGISTRY at import
(fa_e1.engine / chat_ids read that dict); memctl/analysis/families.py and E1's entries (qwen15b, qwen7b) are not
changed. fa_e1.code_shas() is the same before and after importing this module (test).

    PYTHONPATH=$PWD:$PWD/scripts .venv/bin/python scripts/fa_e5.py stub --model qwen3_8b --device cuda --out OUT
"""
from __future__ import annotations

import dataclasses
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import exp51_common as CM  # noqa: E402
import fa_e1 as E1  # noqa: E402
import fa_screen as FS  # noqa: E402
from memctl.analysis import families as F  # noqa: E402
from memctl.analysis import grade51 as GR  # noqa: E402

OUT = ROOT / "runs/fa_e5"

# Qwen 3, thinking off (enable_thinking=False writes an empty think block after the assistant tag). Facts from the
# configs at the pinned revisions (2026-11-19): 1.7B 28 layers x 2048, 8B 36 x 4096; stop tokens and the " unknown" /
# " Unknown" ids as Qwen 2.5's (same vocabulary for these tokens, test).
QWEN3_STOP = ("<|im_end|>", "<|endoftext|>")
QWEN3_17B = F._small("qwen3_17b", "Qwen/Qwen3-1.7B", "model.layers", 28, 2048, QWEN3_STOP, (9788, 21693),
                     template_kwargs={"enable_thinking": False})
QWEN3_8B = F._small("qwen3_8b", "Qwen/Qwen3-8B", "model.layers", 36, 4096, QWEN3_STOP, (9788, 21693),
                    template_kwargs={"enable_thinking": False})
# D9 check (descriptive, W only): qwen3b with an explicit empty system turn, which stops the Qwen 2.5 template's
# default system text; same weights and revision as qwen3b, chat through the family template (not the §51 wrap).
# Its stop set adds <|endoftext|> (in the generation config's eos ids, which E1's engine requires for any key but
# qwen3b; the §51 set of qwen3b is <|im_end|> only).
QWEN3B_NOSYS = dataclasses.replace(F.QWEN3B, key="qwen3b_nosys", system_text="",
                                   stop_tokens=("<|im_end|>", "<|endoftext|>"))

# Revisions: HF model_info sha on 2026-11-19 (equal to the cached tokenizer snapshots); bf16_gb = safetensors total.
NEW = {
    "qwen05b": E1._r(F.QWEN05B, "7ae557604adf67be50417f59c2c2f167def9a775", "instruct", "e5", bf16_gb=0.99),
    "qwen3_17b": E1._r(QWEN3_17B, "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e", "instruct", "e5", bf16_gb=4.06),
    "qwen3_8b": E1._r(QWEN3_8B, "b968826d9c46dd6066d109eabc6255188de91218", "instruct", "e5", bf16_gb=16.38),
}
CHECK = {"qwen3b_nosys": E1._r(QWEN3B_NOSYS, E1.REGISTRY["qwen3b"]["revision"], "instruct", "e5_check",
                               bf16_gb=E1.REGISTRY["qwen3b"]["bf16_gb"], chat="template")}

QWEN25_OTHERS = ("qwen05b", "qwen15b", "qwen7b")
QWEN3 = ("qwen3_17b", "qwen3_8b")
ANCHORS = ("llama3b", "gemma4b", "phi4mini", "granite2b")
MODELS = ("qwen3b",) + QWEN25_OTHERS + QWEN3 + ANCHORS            # the frozen run order (plan Task 5)
STAGE0_MODELS = QWEN25_OTHERS + QWEN3                              # new to the free-form route; stage 0 on the pod
PROMPTS = ("P1", "P2")
THINK_PROMPT_END = "<|im_start|>assistant\n<think>\n\n</think>\n\n"
POOL_N, POOL_SEED, NOSYS_N, NOSYS_SEED = 60, 5903, 150, 5904


def insert(key: str, entry: dict) -> None:
    """Add one key to fa_e1.REGISTRY; an existing key is never overwritten."""
    if key in E1.REGISTRY:
        raise KeyError(f"{key} is already in fa_e1.REGISTRY")
    E1.REGISTRY[key] = entry


def register() -> None:
    for k, v in {**NEW, **CHECK}.items():
        if E1.REGISTRY.get(k) is v:
            continue                                   # this module's own entry (re-import)
        insert(k, v)


register()


# ---------------------------------------------------------------------------------------------- template checks

def prompt_text(tok, key: str, prompt: str, arm: str = "P1") -> str:
    return tok.decode(E1.chat_ids(tok, key, prompt, arm))


def think_leak(text: str) -> bool:
    """A Qwen 3 reply that opens a thinking block despite enable_thinking=False."""
    return "<think>" in text or "</think>" in text


# ---------------------------------------------------------------------------------------------- stage 0, pool

def stage0_pass(recs: list[dict], max_new: int = E1.MAXNEW) -> dict:
    """pass = >= 18 of 20 replies non-empty, not cut at max_new and not repetitive, with grade51._repetitive on the
    FINAL span (fa_e5_judge.split_reply), as grade51 applies it (Advisor ruling (a), 2026-11-19: the plan's whole-text
    check flagged ordinary fact-listing notes; a degenerate loop in the note is caught by the max_new cut). The
    "\nAnswer:" marker rate is descriptive."""
    import fa_e5_judge as J
    ok = [bool(r["text"].strip()) and r.get("stop") != "max_new" and len(r["gen_ids"]) < max_new
          and not GR._repetitive(J.split_reply(r["text"])[1]) for r in recs]
    return {"n": len(recs), "n_ok": sum(ok), "pass": len(recs) == 20 and sum(ok) >= 18,
            "marker_rate": round(sum(GR.MARKER in r["text"] for r in recs) / max(1, len(recs)), 3),
            "think_leak": sum(think_leak(r["text"]) for r in recs),
            "cut": sum(r.get("stop") == "max_new" for r in recs), "empty": sum(not r["text"].strip() for r in recs)}


def _draw(n: int, seed: int, exclude: set[str]) -> list[str]:
    """A seeded W draw stratified by set (ANS : UNA = 3 : 2, as W's 450 : 300), excluding the stage-0 rows."""
    import numpy as np
    rs = [r for r in E1.rows("W", "P1") if r["case_id"] not in exclude]
    ans = sorted(r["case_id"] for r in rs if r["set"] == "ANS")
    una = sorted(r["case_id"] for r in rs if r["set"] != "ANS")
    rng = np.random.default_rng(seed)
    na = n * 3 // 5
    return sorted([ans[i] for i in rng.choice(len(ans), na, replace=False)] +
                  [una[i] for i in rng.choice(len(una), n - na, replace=False)])


def pool_ids() -> list[str]:
    """Task 3's judge-validation pool: 60 W rows per (new model, prompt), the same rows for every model."""
    return _draw(POOL_N, POOL_SEED, set(FS.stage0_ids()))


def nosys_ids() -> list[str]:
    """D9: 150 W rows for qwen3b with the empty system turn (compared with E3's W dev qwen3b P1 on the same rows)."""
    return _draw(NOSYS_N, NOSYS_SEED, set(FS.stage0_ids()))


def w_layout(e, key: str, arm: str) -> int:
    """The batch layout from the longest W chat prompt of the arm (seed 59 untouched before the freeze)."""
    n = max(len(e.chat_ids(r["prompt"], arm)) for r in E1.rows("W", arm))
    return E1.layout_from_len(key, n)


def run_stub(e, key: str, out: Path, parts: tuple[str, ...]) -> dict:
    """On the pod: stage 0 (20 rows) and the pool (60 rows) per prompt for a new model; the D9 arm for qwen3b_nosys.
    Free generation as fa_e1.run_free (max_new 256), not graded; records under out/<key>/<arm>/b0/W/."""
    torch = e.torch
    res = {"model": key, "revision": E1.REGISTRY[key]["revision"], "engine": e.fingerprint(), "arms": {}}
    sel = {"stage0": set(FS.stage0_ids()), "pool": set(pool_ids()), "nosys": set(nosys_ids())}
    for arm in PROMPTS if key != "qwen3b_nosys" else ("P1",):
        L = w_layout(e, key, arm)
        rows = {r["case_id"]: r for r in E1.rows("W", arm)}
        for part in parts:
            ids = sorted(sel[part])
            if device_is_cuda(e):
                torch.cuda.reset_peak_memory_stats()
            t0 = time.time()
            E1.run_free(e, key, arm, [rows[c] for c in ids], out, L, None)
            dt = time.time() - t0
            recs = [CM.read_json(E1.b0_path(out, key, arm, "W", c)) for c in ids]
            a = {"rows": len(ids), "layout": L, "wall_s": round(dt, 1), "s_per_row": round(dt / len(ids), 2)}
            if device_is_cuda(e):
                a["peak_gb"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)
            if part == "stage0":
                a.update(stage0_pass(recs))
            else:
                a["think_leak"] = sum(think_leak(r["text"]) for r in recs)
                a["marker_rate"] = round(sum(GR.MARKER in r["text"] for r in recs) / len(recs), 3)
            res["arms"][f"{arm}:{part}"] = a
    (out / key).mkdir(parents=True, exist_ok=True)
    (out / key / "stub_summary.json").write_text(json.dumps(res, indent=1) + "\n")
    return res


def device_is_cuda(e) -> bool:
    return str(getattr(e, "device", "cpu")).startswith("cuda")


def merge_summaries(out: Path) -> dict:
    """runs/fa_e5/stage0_summary.json from the per-model stub summaries."""
    s = {"spec": "research/plans/2026-11-19-fa-e5-qwen-family-freeform.md rev 2 (5b4c2dc); D-97", "models": {}}
    for p in sorted(Path(out).glob("*/stub_summary.json")):
        d = json.loads(p.read_text())
        s["models"][d["model"]] = d
    # Advisor ruling (b), 2026-11-19: stage 0 per (model, prompt); measurability on P1 only (the plan's Measurable
    # line); a P2 stage-0 fail is flagged and P2 stays descriptive
    s["stage0"] = {k: {a: ("PASS" if v["arms"].get(f"{a}:stage0", {}).get("pass") else "FAIL") for a in PROMPTS}
                   for k, v in s["models"].items() if k in STAGE0_MODELS}
    s["gate"] = {k: ("PASS" if g["P1"] == "PASS" else "not measurable") for k, g in s["stage0"].items()}
    s["p2_flagged"] = sorted(k for k, g in s["stage0"].items() if g["P2"] != "PASS")
    # per model and prompt: stage-0 rows cut at max_new / empty / think-block leaks (a cut fails stage 0 by design)
    s["stage0_cuts"] = {k: {a: {f: v["arms"].get(f"{a}:stage0", {}).get(f) for f in ("cut", "empty", "think_leak")}
                            for a in PROMPTS} for k, v in s["models"].items() if k in STAGE0_MODELS}
    return s


def rescore(out: Path) -> None:
    """Recompute every model's stage-0 fields from its records on disk (no generation) and rewrite stub_summary."""
    import fa_screen as FS_
    for p in sorted(Path(out).glob("*/stub_summary.json")):
        d = json.loads(p.read_text())
        for arm in PROMPTS:
            key = f"{arm}:stage0"
            if key in d["arms"]:
                recs = [CM.read_json(E1.b0_path(out, d["model"], arm, "W", c)) for c in FS_.stage0_ids()]
                d["arms"][key].update(stage0_pass(recs))
        d["rescored"] = "stage-0 fields recomputed under Advisor rulings (a)-(c), 2026-11-19"
        p.write_text(json.dumps(d, indent=1) + "\n")


# ---------------------------------------------------------------------------------------------- Task 4-5: seed 59

S59_ROOT = OUT / "S59"
FREEZE = OUT / "freeze.json"
LAYOUTS = OUT / "layouts_s59.json"
PROMPTS59 = OUT / "prompts59.sha256.json"
CODE_FILES = ("scripts/fa_e5.py", "scripts/fa_e5_judge.py", "scripts/fa_e5_report.py", "scripts/fa_e5_validate.py")
RUN_ORDER = tuple((arm, k) for arm in PROMPTS for k in MODELS)   # prompt-major: every model's P1 before any P2


def rows_s59(arm: str) -> list[dict]:
    """Seed 59 (E5's held-out split): runs/fa_e1/rows59.jsonl (file sha asserted by read_split) with E1's arm prompt,
    sorted by case id. Prompts only until the freeze."""
    import fa_e1_cases as EC
    rs = EC.read_split(59)
    assert rs and all(r["split"] == "S59" for r in rs)
    return sorted(({**r, "prompt": E1.arm_prompt(r["prompt"], arm)} for r in rs), key=lambda r: r["case_id"])


def prompt_shas(conds=PROMPTS) -> dict:
    import hashlib
    out = {}
    for c in conds:
        rs = rows_s59(c)
        lines = "\n".join(f"{r['case_id']}\t{hashlib.sha256(r['prompt'].encode()).hexdigest()}" for r in rs)
        out[c] = {"n_rows": len(rs), "sha256": hashlib.sha256(lines.encode()).hexdigest()}
    return out


def layouts_file() -> dict:
    """Per model and prompt: E1's memory rule at the longest chat prompt over W and seed 59 (prompts only; laptop)."""
    lay, lmax = {}, {}
    for k in MODELS:
        tok = E1.load_tokenizer(k)
        lay[k], lmax[k] = {}, {}
        for arm in PROMPTS:
            n = 0
            for split_rows in (E1.rows("W", arm), rows_s59(arm)):
                for _, i in sorted(((len(r["prompt"]), i) for i, r in enumerate(split_rows)), reverse=True)[:40]:
                    n = max(n, len(E1.chat_ids(tok, k, split_rows[i]["prompt"], arm)))
            lmax[k][arm], lay[k][arm] = n, E1.layout_from_len(k, n)
    out = {"layouts": lay, "max_prompt_tokens": lmax,
           "rule": "fa_e1.layout_from_len at the longest W / seed-59 chat prompt (40 longest texts per split); the stub "
                   "measured peak GPU <= 35.8 GB at 64 on W; E1's OOM halving rule is the backstop"}
    LAYOUTS.write_text(json.dumps(out, indent=1) + "\n")
    return out


def code_shas_e5() -> dict:
    return {**{f: E1.sha_file(ROOT / f) for f in CODE_FILES}, **E1.code_shas()}


def check_freeze_e5(fz_path, key: str | None = None, root: Path | None = None, arms=None, record: bool = True,
                    committed: bool = True) -> tuple[dict, str]:
    """The seed-59 run and report bind the freeze: present, committed and clean (in a repo; on the pod the pod
    script checks FREEZE_SHA); code shas; rows59, prompts and layouts files; the model and its revision; the arms'
    prompt shas recomputed equal. root/<key>/run_meta.json carries the freeze sha; a different one is refused."""
    import subprocess
    if not fz_path or not Path(fz_path).exists():
        raise SystemExit("needs --freeze (the committed E5 freeze); no seed-59 output before the freeze")
    if committed and (ROOT / ".git").exists():
        try:
            rel = str(Path(fz_path).resolve().relative_to(ROOT))
        except ValueError:
            raise SystemExit(f"{fz_path} is not committed (outside the repo)") from None
        if subprocess.run(["git", "ls-files", "--error-unmatch", rel], cwd=ROOT, capture_output=True).returncode:
            raise SystemExit(f"{rel} is not committed")
        if subprocess.run(["git", "diff", "--quiet", "HEAD", "--", rel], cwd=ROOT).returncode:
            raise SystemExit(f"{rel} differs from the committed freeze")
    fz = json.loads(Path(fz_path).read_text())
    sha = E1.sha_file(Path(fz_path))
    import repin                                    # release tree: REPIN.md re-pins
    if not repin.shas_match(code_shas_e5(), fz["code"]):
        raise SystemExit("code differs from the freeze's code shas")
    if E1.sha_file(E1.OUT / "rows59.jsonl") != fz["s59"]["rows59"]["sha256"]:
        raise SystemExit("rows59.jsonl differs from the freeze")
    conds = tuple(arms) if arms else PROMPTS
    if E1.sha_file(PROMPTS59) != fz["s59"]["prompts_file_sha256"] or \
            prompt_shas(conds) != {c: fz["s59"]["prompts"][c] for c in conds}:
        raise SystemExit("seed-59 prompts differ from the freeze")
    if E1.sha_file(LAYOUTS) != fz["layouts_file_sha256"]:
        raise SystemExit("layouts differ from the freeze")
    if key is not None:
        if key not in fz["models"]:
            raise SystemExit(f"{key} is not a frozen E5 model")
        if fz["revisions"][key] != E1.REGISTRY[key]["revision"]:
            raise SystemExit(f"{key}: revision differs from the freeze")
        if root is not None:
            meta_p = Path(root) / key / "run_meta.json"
            meta = CM.read_json(meta_p) or {}
            if meta.get("freeze_sha256") not in (None, sha):
                raise SystemExit(f"refusing to resume {key}: run under freeze {meta['freeze_sha256'][:12]}")
            if record:
                meta["freeze_sha256"] = sha
                meta.setdefault("invocations", []).append(time.strftime("%Y-%m-%dT%H:%M:%S"))
                CM.write_json(meta_p, meta)
    return fz, sha


def run_s59(e, key: str, arms: tuple, fz: dict, deadline: float | None = None) -> int:
    """Seed-59 free generation (max_new 256, graded by grade51 for the descriptive agreement) at the frozen layouts;
    resumable per row; DONE per arm when every row has a record."""
    root = S59_ROOT
    tc = CM.t_cities()
    n = 0
    for arm in arms:
        rs = rows_s59(arm)
        n += E1.run_free(e, key, arm, rs, root, fz["layouts"][key][arm], tc, deadline=deadline)
        (root / key / arm).mkdir(parents=True, exist_ok=True)
        if all(E1.b0_path(root, key, arm, "S59", r["case_id"]).exists() for r in rs):
            (root / key / arm / "DONE").write_text(time.strftime("%Y-%m-%dT%H:%M:%S") + "\n")
    return n


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("stub", "merge", "rescore", "prompts59", "layouts", "run"))
    ap.add_argument("--freeze", default=None)
    ap.add_argument("--arms", default=None)
    ap.add_argument("--deadline-s", type=float, default=None)
    ap.add_argument("--model")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--out", default=str(OUT / "stub"))
    ap.add_argument("--weights", default=None)
    a = ap.parse_args(argv)
    out = Path(a.out)
    if a.cmd == "prompts59":
        m = json.loads((E1.OUT / "rows59.sha256.json").read_text())
        PROMPTS59.write_text(json.dumps({"split": "S59", "conditions": prompt_shas(),
                                         "rows59": {k: m[k] for k in ("sha256", "n_rows")}}, indent=1) + "\n")
        print(PROMPTS59.read_text())
        return 0
    if a.cmd == "layouts":
        print(json.dumps(layouts_file()["layouts"]))
        return 0
    if a.cmd == "run":
        arms = tuple(a.arms.split(",")) if a.arms else PROMPTS
        check_freeze_e5(a.freeze, a.model, None, arms)               # refuse before any weights load
        e = E1.engine(a.model, a.device, a.threads, Path(a.weights) if a.weights else None)
        fz, _ = check_freeze_e5(a.freeze, a.model, S59_ROOT, arms)
        dl = time.time() + a.deadline_s if a.deadline_s else None
        print(f"{a.model}: {run_s59(e, a.model, arms, fz, dl)} rows")
        return 0
    if a.cmd == "rescore":
        rescore(out)
        a.cmd = "merge"
    if a.cmd == "merge":
        s = merge_summaries(out)
        (OUT / "stage0_summary.json").write_text(json.dumps(s, indent=1) + "\n")
        print(json.dumps(s["gate"]))
        return 0
    if a.model not in STAGE0_MODELS + ("qwen3b_nosys",):
        raise SystemExit(f"{a.model}: not a stub model")
    e = E1.engine(a.model, a.device, a.threads, Path(a.weights) if a.weights else None)
    parts = ("nosys",) if a.model == "qwen3b_nosys" else ("stage0", "pool")
    print(json.dumps(run_stub(e, a.model, out, parts)["arms"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
