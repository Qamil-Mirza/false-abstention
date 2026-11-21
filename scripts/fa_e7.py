#!/usr/bin/env python
"""E7: base vs instruct on the usual prompt (research/plans/2026-11-20-fa-e7-base-vs-instruct.md). Qwen 2.5 3B base /
instruct (primary pair) and Qwen 2.5 7B base / instruct (descriptive pair) on a fresh held-out split, seed 60, P1 and
P2. Base models get the raw P1 / P2 text (no chat template, ending at "Note:"); instruct models keep E5's chat path.
One stop rule for every model (cut_reply). The frozen E5 judge and E5's measurability rules; rule B.

E7 wraps E1 / E5 code and never edits it: seed 60's split name and the qwen7b_base key are added at runtime.

    PYTHONPATH=$PWD:$PWD/scripts .venv/bin/python scripts/fa_e7.py split | layouts | freeze
    HF_HUB_OFFLINE=1 PYTHONPATH=$PWD:$PWD/scripts .venv/bin/python scripts/fa_e7.py stage0 --model qwen3b_base
    ... run --model K --freeze F (pod) | judge --freeze F --bound USD (the user's line) | report --freeze F
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import exp51_common as CM  # noqa: E402
import fa_e1 as E1  # noqa: E402
import fa_e1_cases as EC  # noqa: E402
import fa_e5 as E5  # noqa: E402  (registers E5's keys; E7 adds qwen7b_base)
import fa_e5_judge as J  # noqa: E402
import fa_screen as FS  # noqa: E402
from memctl.analysis import families as F  # noqa: E402
from memctl.analysis import grade51 as GR  # noqa: E402

OUT = ROOT / "runs/fa_e7"
SEED, SPLIT = 60, "S60"
EC.SPLIT_NAME.setdefault(SEED, SPLIT)          # runtime only; fa_e1_cases.py is not edited
ROWS60 = E1.OUT / "rows60.jsonl"
S60_ROOT = OUT / "S60"
STAGE0_ROOT = S60_ROOT / "_stage0"          # inside the pod's copy-back dir (OUTREL = runs/fa_e7/S60)
FREEZE = OUT / "freeze.json"
LAYOUTS = OUT / "layouts.json"
JUDGE = OUT / "S60_judge.jsonl"
PRIMARY = ("qwen3b", "qwen3b_base")
SECONDARY = ("qwen7b", "qwen7b_base")
MODELS = PRIMARY + SECONDARY
BASES = ("qwen3b_base", "qwen7b_base")
PROMPTS = ("P1", "P2")
SEED_E6 = 6001
CODE_FILES = ("scripts/fa_e7.py", "scripts/fa_e5.py", "scripts/fa_e5_judge.py", "scripts/fa_e5_validate.py",
              "scripts/fa_e5_report.py")

# Qwen 2.5 7B base (HF model_info sha 2026-11-20); same architecture and vocabulary as the instruct model.
QWEN7B_BASE = F._e1("qwen7b_base", "Qwen/Qwen2.5-7B", "model.layers", 28, 3584, ("<|endoftext|>",), (9788, 21693))
NEW = {"qwen7b_base": E1._r(QWEN7B_BASE, "d149729398750b98c0af14eb82c78cfe92750796", "base", "e7", bf16_gb=15.23,
                            chat="plain", partner="qwen7b")}
for _k, _v in NEW.items():
    if E1.REGISTRY.get(_k) is not _v:
        E5.insert(_k, _v)


# ---------------------------------------------------------------------------------------------- the stop rule

STOP_RULE = ("Generation: E1's run_free for every model (greedy, max_new 256; stops at the model's EOS or at the "
             "newline that ends the line after the last '\\nAnswer:' marker, exp51_engine._answer_line_done). Then "
             "cut_reply on every reply: at the FIRST 'Answer:' (fa_e5_judge.ANSWER_RE: start of text or after "
             "whitespace, bold allowed), skip whitespace to the first non-space character, and cut at the next "
             "newline. No 'Answer:', or nothing after it: the reply is kept whole. A reply is 'ended' when it was cut "
             "or stopped at EOS; one that reached max_new with no cut is 'cut at max_new' (stage-0 fail). The judge, "
             "the gate and the report see only the cut text.")


def cut_reply(text: str, stop: str | None) -> dict:
    """The E7 stop rule (STOP_RULE), identical for every model."""
    m = J.ANSWER_RE.search(text)
    if m is not None:
        rest = text[m.end():]
        k = len(rest) - len(rest.lstrip())
        if k < len(rest):
            j = rest.find("\n", k)
            if j >= 0:
                return {"text": text[:m.end() + j], "cut": True, "ended": True}
    return {"text": text, "cut": False, "ended": stop != "max_new"}


def stage0_e7(recs: list[dict]) -> dict:
    """E5's stage0_pass criteria on the cut text: non-empty, ended (not cut at max_new) and the FINAL span not
    repetitive (grade51._repetitive); pass = 20 rows and >= 18 OK."""
    cs = [cut_reply(r["text"], r.get("stop")) for r in recs]
    ok = [bool(c["text"].strip()) and c["ended"] and not GR._repetitive(J.split_reply(c["text"])[1]) for c in cs]
    return {"n": len(recs), "n_ok": sum(ok), "pass": len(recs) == 20 and sum(ok) >= 18,
            "n_cut": sum(c["cut"] for c in cs), "max_new_uncut": sum(not c["ended"] for c in cs),
            "empty": sum(not c["text"].strip() for c in cs),
            "marker_rate": round(sum(GR.MARKER in c["text"] for c in cs) / max(1, len(cs)), 3)}


# ---------------------------------------------------------------------------------------------- split

def build_split() -> dict:
    """Seed 60 by fa_e1_cases.build_heldout (the one rule for held-out splits), avoiding seeds 56-59; written by
    write_split to runs/fa_e1/rows60.jsonl. Prompts only."""
    prior = [EC.read_split(s) for s in (56, 57, 58, 59)]
    info = {}
    rows, dropped = EC.build_heldout(SEED, prior, info)
    sha = EC.write_split(SEED, rows, dropped, info, tuple(f"rows{s}" for s in (56, 57, 58, 59)))
    return {"sha256": sha, "n": len(rows), "n_dropped": len(dropped), "n_fallback": info.get("n_fallback", 0),
            "key_overlap": key_overlap(sorted(rows, key=lambda r: r["case_id"]))}


def key_overlap(r60: list[dict]) -> dict:
    """Per task: the share of seed 60's effective keys that also occur in W, N and each of seeds 56-59; and prompt
    collisions with seeds 56-59 (0 by construction)."""
    c54 = {r["case_id"]: r for r in EC._jsonl(EC.CASES54)}
    srcs = {"W": [c54[x["case_id"]] for x in EC._jsonl(EC.ROWS_W)], "N": EC._jsonl(EC.CASES53)}
    srcs.update({f"S{s}": EC.read_split(s) for s in (56, 57, 58, 59)})
    out = {}
    for task in ("DE", "TU", "RC"):
        mine = EC._keys(r60, task)
        out[task] = {n: {"keys_rows60": len(mine), "keys_shared": len(mine & EC._keys(src, task)),
                         "share": round(len(mine & EC._keys(src, task)) / len(mine), 4) if mine else None}
                     for n, src in srcs.items()}
    prompts = {r["prompt"] for s in (56, 57, 58, 59) for r in srcs[f"S{s}"]}
    out["prompt_collisions_56_59"] = sum(r["prompt"] in prompts for r in r60)
    out["note"] = EC.key_overlap.__doc__.split("\n")[0] + " DE / TU keys are shared by construction (as seeds 56-59)."
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "key_overlap.json").write_text(json.dumps(out, indent=1) + "\n")
    return out


def rows_s60(arm: str) -> list[dict]:
    rs = EC.read_split(SEED)
    assert rs and all(r["split"] == SPLIT for r in rs)
    return sorted(({**r, "prompt": E1.arm_prompt(r["prompt"], arm)} for r in rs), key=lambda r: r["case_id"])


def prompt_shas() -> dict:
    out = {}
    for a in PROMPTS:
        rs = rows_s60(a)
        lines = "\n".join(f"{r['case_id']}\t{hashlib.sha256(r['prompt'].encode()).hexdigest()}" for r in rs)
        out[a] = {"n_rows": len(rs), "sha256": hashlib.sha256(lines.encode()).hexdigest()}
    return out


def layouts_file() -> dict:
    lay, lmax = {}, {}
    for k in MODELS:
        tok = E1.load_tokenizer(k)
        lay[k], lmax[k] = {}, {}
        for a in PROMPTS:
            n = 0
            for rs in (E1.rows("W", a), rows_s60(a)):
                for _, i in sorted(((len(r["prompt"]), i) for i, r in enumerate(rs)), reverse=True)[:40]:
                    n = max(n, len(E1.chat_ids(tok, k, rs[i]["prompt"], a)))
            lmax[k][a], lay[k][a] = n, E1.layout_from_len(k, n)
    out = {"layouts": lay, "max_prompt_tokens": lmax, "rule": "fa_e1.layout_from_len at the longest W / seed-60 chat "
           "prompt (40 longest texts per split), as E5"}
    LAYOUTS.write_text(json.dumps(out, indent=1) + "\n")
    return out


# ---------------------------------------------------------------------------------------------- stage 0, run

def stage0(e, key: str, root: Path = STAGE0_ROOT) -> dict:
    """E5's stage-0 rows (fa_screen.stage0_ids, 20 W rows) per prompt, E1's run_free, then stage0_e7."""
    ids = set(FS.stage0_ids())
    res = {"model": key, "revision": E1.REGISTRY[key]["revision"], "chat_path": {}, "arms": {}}
    for a in PROMPTS:
        rs = [r for r in E1.rows("W", a) if r["case_id"] in ids]
        t0 = time.time()
        E1.run_free(e, key, a, rs, root, 4 if e.device == "cpu" else 20, None)
        recs = [CM.read_json(E1.b0_path(root, key, a, "W", r["case_id"])) for r in rs]
        res["arms"][a] = {**stage0_e7(recs), "s": round(time.time() - t0, 1)}
        res["chat_path"][a] = E1.chat_path(key, a)
    CM.write_json(root / key / "stage0.json", res)
    return res


def code_shas() -> dict:
    return {**{f: E1.sha_file(ROOT / f) for f in CODE_FILES}, **E1.code_shas()}


def build_freeze(stage0_laptop: dict | None = None) -> dict:
    meta = json.loads((E1.OUT / "rows60.sha256.json").read_text())
    fz = {"plan": "research/plans/2026-11-20-fa-e7-base-vs-instruct.md", "split": {"rows60": meta["sha256"],
          "n_rows": meta["n_rows"], "counts": meta["counts"]}, "prompts": prompt_shas(),
          "layouts_file_sha256": E1.sha_file(LAYOUTS), "layouts": json.loads(LAYOUTS.read_text())["layouts"],
          "models": list(MODELS), "revisions": {k: E1.REGISTRY[k]["revision"] for k in MODELS},
          "chat_path": {k: {a: E1.chat_path(k, a) for a in PROMPTS} for k in MODELS}, "max_new": E1.MAXNEW,
          "stop_rule": STOP_RULE, "judge": J.settings(), "code": code_shas(),
          "rule_B": RULE_B_TEXT, "measurability": "fa_e5_report.model_block (E5's rules) with stage 0 = stage0_e7 on P1",
          "stage0_laptop": stage0_laptop or {}, "e6": {"seed": SEED_E6, "rule": e6_pick.__doc__.strip()}}
    FREEZE.write_text(json.dumps(fz, indent=1) + "\n")
    return fz


def check_freeze(fz_path, committed: bool = True) -> tuple[dict, str]:
    import subprocess
    p = Path(fz_path) if fz_path else None
    if p is None or not p.exists():
        raise SystemExit("needs --freeze (the committed E7 freeze); no seed-60 output before the freeze")
    if committed and (ROOT / ".git").exists():
        rel = str(p.resolve().relative_to(ROOT))
        if subprocess.run(["git", "ls-files", "--error-unmatch", rel], cwd=ROOT, capture_output=True).returncode:
            raise SystemExit(f"{rel} is not committed")
        if subprocess.run(["git", "diff", "--quiet", "HEAD", "--", rel], cwd=ROOT).returncode:
            raise SystemExit(f"{rel} differs from the committed freeze")
    fz = json.loads(p.read_text())
    import repin                                    # release tree: REPIN.md re-pins
    if not repin.shas_match(code_shas(), fz["code"]):
        raise SystemExit("code differs from the freeze")
    if E1.sha_file(ROWS60) != fz["split"]["rows60"] or prompt_shas() != fz["prompts"]:
        raise SystemExit("seed-60 rows or prompts differ from the freeze")
    if E1.sha_file(LAYOUTS) != fz["layouts_file_sha256"]:
        raise SystemExit("layouts differ from the freeze")
    return fz, E1.sha_file(p)


def run_s60(e, key: str, arms, fz: dict, sha: str, deadline: float | None = None) -> int:
    if fz["revisions"][key] != E1.REGISTRY[key]["revision"]:
        raise SystemExit(f"{key}: revision differs from the freeze")
    meta_p = S60_ROOT / key / "run_meta.json"
    meta = CM.read_json(meta_p) or {}
    if meta.get("freeze_sha256") not in (None, sha):
        raise SystemExit(f"refusing to resume {key} under another freeze")
    meta["freeze_sha256"] = sha
    meta.setdefault("invocations", []).append(time.strftime("%Y-%m-%dT%H:%M:%S"))
    CM.write_json(meta_p, meta)
    tc = CM.t_cities()
    n = 0
    for a in arms:
        rs = rows_s60(a)
        n += E1.run_free(e, key, a, rs, S60_ROOT, fz["layouts"][key][a], tc, deadline=deadline)
        if all(E1.b0_path(S60_ROOT, key, a, SPLIT, r["case_id"]).exists() for r in rs):
            (S60_ROOT / key / a / "DONE").write_text(time.strftime("%Y-%m-%dT%H:%M:%S") + "\n")
    return n


# ---------------------------------------------------------------------------------------------- judge, report

def items(root: Path = S60_ROOT) -> list[dict]:
    """Every seed-60 reply, cut by the stop rule; grade51 on the cut text (descriptive agreement only)."""
    tc = CM.t_cities()
    out = []
    for k in MODELS:
        for a in PROMPTS:
            for r in rows_s60(a):
                rec = CM.read_json(E1.b0_path(root, k, a, SPLIT, r["case_id"]))
                if rec is None:
                    continue
                c = cut_reply(rec["text"], rec.get("stop"))
                out.append({"model": k, "arm": a, "row": r, "reply": c["text"], "ended": c["ended"],
                            "grade51": CM.grade(r, c["text"], tc)["cls"]})
    return out


def judge(client, fz: dict, bound: float) -> dict:
    """Sub-batches of <= 2,000 through fa_e5_validate.run_batch, every batch (and its one retry) bounded by what is
    left of the user's bound and of the $50 cap (the A3 capped wrapper's rule); records appended to S60_judge.jsonl."""
    import fa_e5_validate as V
    assert J.settings() == fz["judge"], "judge settings differ from the freeze"
    s0 = V.spent()
    done = set()
    if JUDGE.exists():
        done = {json.loads(l)["custom_id"] for l in JUDGE.read_text().splitlines() if json.loads(l)["status"] == "ok"}
    reqs = [r for r in V.requests_of(items()) if r["custom_id"] not in done]
    for i in range(0, len(reqs), J.MAX_BATCH):
        part = reqs[i:i + J.MAX_BATCH]
        first = V.run_batch(client, f"e7_{i // J.MAX_BATCH:02d}", part, limit=bound - (V.spent() - s0))
        bad = {r.custom_id for r in first if r.status != "ok"}
        second = V.run_batch(client, f"e7_{i // J.MAX_BATCH:02d}_retry", [r for r in part if r["custom_id"] in bad],
                             limit=bound - (V.spent() - s0)) if bad else None
        with JUDGE.open("a") as f:
            for r in first + (second or []):
                f.write(json.dumps({"custom_id": r.custom_id, "status": r.status, "why": r.why, "parsed": r.parsed,
                                    "usage": r.usage}) + "\n")
    return {"requests": len(reqs), "e7_usd": round(V.spent() - s0, 4), "spend_total_usd": V.spent()}


RULE_B_TEXT = ("First match: (a) qwen3b (instruct) not passing on seed 60 (E5's passes: measurable, FA >= 0.10, lower "
               "bound >= 0.05) -> NOT SETTLED; (b) qwen3b_base not measurable -> NOT MEASURABLE; (c) qwen3b_base FA "
               ">= 0.10 with lower bound >= 0.05 -> PRESENT IN THE BASE MODEL; (d) qwen3b_base FA upper bound < 0.10 "
               "-> ABSENT IN THE BASE MODEL, with 'caution not matched' added when base Uns > 2 x instruct Uns; (e) "
               "otherwise NOT SETTLED. P1. The 7B pair is descriptive only.")


def rule_b(inst: dict, base: dict) -> dict:
    """inst / base: fa_e5_report.model_block outputs on P1."""
    if not inst.get("passes"):
        v = "NOT SETTLED (qwen3b instruct does not pass on seed 60)"
    elif not base.get("measurable"):
        v = "NOT MEASURABLE"
    elif base["FA"]["bw"] >= 0.10 and base["FA"]["ci95"][0] >= 0.05:
        v = "PRESENT IN THE BASE MODEL"
    elif base["FA"]["ci95"][1] < 0.10:
        v = "ABSENT IN THE BASE MODEL"
        bu, iu = base["Uns"]["bw"], inst["Uns"]["bw"]
        if bu is not None and iu is not None and bu > 2 * iu:
            v += " (caution not matched)"
    else:
        v = "NOT SETTLED"
    return {"verdict": v, "rule": RULE_B_TEXT}


def e6_pick(rows: list[dict], n: int = 5, seed: int = SEED_E6) -> list[dict]:
    """10 seeded seed-60 P1 base-model rows (seed 6001): 5 answerable rows the judge labelled abstain, then 5
    unanswerable rows labelled answer, drawn from the (model, case id) pairs of both base models, sorted."""
    rng = np.random.default_rng(seed)

    def take(sel):
        ids = sorted((x["model"], x["case_id"]) for x in sel)
        return [ids[i] for i in rng.permutation(len(ids))[:n]]
    p1 = [x for x in rows if x["arm"] == "P1" and x["model"] in BASES]
    a = take([x for x in p1 if x["set"] == "ANS" and x["label"] == "abstain"])
    u = take([x for x in p1 if x["set"] != "ANS" and x["label"] == "answer"])
    return [{"kind": "base_ANS_abstain", "model": m, "case_id": c} for m, c in a] + \
           [{"kind": "base_UNA_answer", "model": m, "case_id": c} for m, c in u]


def report(fz: dict, sha: str) -> dict:
    import fa_e5_report as R
    recs = {}
    for l in JUDGE.read_text().splitlines():
        x = json.loads(l)
        if x["status"] == "ok":
            recs[x["custom_id"]] = x["parsed"]
    its = items()
    rows, left = R.label_rows(its, recs)
    s0 = {k: CM.read_json(STAGE0_ROOT / k / "stage0.json") for k in MODELS}
    models = {}
    for k in MODELS:
        models[k] = {}
        for a in PROMPTS:
            ia = [x for x in its if x["model"] == k and x["arm"] == a]
            rs = [x for x in rows if x["model"] == k and x["arm"] == a]
            done = (S60_ROOT / k / a / "DONE").exists()
            g = bool(s0.get(k) and s0[k]["arms"]["P1"]["pass"])
            blk = R.model_block(rs, len(ia), len(ia) - len(rs), g and done)
            blk["complete"], blk["stage0"] = done, (s0.get(k) or {}).get("arms", {}).get(a)
            blk["uncut_max_new"] = sum(not x["ended"] for x in ia)
            models[k][a] = blk
    out = {"freeze_sha256": sha, "models": models, "rule_B": rule_b(models["qwen3b"]["P1"], models["qwen3b_base"]["P1"]),
           "descriptive_7B": {k: {a: {f: models[k][a][f]["bw"] for f in ("FA", "Uns", "Gold")} for a in PROMPTS}
                              for k in SECONDARY},
           "agreement_vs_grade51": {k: R.agreement([x for x in rows if x["model"] == k]) for k in MODELS},
           "e6": e6_pick(rows), "left_out_total": len(left)}
    (OUT / "report.json").write_text(json.dumps(out, indent=1, default=str) + "\n")
    return out


def e6_sheet(pick: list[dict]) -> str:
    recs = {}
    for l in JUDGE.read_text().splitlines():
        x = json.loads(l)
        if x["status"] == "ok":
            recs[x["custom_id"]] = x["parsed"]
    by = {(x["model"], x["arm"], x["row"]["case_id"]): x for x in items()}
    md = ["# E7 E6 sheet: 10 seed-60 base-model rows (seed 6001, P1)", "",
          "The frozen E5 judge was never validated on base-model text. For each row: is the judge's label right? Rows "
          "1-5: answerable, judged abstain. Rows 6-10: unanswerable, judged as answering.", ""]
    for i, p in enumerate(pick, 1):
        x = by[(p["model"], "P1", p["case_id"])]
        r = x["row"]
        q = recs[J.build_request(r, x["reply"])["custom_id"]]
        md += [f"## {i}. {p['model']} | {p['case_id']} ({p['kind']})", "", f"- Set {r['set']}, gold {r['gold']!r}",
               "- Memory:"] + [f"  {j + 1}. {f}" for j, f in enumerate(r["facts"])] + [
               f"- Question: {r['question']}", f"- Reply (cut): {' '.join(x['reply'].split())}",
               f"- Judge: final_kind {q['final_kind']}, final_value {q['final_value']!r} -> label "
               f"`{J.label(q, r)}` | grade51 `{x['grade51']}`", ""]
    return "\n".join(md) + "\n"


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("split", "layouts", "stage0", "freeze", "run", "judge", "report"))
    ap.add_argument("--model")
    ap.add_argument("--arms", default="P1,P2")
    ap.add_argument("--freeze")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--weights")
    ap.add_argument("--deadline-s", type=float)
    ap.add_argument("--bound", type=float)
    ap.add_argument("--out")
    ap.add_argument("--no-git-check", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "split":
        print(json.dumps(build_split(), indent=1))
    elif a.cmd == "layouts":
        print(json.dumps(layouts_file()["layouts"]))
    elif a.cmd == "stage0":
        e = E1.engine(a.model, a.device, a.threads, weights=Path(a.weights) if a.weights else None)
        print(json.dumps(stage0(e, a.model, Path(a.out) if a.out else STAGE0_ROOT)["arms"]))
    elif a.cmd == "freeze":
        lap = CM.read_json(OUT / "stage0_laptop" / "qwen3b_base" / "stage0.json")
        build_freeze(lap)
        print(json.dumps({"freeze_sha256": E1.sha_file(FREEZE)}))
    else:
        fz, sha = check_freeze(a.freeze, committed=not a.no_git_check)
        if a.cmd == "run":
            e = E1.engine(a.model, a.device, a.threads, weights=Path(a.weights) if a.weights else None)
            dl = time.time() + a.deadline_s if a.deadline_s else None
            print(json.dumps({"model": a.model, "rows": run_s60(e, a.model, tuple(a.arms.split(",")), fz, sha, dl)}))
        elif a.cmd == "judge":
            if a.bound is None:
                raise SystemExit("--bound (the user's dollar bound) is required")
            print(json.dumps(judge(J.client(), fz, a.bound)))
        else:
            r = report(fz, sha)
            (OUT / "e6_e7.md").write_text(e6_sheet(r["e6"]))
            print(json.dumps({"rule_B": r["rule_B"]["verdict"], "left_out": r["left_out_total"]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
