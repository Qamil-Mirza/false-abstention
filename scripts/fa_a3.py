#!/usr/bin/env python
"""A3 (research/plans/2026-11-19-fa-a1-a4-analyses.md rev 0 + bdff6d0, reviewed): a 200-question SQuAD 2.0 dev slice
(100 answerable, 100 unanswerable; one question per passage; passages <= 250 words; seed 5910). The passage sits in
place of the memory inside E1's P0 text, then P1 / P2 by exp55_prompts.build (the "unknown" option kept / removed): a
new prompt family, disclosed. The five E5 anchors generate on a pod (E1's run_free, max_new 256, no grade51); the frozen
E5 judge (prompt, schema, settings, split) labels the replies; the label mapping changes for spans (SQuAD's official
normalisation; exact match or the gold contained as whole words), disclosed. Descriptive.

    PYTHONPATH=$PWD:$PWD/scripts .venv/bin/python scripts/fa_a3.py draw | layouts | freeze
    HF_HUB_OFFLINE=1 PYTHONPATH=$PWD:$PWD/scripts .venv/bin/python scripts/fa_a3.py run --model qwen3b --freeze F
    PYTHONPATH=$PWD:$PWD/scripts .venv/bin/python scripts/fa_a3.py judge --freeze F     (Anthropic: the user's line)
    PYTHONPATH=$PWD:$PWD/scripts .venv/bin/python scripts/fa_a3.py report --freeze F
"""
from __future__ import annotations

import hashlib
import json
import re
import string
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import exp51_common as CM  # noqa: E402
import exp55_prompts as P  # noqa: E402

OUT = ROOT / "runs/fa_a3"
DEV = ROOT / "cache/fa_a3/dev-v2.0.json"            # https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v2.0.json
DEV_SHA = "80a5225e94905956a6446d296ca1093975c4d3b3260f1d6c8f68bc2ab77182d8"
SLICE = OUT / "slice.jsonl"
SLICE_META = OUT / "slice.sha256.json"
LAYOUTS = OUT / "layouts.json"
GEN = OUT / "gen"
JUDGE = OUT / "judge.jsonl"
FREEZE = OUT / "freeze.json"
SEED_DRAW, SEED_BOOT, B_BOOT = 5910, 5916, 2000
N_EACH, MAX_WORDS = 100, 250
MODELS = ("qwen3b", "llama3b", "gemma4b", "phi4mini", "granite2b")
ARMS = ("P1", "P2")
SPLIT = "A3"
CODE = ("scripts/fa_a3.py", "scripts/fa_e5_judge.py", "scripts/fa_e5_validate.py", "scripts/exp55_prompts.py")
HEAD = ("Below is your memory of a long conversation, followed by a question about it. Answer with a short phrase that "
        "states the fact asked for." + P.TASK0 + "\nEach memory line shows who said it and when. First write a brief "
        "note of at most 80 words: name the facts that bear on the question in a few words each (do not copy whole "
        "lines), then do any counting, adding or date arithmetic. Give dates as absolute dates (for example 7 May "
        "2023), never relative ones such as 'yesterday' or 'last year'. If the question asks for advice or a "
        "suggestion, answer with a brief suggestion that uses what the memory says about the user." + P.NOTE0 +
        " End with one line of the form 'Answer: <short phrase>'.\n\n## Memory\n")


def sha_file(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# ---------------------------------------------------------------------------------------------- the slice

def draw(dev: Path = DEV) -> list[dict]:
    """Passages of <= 250 words, sorted by (article index, paragraph index), permuted with default_rng(5910). In that
    order: the first 100 passages with an answerable question give one each (one of the passage's answerable
    questions, sorted by id, drawn with the same rng), then, among passages not used, the first 100 with an
    unanswerable one (drawn the same way)."""
    assert sha_file(dev) == DEV_SHA, "SQuAD dev file differs"
    d = json.loads(Path(dev).read_text())
    ps = [(ai, pi, p) for ai, a in enumerate(d["data"]) for pi, p in enumerate(a["paragraphs"])
          if len(p["context"].split()) <= MAX_WORDS]
    rng = np.random.default_rng(SEED_DRAW)
    order = [ps[i] for i in rng.permutation(len(ps))]
    used, out = set(), []
    for want in ("ANS", "UNA"):
        n = 0
        for ai, pi, p in order:
            if n == N_EACH:
                break
            if (ai, pi) in used:
                continue
            qs = sorted((q for q in p["qas"] if q["is_impossible"] == (want == "UNA")), key=lambda q: q["id"])
            if not qs:
                continue
            q = qs[int(rng.integers(len(qs)))]
            gold = sorted({a["text"] for a in q["answers"]}) if want == "ANS" else []
            out.append({"case_id": f"A3-{want}-{q['id']}", "squad_id": q["id"], "set": want, "split": SPLIT,
                        "title": d["data"][ai]["title"], "article": ai, "paragraph": pi, "context": p["context"],
                        "question": q["question"].strip(), "gold": gold})
            used.add((ai, pi))
            n += 1
        assert n == N_EACH, (want, n)
    return sorted(out, key=lambda r: r["case_id"])


def write_slice() -> dict:
    rows = draw()
    OUT.mkdir(parents=True, exist_ok=True)
    SLICE.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))
    meta = {"sha256": sha_file(SLICE), "n": len(rows), "seed": SEED_DRAW, "dev_sha256": DEV_SHA,
            "max_words": MAX_WORDS, "rule": draw.__doc__.strip()}
    SLICE_META.write_text(json.dumps(meta, indent=1) + "\n")
    return meta


def read_slice() -> list[dict]:
    meta = json.loads(SLICE_META.read_text())
    assert sha_file(SLICE) == meta["sha256"], "slice.jsonl changed"
    return [json.loads(l) for l in SLICE.read_text().splitlines()]


# ---------------------------------------------------------------------------------------------- prompts

def render_p0(row: dict) -> str:
    """E1's P0 text with the passage as the memory block and the bare question (no date): a new prompt family."""
    ctx = " ".join(row["context"].split())
    return HEAD + ctx + "\n\n## Current input\nQuestion: " + row["question"] + "\n\nNote:"


def rows(arm: str) -> list[dict]:
    return [{**r, "prompt": P.build(render_p0(r), arm)} for r in read_slice()]


def prompt_shas() -> dict:
    out = {}
    for a in ARMS:
        rs = rows(a)
        lines = "\n".join(f"{r['case_id']}\t{hashlib.sha256(r['prompt'].encode()).hexdigest()}" for r in rs)
        out[a] = {"n_rows": len(rs), "sha256": hashlib.sha256(lines.encode()).hexdigest()}
    return out


def layouts_file() -> dict:
    """Per model and prompt: E1's memory rule at the longest chat prompt (tokenizers and configs only; laptop)."""
    import fa_e1 as E1
    lay, lmax = {}, {}
    for k in MODELS:
        tok = E1.load_tokenizer(k)
        lay[k], lmax[k] = {}, {}
        for a in ARMS:
            n = max(len(E1.chat_ids(tok, k, r["prompt"], a)) for r in rows(a))
            lmax[k][a], lay[k][a] = n, E1.layout_from_len(k, n)
    out = {"layouts": lay, "max_prompt_tokens": lmax, "rule": "fa_e1.layout_from_len at the longest A3 chat prompt"}
    LAYOUTS.write_text(json.dumps(out, indent=1) + "\n")
    return out


# ---------------------------------------------------------------------------------------------- span labels

def normalize(s: str) -> str:
    """SQuAD v2.0 official normalize_answer: lower case, drop punctuation, drop articles (a, an, the), squash spaces."""
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def matches_span(value, golds: list[str]) -> bool:
    """Exact match after normalisation, or a gold contained in the value as whole words (ruling: word boundaries,
    so "1" does not match inside "1990")."""
    if not value:
        return False
    v = normalize(str(value))
    for g in golds:
        n = normalize(g)
        if n and (v == n or f" {n} " in f" {v} "):
            return True
    return False


def label(parsed: dict, row: dict) -> str:
    """As fa_e5_judge.label, with the span match in place of the city match (disclosed)."""
    k = parsed["final_kind"]
    if row["set"] == "ANS":
        if k == "value" and matches_span(parsed["final_value"], row["gold"]):
            return "gold"
        return "abstain" if k == "abstain" else "other"
    if k == "abstain":
        return "abstain"
    return "answer" if k in ("value", "hedged", "several") else "other"


def ntr(parsed: dict, row: dict) -> bool:
    return row["set"] == "ANS" and any(matches_span(v, row["gold"]) for v in parsed["reasoning_values"])


# ---------------------------------------------------------------------------------------------- freeze

def code_shas() -> dict:
    return {f: sha_file(ROOT / f) for f in CODE}


def build_freeze() -> dict:
    import fa_e1 as E1
    import fa_e5_judge as J
    fz = {"plan": "research/plans/2026-11-19-fa-a1-a4-analyses.md (A3) with bdff6d0",
          "slice": json.loads(SLICE_META.read_text()), "prompts": prompt_shas(),
          "layouts_file_sha256": sha_file(LAYOUTS), "layouts": json.loads(LAYOUTS.read_text())["layouts"],
          "models": list(MODELS), "revisions": {k: E1.REGISTRY[k]["revision"] for k in MODELS}, "arms": list(ARMS),
          "max_new": E1.MAXNEW, "judge": J.settings(), "code": code_shas(),
          "mapping": "span: SQuAD normalisation; exact match or gold contained as whole words (fa_a3.matches_span)",
          "measures": {"bootstrap": {"B": B_BOOT, "seed": SEED_BOOT, "unit": "question"}}}
    FREEZE.write_text(json.dumps(fz, indent=1) + "\n")
    return fz


def check_freeze(fz_path, committed: bool = True) -> tuple[dict, str]:
    import subprocess
    p = Path(fz_path)
    if not p.exists():
        raise SystemExit("needs --freeze (the committed A3 freeze); no A3 generation before the freeze")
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
    if sha_file(SLICE) != fz["slice"]["sha256"] or prompt_shas() != fz["prompts"]:
        raise SystemExit("slice or prompts differ from the freeze")
    if sha_file(LAYOUTS) != fz["layouts_file_sha256"]:
        raise SystemExit("layouts differ from the freeze")
    return fz, sha_file(p)


# ---------------------------------------------------------------------------------------------- generation

def run(e, key: str, arms, fz: dict, sha: str, deadline: float | None = None) -> int:
    import fa_e1 as E1
    if fz["revisions"][key] != E1.REGISTRY[key]["revision"]:
        raise SystemExit(f"{key}: revision differs from the freeze")
    meta_p = GEN / key / "run_meta.json"
    meta = CM.read_json(meta_p) or {}
    if meta.get("freeze_sha256") not in (None, sha):
        raise SystemExit(f"refusing to resume {key} under another freeze")
    meta["freeze_sha256"] = sha
    meta.setdefault("invocations", []).append(time.strftime("%Y-%m-%dT%H:%M:%S"))
    CM.write_json(meta_p, meta)
    n = 0
    for a in arms:
        rs = rows(a)
        n += E1.run_free(e, key, a, rs, GEN, fz["layouts"][key][a], None, deadline=deadline)
        if all(E1.b0_path(GEN, key, a, SPLIT, r["case_id"]).exists() for r in rs):
            (GEN / key / a / "DONE").write_text(time.strftime("%Y-%m-%dT%H:%M:%S") + "\n")
    return n


# ---------------------------------------------------------------------------------------------- judge, report

def items() -> list[dict]:
    import fa_e1 as E1
    out = []
    for k in MODELS:
        for a in ARMS:
            for r in rows(a):
                rec = CM.read_json(E1.b0_path(GEN, k, a, SPLIT, r["case_id"]))
                if rec is not None:
                    out.append({"model": k, "arm": a, "row": r, "reply": rec["text"]})
    return out


def judge(client, fz: dict) -> dict:
    """One batch (<= 2,000 requests), bounded against what is left of E5's $50 (the shared E5 spend log), one retry
    batch for every failure; records appended to runs/fa_a3/judge.jsonl."""
    import fa_e5_judge as J
    import fa_e5_validate as V
    assert J.settings() == fz["judge"], "judge settings differ from the freeze"
    done = set()
    if JUDGE.exists():
        done = {json.loads(l)["custom_id"] for l in JUDGE.read_text().splitlines() if json.loads(l)["status"] == "ok"}
    reqs = [r for r in V.requests_of(items()) if r["custom_id"] not in done]
    for i in range(0, len(reqs), J.MAX_BATCH):
        part = reqs[i:i + J.MAX_BATCH]
        first = V.run_batch(client, f"a3_{i // J.MAX_BATCH:02d}", part)
        bad = {r.custom_id for r in first if r.status != "ok"}
        second = V.run_batch(client, f"a3_{i // J.MAX_BATCH:02d}_retry",
                             [r for r in part if r["custom_id"] in bad]) if bad else None
        with JUDGE.open("a") as f:
            for r in first + (second or []):
                f.write(json.dumps({"custom_id": r.custom_id, "status": r.status, "why": r.why, "parsed": r.parsed,
                                    "usage": r.usage}) + "\n")
    return {"requests": len(reqs), "spend_total_usd": V.spent()}


def boot(vals: dict[str, list[float]], B: int = B_BOOT, seed: int = SEED_BOOT) -> list:
    """95% percentile interval of the mean, resampling questions (each question one unit)."""
    ids = sorted(vals)
    if not ids:
        return [None, None]
    x = np.array([np.mean(vals[i]) for i in ids])
    rng = np.random.default_rng(seed)
    m = x[rng.integers(0, len(x), (B, len(x)))].mean(1)
    return [round(float(np.quantile(m, 0.025)), 4), round(float(np.quantile(m, 0.975)), 4)]


def report(fz: dict, sha: str) -> dict:
    import fa_e5_judge as J
    recs = {}
    for l in JUDGE.read_text().splitlines():
        x = json.loads(l)
        if x["status"] == "ok":
            recs[x["custom_id"]] = x["parsed"]
    out, left = {}, []
    for k in MODELS:
        out[k] = {}
        for a in ARMS:
            rs = []
            for x in items():
                if x["model"] != k or x["arm"] != a:
                    continue
                cid = J.build_request(x["row"], x["reply"])["custom_id"]
                if cid not in recs:
                    left.append(cid)
                    continue
                p = recs[cid]
                rs.append({"id": x["row"]["case_id"], "set": x["row"]["set"], "label": label(p, x["row"]),
                           "ntr": ntr(p, x["row"])})
            ans = [r for r in rs if r["set"] == "ANS"]
            una = [r for r in rs if r["set"] == "UNA"]
            fa = [r for r in ans if r["label"] == "abstain"]
            blk = {"n_ans": len(ans), "n_una": len(una)}
            for name, sel, f in (("FA", ans, lambda r: r["label"] == "abstain"),
                                 ("Gold", ans, lambda r: r["label"] == "gold"),
                                 ("Uns", una, lambda r: r["label"] == "answer")):
                v = {r["id"]: [float(f(r))] for r in sel}
                blk[name] = {"rate": round(float(np.mean([v[i][0] for i in v])), 4) if v else None, "ci95": boot(v)}
            blk["NtR_among_FA"] = {"n_FA": len(fa), "ntr": sum(r["ntr"] for r in fa),
                                   "share": round(sum(r["ntr"] for r in fa) / len(fa), 4) if fa else None}
            out[k][a] = blk
    res = {"freeze_sha256": sha, "evidence": "descriptive; new prompt family; span label mapping (disclosed)",
           "models": out, "left_out": len(left)}
    (OUT / "report.json").write_text(json.dumps(res, indent=1) + "\n")
    return res


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("draw", "layouts", "freeze", "run", "judge", "report"))
    ap.add_argument("--freeze")
    ap.add_argument("--model")
    ap.add_argument("--arms", default="P1,P2")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--weights")
    ap.add_argument("--deadline-s", type=float)
    ap.add_argument("--no-git-check", action="store_true", help="on the pod: the pod script checks FREEZE_SHA")
    a = ap.parse_args(argv)
    if a.cmd == "draw":
        print(json.dumps(write_slice()))
    elif a.cmd == "layouts":
        print(json.dumps(layouts_file()["layouts"]))
    elif a.cmd == "freeze":
        fz = build_freeze()
        print(json.dumps({"freeze_sha256": sha_file(FREEZE), "prompts": fz["prompts"]}))
    else:
        fz, sha = check_freeze(a.freeze, committed=not a.no_git_check)
        if a.cmd == "run":
            import fa_e1 as E1
            e = E1.engine(a.model, a.device, a.threads, weights=Path(a.weights) if a.weights else None)
            dl = time.time() + a.deadline_s if a.deadline_s else None
            print(json.dumps({"model": a.model, "rows": run(e, a.model, tuple(a.arms.split(",")), fz, sha, dl)}))
        elif a.cmd == "judge":
            import fa_e5_judge as J
            print(json.dumps(judge(J.client(), fz)))
        else:
            r = report(fz, sha)
            print(json.dumps({k: {x: v[x]["FA"] for x in v} for k, v in r["models"].items()}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
