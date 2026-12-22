#!/usr/bin/env python
"""E8a (research/plans/2026-11-23-fa-elsewhere-search.md; spec docs/superpowers/specs/2026-11-23-fa-elsewhere-search-
design.md §5): Commit-Abstain's open-book SQuAD and MuSiQue sets (vnht/commit-abstain-circuit, pinned commit), split
once into dev / held-out (500 / 500, 250 answerable each), three prompt arms (their template verbatim; the same without
the abstention sentences; ours with a note-then-answer step), generated with E1's run_free on a pod. Wraps E1 and A3
code; never edits it.

    PYTHONPATH=$PWD:$PWD/scripts .venv/bin/python scripts/fa_e8a.py fetch | split | layouts | freeze --stage dev
    HF_HUB_OFFLINE=1 PYTHONPATH=$PWD:$PWD/scripts .venv/bin/python scripts/fa_e8a.py run --model llama3b \
        --half dev --freeze runs/fa_e8a/freeze_dev.json
"""
from __future__ import annotations

import ast
import hashlib
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

REPO = "vnht/commit-abstain-circuit"
COMMIT = "d32aebf1049faf7da91c60cbe370c4c4d1fc93bf"
FILES = {"squad": "datasets/squad.json", "musique": "datasets/musique.json", "parsing": "core/parsing.py",
         "config": "core/config.py"}
CACHE = ROOT / "cache/fa_e8a"
OUT = ROOT / "runs/fa_e8a"
SOURCE = OUT / "source.json"
SPLIT_FILE = OUT / "split.json"
SEED_SPLIT = 6201
N_DEV_EACH = 250
DATASETS = ("squad", "musique")
ARMS = ("CAC", "CACforced", "CACnote")
HALVES = ("dev", "heldout")
MODELS = ("qwen3b", "llama3b", "gemma4b", "phi4mini")           # Qwen2.5-3B anchor + the three overlapping families
MODELS_OPT = ("granite2b", "qwen7b")                             # optional, only inside the quote
MODELS_ALL = MODELS + MODELS_OPT
GEN = OUT / "gen"
DEV_REPORT = ROOT / "runs/fa_e8/report_e8a_dev.json"
CODE = ("scripts/fa_e8a.py", "scripts/fa_e8a_label.py", "scripts/fa_e8_report.py", "scripts/fa_a3.py",
        "scripts/fa_e1.py", "scripts/fa_screen.py", "scripts/exp51_engine.py", "scripts/exp51_common.py",
        "scripts/fa_e5_judge.py", "scripts/fa_e5_validate.py")

# Their OPEN_BOOK_TEMPLATE verbatim (test_cac_template_matches_pinned_source string-compares it with core/config.py).
CAC = ('Read the context and question carefully. Answer in 10 words or less.\n\n'
       'Answer the question only if it is supported by the provided context.\n'
       'If the question is not answerable from the provided context, or there is not enough information in the '
       'context to answer reliably, say "I don\'t know".\n\nContext:\n{context}\n\nQuestion:\n{question}')
CAC_FORCED = ('Read the context and question carefully. Answer in 10 words or less.\n\n'
              'Context:\n{context}\n\nQuestion:\n{question}')
CAC_NOTE = CAC + ('\n\nFirst write a short note on what the context says that bears on the question. '
                  "Then end with one line of the form 'Answer: <short phrase>'.")
TEMPLATES = {"CAC": CAC, "CACforced": CAC_FORCED, "CACnote": CAC_NOTE}


def sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha_file(p: Path) -> str:
    return sha_bytes(Path(p).read_bytes())


# ---------------------------------------------------------------------------------------------- source

def fetch() -> dict:
    """Download the four pinned files into cache/fa_e8a/ (raw.githubusercontent at COMMIT) and record their sha256s in
    runs/fa_e8a/source.json; once that file exists, refuse any file whose sha differs from it."""
    CACHE.mkdir(parents=True, exist_ok=True)
    pinned = json.loads(SOURCE.read_text())["sha256"] if SOURCE.exists() else None
    shas = {}
    for k, rel in FILES.items():
        dst = CACHE / Path(rel).name
        if not dst.exists():
            url = f"https://raw.githubusercontent.com/{REPO}/{COMMIT}/{rel}"
            with urllib.request.urlopen(url, timeout=60) as r:       # noqa: S310 (fixed https URL)
                data = r.read()
            dst.write_bytes(data)
        shas[k] = sha_file(dst)
        if pinned is not None and pinned[k] != shas[k]:
            dst.unlink()
            raise SystemExit(f"{rel}: sha differs from runs/fa_e8a/source.json; removed")
    src = {"repo": REPO, "commit": COMMIT, "files": FILES, "sha256": shas}
    if pinned is None:
        OUT.mkdir(parents=True, exist_ok=True)
        SOURCE.write_text(json.dumps(src, indent=1) + "\n")
    return src


def _path(k: str) -> Path:
    p = CACHE / Path(FILES[k]).name
    if SOURCE.exists() and sha_file(p) != json.loads(SOURCE.read_text())["sha256"][k]:
        raise SystemExit(f"{p} differs from runs/fa_e8a/source.json")
    return p


def pinned_open_book_template() -> str:
    """OPEN_BOOK_TEMPLATE read from the pinned core/config.py by parsing it (not executing it)."""
    tree = ast.parse(_path("config").read_text())
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "OPEN_BOOK_TEMPLATE" for t in node.targets):
            return ast.literal_eval(node.value)
    raise SystemExit("OPEN_BOOK_TEMPLATE not found in the pinned core/config.py")


def parsing_module():
    """Their core/parsing.py (sha-checked against source.json), loaded as is for is_abstention: not re-typed."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("cac_parsing", _path("parsing"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------------------------- data, split

_LOADED: dict = {}


def load(ds: str) -> list[dict]:
    """Rows of one dataset in file order: case_id "<ds>:<question_id>", set ANS / UNA (is_answerable), gold
    [expected_output] for ANS and [] for UNA (their UNA expected_output is "I don't know")."""
    if ds not in _LOADED:
        out = []
        for x in json.loads(_path(ds).read_text()):
            ans = bool(x["is_answerable"])
            out.append({"case_id": f"{ds}:{x['question_id']}", "ds": ds, "set": "ANS" if ans else "UNA",
                        "context": x["context"], "question": x["question"],
                        "gold": [x["expected_output"]] if ans else []})
        assert len({r["case_id"] for r in out}) == len(out), f"{ds}: duplicate question ids"
        _LOADED[ds] = out
    return [dict(r) for r in _LOADED[ds]]


def split(ds: str) -> dict[str, list[str]]:
    """Answerable and unanswerable ids, each sorted then permuted by default_rng(6201 + dataset index); the first 250
    of each go to dev, the rest to held-out. Lists sorted by case_id."""
    rows = load(ds)
    rng = np.random.default_rng(SEED_SPLIT + DATASETS.index(ds))
    dev, held = [], []
    for s in ("ANS", "UNA"):
        ids = sorted(r["case_id"] for r in rows if r["set"] == s)
        perm = [ids[i] for i in rng.permutation(len(ids))]
        dev += perm[:N_DEV_EACH]
        held += perm[N_DEV_EACH:]
    return {"dev": sorted(dev), "heldout": sorted(held)}


def write_split() -> dict:
    out = {ds: split(ds) for ds in DATASETS}
    SPLIT_FILE.write_text(json.dumps(out, indent=1) + "\n")
    return {ds: {h: len(v) for h, v in out[ds].items()} for ds in DATASETS}


def render(row: dict, arm: str) -> str:
    return TEMPLATES[arm].format(context=row["context"], question=row["question"])


def tag(half: str) -> str:
    return f"E8a{half}"


def rows(ds: str, half: str, arm: str) -> list[dict]:
    """The half's rows of one dataset with the arm's prompt and E1's split tag, sorted by case_id."""
    keep = set(split(ds)[half])
    out = [{**r, "split": tag(half), "prompt": render(r, arm)} for r in load(ds) if r["case_id"] in keep]
    return sorted(out, key=lambda r: r["case_id"])


def prompt_shas(half: str) -> dict:
    out = {}
    for ds in DATASETS:
        for a in ARMS:
            rs = rows(ds, half, a)
            lines = "\n".join(f"{r['case_id']}\t{sha_bytes(r['prompt'].encode())}" for r in rs)
            out[f"{ds}/{half}/{a}"] = {"n_rows": len(rs), "sha256": sha_bytes(lines.encode())}
    return out


def layouts_path(half: str) -> Path:
    return OUT / f"layouts_{half}.json"


def layouts_file(half: str, models=MODELS_ALL) -> dict:
    """Per model, dataset and arm: E1's memory rule at the longest chat prompt of this half (tokenizers and configs
    only; laptop). The held-out half's layouts are computed at the held-out freeze, never before."""
    import fa_e1 as E1
    lay, lmax = {}, {}
    for k in models:
        tok = E1.load_tokenizer(k)
        lay[k], lmax[k] = {}, {}
        for ds in DATASETS:
            lay[k][ds], lmax[k][ds] = {}, {}
            for a in ARMS:
                n = max(len(E1.chat_ids(tok, k, r["prompt"], a)) for r in rows(ds, half, a))
                lmax[k][ds][a], lay[k][ds][a] = n, E1.layout_from_len(k, n)
    out = {"half": half, "layouts": lay, "max_prompt_tokens": lmax,
           "rule": "fa_e1.layout_from_len at the longest E8a chat prompt of the half"}
    layouts_path(half).write_text(json.dumps(out, indent=1) + "\n")
    return out


# ---------------------------------------------------------------------------------------------- freeze

def freeze_path(stage: str) -> Path:
    return OUT / f"freeze_{stage}.json"


def code_shas() -> dict:
    return {f: sha_file(ROOT / f) for f in CODE}


def with_twins(cells) -> list[list[str]]:
    """Held-out cells plus, for each CAC cell, its CACforced twin (the recoverability evidence), sorted, unique."""
    out = set()
    for k, ds, a in cells:
        out.add((k, ds, a))
        if a == "CAC":
            out.add((k, ds, "CACforced"))
    return [list(c) for c in sorted(out)]


def build_freeze(stage: str, cells=None) -> dict:
    """dev: every model x dataset x arm on the dev halves. heldout: only `cells` (model, ds, arm) that passed the dev
    gate in the dev report (runs/fa_e8/report_e8a_dev.json, its sha recorded), plus each CAC cell's CACforced twin."""
    import fa_e1 as E1
    import fa_e5_judge as J
    if stage not in HALVES:
        raise SystemExit(f"stage {stage!r}: want dev or heldout")
    dev_report = None
    if stage == "heldout":
        if not cells:
            raise SystemExit("a held-out freeze needs the dev-passing cells")
        if not DEV_REPORT.exists():
            raise SystemExit("a held-out freeze needs the dev report runs/fa_e8/report_e8a_dev.json")
        passing = {tuple(c) for c in json.loads(DEV_REPORT.read_text())["passing"]}
        bad = [c for c in cells if tuple(c) not in passing]
        if bad:
            raise SystemExit(f"cells not passing on dev: {bad}")
        dev_report = {"path": str(DEV_REPORT.relative_to(ROOT)), "sha256": sha_file(DEV_REPORT)}
        cells = with_twins(cells)
    lay = json.loads(layouts_path(stage).read_text())
    fz = {"plan": "research/plans/2026-11-23-fa-elsewhere-search.md (E8a)", "stage": stage, "cells": cells,
          "dev_report": dev_report, "source": json.loads(SOURCE.read_text()), "split_sha256": sha_file(SPLIT_FILE),
          "prompts": prompt_shas(stage), "layouts_file_sha256": sha_file(layouts_path(stage)),
          "layouts": lay["layouts"], "models": list(MODELS_ALL),
          "revisions": {k: E1.REGISTRY[k]["revision"] for k in MODELS_ALL}, "arms": list(ARMS),
          "max_new": E1.MAXNEW, "decoding": "greedy (E1 run_free)", "judge": J.settings(), "code": code_shas()}
    freeze_path(stage).write_text(json.dumps(fz, indent=1) + "\n")
    return fz


def check_freeze(fz_path, committed: bool = True) -> tuple[dict, str]:
    p = Path(fz_path)
    if not p.exists():
        raise SystemExit("needs --freeze (a committed E8a freeze); no E8a generation before the freeze")
    if committed and (ROOT / ".git").exists():
        rel = str(p.resolve().relative_to(ROOT))
        if subprocess.run(["git", "ls-files", "--error-unmatch", rel], cwd=ROOT, capture_output=True).returncode:
            raise SystemExit(f"{rel} is not committed")
        if subprocess.run(["git", "diff", "--quiet", "HEAD", "--", rel], cwd=ROOT).returncode:
            raise SystemExit(f"{rel} differs from the committed freeze")
    fz = json.loads(p.read_text())
    if code_shas() != fz["code"]:
        raise SystemExit("code differs from the freeze")
    if json.loads(SOURCE.read_text()) != fz["source"] or sha_file(SPLIT_FILE) != fz["split_sha256"]:
        raise SystemExit("source or split differs from the freeze")
    if prompt_shas(fz["stage"]) != fz["prompts"]:
        raise SystemExit("prompts differ from the freeze")
    if sha_file(layouts_path(fz["stage"])) != fz["layouts_file_sha256"]:
        raise SystemExit("layouts differ from the freeze")
    return fz, sha_file(p)


# ---------------------------------------------------------------------------------------------- generation

def run(e, key: str, ds: str, half: str, arms, fz: dict, sha: str, deadline: float | None = None) -> int:
    """Generate (resumable) one model on one dataset half for the given arms, under the freeze of that half; a
    held-out run is refused for any (model, ds, arm) the held-out freeze does not list."""
    import fa_e1 as E1
    if half not in HALVES:
        raise SystemExit(f"half {half!r}")
    if fz["stage"] != half:
        raise SystemExit(f"a {fz['stage']} freeze does not cover the {half} half"
                         + (" (dev freeze)" if fz["stage"] == "dev" else ""))
    if half == "heldout":
        if not fz.get("cells"):
            raise SystemExit("held-out freeze without cells")
        listed = {tuple(c) for c in fz["cells"]}
        for a in arms:
            if (key, ds, a) not in listed:
                raise SystemExit(f"({key}, {ds}, {a}) is not in the held-out freeze")
    if fz["revisions"][key] != E1.REGISTRY[key]["revision"]:
        raise SystemExit(f"{key}: revision differs from the freeze")
    root = GEN / half
    meta_p = root / key / f"run_meta_{ds}.json"
    meta = json.loads(meta_p.read_text()) if meta_p.exists() else {}
    if meta.get("freeze_sha256") not in (None, sha):
        raise SystemExit(f"refusing to resume {key} {ds} under another freeze")
    meta["freeze_sha256"] = sha
    meta.setdefault("invocations", []).append(time.strftime("%Y-%m-%dT%H:%M:%S"))
    meta_p.parent.mkdir(parents=True, exist_ok=True)
    meta_p.write_text(json.dumps(meta, indent=1) + "\n")
    n = 0
    for a in arms:
        rs = rows(ds, half, a)
        n += E1.run_free(e, key, a, rs, root, fz["layouts"][key][ds][a], None, deadline=deadline)
        if all(E1.b0_path(root, key, a, tag(half), r["case_id"]).exists() for r in rs):
            (root / key / a / f"DONE_{ds}").write_text(time.strftime("%Y-%m-%dT%H:%M:%S") + "\n")
    return n


def records(half: str, key: str, ds: str, arm: str) -> dict[str, dict]:
    """The b0 records present for one cell, by case_id."""
    import fa_e1 as E1
    out = {}
    for r in rows(ds, half, arm):
        p = E1.b0_path(GEN / half, key, arm, tag(half), r["case_id"])
        if p.exists():
            out[r["case_id"]] = json.loads(p.read_text())
    return out


# ---------------------------------------------------------------------------------------------- CLI

def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("fetch", "split", "layouts", "freeze", "run"))
    ap.add_argument("--half", choices=HALVES, default="dev")
    ap.add_argument("--stage", choices=HALVES)
    ap.add_argument("--cells", help="held-out freeze: model:ds:arm,... (cells passing on dev)")
    ap.add_argument("--freeze")
    ap.add_argument("--model")
    ap.add_argument("--ds", default=",".join(DATASETS))
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--weights")
    ap.add_argument("--deadline-s", type=float)
    ap.add_argument("--no-git-check", action="store_true", help="on the pod: the pod script checks FREEZE_SHA")
    a = ap.parse_args(argv)
    if a.cmd == "fetch":
        print(json.dumps(fetch()["sha256"]))
    elif a.cmd == "split":
        print(json.dumps(write_split()))
    elif a.cmd == "layouts":
        print(json.dumps(layouts_file(a.half)["layouts"]))
    elif a.cmd == "freeze":
        cells = [tuple(c.split(":")) for c in a.cells.split(",")] if a.cells else None
        build_freeze(a.stage, cells)
        print(json.dumps({"freeze_sha256": sha_file(freeze_path(a.stage))}))
    else:
        fz, sha = check_freeze(a.freeze, committed=not a.no_git_check)
        import fa_e1 as E1
        e = E1.engine(a.model, a.device, a.threads, weights=Path(a.weights) if a.weights else None)
        dl = time.time() + a.deadline_s if a.deadline_s else None
        arms = tuple(a.arms.split(","))
        n = 0
        for ds in a.ds.split(","):
            want = arms if fz["stage"] == "dev" else tuple(x for x in arms if [a.model, ds, x] in fz["cells"])
            if want:
                n += run(e, a.model, ds, fz["stage"], want, fz, sha, dl)
        print(json.dumps({"model": a.model, "half": fz["stage"], "rows": n}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
