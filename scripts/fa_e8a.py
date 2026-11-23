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


# ---------------------------------------------------------------------------------------------- CLI

def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("fetch", "split"))
    a = ap.parse_args(argv)
    if a.cmd == "fetch":
        print(json.dumps(fetch()["sha256"]))
    elif a.cmd == "split":
        print(json.dumps(write_split()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
