#!/usr/bin/env python
"""E15: Llama 3.2 3B Instruct weights onto E14's Modal volume (fa-e14-weights at /w/llama3b), so the E14 GPU job
(scripts/fa_e14_modal.py::main, unedited) runs E15's prompts file with E14_MODELS=llama3b.

Why a separate fetch: fa_e14_modal.fetch reads model ids from runs/fa_e14/prompts_STUB.json, downloads from the repo
named there (meta-llama is gated; no HF token is passed) and rewrites /w/MANIFEST.json with the fetched models only.
This one follows E11's pod weights(): the bundled official config / tokenizer files (runs/fa_e1/pod_files/llama3b,
checked against runs/fa_e1/pod_files.sha256 locally) plus the ungated mirror's two shards, each checked against the
official LFS sha256 (fa_e15_screen.WEIGHTS_SOURCE); it then MERGES llama3b's files into /w/MANIFEST.json, keeping every
other model's entries (fa_e15_screen.merge_manifest). CPU only.

    .venv/bin/modal run scripts/fa_e15_modal_fetch.py      # on the user's line (CPU minutes; storage on the volume)
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
APP = modal.App("fa-e15-fetch")
WVOL = modal.Volume.from_name("fa-e14-weights", create_if_missing=True)
FETCH_IMAGE = modal.Image.debian_slim(python_version="3.12").pip_install("huggingface_hub[hf_xet]==1.33.0")
KEY = "llama3b"


def file_sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def merge_manifest(old: dict, key: str, model: list, files: dict) -> dict:     # = fa_e15_screen.merge_manifest
    new = json.loads(json.dumps(old)) if old else {"models": {}, "files": {}}
    new.setdefault("models", {})[key] = list(model)
    new["files"] = {k: v for k, v in new.get("files", {}).items() if not k.startswith(f"{key}/")}
    new["files"].update(files)
    return new


@APP.function(image=FETCH_IMAGE, cpu=2.0, memory=4096, timeout=3600, volumes={"/w": WVOL})
def fetch_remote(bundled: dict, mirror: str, rev: str, shards: dict, model: list) -> dict:
    from huggingface_hub import hf_hub_download
    d = Path("/w") / KEY
    d.mkdir(parents=True, exist_ok=True)
    for name, b in bundled.items():
        (d / name).write_bytes(b)
    for f, want in shards.items():
        p = d / f
        if not (p.exists() and file_sha(p) == want):
            p = Path(hf_hub_download(mirror, f, revision=rev, local_dir=str(d)))
        got = file_sha(p)
        assert got == want, f"{f}: sha256 {got} != official {want}"
    files = {f"{KEY}/{p.relative_to(d)}": file_sha(p) for p in sorted(d.rglob("*"))
             if p.is_file() and ".cache" not in p.parts}
    WVOL.reload()
    mp = Path("/w/MANIFEST.json")
    old = json.loads(mp.read_text()) if mp.exists() else {}
    mp.write_text(json.dumps(merge_manifest(old, KEY, model, files), indent=1, sort_keys=True))
    WVOL.commit()
    return files


@APP.local_entrypoint()
def main():
    sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
    import fa_e15_screen as S
    sums = dict(l.split("  ")[::-1] for l in (ROOT / "runs/fa_e1/pod_files.sha256").read_text().splitlines())
    bundled = S.bundled_files()
    for n, b in bundled.items():
        assert hashlib.sha256(b).hexdigest() == sums[f"pod_files/{KEY}/{n}"], n
    ws = S.WEIGHTS_SOURCE
    files = fetch_remote.remote(bundled, ws["mirror"], ws["mirror_revision"], ws["shards"], [S.MODEL_ID, S.REVISION])
    out = ROOT / "runs/fa_e15/weights_manifest.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"volume": "fa-e14-weights", "key": KEY, "model": [S.MODEL_ID, S.REVISION],
                               "weights_source": ws, "files": files}, indent=1) + "\n")
    print(f"{len(files)} files; manifest {out.relative_to(ROOT)}")
