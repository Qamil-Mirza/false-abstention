#!/usr/bin/env python
"""E20 Modal jobs (spec docs/superpowers/specs/2026-12-20-fa-e20-third-party-tunes-design.md rev 0; modelled on
scripts/fa_e18_modal.py and fa_e14_modal.py's CPU fetch). The container imports this file, so it imports no project
module at load time.

- fetch (CPU, one container per tune, in parallel): the files listed in runs/fa_e20/expected_files.json (root weights,
  config, tokenizer, chat template; no trainer state, no checkpoint-* dirs, T1's pytorch_model.bin left out) from the
  pinned revision into fa-e20-weights /<key>/; each checked against the Hub's LFS sha256 (weights) or git blob id
  (small files); a per-tune sha256 manifest /<key>.MANIFEST.json; runs/fa_e20/weights_manifest.json locally.
- main (L40S, one job per model, in parallel): scripts/fa_e20_tunes.py run as a subprocess, fp32 HF engine. Weights:
  qwen3b = fa-e13-weights /instruct (aa8e7253), qwen3b_base = fa-e13-weights /base (3aab1f19, E7's pin), t1-t9 =
  fa-e20-weights /<key>; every file sha-checked against its manifest. SURVEY copies back status / timing / format only.

Paid (only on the user's own line in the Executor pane; timeouts are the hard caps):
    .venv/bin/modal run scripts/fa_e20_modal.py::fetch
    set -a; . scripts/fa_e20_<stage>.env; set +a; .venv/bin/modal run --detach scripts/fa_e20_modal.py::main
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
APP = modal.App("fa-e20")
V13 = modal.Volume.from_name("fa-e13-weights", create_if_missing=False)
V20 = modal.Volume.from_name("fa-e20-weights", create_if_missing=True)
OVOL = modal.Volume.from_name("fa-e20-out", create_if_missing=True)
PIP = ["transformers==5.17.0", "accelerate==1.16.0", "numpy==2.1.2", "safetensors==0.8.0", "tokenizers==0.23.3",
       "scipy==1.18.1", "Jinja2==3.1.6", "huggingface_hub==1.33.0", "pytest==8.4.2"]      # E16-E19's image
IMAGE = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("torch==2.8.0", index_url="https://download.pytorch.org/whl/cu128")
         .pip_install(*PIP))
FETCH_IMAGE = modal.Image.debian_slim(python_version="3.12").pip_install("huggingface_hub==1.33.0")
TUNES = tuple(f"t{i}" for i in range(1, 10))
MODELS = ("qwen3b", "qwen3b_base") + TUNES
WATCH = ("scripts", "tests", "analysis", "runs/fa_e20", "docs/superpowers/specs", "pyproject.toml")
MARGIN_S = 150
ROW_DIRS = ("b0",)                                # never copied back from a SURVEY
DATA = ["runs/fa_e1/rows72.jsonl"]
FETCH_TIMEOUT_S = 600


def sha256(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha_path(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def git_blob_sha(p: Path) -> str:
    b = Path(p).read_bytes()
    return hashlib.sha1(b"blob %d\0" % len(b) + b).hexdigest()


# ---------------------------------------------------------------- weights (CPU)
def _fetch_one(key: str, spec: dict) -> dict:
    from huggingface_hub import hf_hub_download
    t0 = time.time()
    d = Path("/w20") / key
    man, checks = {}, {}
    for f, meta in sorted(spec["files"].items()):
        p = Path(hf_hub_download(spec["repo"], f, revision=spec["revision"], local_dir=str(d)))
        h = sha_path(p)
        if meta.get("sha256"):
            assert h == meta["sha256"], f"{key}/{f}: sha256 {h} != hub LFS {meta['sha256']}"
            checks[f] = "lfs_sha256"
        else:
            g = git_blob_sha(p)
            assert g == meta["blob_id"], f"{key}/{f}: git blob {g} != hub {meta['blob_id']}"
            checks[f] = "git_blob"
        assert p.stat().st_size == meta["size"], f"{key}/{f}: size"
        man[f"{key}/{f}"] = h
    shutil.rmtree(d / ".cache", ignore_errors=True)
    extra = sorted(str(p.relative_to(d)) for p in d.rglob("*") if p.is_file() and str(p.relative_to(d)) not in spec["files"])
    assert not extra, f"{key}: unexpected files {extra}"
    Path(f"/w20/{key}.MANIFEST.json").write_text(json.dumps({"repo": spec["repo"], "revision": spec["revision"],
                                                             "files": man}, indent=1, sort_keys=True))
    V20.commit()
    return {"key": key, "files": man, "checks": checks, "s": round(time.time() - t0, 1)}


fetch_one = APP.function(image=FETCH_IMAGE, cpu=1.0, memory=2048, timeout=FETCH_TIMEOUT_S,
                         volumes={"/w20": V20})(_fetch_one)


@APP.local_entrypoint()
def fetch():
    exp = json.loads((ROOT / "runs/fa_e20/expected_files.json").read_text())
    keys = [k for k in os.environ.get("E20_FETCH", ",".join(TUNES)).split(",") if k]
    calls = {k: fetch_one.spawn(k, exp[k]) for k in keys}
    out = {}
    for k, c in calls.items():
        try:
            out[k] = c.get()
            print(f"{k}: {len(out[k]['files'])} files ok in {out[k]['s']} s", flush=True)
        except Exception as x:  # noqa: BLE001
            print(f"{k}: fetch failed: {x!r}", flush=True)
    p = ROOT / "runs/fa_e20/weights_manifest.json"
    old = json.loads(p.read_text()) if p.exists() else {"volume": "fa-e20-weights", "models": {}}
    old["models"].update(out)
    p.write_text(json.dumps(old, indent=1, sort_keys=True) + "\n")


# ---------------------------------------------------------------- local side
def bundle(data_paths: list[str]) -> tuple[bytes, dict]:
    dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no", "--", *WATCH], cwd=ROOT,
                           capture_output=True, text=True, check=True).stdout.strip()
    if dirty:
        raise SystemExit(f"refusing: uncommitted changes in watched paths:\n{dirty}")
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True,
                          check=True).stdout.strip()
    code = subprocess.run(["git", "archive", "--format=tar", head], cwd=ROOT, capture_output=True, check=True).stdout
    buf = io.BytesIO()
    files = {}
    with tarfile.open(fileobj=buf, mode="w:gz") as t:
        src = tarfile.open(fileobj=io.BytesIO(code))
        for m in src.getmembers():
            t.addfile(m, src.extractfile(m) if m.isfile() else None)
        for dp in data_paths:
            for p in sorted((ROOT / dp).rglob("*")) if (ROOT / dp).is_dir() else [ROOT / dp]:
                if p.is_file():
                    rel = str(p.relative_to(ROOT))
                    files[rel] = sha256(p.read_bytes())
                    t.add(p, arcname=rel)
        mb = json.dumps({"head": head, "data": files}, sort_keys=True).encode()
        ti = tarfile.TarInfo("BUNDLE.json")
        ti.size = len(mb)
        t.addfile(ti, io.BytesIO(mb))
    data = buf.getvalue()
    return data, {"head": head, "n_data": len(files), "bytes": len(data), "sha256": sha256(data)}


# ---------------------------------------------------------------- container side
def _check_weights(key: str) -> tuple[Path, int]:
    if key in ("qwen3b", "qwen3b_base"):
        sub = "instruct" if key == "qwen3b" else "base"
        files = {r.lstrip("/"): h for r, h in json.loads(Path("/v13/MANIFEST.json").read_text()).items()}
        mount = Path("/v13")
    else:
        sub, mount = key, Path("/w20")
        files = json.loads((mount / f"{key}.MANIFEST.json").read_text())["files"]
    n = 0
    for r, h in files.items():
        if not r.startswith(sub + "/"):
            continue
        assert sha_path(mount / r) == h, f"weight sha mismatch {r}"
        n += 1
    assert n > 0, f"no weight files for {key}"
    return mount / sub, n


def _job(blob: bytes, cfg: dict) -> bytes:
    t0 = time.time()
    key = cfg["model"]
    import tempfile
    work = Path(tempfile.mkdtemp(prefix="work-", dir="/"))   # Modal may reuse a warm container for the next input
    with tarfile.open(fileobj=io.BytesIO(blob)) as t:
        t.extractall(work, filter="data")
    bm = json.loads((work / "BUNDLE.json").read_text())
    for rel, h in bm["data"].items():
        assert sha256((work / rel).read_bytes()) == h, f"data sha mismatch {rel}"
    wdir, n_w = _check_weights(key)
    outrel = cfg["outrel"]
    out = work / outrel
    vol_dir = Path("/o/runs") / cfg["run_name"] / key
    if cfg.get("resume_from"):
        src = Path("/o/runs") / cfg["resume_from"] / key
        if src.exists():
            shutil.copytree(src, out / key, dirs_exist_ok=True)
    (out / key).mkdir(parents=True, exist_ok=True)
    log = open(out / key / "modal.log", "a")

    def note(msg: str) -> None:
        log.write(f"[{time.strftime('%H:%M:%S')} +{time.time() - t0:.0f}s] {msg}\n")
        log.flush()

    note(f"bundle head {bm['head']} data {len(bm['data'])} ok; {key} weights {n_w} files ok at {wdir}; cfg {cfg}")
    env = {**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "PYTHONPATH": f"{work}:{work}/scripts",
           "PYTHONUNBUFFERED": "1"}
    (out / key / "env.txt").write_text(subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True,
                                                      text=True).stdout)
    (out / key / "gpu.txt").write_text(subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout)
    left = cfg["hard_s"] - (time.time() - t0)
    margin = cfg.get("margin_s", MARGIN_S)
    cmd = [sys.executable, "scripts/fa_e20_tunes.py", "run", "--stage", cfg["stage"], "--model", key, "--root",
           str(out), "--device", "cuda", "--weights", str(wdir), "--deadline-s", str(int(max(30, left - margin)))]
    if cfg.get("stop_after_s"):
        cmd += ["--stop-after-s", str(cfg["stop_after_s"])]
    if cfg.get("freeze_sha256"):
        cmd += ["--freeze-sha", cfg["freeze_sha256"]]
    note(f"start: {' '.join(cmd[1:])}")
    ts = time.time()
    with open(out / key / "run.out", "a") as f:
        try:
            rc = subprocess.run(cmd, cwd=work, env=env, stdout=f, stderr=subprocess.STDOUT,
                                timeout=max(20, left - max(10, margin // 3))).returncode
        except subprocess.TimeoutExpired:
            rc = -9
    (out / key / "job.json").write_text(json.dumps({"head": bm["head"], "cfg": cfg, "rc": rc,
                                                    "run_s": round(time.time() - ts, 1), "pre_s": round(ts - t0, 1),
                                                    "total_s": round(time.time() - t0, 1)}, indent=1) + "\n")
    note(f"end rc {rc} in {time.time() - ts:.0f}s")
    log.close()
    vol_dir.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(out / key, vol_dir, dirs_exist_ok=True)     # the full tree stays on the volume
    OVOL.commit()
    buf = io.BytesIO()
    survey = cfg["stage"] == "SURVEY"
    with tarfile.open(fileobj=buf, mode="w:gz") as t:
        t.add(out / key, arcname=f"{outrel}/{key}",
              filter=(lambda ti: None if survey and any(f"/{d}/" in ti.name + "/" for d in ROW_DIRS) else ti))
    shutil.rmtree(work, ignore_errors=True)
    return buf.getvalue()


job = APP.function(image=IMAGE, gpu="L40S", timeout=600, cpu=4.0, memory=49152,
                   volumes={"/v13": V13, "/w20": V20, "/o": OVOL})(_job)


def hard_caps(default: int, overrides: str) -> dict:
    """E20_HARD_S plus per-model overrides 'k:s,k:s'."""
    caps = {m: default for m in MODELS}
    for item in filter(None, overrides.split(",")):
        k, s = item.split(":")
        assert k in caps, k
        caps[k] = int(s)
    return caps


@APP.local_entrypoint()
def main():
    e = os.environ
    gpu, stage, outrel = e["E20_GPU"], e["E20_STAGE"], e["E20_OUTREL"]
    models = [m for m in e.get("E20_MODELS", ",".join(MODELS)).split(",") if m]
    if stage not in ("SURVEY", "RUN") or not set(models) <= set(MODELS):
        raise SystemExit(f"stage {stage!r} / models {models}")
    caps = hard_caps(int(e["E20_HARD_S"]), e.get("E20_HARD_S_OVERRIDES", ""))
    if any((ROOT / outrel / m / "status.json").exists() for m in models):
        raise SystemExit(f"refusing: {outrel} already holds outputs (a new job needs a new dir)")
    cfg = {"stage": stage, "gpu": gpu, "outrel": outrel, "run_name": e["E20_RUN_NAME"]}
    if e.get("E20_RESUME"):
        cfg["resume_from"] = e["E20_RESUME"]
    if e.get("E20_MARGIN_S"):
        cfg["margin_s"] = int(e["E20_MARGIN_S"])
    stop_after = {m: int(s) for m, s in (x.split(":") for x in filter(None, e.get("E20_STOP_AFTER", "").split(",")))}
    if stage == "RUN":
        fz = ROOT / "runs/fa_e20/freeze.json"
        tracked = subprocess.run(["git", "ls-files", "--error-unmatch", str(fz.relative_to(ROOT))], cwd=ROOT,
                                 capture_output=True).returncode == 0
        if not tracked:
            raise SystemExit("refusing RUN: runs/fa_e20/freeze.json is not committed")
        cfg["freeze_sha256"] = sha256(fz.read_bytes())
    blob, meta = bundle(DATA)
    print(json.dumps({"bundle": meta, "cfg": cfg, "models": models, "caps": {m: caps[m] for m in models}}), flush=True)
    calls = {}
    for m in models:
        c = {**cfg, "model": m, "hard_s": caps[m], **({"stop_after_s": stop_after[m]} if m in stop_after else {})}
        calls[m] = job.with_options(gpu=gpu, timeout=caps[m]).spawn(blob, c)
    for m, c in calls.items():
        try:
            res = c.get()
        except Exception as x:  # noqa: BLE001
            print(f"{m}: job failed: {x!r}", flush=True)
            continue
        with tarfile.open(fileobj=io.BytesIO(res)) as t:
            t.extractall(ROOT, filter="data")
        print(f"{m}: copied back to {outrel}/{m}", flush=True)
    (ROOT / outrel / "bundle.json").write_text(json.dumps({**meta, **cfg, "models": models,
                                                           "caps": {m: caps[m] for m in models}}, indent=1) + "\n")


if __name__ == "__main__":
    if sys.argv[1:2] == ["bundle"]:
        print(json.dumps(bundle(DATA)[1], indent=1))
    else:
        raise SystemExit(__doc__)
