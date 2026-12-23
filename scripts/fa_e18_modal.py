#!/usr/bin/env python
"""E18 Modal job (spec docs/superpowers/specs/2026-12-20-fa-e18-neutral-battery-design.md; modelled on
scripts/fa_e17_modal.py). The container imports this file, so it imports no project module at load time; it runs
scripts/fa_e18_battery.py as a subprocess, one job per model (the four in parallel), fp32 HF engine, L40S.

Weights (each file sha-checked in the container against its volume manifest):
- qwen3b: fa-e13-weights /instruct (Qwen2.5-3B-Instruct aa8e7253, full snapshot; E16/E17);
- llama3b: fa-e14-weights /llama3b (Llama-3.2-3B-Instruct 0cb88a4f; E14/E15);
- gemma4b, phi4mini: fa-e18-weights /gemma4b, /phi4mini (the pinned local snapshots, uploaded by `upload`).

Stages: STUB (W rows, N1; job a stops early, job b resumes from job a's rows on the volume; only timing / memory /
status come back to the laptop, no row file: nobody reads output before the freeze) and RUN (after the committed
freeze: stage 0 on 16 W rows -> gate, then seed 70; every row file comes back).

    .venv/bin/python scripts/fa_e18_modal.py upload           # local -> fa-e18-weights (free; no compute)
Paid (only on the user's own line in the Executor pane; the Modal timeout is the hard cap per job):
    set -a; . scripts/fa_e18_<stage>.env; set +a; .venv/bin/modal run --detach scripts/fa_e18_modal.py::main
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
APP = modal.App("fa-e18")
V13 = modal.Volume.from_name("fa-e13-weights", create_if_missing=False)
V14 = modal.Volume.from_name("fa-e14-weights", create_if_missing=False)
V18 = modal.Volume.from_name("fa-e18-weights", create_if_missing=True)
OVOL = modal.Volume.from_name("fa-e18-out", create_if_missing=True)
PIP = ["transformers==5.17.0", "accelerate==1.16.0", "numpy==2.1.2", "safetensors==0.8.0", "tokenizers==0.23.3",
       "scipy==1.18.1", "Jinja2==3.1.6", "huggingface_hub==1.33.0", "pytest==8.4.2"]      # E16 / E17's image
IMAGE = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("torch==2.8.0", index_url="https://download.pytorch.org/whl/cu128")
         .pip_install(*PIP))
MODELS = ("qwen3b", "llama3b", "gemma4b", "phi4mini")
# model -> (mount, dir inside the mount, manifest path, manifest kind)
WEIGHTS = {"qwen3b": ("/v13", "instruct", "/v13/MANIFEST.json", "e13"),
           "llama3b": ("/v14", "llama3b", "/v14/MANIFEST.json", "e14"),
           "gemma4b": ("/v18", "gemma4b", "/v18/MANIFEST.json", "e18"),
           "phi4mini": ("/v18", "phi4mini", "/v18/MANIFEST.json", "e18")}
LOCAL_SNAP = {"gemma4b": ("models--google--gemma-3-4b-it", "093f9f388b31de276ce2de164bdc2081324b9767"),
              "phi4mini": ("models--microsoft--Phi-4-mini-instruct", "cfbefacb99257ffa30c83adab238a50856ac3083")}
WATCH = ("scripts", "tests", "analysis", "runs/fa_e18", "docs/superpowers/specs", "pyproject.toml")
MARGIN_S = 150
ROW_DIRS = ("b0", "step")                         # never copied back from a STUB


def sha256(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha_path(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------- local side
def upload() -> dict:
    """gemma4b and phi4mini (the pinned local snapshots, resolved files) to fa-e18-weights with a sha manifest."""
    man = {}
    with V18.batch_upload(force=True) as b:
        for key, (repo, rev) in LOCAL_SNAP.items():
            d = Path.home() / ".cache/huggingface/hub" / repo / "snapshots" / rev
            for p in sorted(d.rglob("*")):
                if p.is_file():
                    remote = f"{key}/{p.relative_to(d)}"
                    man[remote] = sha_path(p.resolve())
                    b.put_file(str(p.resolve()), "/" + remote)
        b.put_file(io.BytesIO(json.dumps({"files": man, "snapshots": LOCAL_SNAP}, indent=1, sort_keys=True).encode()),
                   "/MANIFEST.json")
    out = ROOT / "runs/fa_e18/weights_manifest.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"volume": "fa-e18-weights", "snapshots": LOCAL_SNAP, "files": man}, indent=1) + "\n")
    return {"files": len(man), "manifest": str(out.relative_to(ROOT))}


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
    mount, sub, man_path, kind = WEIGHTS[key]
    man = json.loads(Path(man_path).read_text())
    files = man if kind == "e13" else man["files"]
    n = 0
    for remote, h in files.items():
        r = remote.lstrip("/")
        if not r.startswith(sub + "/"):
            continue
        assert sha_path(Path(mount) / r) == h, f"weight sha mismatch {r}"
        n += 1
    assert n > 0, f"no weight files for {key}"
    return Path(mount) / sub, n


def _job(blob: bytes, cfg: dict) -> bytes:
    t0 = time.time()
    key = cfg["model"]
    work = Path("/work")
    work.mkdir()
    with tarfile.open(fileobj=io.BytesIO(blob)) as t:
        t.extractall(work, filter="data")
    bm = json.loads((work / "BUNDLE.json").read_text())
    for rel, h in bm["data"].items():
        assert sha256((work / rel).read_bytes()) == h, f"data sha mismatch {rel}"
    wdir, n_w = _check_weights(key)
    outrel = cfg["outrel"]
    out = work / outrel
    out.mkdir(parents=True, exist_ok=True)
    vol_dir = Path("/o/runs") / cfg["run_name"] / key
    if cfg.get("resume_from"):                       # stub b / a resumed run: the earlier job's tree on the volume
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
    cmd = [sys.executable, "scripts/fa_e18_battery.py", "run", "--stage", cfg["stage"], "--model", key, "--root",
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
    stub = cfg["stage"] == "STUB"
    with tarfile.open(fileobj=buf, mode="w:gz") as t:
        t.add(out / key, arcname=f"{outrel}/{key}",
              filter=(lambda ti: None if stub and any(f"/{d}/" in ti.name + "/" for d in ROW_DIRS) else ti))
    return buf.getvalue()


job = APP.function(image=IMAGE, gpu="L40S", timeout=600, cpu=4.0, memory=49152,
                   volumes={"/v13": V13, "/v14": V14, "/v18": V18, "/o": OVOL})(_job)


@APP.local_entrypoint()
def main():
    e = os.environ
    gpu, hard_s, stage, outrel = e["E18_GPU"], int(e["E18_HARD_S"]), e["E18_STAGE"], e["E18_OUTREL"]
    models = [m for m in e.get("E18_MODELS", ",".join(MODELS)).split(",") if m]
    if stage not in ("STUB", "SURVEY", "RUN") or not set(models) <= set(MODELS):
        raise SystemExit(f"stage {stage!r} / models {models}")
    if any((ROOT / outrel / m / "status.json").exists() for m in models):
        raise SystemExit(f"refusing: {outrel} already holds outputs (a new job needs a new dir)")
    cfg = {"stage": stage, "gpu": gpu, "outrel": outrel, "hard_s": hard_s, "run_name": e["E18_RUN_NAME"]}
    if e.get("E18_RESUME"):
        cfg["resume_from"] = e["E18_RESUME"]
    if e.get("E18_MARGIN_S"):
        cfg["margin_s"] = int(e["E18_MARGIN_S"])
    if e.get("E18_STOP_AFTER_S"):
        cfg["stop_after_s"] = int(e["E18_STOP_AFTER_S"])
    data = ["runs/fa_e1/rows70.jsonl"]
    if stage == "RUN":
        fz = ROOT / "runs/fa_e18/freeze.json"
        tracked = subprocess.run(["git", "ls-files", "--error-unmatch", str(fz.relative_to(ROOT))], cwd=ROOT,
                                 capture_output=True).returncode == 0
        if not tracked:
            raise SystemExit("refusing RUN: runs/fa_e18/freeze.json is not committed")
        cfg["freeze_sha256"] = sha256(fz.read_bytes())
    blob, meta = bundle(data)
    print(json.dumps({"bundle": meta, "cfg": cfg, "models": models}), flush=True)
    calls = {m: job.with_options(gpu=gpu, timeout=hard_s).spawn(blob, {**cfg, "model": m}) for m in models}
    for m, c in calls.items():
        try:
            res = c.get()
        except Exception as x:  # noqa: BLE001
            print(f"{m}: job failed: {x!r}", flush=True)
            continue
        with tarfile.open(fileobj=io.BytesIO(res)) as t:
            t.extractall(ROOT, filter="data")
        print(f"{m}: copied back to {outrel}/{m}", flush=True)
    (ROOT / outrel / "bundle.json").write_text(json.dumps({**meta, **cfg, "models": models}, indent=1) + "\n")


if __name__ == "__main__":
    if sys.argv[1:2] == ["upload"]:
        print(json.dumps(upload(), indent=1))
    elif sys.argv[1:2] == ["bundle"]:
        print(json.dumps(bundle(["runs/fa_e1/rows70.jsonl"])[1], indent=1))
    else:
        raise SystemExit(__doc__)
