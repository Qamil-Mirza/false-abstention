#!/usr/bin/env python
"""E13 Modal runner (research/plans/2026-12-01-fa-e13-qwen-transplant.md Task 4; spec
docs/superpowers/specs/2026-12-01-fa-e13-qwen-transplant-design.md). One GPU job per run, both Qwen 2.5 3B checkpoints
resident, fp32, TF32 off (fa_e1.engine settings, used by scripts/fa_e13_transplant.py).

Local commands (no compute is billed by these):
    .venv/bin/python scripts/fa_e13_modal.py upload      # weights -> Modal volume fa-e13-weights (once; shas recorded)
    .venv/bin/python scripts/fa_e13_modal.py bundle      # build + print the code/data bundle (dry run)
Paid run (only on the user's own line in the Executor pane; the Modal timeout is the hard cap):
    set -a; . scripts/fa_e13_plan.env; set +a
    .venv/bin/modal run --detach scripts/fa_e13_modal.py::main

The bundle is `git archive HEAD` (committed code, refuses a dirty tree in the watched paths) plus the uncommitted input
data in DATA_PATHS, each file sha256-listed; the container checks the list, the weight manifest, runs the `model`
tests first (stop on failure), then E13_CMDS in order. Outputs go to the volume fa-e13-out (/runs/<run_id>) and back
to E13_OUTREL locally.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import subprocess
import sys
import tarfile
import time
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
APP = modal.App("fa-e13")
WVOL = modal.Volume.from_name("fa-e13-weights", create_if_missing=True)
OVOL = modal.Volume.from_name("fa-e13-out", create_if_missing=True)
PIP = ["transformers==5.17.0", "accelerate==1.16.0", "numpy==2.1.2", "safetensors==0.8.0", "tokenizers==0.23.3",
       "scipy==1.18.1", "Jinja2==3.1.6", "huggingface_hub==1.33.0", "pytest==8.4.2"]
IMAGE = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("torch==2.8.0", index_url="https://download.pytorch.org/whl/cu128")
         .pip_install(*PIP))
SNAP = {"instruct": ("Qwen--Qwen2.5-3B-Instruct", "aa8e72537993ba99e69dfaafa59ed015b17504d1"),
        "base": ("Qwen--Qwen2.5-3B", "3aab1f1954e9cc14eb9509a215f9e5ca08227a9b")}
WATCH = ("scripts", "tests", "analysis", "runs/fa_e13", "runs/fa_e2", "runs/fa_e9_a7", "docs/superpowers/specs",
         "research/plans")
TESTS = "tests/test_fa_e13_transplant.py"


def sha256(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


# ---------------------------------------------------------------- local side
def snapshot_files(which: str) -> list[tuple[Path, str]]:
    repo, rev = SNAP[which]
    d = Path.home() / ".cache/huggingface/hub" / f"models--{repo}" / "snapshots" / rev
    return [(p, f"/{which}/{p.relative_to(d)}") for p in sorted(d.rglob("*")) if p.is_file()]


def upload() -> dict:
    """Weights + tokenizers to fa-e13-weights with a sha256 manifest (resolved snapshot files, not blob symlinks)."""
    man = {}
    with WVOL.batch_upload(force=True) as b:
        for which in SNAP:
            for p, remote in snapshot_files(which):
                h = hashlib.sha256()
                with open(p, "rb") as f:
                    for chunk in iter(lambda: f.read(1 << 24), b""):
                        h.update(chunk)
                man[remote] = h.hexdigest()
                b.put_file(str(p), remote)
        b.put_file(io.BytesIO(json.dumps(man, indent=1, sort_keys=True).encode()), "/MANIFEST.json")
    out = ROOT / "runs/fa_e13/weights_manifest.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"volume": "fa-e13-weights", "snapshots": SNAP, "files": man}, indent=1) + "\n")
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
@APP.function(image=IMAGE, gpu="L40S", timeout=600, cpu=4.0, memory=49152, volumes={"/w": WVOL, "/o": OVOL})
def job(blob: bytes, cfg: dict) -> bytes:
    t0 = time.time()
    work = Path("/work")
    work.mkdir()
    with tarfile.open(fileobj=io.BytesIO(blob)) as t:
        t.extractall(work, filter="data")
    bm = json.loads((work / "BUNDLE.json").read_text())
    for rel, h in bm["data"].items():
        assert sha256((work / rel).read_bytes()) == h, f"data sha mismatch {rel}"
    man = json.loads(Path("/w/MANIFEST.json").read_text())
    for remote, h in man.items():
        p = Path("/w") / remote.lstrip("/")
        hh = hashlib.sha256()
        with open(p, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 24), b""):
                hh.update(chunk)
        assert hh.hexdigest() == h, f"weight sha mismatch {remote}"
    outrel = cfg["outrel"]
    out = work / outrel
    out.mkdir(parents=True, exist_ok=True)
    if cfg["stage"] == "STUB" and not (out / "rows.json").exists():   # stub reads W's committed rows (no generator)
        (out / "rows.json").write_bytes((work / "runs/fa_e13/W/rows.json").read_bytes())
    log = open(out / "modal.log", "a")

    def note(msg: str) -> None:
        log.write(f"[{time.strftime('%H:%M:%S')} +{time.time() - t0:.0f}s] {msg}\n")
        log.flush()

    note(f"bundle head {bm['head']} data {len(bm['data'])} files ok; weights {len(man)} files ok; cfg {cfg}")
    env = {**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "PYTHONPATH": f"{work}:{work}/scripts",
           "E13_W_INSTRUCT": "/w/instruct", "E13_W_BASE": "/w/base", "E13_OUT": str(out), "E13_STUB_OUT": str(out),
           "E13_STAGE": cfg["stage"], "E13_TWO_MODELS": "1", "E13_TEST_DEVICE": "cuda", "PYTHONUNBUFFERED": "1"}
    (out / "env.txt").write_text(subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True,
                                                text=True).stdout)
    (out / "gpu.txt").write_text(subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout)
    steps = []
    if cfg.get("model_tests", True):
        steps.append(("model_tests", [sys.executable, "-m", "pytest", "-q", "-m", "model", TESTS]))
    for c in cfg["cmds"]:
        steps.append((c, [sys.executable, "scripts/fa_e13_transplant.py", *c.split(), "--device", "cuda"]))
    status = {"head": bm["head"], "stage": cfg["stage"], "gpu": cfg["gpu"], "steps": []}
    hard_s = cfg["hard_s"]
    for name, cmd in steps:
        left = hard_s - (time.time() - t0)                       # keep ~3 min for copy-back before Modal's kill
        if name != "model_tests":
            cmd = [*cmd, "--deadline-s", str(int(max(30, left - 240)))]
        note(f"start {name}: {' '.join(cmd[1:])}")
        ts = time.time()
        with open(out / f"{name.split()[0]}.out", "a") as f:
            try:
                rc = subprocess.run(cmd, cwd=work, env=env, stdout=f, stderr=subprocess.STDOUT,
                                    timeout=max(20, left - 150)).returncode
            except subprocess.TimeoutExpired:
                rc = -9
        status["steps"].append({"name": name, "rc": rc, "s": round(time.time() - ts, 1)})
        note(f"end {name} rc {rc} in {time.time() - ts:.0f}s")
        if rc != 0:
            status["stopped"] = name
            break
    status["total_s"] = round(time.time() - t0, 1)
    (out / "status.json").write_text(json.dumps(status, indent=1) + "\n")
    note("done")
    log.close()
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as t:
        t.add(out, arcname=outrel)
    data = buf.getvalue()
    dst = Path("/o/runs") / cfg["run_id"]
    dst.mkdir(parents=True, exist_ok=True)
    (dst / "out.tar.gz").write_bytes(data)
    OVOL.commit()
    return data


@APP.local_entrypoint()
def main():
    e = os.environ
    gpu, hard_s, stage, outrel = e["E13_GPU"], int(e["E13_HARD_S"]), e["E13_STAGE"], e["E13_OUTREL"]
    cmds = [c.strip() for c in e["E13_CMDS"].split(";") if c.strip()]
    data_paths = [p for p in e.get("E13_DATA", "").split(":") if p]
    if stage == "S63":
        fz = ROOT / "runs/fa_e13/freeze.json"
        if not fz.exists() or subprocess.run(["git", "ls-files", "--error-unmatch", str(fz)], cwd=ROOT,
                                             capture_output=True).returncode:
            raise SystemExit("refusing S63: runs/fa_e13/freeze.json missing or not committed")
    blob, meta = bundle(data_paths)
    run_id = f"{stage}-{gpu}-{time.strftime('%Y%m%dT%H%M%S')}"
    cfg = {"stage": stage, "gpu": gpu, "cmds": cmds, "outrel": outrel, "run_id": run_id, "hard_s": hard_s,
           "model_tests": e.get("E13_MODEL_TESTS", "1") == "1"}
    print(json.dumps({"run_id": run_id, "bundle": meta, "hard_s": hard_s, "cfg": cfg}), flush=True)
    data = job.with_options(gpu=gpu, timeout=hard_s).remote(blob, cfg)
    with tarfile.open(fileobj=io.BytesIO(data)) as t:
        t.extractall(ROOT, filter="data")
    (ROOT / outrel / "bundle.json").write_text(json.dumps({**meta, "run_id": run_id, "hard_s": hard_s}, indent=1) + "\n")
    print(f"copied back to {outrel}", flush=True)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "upload":
        print(json.dumps(upload(), indent=1))
    elif cmd == "bundle":
        print(json.dumps(bundle([p for p in os.environ.get("E13_DATA", "").split(":") if p])[1], indent=1))
    else:
        raise SystemExit(__doc__)
