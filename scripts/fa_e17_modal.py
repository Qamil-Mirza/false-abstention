#!/usr/bin/env python
"""E17 Modal job (plan research/plans/2026-12-20-fa-e17-bias-sweep-N.md; modelled on scripts/fa_e13_modal.py and
scripts/fa_e16_modal_fp32.py). The container imports this file, so it imports no project module at load time: the
local entrypoint imports scripts/fa_e17_bias_sweep.py for the input list, and the container runs that driver as a
subprocess (`run --stage STUB|RUN`). fp32 HF engine (E16's image pins), L40S, weights from fa-e13-weights (/instruct,
Qwen2.5-3B-Instruct aa8e7253, sha-checked), outputs back to E17_OUTREL and to the volume fa-e17-out.

Paid (only on the user's own line in the Executor pane; the Modal timeout is the hard cap):
    set -a; . scripts/fa_e17_<stage>.env; set +a; .venv/bin/modal run --detach scripts/fa_e17_modal.py::main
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


def sha256(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


PIP = ["transformers==5.17.0", "accelerate==1.16.0", "numpy==2.1.2", "safetensors==0.8.0", "tokenizers==0.23.3",
       "scipy==1.18.1", "Jinja2==3.1.6", "huggingface_hub==1.33.0", "pytest==8.4.2"]
WATCH = ("scripts", "tests", "memctl", "runs/fa_e17/inputs.json", "runs/exp53/manifest.json", "research/plans",
         "pyproject.toml")
WEIGHTS_PREFIX = "/instruct/"
MARGIN_S = 150                                             # the driver stops new batches this long before the cap

APP = modal.App("fa-e17")
WVOL = modal.Volume.from_name("fa-e13-weights", create_if_missing=False)
OVOL = modal.Volume.from_name("fa-e17-out", create_if_missing=True)
IMAGE = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("torch==2.8.0", index_url="https://download.pytorch.org/whl/cu128")
         .pip_install(*PIP))


def bundle(data_paths: list[str]) -> tuple[bytes, dict]:
    dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no", "--", *WATCH], cwd=ROOT,
                           capture_output=True, text=True, check=True).stdout.strip()
    if dirty:
        raise SystemExit(f"refusing: uncommitted changes in watched paths:\n{dirty}")
    if subprocess.run(["git", "ls-files", "--error-unmatch", "runs/fa_e17/inputs.json"], cwd=ROOT,
                      capture_output=True).returncode != 0:
        raise SystemExit("refusing: runs/fa_e17/inputs.json is not committed")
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


def _job(blob: bytes, cfg: dict) -> bytes:
    t0 = time.time()
    work = Path("/work")
    work.mkdir()
    with tarfile.open(fileobj=io.BytesIO(blob)) as t:
        t.extractall(work, filter="data")
    bm = json.loads((work / "BUNDLE.json").read_text())
    for rel, h in bm["data"].items():
        assert sha256((work / rel).read_bytes()) == h, f"data sha mismatch {rel}"
    inp = json.loads((work / "runs/fa_e17/inputs.json").read_text())
    for rel, h in inp["files"].items():
        assert sha256((work / rel).read_bytes()) == h, f"input sha mismatch {rel}"
    man = json.loads(Path("/w/MANIFEST.json").read_text())
    n_w = 0
    for remote, h in man.items():
        if not remote.startswith(WEIGHTS_PREFIX):
            continue
        hh = hashlib.sha256()
        with open(Path("/w") / remote.lstrip("/"), "rb") as f:
            for chunk in iter(lambda: f.read(1 << 24), b""):
                hh.update(chunk)
        assert hh.hexdigest() == h, f"weight sha mismatch {remote}"
        n_w += 1
    outrel = cfg["outrel"]
    out = work / outrel
    out.mkdir(parents=True, exist_ok=True)
    if cfg.get("resume_from"):                              # stub b: start from stub a's rows (a new container)
        src = work / cfg["resume_from"]
        for sub in ("arms", "timing.json"):
            if (src / sub).is_dir():
                shutil.copytree(src / sub, out / sub, dirs_exist_ok=True)
            elif (src / sub).exists():
                shutil.copyfile(src / sub, out / sub)
    log = open(out / "modal.log", "a")

    def note(msg: str) -> None:
        log.write(f"[{time.strftime('%H:%M:%S')} +{time.time() - t0:.0f}s] {msg}\n")
        log.flush()

    note(f"bundle head {bm['head']} data {len(bm['data'])} files ok; inputs {len(inp['files'])} ok; "
         f"instruct weights {n_w} files ok; cfg {cfg}")
    env = {**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "PYTHONPATH": f"{work}:{work}/scripts",
           "PYTHONUNBUFFERED": "1", "E17_IN_JOB": "1"}
    (out / "env.txt").write_text(subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True,
                                                text=True).stdout)
    (out / "gpu.txt").write_text(subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout)
    left = cfg["hard_s"] - (time.time() - t0)
    cmd = [sys.executable, "scripts/fa_e17_bias_sweep.py", "run", "--stage", cfg["stage"], "--root", str(out),
           "--device", "cuda", "--snapshot", "/w/instruct", "--deadline-s", str(int(max(30, left - MARGIN_S)))]
    if cfg.get("stop_after_s"):
        cmd += ["--stop-after-s", str(cfg["stop_after_s"])]
    note(f"start: {' '.join(cmd[1:])}")
    ts = time.time()
    with open(out / "run.out", "a") as f:
        try:
            rc = subprocess.run(cmd, cwd=work, env=env, stdout=f, stderr=subprocess.STDOUT,
                                timeout=max(20, left - 60)).returncode
        except subprocess.TimeoutExpired:
            rc = -9
    status = {"head": bm["head"], "cfg": cfg, "rc": rc, "run_s": round(time.time() - ts, 1),
              "pre_s": round(ts - t0, 1), "total_s": round(time.time() - t0, 1)}
    (out / "status.json").write_text(json.dumps(status, indent=1) + "\n")
    note(f"end rc {rc} in {time.time() - ts:.0f}s")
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


job = APP.function(image=IMAGE, gpu="L40S", timeout=600, cpu=4.0, memory=49152,
                   volumes={"/w": WVOL, "/o": OVOL})(_job)


@APP.local_entrypoint()
def main():
    e = os.environ
    gpu, hard_s, stage, outrel = e["E17_GPU"], int(e["E17_HARD_S"]), e["E17_STAGE"], e["E17_OUTREL"]
    if stage not in ("STUB", "RUN"):
        raise SystemExit(f"stage {stage!r}")
    if (ROOT / outrel / "arms").exists():
        raise SystemExit(f"refusing: {outrel} already holds arm outputs (a new job needs a new dir)")
    cfg = {"stage": stage, "gpu": gpu, "outrel": outrel, "hard_s": hard_s}
    sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
    import fa_e17_bias_sweep as D                        # local only (project modules)
    data_paths = D.input_paths()
    if e.get("E17_RESUME"):
        cfg["resume_from"] = e["E17_RESUME"]
        data_paths += [f"{e['E17_RESUME']}/arms", f"{e['E17_RESUME']}/timing.json"]
    if e.get("E17_STOP_AFTER_S"):
        cfg["stop_after_s"] = int(e["E17_STOP_AFTER_S"])
    blob, meta = bundle(data_paths)
    cfg["run_id"] = f"{stage}-{gpu}-{time.strftime('%Y%m%dT%H%M%S')}"
    print(json.dumps({"bundle": meta, "cfg": cfg}), flush=True)
    data = job.with_options(gpu=gpu, timeout=hard_s).remote(blob, cfg)
    with tarfile.open(fileobj=io.BytesIO(data)) as t:
        t.extractall(ROOT, filter="data")
    (ROOT / outrel / "bundle.json").write_text(json.dumps({**meta, "run_id": cfg["run_id"], "hard_s": hard_s},
                                                          indent=1) + "\n")
    print(f"copied back to {outrel}", flush=True)


if __name__ == "__main__":
    raise SystemExit(__doc__)
