#!/usr/bin/env python
"""E16 rev 2 Modal runner: the fp32 HF engine on one GPU (spec Amendment 1, plan Task 4; modelled on
scripts/fa_e13_modal.py). One job per run; stages STUB (W, run twice as two separate jobs) and S67 (after the rev-2
freeze is committed).

The bundle is `git archive HEAD` (committed code; refuses a dirty tree in the watched paths) without runs/fa_e16/S67/
(the vLLM outputs and the sealed file never travel), plus the uncommitted data paths in E16_DATA (sha256-listed; none
are needed: the inputs are the committed prompts files). The container checks the bundle list and the sha of the
/instruct weights in fa-e13-weights (Qwen2.5-3B-Instruct at aa8e7253), writes env.txt / gpu.txt, then runs
`scripts/fa_e16_fp32.py gen --stage <STAGE>` with a deadline that stops new chunks ~4 min before the cap. Outputs go
back to E16_OUTREL locally and to the volume fa-e16-out (/runs/<run_id>/out.tar.gz).

Paid runs (only on the user's own line; the Modal timeout is the hard cap):
    set -a; . scripts/fa_e16_fp32_stub_a.env; set +a; .venv/bin/modal run --detach scripts/fa_e16_modal_fp32.py::main
    set -a; . scripts/fa_e16_fp32_stub_b.env; set +a; .venv/bin/modal run --detach scripts/fa_e16_modal_fp32.py::main
Dry run (no compute): .venv/bin/python scripts/fa_e16_modal_fp32.py bundle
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
APP = modal.App("fa-e16-fp32")
WVOL = modal.Volume.from_name("fa-e13-weights", create_if_missing=False)
OVOL = modal.Volume.from_name("fa-e16-out", create_if_missing=True)
PIP = ["transformers==5.17.0", "accelerate==1.16.0", "numpy==2.1.2", "safetensors==0.8.0", "tokenizers==0.23.3",
       "scipy==1.18.1", "Jinja2==3.1.6", "huggingface_hub==1.33.0", "pytest==8.4.2"]
IMAGE = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("torch==2.8.0", index_url="https://download.pytorch.org/whl/cu128")
         .pip_install(*PIP))
WATCH = ("scripts", "tests", "analysis", "runs/fa_e16", "runs/fa_e14", "docs/superpowers/specs", "research/plans",
         "pyproject.toml")
EXCLUDE = ("runs/fa_e16/S67/",)                  # the vLLM S67 outputs and report_sealed.json: never in the bundle
FREEZE2 = "runs/fa_e16/freeze_rev2.json"
PROMPTS = "runs/fa_e16/prompts_S67.json"
WEIGHTS_PREFIX = "/instruct/"


def sha256(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def keep(name: str) -> bool:
    """Archive members that go into the bundle (everything except runs/fa_e16/S67/)."""
    return not any(name == e.rstrip("/") or name.startswith(e) for e in EXCLUDE)


# ---------------------------------------------------------------- local side
def committed_clean(rel: str) -> bool:
    return (subprocess.run(["git", "ls-files", "--error-unmatch", rel], cwd=ROOT, capture_output=True).returncode == 0
            and subprocess.run(["git", "diff", "--quiet", "HEAD", "--", rel], cwd=ROOT).returncode == 0)


def bundle(data_paths: list[str]) -> tuple[bytes, dict]:
    dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no", "--", *WATCH], cwd=ROOT,
                           capture_output=True, text=True, check=True).stdout.strip()
    if dirty:
        raise SystemExit(f"refusing: uncommitted changes in watched paths:\n{dirty}")
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True,
                          check=True).stdout.strip()
    code = subprocess.run(["git", "archive", "--format=tar", head], cwd=ROOT, capture_output=True, check=True).stdout
    buf = io.BytesIO()
    files, dropped = {}, 0
    with tarfile.open(fileobj=buf, mode="w:gz") as t:
        src = tarfile.open(fileobj=io.BytesIO(code))
        for m in src.getmembers():
            if not keep(m.name):
                dropped += 1
                continue
            t.addfile(m, src.extractfile(m) if m.isfile() else None)
        for dp in data_paths:
            if not keep(dp):
                raise SystemExit(f"refusing data path {dp}")
            for p in sorted((ROOT / dp).rglob("*")) if (ROOT / dp).is_dir() else [ROOT / dp]:
                if p.is_file():
                    rel = str(p.relative_to(ROOT))
                    files[rel] = sha256(p.read_bytes())
                    t.add(p, arcname=rel)
        mb = json.dumps({"head": head, "data": files, "excluded": list(EXCLUDE)}, sort_keys=True).encode()
        ti = tarfile.TarInfo("BUNDLE.json")
        ti.size = len(mb)
        t.addfile(ti, io.BytesIO(mb))
    data = buf.getvalue()
    return data, {"head": head, "n_data": len(files), "n_excluded": dropped, "bytes": len(data), "sha256": sha256(data)}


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
    assert not (work / "runs/fa_e16/S67").exists(), "the vLLM S67 directory is in the bundle"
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
    if cfg["stage"] == "S67":
        assert sha256((work / FREEZE2).read_bytes()) == cfg["freeze_rev2_sha256"], "freeze_rev2.json differs"
        assert sha256((work / PROMPTS).read_bytes()) == cfg["prompts_sha256"], "prompts_S67.json differs"
    outrel = cfg["outrel"]
    out = work / outrel
    out.mkdir(parents=True, exist_ok=True)
    log = open(out / "modal.log", "a")

    def note(msg: str) -> None:
        log.write(f"[{time.strftime('%H:%M:%S')} +{time.time() - t0:.0f}s] {msg}\n")
        log.flush()

    note(f"bundle head {bm['head']} data {len(bm['data'])} files ok; instruct weights {n_w} files ok; cfg {cfg}")
    env = {**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "PYTHONPATH": f"{work}:{work}/scripts",
           "E16_W_INSTRUCT": "/w/instruct", "E16_OUT": str(out), "PYTHONUNBUFFERED": "1"}
    (out / "env.txt").write_text(subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True,
                                                text=True).stdout)
    (out / "gpu.txt").write_text(subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout)
    status = {"head": bm["head"], "stage": cfg["stage"], "gpu": cfg["gpu"], "run_id": cfg["run_id"],
              "prompts_sha256": cfg.get("prompts_sha256"), "freeze_rev2_sha256": cfg.get("freeze_rev2_sha256"),
              "steps": []}
    left = cfg["hard_s"] - (time.time() - t0)
    cmd = [sys.executable, "scripts/fa_e16_fp32.py", "gen", "--stage", cfg["stage"], "--out", str(out),
           "--device", "cuda", "--deadline-s", str(int(max(30, left - 240)))]
    note(f"start gen: {' '.join(cmd[1:])}")
    ts = time.time()
    with open(out / "gen.out", "a") as f:
        try:
            rc = subprocess.run(cmd, cwd=work, env=env, stdout=f, stderr=subprocess.STDOUT,
                                timeout=max(20, left - 150)).returncode
        except subprocess.TimeoutExpired:
            rc = -9
    status["steps"].append({"name": "gen", "rc": rc, "s": round(time.time() - ts, 1)})
    note(f"end gen rc {rc} in {time.time() - ts:.0f}s")
    if rc != 0:
        status["stopped"] = "gen"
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
    gpu, hard_s, stage, outrel = e["E16_GPU"], int(e["E16_HARD_S"]), e["E16_STAGE"], e["E16_OUTREL"]
    if stage not in ("STUB", "S67"):
        raise SystemExit(f"stage {stage!r}")
    if not keep(outrel + "/") or outrel.rstrip("/") == "runs/fa_e16/S67":
        raise SystemExit("refusing: the output dir is the vLLM S67 directory")
    if (ROOT / outrel).exists() and any((ROOT / outrel).glob("*.jsonl")):
        raise SystemExit(f"refusing: {outrel} already holds outputs (a new job needs a new dir)")
    data_paths = [p for p in e.get("E16_DATA", "").split(":") if p]
    cfg = {"stage": stage, "gpu": gpu, "outrel": outrel, "hard_s": hard_s}
    if stage == "S67":
        if not (ROOT / FREEZE2).exists() or not committed_clean(FREEZE2):
            raise SystemExit(f"refusing S67: {FREEZE2} missing or not committed")
        if not committed_clean(PROMPTS):
            raise SystemExit(f"refusing S67: {PROMPTS} not committed")
        cfg["freeze_rev2_sha256"] = sha256((ROOT / FREEZE2).read_bytes())
        cfg["prompts_sha256"] = sha256((ROOT / PROMPTS).read_bytes())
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
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "bundle":
        print(json.dumps(bundle([p for p in os.environ.get("E16_DATA", "").split(":") if p])[1], indent=1))
    else:
        raise SystemExit(__doc__)
