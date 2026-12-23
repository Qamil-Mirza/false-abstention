#!/usr/bin/env python
"""E19 Modal job (spec docs/superpowers/specs/2026-12-20-fa-e19-fallback-token-design.md rev 1; modelled on
scripts/fa_e18_modal.py). The container imports this file, so it imports no project module at load time; it runs
scripts/fa_e19_fallback.py as a subprocess, one job per prompt group (P1: P1 x unknown / SKIP / Kel, then stage 2;
N1: N1 x unknown / SKIP / Kel), the two in parallel, fp32 HF engine, L40S.

Weights: fa-e13-weights /instruct (Qwen2.5-3B-Instruct aa8e7253, full snapshot; E16-E18), each file sha-checked in
the container against the volume manifest.

Stages: SURVEY (E18's 16 W survey rows, the group's 3 arms, no grade; job a stops early, job b resumes from job a's
tree on the volume; only status / timing / format come back, no row file) and RUN (after the committed freeze: seed
71; every row file comes back).

Paid (only on the user's own line in the Executor pane; the Modal timeout is the hard cap per job):
    set -a; . scripts/fa_e19_<stage>.env; set +a; .venv/bin/modal run --detach scripts/fa_e19_modal.py::main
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
APP = modal.App("fa-e19")
V13 = modal.Volume.from_name("fa-e13-weights", create_if_missing=False)
OVOL = modal.Volume.from_name("fa-e19-out", create_if_missing=True)
PIP = ["transformers==5.17.0", "accelerate==1.16.0", "numpy==2.1.2", "safetensors==0.8.0", "tokenizers==0.23.3",
       "scipy==1.18.1", "Jinja2==3.1.6", "huggingface_hub==1.33.0", "pytest==8.4.2"]      # E16-E18's image
IMAGE = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("torch==2.8.0", index_url="https://download.pytorch.org/whl/cu128")
         .pip_install(*PIP))
GROUPS = ("P1", "N1")
KEY = "qwen3b"
WDIR, WSUB, WMAN = "/v13", "instruct", "/v13/MANIFEST.json"
WATCH = ("scripts", "tests", "analysis", "runs/fa_e19", "docs/superpowers/specs", "pyproject.toml")
MARGIN_S = 150
ROW_DIRS = ("b0", "margin", "knock", "dla")       # never copied back from a SURVEY
DATA = ["runs/fa_e1/rows71.jsonl"]


def sha256(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha_path(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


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
def _check_weights() -> tuple[Path, int]:
    man = json.loads(Path(WMAN).read_text())
    n = 0
    for remote, h in man.items():
        r = remote.lstrip("/")
        if not r.startswith(WSUB + "/"):
            continue
        assert sha_path(Path(WDIR) / r) == h, f"weight sha mismatch {r}"
        n += 1
    assert n > 0, "no weight files"
    return Path(WDIR) / WSUB, n


def _job(blob: bytes, cfg: dict) -> bytes:
    t0 = time.time()
    group = cfg["group"]
    import tempfile
    work = Path(tempfile.mkdtemp(prefix="work-", dir="/"))   # Modal may reuse a warm container for the next input
    with tarfile.open(fileobj=io.BytesIO(blob)) as t:
        t.extractall(work, filter="data")
    bm = json.loads((work / "BUNDLE.json").read_text())
    for rel, h in bm["data"].items():
        assert sha256((work / rel).read_bytes()) == h, f"data sha mismatch {rel}"
    wdir, n_w = _check_weights()
    outrel = cfg["outrel"]
    out = work / outrel
    gdir = out / KEY
    vol_dir = Path("/o/runs") / cfg["run_name"] / group
    if cfg.get("resume_from"):                       # survey b / a resumed run: the earlier job's tree on the volume
        src = Path("/o/runs") / cfg["resume_from"] / group
        if src.exists():
            shutil.copytree(src, gdir, dirs_exist_ok=True)
    gdir.mkdir(parents=True, exist_ok=True)
    log = open(gdir / f"modal_{group}.log", "a")

    def note(msg: str) -> None:
        log.write(f"[{time.strftime('%H:%M:%S')} +{time.time() - t0:.0f}s] {msg}\n")
        log.flush()

    note(f"bundle head {bm['head']} data {len(bm['data'])} ok; weights {n_w} files ok at {wdir}; cfg {cfg}")
    env = {**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "PYTHONPATH": f"{work}:{work}/scripts",
           "PYTHONUNBUFFERED": "1"}
    (gdir / f"env_{group}.txt").write_text(subprocess.run([sys.executable, "-m", "pip", "freeze"],
                                                          capture_output=True, text=True).stdout)
    (gdir / f"gpu_{group}.txt").write_text(subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout)
    left = cfg["hard_s"] - (time.time() - t0)
    margin = cfg.get("margin_s", MARGIN_S)
    cmd = [sys.executable, "scripts/fa_e19_fallback.py", "run", "--stage", cfg["stage"], "--group", group, "--root",
           str(out), "--device", "cuda", "--weights", str(wdir), "--deadline-s", str(int(max(30, left - margin)))]
    if cfg.get("stop_after_s"):
        cmd += ["--stop-after-s", str(cfg["stop_after_s"])]
    if cfg.get("freeze_sha256"):
        cmd += ["--freeze-sha", cfg["freeze_sha256"]]
    note(f"start: {' '.join(cmd[1:])}")
    ts = time.time()
    with open(gdir / f"run_{group}.out", "a") as f:
        try:
            rc = subprocess.run(cmd, cwd=work, env=env, stdout=f, stderr=subprocess.STDOUT,
                                timeout=max(20, left - max(10, margin // 3))).returncode
        except subprocess.TimeoutExpired:
            rc = -9
    (gdir / f"job_{group}.json").write_text(json.dumps({"head": bm["head"], "cfg": cfg, "rc": rc,
                                                        "run_s": round(time.time() - ts, 1),
                                                        "pre_s": round(ts - t0, 1),
                                                        "total_s": round(time.time() - t0, 1)}, indent=1) + "\n")
    note(f"end rc {rc} in {time.time() - ts:.0f}s")
    log.close()
    vol_dir.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(gdir, vol_dir, dirs_exist_ok=True)       # the full tree stays on the volume
    OVOL.commit()
    buf = io.BytesIO()
    survey = cfg["stage"] == "SURVEY"
    with tarfile.open(fileobj=buf, mode="w:gz") as t:
        t.add(gdir, arcname=f"{outrel}/{KEY}",
              filter=(lambda ti: None if survey and any(f"/{d}/" in ti.name + "/" for d in ROW_DIRS) else ti))
    shutil.rmtree(work, ignore_errors=True)
    return buf.getvalue()


job = APP.function(image=IMAGE, gpu="L40S", timeout=600, cpu=4.0, memory=49152,
                   volumes={"/v13": V13, "/o": OVOL})(_job)


@APP.local_entrypoint()
def main():
    e = os.environ
    gpu, hard_s, stage, outrel = e["E19_GPU"], int(e["E19_HARD_S"]), e["E19_STAGE"], e["E19_OUTREL"]
    groups = [g for g in e.get("E19_GROUPS", ",".join(GROUPS)).split(",") if g]
    if stage not in ("SURVEY", "RUN") or not set(groups) <= set(GROUPS):
        raise SystemExit(f"stage {stage!r} / groups {groups}")
    if any((ROOT / outrel / KEY / f"status_{g}.json").exists() for g in groups):
        raise SystemExit(f"refusing: {outrel} already holds outputs (a new job needs a new dir)")
    cfg = {"stage": stage, "gpu": gpu, "outrel": outrel, "hard_s": hard_s, "run_name": e["E19_RUN_NAME"]}
    if e.get("E19_RESUME"):
        cfg["resume_from"] = e["E19_RESUME"]
    if e.get("E19_MARGIN_S"):
        cfg["margin_s"] = int(e["E19_MARGIN_S"])
    if e.get("E19_STOP_AFTER_S"):
        cfg["stop_after_s"] = int(e["E19_STOP_AFTER_S"])
    if stage == "RUN":
        fz = ROOT / "runs/fa_e19/freeze.json"
        tracked = subprocess.run(["git", "ls-files", "--error-unmatch", str(fz.relative_to(ROOT))], cwd=ROOT,
                                 capture_output=True).returncode == 0
        if not tracked:
            raise SystemExit("refusing RUN: runs/fa_e19/freeze.json is not committed")
        cfg["freeze_sha256"] = sha256(fz.read_bytes())
    blob, meta = bundle(DATA)
    print(json.dumps({"bundle": meta, "cfg": cfg, "groups": groups}), flush=True)
    calls = {g: job.with_options(gpu=gpu, timeout=hard_s).spawn(blob, {**cfg, "group": g}) for g in groups}
    for g, c in calls.items():
        try:
            res = c.get()
        except Exception as x:  # noqa: BLE001
            print(f"{g}: job failed: {x!r}", flush=True)
            continue
        with tarfile.open(fileobj=io.BytesIO(res)) as t:
            t.extractall(ROOT, filter="data")
        print(f"{g}: copied back to {outrel}/{KEY}", flush=True)
    (ROOT / outrel / f"bundle_{'_'.join(groups)}.json").write_text(
        json.dumps({**meta, **cfg, "groups": groups}, indent=1) + "\n")


if __name__ == "__main__":
    if sys.argv[1:2] == ["bundle"]:
        print(json.dumps(bundle(DATA)[1], indent=1))
    else:
        raise SystemExit(__doc__)
