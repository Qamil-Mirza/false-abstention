#!/usr/bin/env python
"""E14 Modal runner (research/plans/2026-12-03-fa-e14-reasoning-screen.md Task 2; spec
docs/superpowers/specs/2026-12-03-fa-e14-qwen3-thinking-screen-design.md rev 1). vLLM bf16 on one GPU (L40S).

The job does no prompt building: it reads the prompts file written locally by `scripts/fa_e14_screen.py prompts`
(rendered chat text + sampling params per model and arm) and writes one JSONL per (model, arm) in the schema
`readout` reads: {case_id, text, n_prompt_tokens, n_gen_tokens, finish_reason}. Each model runs in its own worker
process (vLLM's GPU memory is released by process exit). Arms resume per (model, arm, case_id).

Local commands:
    .venv/bin/modal run scripts/fa_e14_modal.py::fetch     # weights -> volume fa-e14-weights (CPU; on the user's line)
Paid run (only on the user's own line in the Executor pane; the Modal timeout is the hard cap):
    set -a; . scripts/fa_e14_stub.env; set +a; .venv/bin/modal run --detach scripts/fa_e14_modal.py::main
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
APP = modal.App("fa-e14")
WVOL = modal.Volume.from_name("fa-e14-weights", create_if_missing=True)
OVOL = modal.Volume.from_name("fa-e14-out", create_if_missing=True)
VLLM = "vllm==0.11.0"
TRANSFORMERS = "transformers==4.57.1"          # vllm 0.11.0 breaks on transformers 5.x (all_special_tokens_extended)
IMAGE = (modal.Image.debian_slim(python_version="3.12")
         .pip_install(VLLM, TRANSFORMERS, "huggingface_hub[hf_xet]")
         .env({"VLLM_LOGGING_LEVEL": "WARNING"}))
FETCH_IMAGE = modal.Image.debian_slim(python_version="3.12").pip_install("huggingface_hub[hf_xet]==1.33.0")
PATTERNS = ["*.safetensors", "*.json", "*.txt", "*.model", "*.jinja"]


def sha256(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def file_sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------- weights (CPU)
@APP.function(image=FETCH_IMAGE, cpu=2.0, memory=4096, timeout=3600, volumes={"/w": WVOL})
def fetch_remote(models: dict) -> dict:
    """models: {key: [repo_id, revision]} -> /w/<key>/ at that revision; returns {key/file: sha256}."""
    from huggingface_hub import snapshot_download
    man = {}
    for key, (repo, rev) in models.items():
        d = Path("/w") / key
        snapshot_download(repo, revision=rev, local_dir=str(d), allow_patterns=PATTERNS)
        for p in sorted(d.rglob("*")):
            if p.is_file() and ".cache" not in p.parts:
                man[f"{key}/{p.relative_to(d)}"] = file_sha(p)
    Path("/w/MANIFEST.json").write_text(json.dumps({"models": models, "files": man}, indent=1, sort_keys=True))
    WVOL.commit()
    return man


@APP.local_entrypoint()
def fetch():
    P = json.loads((ROOT / "runs/fa_e14/prompts_STUB.json").read_text())   # model ids + pinned revisions
    models = {k: [m["model_id"], m["revision"]] for k, m in P["models"].items()}
    man = fetch_remote.remote(models)
    out = ROOT / "runs/fa_e14/weights_manifest.json"
    out.write_text(json.dumps({"volume": "fa-e14-weights", "models": models, "files": man}, indent=1) + "\n")
    print(f"{len(man)} files; manifest {out.relative_to(ROOT)}")


# ---------------------------------------------------------------- worker (one model, in its own process)
def worker(prompts_path: str, key: str, outdir: str, deadline: float) -> int:
    """One model: every arm in the prompts file (schema fa_e14_prompts/1), token-id prompts, every sampling field
    passed explicitly (no generation_config defaults)."""
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt
    P = json.loads(Path(prompts_path).read_text())
    m = P["models"][key]
    max_new = max(m["sampling"][a]["max_tokens"] for a in m["arms"])
    t0 = time.time()
    llm = LLM(model=f"/w/{key}", dtype="bfloat16", max_model_len=int(m["max_prompt_tokens"]) + max_new + 16,
              gpu_memory_utilization=0.90, seed=0, generation_config="vllm")
    timing = {"load_s": round(time.time() - t0, 1), "arms": {}}
    rc = 0
    for arm in m["arms"]:
        items = P["prompts"][key][arm]
        p = Path(outdir) / f"{key}__{arm}.jsonl"
        done = {json.loads(l)["case_id"] for l in p.read_text().splitlines()} if p.exists() else set()
        todo = [(cid, x) for cid, x in items.items() if cid not in done]
        if not todo:
            continue
        if time.time() > deadline:
            rc = 3
            break
        s = m["sampling"][arm]
        kw = dict(n=1, temperature=s["temperature"], top_p=s["top_p"], top_k=s["top_k"], min_p=s["min_p"],
                  repetition_penalty=s["repetition_penalty"], presence_penalty=s["presence_penalty"],
                  frequency_penalty=s["frequency_penalty"], max_tokens=s["max_tokens"], seed=s["seed"],
                  stop_token_ids=s["stop_token_ids"], skip_special_tokens=s["skip_special_tokens"])
        sp = [SamplingParams(**kw) for _ in todo]
        ts = time.time()
        outs = llm.generate([TokensPrompt(prompt_token_ids=x["prompt_ids"]) for _, x in todo], sp, use_tqdm=False)
        dt = time.time() - ts
        n_gen, n_cut = 0, 0
        with p.open("a") as f:
            for (cid, x), o in zip(todo, outs):
                c = o.outputs[0]
                n_gen += len(c.token_ids)
                n_cut += c.finish_reason == "length"
                f.write(json.dumps({"case_id": cid, "text": c.text, "n_prompt_tokens": len(o.prompt_token_ids),
                                    "n_gen_tokens": len(c.token_ids), "finish_reason": c.finish_reason}) + "\n")
        timing["arms"][arm] = {"n": len(todo), "wall_s": round(dt, 1), "gen_tokens": n_gen, "cut": n_cut,
                               "tok_per_s": round(n_gen / max(dt, 1e-6), 1)}
        (Path(outdir) / f"timing__{key}.json").write_text(json.dumps(timing, indent=1) + "\n")
    return rc


# ---------------------------------------------------------------- GPU job
@APP.function(image=IMAGE, gpu="L40S", timeout=600, cpu=4.0, memory=32768, volumes={"/w": WVOL, "/o": OVOL})
def job(prompts: bytes, cfg: dict) -> bytes:
    t0 = time.time()
    out = Path("/work") / cfg["outrel"]
    out.mkdir(parents=True, exist_ok=True)
    pp = Path("/work/prompts.json")
    pp.write_bytes(prompts)
    assert sha256(prompts) == cfg["prompts_sha256"]
    man = json.loads(Path("/w/MANIFEST.json").read_text())
    for rel, h in man["files"].items():
        assert file_sha(Path("/w") / rel) == h, f"weight sha mismatch {rel}"
    log = open(out / "modal.log", "a")

    def note(msg):
        log.write(f"[{time.strftime('%H:%M:%S')} +{time.time() - t0:.0f}s] {msg}\n")
        log.flush()

    note(f"prompts {cfg['prompts_sha256'][:12]} ok; weights {len(man['files'])} files ok; cfg {cfg}")
    (out / "env.txt").write_text(subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True,
                                                text=True).stdout)
    (out / "gpu.txt").write_text(subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout)
    status = {"stage": cfg["stage"], "gpu": cfg["gpu"], "prompts_sha256": cfg["prompts_sha256"], "steps": []}
    for key in cfg["models"]:
        left = cfg["hard_s"] - (time.time() - t0)
        deadline = time.time() + left - cfg["margin_s"]      # no new arm starts within margin_s of the cap
        note(f"start {key}")
        ts = time.time()
        with open(out / f"worker__{key}.out", "a") as f:
            try:
                rc = subprocess.run([sys.executable, __file__, "worker", str(pp), key, str(out), str(deadline)],
                                    stdout=f, stderr=subprocess.STDOUT, timeout=max(30, left - 150)).returncode
            except subprocess.TimeoutExpired:
                rc = -9
        status["steps"].append({"model": key, "rc": rc, "s": round(time.time() - ts, 1)})
        note(f"end {key} rc {rc} in {time.time() - ts:.0f}s")
        if rc != 0:
            status["stopped"] = key
            break
    status["total_s"] = round(time.time() - t0, 1)
    (out / "status.json").write_text(json.dumps(status, indent=1) + "\n")
    note("done")
    log.close()
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as t:
        t.add(out, arcname=cfg["outrel"])
    data = buf.getvalue()
    dst = Path("/o/runs") / cfg["run_id"]
    dst.mkdir(parents=True, exist_ok=True)
    (dst / "out.tar.gz").write_bytes(data)
    OVOL.commit()
    return data


@APP.local_entrypoint()
def main():
    e = os.environ
    gpu, hard_s, stage, outrel = e["E14_GPU"], int(e["E14_HARD_S"]), e["E14_STAGE"], e["E14_OUTREL"]
    pf = ROOT / e["E14_PROMPTS"]
    if subprocess.run(["git", "ls-files", "--error-unmatch", str(pf)], cwd=ROOT, capture_output=True).returncode \
            or subprocess.run(["git", "diff", "--quiet", "HEAD", "--", str(pf)], cwd=ROOT).returncode:
        raise SystemExit(f"refusing: {pf} is not committed or has uncommitted changes")
    prompts = pf.read_bytes()
    models = [m for m in e["E14_MODELS"].split(",") if m]
    run_id = f"{stage}-{gpu}-{time.strftime('%Y%m%dT%H%M%S')}"
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    cfg = {"stage": stage, "gpu": gpu, "hard_s": hard_s, "margin_s": int(e.get("E14_MARGIN_S", "300")), "outrel": outrel, "run_id": run_id, "models": models,
           "prompts_sha256": sha256(prompts), "head": head}
    print(json.dumps({"run_id": run_id, "cfg": cfg}), flush=True)
    data = job.with_options(gpu=gpu, timeout=hard_s).remote(prompts, cfg)
    with tarfile.open(fileobj=io.BytesIO(data)) as t:
        t.extractall(ROOT, filter="data")
    print(f"copied back to {outrel}", flush=True)


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "worker":
    sys.exit(worker(sys.argv[2], sys.argv[3], sys.argv[4], float(sys.argv[5])))
