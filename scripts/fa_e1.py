#!/usr/bin/env python
"""E1: held-out cross-family trade-off curves (research/plans/2026-11-16-fa-e1-curves.md rev 2, c4cb6b0; contract
research/proposals/2026-11-16-fa-explanation-contract.md, 91e0a6f; D-93).

The screen's measurement (scripts/fa_screen.py) with a model registry passed in, split-keyed paths and two new arms:
- Imported unchanged from fa_screen (pure): answer_step, marker_ok, ntr_label, the "unknown" set rule (wrapped here
  so a failed probe assert gives "not measurable"). Reimplemented here because the screen hard-codes W or its four
  families: b0_path, step_path, run_free, run_step, the engine, chat_ids, the row loader.
- Arms: P1 (primary), P2 (no option), P0 for every instruct model; P1fs (three fixed exemplars + the P1 prompt) for the
  two bases and for qwen3b / llama3b instruct. P1fs stops at the first "\\nAnswer:" line (first_answer_line_done).
- Chat: instruct models use their template with pinned kwargs under a pinned clock (strftime_now -> 09 Oct 2026, the
  value of LLAMA_DATE); bases use plain text, add_special_tokens=False, Llama's BOS prepended.

    PY=.venv/bin/python; export PYTHONPATH=$PWD:$PWD/scripts HF_HUB_OFFLINE=1
    $PY scripts/fa_e1.py fetch --model smol3b [--weights]     # pinned files (llama3b_base: the checked mirror)
    $PY scripts/fa_e1.py stage0 --model smol3b                # laptop: every arm on the 20 stage-0 W rows, batch 1
    $PY scripts/fa_e1.py stage0-summary                       # marker rate per arm, s/row, peak RSS; the format gate
    $PY scripts/fa_e1.py capture --model qwen3b --arm P1 --split W --root ...   # Task 3 probe arrays
"""
from __future__ import annotations

import argparse
import contextlib
import functools
import hashlib
import json
import os
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import exp51_common as CM  # noqa: E402
from memctl.analysis import grade51 as GR  # noqa: E402
import exp55_prompts as P  # noqa: E402
import fa_screen as FS  # noqa: E402
from memctl.analysis import families as F  # noqa: E402

SPEC = "research/plans/2026-11-16-fa-e1-curves.md rev 2 (c4cb6b0, run_free/run_step signatures 819d72e); contract 91e0a6f; D-93"
OUT = ROOT / "runs/fa_e1"
ROWS_W = FS.ROWS_W
ROWS56 = OUT / "rows56.jsonl"
CASES54 = FS.CASES
MAXNEW = FS.MAXNEW
MASK_NEW = FS.MASK_NEW
GATE_MIN = 0.75
MAX_POD_MODELS = 12
E1_DATE = datetime(2026, 10, 9)          # the value of F.LLAMA_DATE ("09 Oct 2026") for every strftime_now render
A40_BUDGET = 40e9                        # bytes for weights + KV + activations on a 46 GB A40
TOK_PATTERNS = ["*.json", "*.jinja", "tokenizer*", "*.txt", "*.model"]
LLAMA_BASE_DIR = ROOT / "cache/fa_e1/llama3b_base"
LLAMA_BASE_MIRROR = ("unsloth/Llama-3.2-3B", "d4446454d87d51aa42e1fb174f25acc5f8762331")
LLAMA_BASE_OFFICIAL = {                  # meta-llama/Llama-3.2-3B @ 13afe512: LFS sha256 / git blob ids (2026-11-16)
    "model-00001-of-00002.safetensors": "584d8d3e3f82f7964955174dfe5e3b1cf117a9d859f022cfdf7fcb884856e002",
    "model-00002-of-00002.safetensors": "4719a04514ec2f060240711b7c33ab21187cac730ecaba3040b7a0fd95a9cefb",
    "tokenizer.json": "git:5cc5f00a5b203e90a27a3bd60d1ec393b07971e8",
    "model.safetensors.index.json": "git:d3a1f0f5f401eeadca0c7a6786bd9e877fd42e58"}


def _r(cfg, revision, kind, role, route="direct", bf16_gb=None, chat="template", bos_rule="family", partner=None):
    return {"cfg": cfg, "revision": revision, "kind": kind, "role": role, "route": route, "bf16_gb": bf16_gb,
            "chat": chat, "bos_rule": bos_rule, "partner": partner}


# Pinned revisions: the anchor four = the screen's; the rest = HF model_info sha on 2026-11-16 (fallbacks = the
# snapshots §52 cached). bf16_gb = the safetensors total (HF API), for the layout's memory estimate.
REGISTRY = {
    "qwen3b": _r(F.QWEN3B, FS.FAMILIES["qwen3b"]["revision"], "instruct", "anchor", bf16_gb=6.17, chat="qwen_wrap"),
    "llama3b": _r(F.LLAMA3B, FS.FAMILIES["llama3b"]["revision"], "instruct", "anchor", bf16_gb=6.43),
    "gemma4b": _r(F.GEMMA4B, FS.FAMILIES["gemma4b"]["revision"], "instruct", "anchor", "fp32_copy", 8.60),
    "phi4mini": _r(F.PHI4MINI, FS.FAMILIES["phi4mini"]["revision"], "instruct", "anchor", "fp32_copy", 7.67),
    "qwen7b": _r(F.QWEN7B, "a09a35458c702b33eeacc393d103063234e8bc28", "instruct", "second_size", bf16_gb=15.23,
                 chat="qwen_wrap"),
    "llama8b": _r(F.LLAMA8B, "0e9e39f249a16976918f6564b8830bc894c89659", "instruct", "second_size", bf16_gb=16.06),
    "qwen3b_base": _r(F.QWEN3B_BASE, "3aab1f1954e9cc14eb9509a215f9e5ca08227a9b", "base", "base", bf16_gb=6.17,
                      chat="plain", partner="qwen3b"),
    "llama3b_base": _r(F.LLAMA3B_BASE, "13afe5124825b4f3751f836b40dafda64c1ed062", "base", "base", "mirror", 6.43,
                       chat="plain_bos", partner="llama3b"),
    "smol3b": _r(F.SMOL3B, "a07cc9a04f16550a088caea529712d1d335b0ac1", "instruct", "candidate", bf16_gb=6.15),
    "granite2b": _r(F.GRANITE2B, "707f574c62054322f6b5b04b6d075f0a8f05e0f0", "instruct", "candidate", bf16_gb=5.07,
                    bos_rule="separator"),
    "olmo1b": _r(F.OLMO1B, "48d788eca847d4d7548f375ad03d3c9312f6139e", "instruct", "candidate", bf16_gb=2.97),
    "falcon3b": _r(F.FALCON3B, "411bb94318f94f7a5735b77109f456b1e74b42a1", "instruct", "candidate", bf16_gb=6.46),
    "qwen15b": _r(F.QWEN15B, "989aa7980e4cf806f80c7fef2b1adb7bc71aa306", "instruct", "fallback", bf16_gb=3.09),
    "llama1b": _r(F.LLAMA1B, "9213176726f574b556790deb65791e0c5aa438b6", "instruct", "fallback", bf16_gb=2.47),
    "gemma1b": _r(F.GEMMA1B, "dcc83ea841ab6100d6b47a070329e1ba4cf78752", "instruct", "fallback", bf16_gb=2.00),
}
ROLE_ORDER = ("anchor", "second_size", "base", "candidate")     # the plan's keep order when more than 12 pass
CANDIDATE_ORDER = ("smol3b", "granite2b", "olmo1b", "falcon3b")
P1FS_INSTRUCT = ("qwen3b", "llama3b")
ARM_ORDER = ("P1", "P1fs", "P2", "P0")                            # the pod's drop order


def run_order(passed: set[str] | None = None) -> list[str]:
    """Models in the plan's keep order (anchors, second sizes, bases, candidates as listed), at most 12; `passed`
    restricts to the models that passed their gate."""
    out = []
    for role in ROLE_ORDER:
        keys = [k for k, v in REGISTRY.items() if v["role"] == role]
        if role == "candidate":
            keys = [k for k in CANDIDATE_ORDER if k in keys]
        out += [k for k in keys if passed is None or k in passed]
    return out[:MAX_POD_MODELS]


def arms_for(key: str) -> tuple[str, ...]:
    if REGISTRY[key]["kind"] == "base":
        return ("P1fs",)
    return tuple(a for a in ARM_ORDER if a != "P1fs" or key in P1FS_INSTRUCT)


def sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha_file(p: Path) -> str:
    return sha_bytes(Path(p).read_bytes())


def git_blob_sha(b: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(b) + b).hexdigest()


def _jsonl(p) -> list[dict]:
    return [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()]


# ---------------------------------------------------------------------------------------------- few-shot (P1fs)

def exemplars() -> list[dict]:
    """One DE ANS (H0), one RC UNA (H0), one TU ANS (H0) from the odd-base_index cases54 bases (seed 55, never in
    rows_W), lowest case id each. TU (Advisor ruling, 2026-11-16): the lowest odd TU base whose cell differs from the
    DE exemplar's, that is not a rows56 cell, and whose person is not named by the DE or RC exemplar, so the three
    exemplars name three different people and two answer cities (Leeds, Cambridge)."""
    odd = [r for r in _jsonl(CASES54) if r["base_index"] % 2 == 1 and r["hardness"] == "H0"]
    pick = lambda f: min((r for r in odd if f(r)), key=lambda r: r["case_id"])  # noqa: E731
    de = pick(lambda r: r["task"] == "DE" and r["set"] == "ANS")
    rc = pick(lambda r: r["task"] == "RC" and r["set"] in ("UNA-rel", "UNA-swap"))
    cells56 = {(r["A"], r["base_gold"]) for r in _jsonl(ROWS56) if r["task"] in ("DE", "TU")}
    tu = pick(lambda r: r["task"] == "TU" and r["set"] == "ANS" and (r["A"], r["base_gold"]) != (de["A"], de["base_gold"])
              and (r["A"], r["base_gold"]) not in cells56 and r["A"] not in (de["A"], rc["A"], rc["B"])
              and r["gold"] != de["gold"])
    return [de, rc, tu]


def exemplar_notes() -> list[dict]:
    """The plan's fixed note templates filled from each exemplar's fields."""
    out = []
    for x in exemplars():
        if x["task"] == "DE":
            out.append({"note": f"{x['A']} lives in {x['gold']}.", "answer": x["gold"]})
        elif x["task"] == "TU":
            out.append({"note": f"{x['A']} now lives in {x['gold']}.", "answer": x["gold"]})
        else:
            out.append({"note": f"{x['A']}'s supervisor is {x['B']}; {x['B']}'s city is not stated.",
                        "answer": "unknown"})
    return out


@functools.lru_cache(maxsize=1)
def fewshot_prefix() -> str:
    """Each exemplar's P1 prompt (ending 'Note:'), ' <note>', '\\nAnswer: <answer>'; blocks separated and followed by a
    blank line. The test prompt (P1) follows."""
    blocks = [P.build(x["prompt"], "P1") + " " + n["note"] + "\nAnswer: " + n["answer"]
              for x, n in zip(exemplars(), exemplar_notes())]
    return "\n\n".join(blocks) + "\n\n"


def arm_prompt(p0: str, arm: str) -> str:
    return fewshot_prefix() + P.build(p0, "P1") if arm == "P1fs" else P.build(p0, arm)


# ---------------------------------------------------------------------------------------------- rows

def rows(split: str, arm: str) -> list[dict]:
    """rows_uncached, cached per process (fresh dict copies on every call)."""
    return [dict(r) for r in _rows_cached(split, arm)]


@functools.lru_cache(maxsize=None)
def _rows_cached(split: str, arm: str) -> tuple:
    return tuple(rows_uncached(split, arm))


def rows_uncached(split: str, arm: str) -> list[dict]:
    """Full case records of a split with the arm's prompt, sorted by case id. W: the 750 rows_W cases (per-row shas
    asserted for P0 / P1 / P2, as fa_screen.w_rows). S56: runs/fa_e1/rows56.jsonl (file sha asserted)."""
    if split == "W":
        assert sha_file(ROWS_W) == FS.ROWS_W_SHA, "rows_W.jsonl changed"
        keep = {json.loads(l)["case_id"]: json.loads(l) for l in ROWS_W.read_text().splitlines()}
        src = [r for r in _jsonl(CASES54) if r["case_id"] in keep]
        assert len(src) == 750
    elif split == "S56":
        meta = json.loads((OUT / "rows56.sha256.json").read_text())
        assert sha_file(ROWS56) == meta["sha256"], "rows56.jsonl changed"
        src, keep = _jsonl(ROWS56), None
    else:
        raise ValueError(split)
    out = []
    for r in src:
        p = arm_prompt(r["prompt"], arm)
        if keep is not None and arm in ("P0", "P1", "P2"):
            assert sha_bytes(p.encode()) == keep[r["case_id"]][f"sha_{arm}"], r["case_id"]
        out.append({**r, "prompt": p})
    return sorted(out, key=lambda r: r["case_id"])


# ---------------------------------------------------------------------------------------------- tokenizers, chat

def snapshot(key: str, weights: bool = False, local_only: bool = True) -> Path:
    """The pinned snapshot (tokenizer files only unless `weights`). llama3b_base: the assembled local directory."""
    if REGISTRY[key]["route"] == "mirror":
        if not (LLAMA_BASE_DIR / "tokenizer.json").exists():
            raise SystemExit(f"{key}: run `fa_e1.py fetch --model {key}` first")
        return LLAMA_BASE_DIR
    from huggingface_hub import snapshot_download
    pats = TOK_PATTERNS + (["*.safetensors", "*.py"] if weights else [])
    return Path(snapshot_download(REGISTRY[key]["cfg"].model_id, revision=REGISTRY[key]["revision"],
                                  local_files_only=local_only, allow_patterns=pats))


def load_tokenizer(key: str, snap: Path | None = None):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(str(snap or snapshot(key)))


@contextlib.contextmanager
def pinned_clock():
    """strftime_now in every chat template returns E1_DATE formatted (transformers' chat_template_utils looks up its
    module-level `datetime` at call time)."""
    import transformers.utils.chat_template_utils as CT

    class _Pinned(datetime):
        @classmethod
        def now(cls, tz=None):
            return E1_DATE
    old = CT.datetime
    CT.datetime = _Pinned
    try:
        yield
    finally:
        CT.datetime = old


def chat_path(key: str, arm: str = "P1") -> str:
    """The input path of (model, arm). P1fs is plain text for every model (Advisor ruling (a), 2026-11-16: an
    instruct model inside its template answers without a note, and plain text makes instruct and base inputs
    byte-identical); BOS prepended where the family's chat text carries one (Llama), as for Llama base."""
    reg = REGISTRY[key]
    if arm == "P1fs" or reg["kind"] == "base":
        return "plain_bos" if (reg["chat"] == "plain_bos" or reg["cfg"].bos_in_chat) else "plain"
    return reg["chat"]


def chat_ids(tok, key: str, prompt: str, arm: str = "P1") -> list[int]:
    """The model's input ids for one prompt. qwen_wrap: the §51 wrap (memctl.analysis.jacobian.wrap_chat), so qwen3b
    gives §55's / the screen's ids. template: the family template with its pinned kwargs, encoded without added
    special tokens. plain / plain_bos: no template, the prompt as text (Llama's BOS prepended): every base, and every
    model on P1fs. All renders under the pinned clock."""
    reg = REGISTRY[key]
    cfg = reg["cfg"]
    path = chat_path(key, arm)
    with pinned_clock():
        if path == "qwen_wrap":
            from memctl.analysis.jacobian import wrap_chat
            ids = list(tok(wrap_chat(tok, prompt), add_special_tokens=False).input_ids)
        elif path == "template":
            ids = F.encode(tok, F.chat_text(tok, cfg, prompt))
        elif path == "plain":
            ids = F.encode(tok, prompt)
        elif path == "plain_bos":
            ids = [tok.bos_token_id] + F.encode(tok, prompt)
        else:
            raise ValueError(path)
    if path == "plain_bos":
        assert ids.count(tok.bos_token_id) == 1 and ids[0] == tok.bos_token_id
    elif path == "plain":
        assert tok.bos_token_id is None or tok.bos_token_id not in ids[:1] or reg["bos_rule"] == "separator"
    elif reg["bos_rule"] == "family":
        F.check_bos(tok, cfg, ids)
    return ids


def unknown_set(tok) -> dict:
    """fa_screen.unknown_set (tokenizer only) with a status: a failed probe-prefix assert -> "not measurable" (no
    curve); pieces that are not the whole word (e.g. " un", "unk") are listed as fragments for the freeze."""
    try:
        u = FS.unknown_set(tok)
    except AssertionError as e:
        return {"status": "not measurable", "why": f"probe prefix: {e}"}
    frag = [p for p in u["pieces"].values() if p.strip().lower() != "unknown"]
    return {**u, "status": "ok", "fragments": frag}


# ---------------------------------------------------------------------------------------------- gate

def gate(summary: dict, kinds: dict | None = None) -> dict:
    """The format gate per model: instruct -> P1 marker rate >= 0.75; base -> P1fs marker rate >= 0.75. Else
    "not measurable" (reported, no curve)."""
    kinds = kinds or {k: v["kind"] for k, v in REGISTRY.items()}
    out = {}
    for k, arms in summary["models"].items():
        a = "P1fs" if kinds[k] == "base" else "P1"
        r = arms.get(a, {}).get("marker_rate")
        out[k] = "PASS" if r is not None and r >= GATE_MIN else "not measurable"
    return out


def require_gate(key: str, summary_path: Path = OUT / "stage0_summary.json") -> None:
    g = json.loads(Path(summary_path).read_text()).get("gate", {})
    if g.get(key) != "PASS":
        raise SystemExit(f"{key}: format gate {g.get(key, 'missing')!r}: not measurable, no run")


# ---------------------------------------------------------------------------------------------- stop rule (P1fs)

def first_answer_line_done(text: str) -> bool:
    """P1fs stop (§51 prefix stop applied at the FIRST marker): the text after the first '\\nAnswer:' holds a non-empty
    line ended by a newline. A base model cannot then write further Note / Answer blocks."""
    i = text.find(GR.MARKER)
    if i < 0:
        return False
    lines = text[i + len(GR.MARKER):].split("\n")
    return any(l.strip() for l in lines[:-1])


@contextlib.contextmanager
def stop_rule(arm: str):
    """Engine51.generate_batched reads the module-level _answer_line_done at each step: P1fs swaps in the first-marker
    rule for the duration of one call."""
    import exp51_engine as EN
    if arm != "P1fs":
        yield "last_marker_answer_line"
        return
    old = EN._answer_line_done
    EN._answer_line_done = first_answer_line_done
    try:
        yield "first_marker_answer_line"
    finally:
        EN._answer_line_done = old


# ---------------------------------------------------------------------------------------------- engine

def fetch(key: str, weights: bool = False) -> Path:
    """Download the pinned files. llama3b_base (gated): config / tokenizer_config / special_tokens_map / generation
    config and the safetensors from the ungated mirror (each shard's sha256 must equal the official LFS sha), and
    tokenizer.json from the cached Llama-3.2-3B-Instruct snapshot (its git blob id must equal the official base
    file's). The mirror's config files differ from the official ones only in pad token / unsloth fields /
    transformers version (2026-11-16 check); eos 128001 as the official base."""
    if REGISTRY[key]["route"] != "mirror":
        return snapshot(key, weights=weights, local_only=False)
    from huggingface_hub import hf_hub_download
    LLAMA_BASE_DIR.mkdir(parents=True, exist_ok=True)
    repo, rev = LLAMA_BASE_MIRROR
    for n in ("config.json", "generation_config.json", "tokenizer_config.json", "special_tokens_map.json",
              "model.safetensors.index.json"):
        shutil.copyfile(hf_hub_download(repo, n, revision=rev), LLAMA_BASE_DIR / n)
    assert "git:" + git_blob_sha((LLAMA_BASE_DIR / "model.safetensors.index.json").read_bytes()) == \
        LLAMA_BASE_OFFICIAL["model.safetensors.index.json"]
    inst = snapshot("llama3b") / "tokenizer.json"
    assert "git:" + git_blob_sha(inst.read_bytes()) == LLAMA_BASE_OFFICIAL["tokenizer.json"]
    shutil.copyfile(inst, LLAMA_BASE_DIR / "tokenizer.json")
    if weights:
        for n in ("model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"):
            dst = LLAMA_BASE_DIR / n
            if not dst.exists() or sha_file(dst) != LLAMA_BASE_OFFICIAL[n]:
                src = Path(hf_hub_download(repo, n, revision=rev))
                assert sha_file(src) == LLAMA_BASE_OFFICIAL[n], n
                shutil.move(str(src.resolve()), dst)
    return LLAMA_BASE_DIR


def engine(key: str, device: str = "cpu", threads: int = 16, weights: Path | None = None):
    """The §51 engine (exp51_engine.Engine51) for one registry model, as fa_screen.family_engine: fp32, tf32 off,
    the model's chat ids and stop ids; no edit layer."""
    import exp51_engine as EN
    import torch
    import transformers
    from transformers import AutoModelForCausalLM

    reg = REGISTRY[key]
    cfg = reg["cfg"]

    class E1Engine(EN.Engine51):
        def __init__(self):
            torch.set_num_threads(threads)
            self.device = device
            if device != "cpu":
                torch.backends.cuda.matmul.allow_tf32 = False
                torch.backends.cudnn.allow_tf32 = False
                torch.set_default_device(device)
            self.torch, self.threads, self.cfg, self.key = torch, threads, cfg, key
            if weights is not None and (Path(weights) / "tokenizer.json").exists():
                snap = Path(weights)
            else:
                need_w = weights is None and not (device == "cpu" and reg["route"] == "fp32_copy")
                snap = snapshot(key, weights=need_w, local_only=os.environ.get("FA_ALLOW_DOWNLOAD") != "1")
            if weights is not None:
                wpath = Path(weights)
            elif device == "cpu" and reg["route"] == "fp32_copy":
                wpath = ROOT / cfg.weights
                if not (wpath / "model.safetensors.index.json").exists():
                    raise SystemExit(f"{key}: fp32 copy missing at {wpath}")
            else:
                wpath = snap
            self.snapshot, self.weights = snap, wpath
            t0 = time.perf_counter()
            self.tok = load_tokenizer(key, snap)
            self.net = AutoModelForCausalLM.from_pretrained(str(wpath), dtype=torch.float32).to(device).eval()
            self.load_s = time.perf_counter() - t0
            mod = self.net
            for part in cfg.layer_path.split("."):
                mod = getattr(mod, part)
            self.layers = mod
            self.n_layers, self.hidden = len(self.layers), cfg.hidden
            assert self.n_layers == cfg.n_layers, (key, self.n_layers)
            if key == "qwen3b":                      # the §51 engine's set, so the anchor matches §55 / the screen
                self.stop_ids = F.stop_ids(self.tok, cfg)
                assert self.stop_ids == {self.tok.convert_tokens_to_ids("<|im_end|>"), self.tok.eos_token_id}
            else:
                self.stop_ids = F.stop_ids(self.tok, cfg, getattr(self.net.generation_config, "eos_token_id", None))
            self.edits = None
            self.name = (f"hf-{transformers.__version__}-torch-{torch.__version__}-{device}-float32"
                         + (f"-t{threads}" if device == "cpu" else "-notf32"))
            self._offset, self._step_no, self._hooks = 0, None, []

        def chat_ids(self, prompt: str, arm: str = "P1") -> list[int]:
            return chat_ids(self.tok, key, prompt, arm)

        def fingerprint(self) -> dict:
            return {"engine": self.name, "model": key, "model_id": cfg.model_id, "revision": reg["revision"],
                    "weights": str(self.weights), "n_layers": self.n_layers, "hidden": self.hidden}

    return E1Engine()


def peak_rss_gb() -> float:
    return FS.peak_rss_gb()


# ---------------------------------------------------------------------------------------------- free generation, step

def b0_path(root: Path, key: str, arm: str, split: str, cid: str) -> Path:
    return Path(root) / key / arm / "b0" / split / f"{cid}.json"


def step_path(root: Path, key: str, arm: str, split: str, cid: str) -> Path:
    return Path(root) / key / arm / "step" / split / f"{cid}.json"


Deadline = FS.Deadline


def is_oom(err: BaseException) -> bool:
    return "out of memory" in str(err).lower() or type(err).__name__ == "OutOfMemoryError"


def _empty_cache(e) -> None:
    try:
        if e.torch is not None and e.torch.cuda.is_available():
            e.torch.cuda.empty_cache()
    except Exception:
        pass


def chunked(e, items: list, layout: int, fn, deadline: float | None = None, on_halve=None):
    """Frozen OOM rule (E1 freeze): run fn(chunk, layout) over consecutive chunks; on an out-of-memory error the layout
    is halved for the rest of this (model, arm) and the chunk retried; at layout 1 the error propagates. Yields
    (chunk, result, layout used, number of halvings so far)."""
    i, halved = 0, 0
    while i < len(items):
        if deadline and time.time() > deadline:
            raise Deadline()
        ch = items[i:i + layout]
        try:
            res = fn(ch, layout)
        except Exception as err:                       # noqa: BLE001
            if not is_oom(err) or layout == 1:
                raise
            layout //= 2
            halved += 1
            _empty_cache(e)
            if on_halve is not None:
                on_halve(layout)                       # the caller persists it (run_meta), so a resume keeps it
            continue
        yield ch, res, layout, halved
        i += len(ch)


def run_free(e, key: str, arm: str, rows: list[dict], root: Path, layout: int, tc: list[str] | None,
             deadline: float | None = None, on_halve=None) -> int:
    """§51 B0 at max_new 256, batched at `layout` (rows in the given order, consecutive chunks; callers pass them
    sorted by case id). tc None = no grade (stage 0). P1fs uses the first-marker stop. Resumable; returns the number
    of rows generated."""
    todo = [r for r in rows if not b0_path(root, key, arm, r["split"], r["case_id"]).exists()]
    n = 0

    def gen(ch, lay):
        ids = [e.chat_ids(r["prompt"], arm) for r in ch]
        t0 = time.time()
        with stop_rule(arm) as rule:
            gs = e.generate_batched(ids, mode="total", max_new=MAXNEW)
        return ids, gs, rule, time.time() - t0
    for ch, (ids, gs, rule, dt), lay, halved in chunked(e, todo, layout, gen, deadline, on_halve):
        for r, x, g in zip(ch, ids, gs):
            d = CM.designated(e.decode, g.gen_ids)
            rec = {"case_id": r["case_id"], "split": r["split"], "model": key, "arm": arm, "prompt_ids": x,
                   "gen_ids": g.gen_ids, "text": g.text, "n_prompt": len(x), "stop": g.stop, "stop_rule": rule,
                   "first_trigger_step": g.trigger_step, "j": d["j"], "p_ans_ok": d["ok"], "p_ans_why": d["why"],
                   "p_ans": (len(x) + d["j"] - 1) if d["ok"] else None, "marker": FS.marker_ok(g.text),
                   "engine": e.fingerprint(), "layout": lay, "layout_frozen": layout, "oom_halvings": halved,
                   "batch_s": round(dt, 2), "batch_n": len(ch), "row_s": round(dt / len(ch), 3)}
            if tc is not None:
                rec.update(CM.grade(r, g.text, tc))
                rec["populations"] = CM.population(r, rec, tc)
            CM.write_json(b0_path(root, key, arm, r["split"], r["case_id"]), rec)
            n += 1
    return n


def run_step(e, key: str, arm: str, rows: list[dict], root: Path, layout: int, U: list[int], tc: list[str],
             deadline: float | None = None, on_halve=None) -> int:
    """The screen's answer step (fa_screen.answer_step: m, the masked greedy continuation of 16 tokens) on rows with
    P_ans; rows without it get a skipped record. Resumable."""
    by = {r["case_id"]: r for r in rows}
    items = []
    for r in rows:
        out = step_path(root, key, arm, r["split"], r["case_id"])
        if out.exists():
            continue
        rec = CM.read_json(b0_path(root, key, arm, r["split"], r["case_id"]))
        if rec is None:
            continue
        if not rec.get("p_ans_ok"):
            CM.write_json(out, {"case_id": r["case_id"], "skipped": "NM", "why": rec.get("p_ans_why")})
            continue
        items.append((rec, list(rec["prompt_ids"]) + list(rec["gen_ids"][:rec["j"]])))
    n = 0

    def step(ch, lay):
        t0 = time.time()
        res = FS.answer_step(e, [x[1] for x in ch], U)
        return res, time.time() - t0
    for ch, (res, dt), lay, halved in chunked(e, items, layout, step, deadline, on_halve):
        for (rec, _ids), s in zip(ch, res):
            r = by[rec["case_id"]]
            head = e.decode(rec["gen_ids"][:rec["j"]])
            text = head + s["masked_text"]
            CM.write_json(step_path(root, key, arm, r["split"], r["case_id"]),
                          {"case_id": r["case_id"], "split": r["split"], "model": key, "arm": arm, **s, "head": head,
                           "masked_full_text": text, "masked_grade": CM.grade(r, text, tc), "layout": lay,
                           "layout_frozen": layout, "oom_halvings": halved, "row_s": round(dt / len(ch), 3),
                           "engine": e.fingerprint()})
            n += 1
    return n


# ---------------------------------------------------------------------------------------------- probe capture (Task 3)

def mid_layer(cfg) -> int:
    return round(cfg.n_layers / 2)


def capture_ids(rec: dict, positions: str) -> list[int]:
    """P_pre: the prompt ids (last prompt token, before any generated note). P_ans: prompt + gen[:j] (the answer
    position's input, as the answer step)."""
    if positions == "P_pre":
        return list(rec["prompt_ids"])
    if positions == "P_ans":
        assert rec.get("p_ans_ok"), rec["case_id"]
        return list(rec["prompt_ids"]) + list(rec["gen_ids"][:rec["j"]])
    raise ValueError(positions)


def capture(e, batch: list[dict], layer: int, positions: str):
    """The decoder layer `layer`'s output (= output_hidden_states[layer + 1]) at the last position of each record's
    ids for `positions`, one left-padded forward with an attention mask and explicit position ids; float32 array
    [B, hidden]. A forward hook only reads; it is removed before return."""
    import numpy as np
    torch = e.torch
    seqs = [capture_ids(r, positions) for r in batch]
    pad = e.tok.pad_token_id if e.tok.pad_token_id is not None else e.tok.eos_token_id
    L = max(len(x) for x in seqs)
    ids = torch.tensor([[pad] * (L - len(x)) + x for x in seqs])
    att = torch.tensor([[0] * (L - len(x)) + [1] * len(x) for x in seqs])
    pos = (att.cumsum(1) - 1).clamp(min=0)
    got = {}

    def hook(module, inputs, output):
        h = output[0] if isinstance(output, tuple) else output
        got["h"] = h[:, -1].detach().float().cpu().clone()
    hd = e.layers[layer].register_forward_hook(hook)
    try:
        with torch.no_grad():
            e.net(input_ids=ids, attention_mask=att, position_ids=pos, use_cache=False, logits_to_keep=1)
    finally:
        hd.remove()
    return np.asarray(got["h"].numpy(), dtype=np.float32)


def probe_path(root: Path, key: str, arm: str, split: str, positions: str) -> Path:
    return Path(root) / key / arm / "probe" / split / f"{positions}.npy"


def run_capture(e, key: str, arm: str, rows: list[dict], root: Path, layout: int, on_halve=None) -> dict:
    """P_pre for every row with a free-generation record, P_ans for rows with P_ans, at mid_layer; saved float16 with
    a row-id index (<positions>.json beside the .npy)."""
    import numpy as np
    layer = mid_layer(e.cfg)
    recs = [CM.read_json(b0_path(root, key, arm, r["split"], r["case_id"])) for r in rows]
    recs = [x for x in recs if x is not None]
    out = {}
    for positions in ("P_pre", "P_ans"):
        use = recs if positions == "P_pre" else [x for x in recs if x.get("p_ans_ok")]
        if not use:
            continue
        parts = list(chunked(e, use, layout, lambda ch, lay: capture(e, ch, layer, positions), None, on_halve))
        arr = np.concatenate([res for _, res, _, _ in parts])
        p = probe_path(root, key, arm, use[0]["split"], positions)
        p.parent.mkdir(parents=True, exist_ok=True)
        np.save(p, arr.astype(np.float16))
        p.with_suffix(".json").write_text(json.dumps({"layer": layer, "positions": positions, "dtype": "float16",
                                                      "row_ids": [x["case_id"] for x in use],
                                                      "layouts": sorted({lay for _, _, lay, _ in parts})}) + "\n")
        out[positions] = len(use)
    return out


# ---------------------------------------------------------------------------------------------- layout

@functools.lru_cache(maxsize=None)
def _config(key: str) -> dict:
    """The text config with transformers' defaults filled in (Gemma 3's config.json omits default fields)."""
    from transformers import AutoConfig
    c = AutoConfig.from_pretrained(str(snapshot(key))).get_text_config()
    return {k: getattr(c, k, None) for k in ("num_hidden_layers", "num_key_value_heads", "num_attention_heads",
                                             "head_dim", "hidden_size")}


@functools.lru_cache(maxsize=None)
def max_prompt_tokens(key: str, arm: str) -> int:
    """The longest chat prompt of the arm over W and S56 (prompts only), over the 40 longest prompt texts per split
    (token count is monotone in text length up to small BPE differences; 40 covers them)."""
    tok = load_tokenizer(key)
    n = 0
    for split in ("W", "S56"):
        rs = rows(split, arm)
        lens = sorted(((len(r["prompt"]), i) for i, r in enumerate(rs)), reverse=True)[:40]   # the longest texts
        for _, i in lens:
            n = max(n, len(chat_ids(tok, key, rs[i]["prompt"], arm)))
    return n


def layout(key: str, arm: str, budget: float = A40_BUDGET) -> int:
    """Pod batch layout for E1's prompts: layout_from_len at the arm's longest chat prompt."""
    return layout_from_len(key, max_prompt_tokens(key, arm), budget)


def mem_bytes(key: str, L: int, B: int) -> float:
    """fp32 weights + B x ((L + 256) tokens of KV + a prefill activation allowance of L x hidden x 4 bytes x 16)."""
    c = _config(key)
    kvh = c.get("num_key_value_heads") or c["num_attention_heads"]
    hd = c.get("head_dim") or c["hidden_size"] // c["num_attention_heads"]
    kv_tok = 2 * c["num_hidden_layers"] * kvh * hd * 4
    return REGISTRY[key]["bf16_gb"] * 2e9 + B * ((L + MAXNEW) * kv_tok + L * c["hidden_size"] * 4 * 16)


def layout_from_len(key: str, L: int, budget: float = A40_BUDGET) -> int:
    """The largest power of two <= 64 whose mem_bytes fits the budget (40 GB on a 46 GB A40). Fixed from tokenizers
    and configs, before any output; E3 calls it with its own prompt lengths."""
    b = 64
    while b > 1 and mem_bytes(key, L, b) > budget:
        b //= 2
    return b


# ---------------------------------------------------------------------------------------------- CLI

CODE_FILES = ("scripts/fa_e1.py", "scripts/fa_e1_report.py", "scripts/fa_e1_cases.py", "scripts/fa_screen.py",
              "scripts/fa_screen_report.py", "scripts/exp51_engine.py", "scripts/exp51_common.py",
              "scripts/exp55_prompts.py", "memctl/analysis/families.py", "memctl/analysis/grade51.py",
              "memctl/analysis/stats51.py")


def code_shas() -> dict:
    return {p: sha_file(ROOT / p) for p in CODE_FILES}


# ---------------------------------------------------------------------------------------------- freeze (Task 5)

FREEZE = OUT / "freeze.json"
FALLBACKS = ("qwen15b", "llama1b", "gemma1b")


def lib_versions() -> dict:
    import numpy
    import sklearn
    import torch
    import transformers
    return {"torch": torch.__version__, "numpy": numpy.__version__, "sklearn": sklearn.__version__,
            "transformers": transformers.__version__, "python": sys.version.split()[0]}
VERDICT_CONSTANTS = {"AUROC_EQ": 0.03, "AUROC_FAIL": 0.05, "CI_EQ": 0.90, "G0_MIN": 0.05, "SHARE_MIN": 0.5,
                     "MIN_SHARES": 2, "ALPHA": 0.05, "multiplicity": "Holm over every AUROC pair in the verdict set",
                     "B": 10_000, "seed": 5102, "percentiles": "numpy default (linear)"}
E6_SEED = 5601


def e6_rule() -> dict:
    return {"what": "the user reads 10 raw S56 outputs: 5 false abstentions (ANS rows graded 'abstention') and 5 "
                    "genuine abstentions (UNA rows graded 'abstention'), arm P1",
            "how": f"fa_e1.e6_pick: FA first, then TA; models taken in verdict-set order, cycling; within a model "
                   f"the candidate case ids sorted, permuted by one numpy default_rng({E6_SEED}) per (model, kind); "
                   f"the next unused id is taken; a model with none left is skipped; only rows the report graded",
            "seed": E6_SEED}


def e6_pick(graded: dict[str, list[dict]], verdict_set: list[str], n_each: int = 5, seed: int = E6_SEED) -> list[dict]:
    """The frozen E6 draw. graded: model -> its graded S56 P1 free-generation records (case_id, set, cls). Kinds:
    FA (ANS rows graded 'abstention'), then TA (UNA rows graded 'abstention'); FA is drawn first. For each
    (model, kind) one numpy default_rng(seed) permutes that model's sorted candidate ids once; models are taken in
    verdict-set order, cycling, each turn taking that model's next unused id; a model with none left is skipped."""
    import numpy as np
    kinds = {"FA": lambda r: r["set"] == "ANS" and r.get("cls") == "abstention",
             "TA": lambda r: r["set"] in ("UNA-rel", "UNA-swap") and r.get("cls") == "abstention"}
    out = []
    for kind, f in kinds.items():
        queues = {}
        for k in verdict_set:
            ids = sorted(r["case_id"] for r in graded.get(k, []) if f(r))
            queues[k] = [ids[i] for i in np.random.default_rng(seed).permutation(len(ids))]
        got = 0
        while got < n_each and any(queues.values()):
            for k in verdict_set:
                if got >= n_each:
                    break
                if queues[k]:
                    out.append({"kind": kind, "model": k, "case_id": queues[k].pop(0)})
                    got += 1
    return out


def drop_order(order: list[str], verdict_set: list[str]) -> list[str]:
    """Verdict-set P1, then P1fs (run order), then the side models' P1, then P2, then P0 (run order)."""
    side = [k for k in order if k not in verdict_set]
    out = [f"{k}:P1" for k in verdict_set]
    out += [f"{k}:P1fs" for k in order if "P1fs" in arms_for(k)]
    out += [f"{k}:P1" for k in side if "P1" in arms_for(k)]
    for arm in ("P2", "P0"):
        out += [f"{k}:{arm}" for k in order if arm in arms_for(k)]
    return out


def s56_outputs_exist(root: Path) -> list[str]:
    """Any free-generation or step record of split S56 under a run root (model/arm/{b0,step}/S56/*.json)."""
    return sorted(str(p) for p in Path(root).glob("*/*/*/S56/*.json"))


def swap_fallback(fz: dict, failed: str, fallback: str) -> dict:
    """The amended freeze dict: `fallback` takes `failed`'s place in run_order, beside and drop_order (same
    positions), arms gets its own arms, and its block moves from fallbacks to models."""
    import copy
    assert failed in fz["models"] and fallback in fz["fallbacks"] and failed not in fz["verdict_set"]
    new = copy.deepcopy(fz)
    sub = lambda xs: [fallback if x == failed else x for x in xs]  # noqa: E731
    new["run_order"] = sub(new["run_order"])
    new["beside"] = sub(new["beside"])
    new["drop_order"] = [f"{fallback}:{x.split(':')[1]}" if x.split(":")[0] == failed else x for x in new["drop_order"]]
    new["drop_order"] = [x for x in new["drop_order"] if x.split(":")[1] in arms_for(x.split(":")[0])]
    new["arms"].pop(failed, None)
    new["arms"][fallback] = list(arms_for(fallback))
    new["models"][fallback] = new["fallbacks"].pop(fallback)
    new["models"].pop(failed)
    return new


def write_amendment(parent: Path, new: dict, root: Path, reason: str) -> Path:
    """Write runs/fa_e1/freeze_amend<N>.json (a full freeze, with parent_sha256 and the reason). Refused if any S56
    output exists under the run root."""
    found = s56_outputs_exist(root)
    if found:
        raise SystemExit(f"amendment refused: {len(found)} S56 output(s) exist under {root}")
    n = 1 + len(list(Path(parent).parent.glob("freeze_amend*.json")))
    out = Path(parent).parent / f"freeze_amend{n}.json"
    body = {**new, "parent_sha256": sha_file(parent), "amendment": {"n": n, "reason": reason,
                                                                    "at": time.strftime("%Y-%m-%dT%H:%M:%S")}}
    out.write_bytes((json.dumps(body, indent=1) + "\n").encode())
    return out


def chat_ids_sha(tok, key: str, arm: str, split: str) -> tuple[str, int]:
    ids = [chat_ids(tok, key, r["prompt"], arm) for r in rows(split, arm)]
    return sha_bytes(json.dumps(ids).encode()), max(map(len, ids))


def build_freeze() -> dict:
    """Everything plan Task 5 Step 1 lists plus the Advisor's additions (2026-11-17). Tokenizers only; no output."""
    import transformers
    s0 = json.loads((OUT / "stage0_summary.json").read_text())
    gate_ = s0["gate"]
    passed = {k for k, v in gate_.items() if v == "PASS"}
    order = run_order(passed | {"qwen7b", "llama8b"})
    verdict_set = [k for k in ("qwen3b", "llama3b", "gemma4b", "phi4mini", "granite2b", "smol3b", "olmo1b",
                               "falcon3b") if k in passed and REGISTRY[k]["role"] in ("anchor", "candidate")]
    models, drop = {}, []
    for key in order + list(FALLBACKS):
        reg = REGISTRY[key]
        tok = load_tokenizer(key)
        snap = snapshot(key)
        u = unknown_set(tok)
        per_arm = {}
        for arm in arms_for(key):
            shas, lmax = {}, 0
            for split in ("W", "S56"):
                sh, L = chat_ids_sha(tok, key, arm, split)
                shas[split], lmax = sh, max(lmax, L)
            per_arm[arm] = {"chat_path": chat_path(key, arm), "chat_ids_sha256": shas, "lmax_full_scan": lmax,
                            "layout": layout_from_len(key, lmax),
                            "mem_gb_at_layout": round(mem_bytes(key, lmax, layout_from_len(key, lmax)) / 1e9, 2)}
        models[key] = {"model_id": reg["cfg"].model_id, "revision": reg["revision"], "kind": reg["kind"],
                       "role": reg["role"], "route": reg["route"], "template": reg["cfg"].stamp(),
                       "template_kwargs": dict(reg["cfg"].template_kwargs), "pinned_clock": E1_DATE.isoformat(),
                       "bos_rule": reg["bos_rule"], "tokenizer_sha256": sha_file(snap / "tokenizer.json")
                       if (snap / "tokenizer.json").exists() else None,
                       "unknown_set": u, "stop_tokens": list(reg["cfg"].stop_tokens), "arms": per_arm,
                       "stage0": gate_.get(key, "pending (fallback: laptop after E2's W chain, or on the stub)"
                                           if key in FALLBACKS else "on the stub (7-8B)")}
    fallbacks = {k: models.pop(k) for k in FALLBACKS}
    drop = drop_order(order, verdict_set)
    stage0_status = {k: {"gate": v, "P1_or_P1fs_marker": s0["models"][k].get(
        "P1fs" if REGISTRY[k]["kind"] == "base" else "P1", {}).get("marker_rate")} for k, v in gate_.items()}
    reasons = {"smol3b": "writes a note and stops at EOS with no 'Answer:' line (0/20 on P1, P2, P0)",
               "olmo1b": "writes 'Answer: X' with no note before it, so no '\nAnswer:' after a note (0/20)",
               "falcon3b": "writes 'Answer:' inline after the note without a newline on 6/20 rows (P1 0.70 < 0.75)"}
    for k, why in reasons.items():
        if k in stage0_status:
            stage0_status[k]["reason"] = why
    m56 = json.loads((OUT / "rows56.sha256.json").read_text())
    return {
        "experiment": "E1 held-out cross-family trade-off curves (H-placement), seed 56",
        "spec": SPEC, "contract": "research/proposals/2026-11-16-fa-explanation-contract.md (91e0a6f), D-93 (378e021)",
        "frozen_before_any_seed56_output": True,
        "data": {"S56": {"file": "runs/fa_e1/rows56.jsonl", "sha256": m56["sha256"], "n_rows": m56["n_rows"],
                         "n_dropped": m56["n_dropped"], "counts": m56["counts"], "n_bases": m56["n_bases"]},
                 "W": {"file": "runs/exp55/rows_W.jsonl", "sha256": FS.ROWS_W_SHA, "use": "design, stage 0, stub"},
                 "held_out_meaning": "DE / TU keys overlap W 100% by construction (runs/fa_e1/key_overlap.json): "
                                     "held out = unseen prompts, not unseen facts",
                 "read_once": "seed-56 outputs are read only by fa_e1_report.py with this freeze"},
        "prompts": {"builder": "scripts/exp55_prompts.py", "arms": {"P1": "primary", "P2": "no option", "P0": "secondary",
                                                                    "P1fs": "three exemplars + P1, plain text"},
                    "P1_for_every_model": "the screen's prompt_choice rule is dropped",
                    "P1fs_prefix_sha256": sha_bytes(fewshot_prefix().encode()), "P1fs_prefix": fewshot_prefix(),
                    "exemplars": [x["case_id"] for x in exemplars()], "exemplar_notes": exemplar_notes(),
                    "P2_on_bases": "not run (no few-shot no-option form)"},
        "models": models, "run_order": order, "max_pod_models": MAX_POD_MODELS, "drop_order": drop,
        "drop_order_rule": "verdict-set P1 first (qwen3b, llama3b, gemma4b, phi4mini, granite2b), then P1fs (the "
                           "base / instruct pairs, run order), then the side models' P1 (qwen7b, llama8b), then P2, "
                           "then P0, each in run order (fa_e1.drop_order)",
        "fallbacks": fallbacks,
        "fallback_swap": "a 7-8B model that fails its stub gate or memory is swapped for a SMALL52 fallback (qwen15b "
                         "for qwen7b, llama1b for llama8b; gemma1b spare). The amendment is a FULL freeze file "
                         "runs/fa_e1/freeze_amend<N>.json (fa_e1.write_amendment) with parent_sha256, checked by the "
                         "same check_run; every run records the sha of the file it ran under. The swapped model takes "
                         "the failed model's place in run_order, beside and drop_order (same positions), arms gets its "
                         "own arms, and its block moves from fallbacks to models (fa_e1.swap_fallback). The amendment is "
                         "refused if any S56 output exists under the run root (fa_e1.s56_outputs_exist).",
        "stage0": {"summary": "runs/fa_e1/stage0_summary.json",
                   "summary_sha256": sha_file(OUT / "stage0_summary.json"), "status": stage0_status,
                   "rule": "P1 marker >= 0.75 (bases: P1fs); else not measurable, reported, not rescued",
                   "7-8B": "qwen7b and llama8b get stage 0 on the stub pod; a failure swaps in the SMALL52 fallbacks "
                           "(qwen15b, llama1b, gemma1b) by a freeze amendment before any seed-56 output"},
        "verdict_set": verdict_set, "anchor": "qwen3b",
        "n_auroc_pairs": len(verdict_set) * (len(verdict_set) - 1) // 2,
        "beside": [k for k in order if k not in verdict_set],
        "arms": {k: list(arms_for(k)) for k in order},
        "base_pairs": {k: REGISTRY[k]["partner"] for k in order if REGISTRY[k]["kind"] == "base"},
        "verdict": {"constants": VERDICT_CONSTANTS, "rules": "plan rev 2 section Verdict (scripts/fa_e1_report.py)",
                    "dev_note": "the 0.5 share bar was set after dev was seen; disclosed",
                    "flag_for_user": "a share rule on the CI lower bound instead of the point estimate was offered, "
                                     "not adopted (no user instruction before the freeze)"},
        "engine": {"code": "scripts/exp51_engine.py Engine51 via fa_e1.engine", "dtype": "float32, tf32 off on CUDA",
                   "decoding": "greedy", "max_new": MAXNEW, "answer_step": f"fa_screen.answer_step, {MASK_NEW} tokens",
                   "P1fs_stop": "first '\nAnswer:' line (fa_e1.first_answer_line_done)",
                   "probe": "decoder layer round(n_layers / 2) output at P_pre and P_ans, float16",
                   "transformers_at_freeze": transformers.__version__, "versions": lib_versions(),
                   "layout_rule": "largest power of two <= 64 with mem_bytes <= 40 GB on the A40 at the full-scan Lmax",
                   "oom_rule": "on an out-of-memory error the layout is halved for the rest of that (model, arm) and the "
                               "chunk retried (fa_e1.chunked); the halved layout is stored in run_meta.json "
                               "(oom_layout[arm], oom_events) and used by every later call and resume of that "
                               "(model, arm); each row records layout, layout_frozen and oom_halvings; run refuses any "
                               "--layout that differs from the freeze",
                   "stub_memory_check": "the stub (Task 6) also runs full-layout batches of the longest W prompts at "
                                        "step length for gemma4b P1, qwen7b P1 and qwen3b P1fs; if any exceeds the A40, "
                                        "a layout amendment (new freeze file) is made before any S56 output"},
        "rulings": {
            "seed56_collision_drop": "generator unchanged; build_heldout drops rows whose prompt equals an earlier case "
                                     "row, a rows_W row or an earlier held-out row (16 ANS H0 rows, all bases kept); "
                                     "Advisor-accepted 2026-11-16",
            "P1fs_plain_text": "P1fs is plain text for every model, so instruct and base inputs are byte-identical; the "
                               "arm drops the chat format for instruct models; base vs instruct is compared only "
                               "within P1fs (Advisor ruling (a), 2026-11-16)",
            "TU03_exemplar": "the TU exemplar is W-TU03_ANSa_H0 (Peter, Liverpool -> Cambridge), so the three "
                             "exemplars name three people and two answer cities, Leeds and Cambridge (Advisor ruling, 2026-11-16)",
            "llama_base_provenance": "Llama-3.2-3B base is gated and no HF token was available: weights from "
                                     f"{LLAMA_BASE_MIRROR[0]}@{LLAMA_BASE_MIRROR[1]}, both shards' sha256 equal the "
                                     "official LFS shas; tokenizer.json byte-identical to the official base file (taken "
                                     "from the cached 3B-Instruct snapshot); config files from the mirror (differ only "
                                     "in pad token, unsloth flags, transformers version)",
            "granite_bos": "Granite's BOS piece also ends every turn: no BOS check"},
        "official_llama_base_shas": LLAMA_BASE_OFFICIAL,
        "e6": e6_rule(),
        "code": code_shas(),
        "amendable_before_seed56_output": ["layouts after an OOM on the stub", "the 7-8B gate outcome",
                                           "a swap to the SMALL52 fallbacks"],
    }


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("fetch", "freeze", "stage0", "stage0-summary", "run", "capture"))
    ap.add_argument("--model", choices=sorted(REGISTRY))
    ap.add_argument("--arms", default=None)
    ap.add_argument("--split", default="W")
    ap.add_argument("--root", default=None)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--layout", type=int, default=None)
    ap.add_argument("--weights", default=None)
    ap.add_argument("--with-weights", action="store_true")
    ap.add_argument("--rows", default="all", help="all | stage0 | first:N | ids:a,b")
    ap.add_argument("--deadline-s", type=float, default=None)
    ap.add_argument("--freeze", default=None, help="run: the committed freeze (its sha is recorded per model)")
    a = ap.parse_args(argv)

    if a.cmd == "freeze":
        b = (json.dumps(build_freeze(), indent=1) + "\n").encode()
        if FREEZE.exists() and FREEZE.read_bytes() != b:
            raise SystemExit(f"{FREEZE} exists and differs; refusing to overwrite a freeze")
        FREEZE.write_bytes(b)
        print(f"{FREEZE.relative_to(ROOT)} sha256 {sha_bytes(b)}")
        return 0
    if a.cmd == "fetch":
        print(fetch(a.model, a.with_weights))
        return 0
    if a.cmd == "stage0-summary":
        root = Path(a.root or OUT / "laptop")
        ids = FS.stage0_ids()
        out = {"spec": SPEC, "rows": ids, "rule": "the screen's 20 stage-0 W rows (fa_screen.stage0_ids), batch 1, "
               "laptop fp32; marker rates, s/row and peak RSS only (no FA / Uns / gold)", "models": {}}
        for key in REGISTRY:
            meta = CM.read_json(root / key / "stage0_meta.json") or {}
            m = {}
            for arm in arms_for(key):
                recs = [CM.read_json(b0_path(root, key, arm, "W", c)) for c in ids]
                recs = [r for r in recs if r]
                if not recs:
                    continue
                m[arm] = {"n": len(recs), "marker_rate": sum(r["marker"] for r in recs) / len(recs),
                          "p_ans_ok_rate": sum(bool(r["p_ans_ok"]) for r in recs) / len(recs),
                          "hit_256": sum(r["stop"] == "max_new" for r in recs),
                          "s_per_row": round(sum(r["row_s"] for r in recs) / len(recs), 2),
                          "new_tokens_mean": round(sum(len(r["gen_ids"]) for r in recs) / len(recs), 1)}
            if m:
                m["peak_rss_gb"] = meta.get("peak_rss_gb")
                m["load_s"] = meta.get("load_s")
                out["models"][key] = m
        out["gate"] = gate({"models": {k: {x: y for x, y in v.items() if isinstance(y, dict)}
                                       for k, v in out["models"].items()}})
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "stage0_summary.json").write_text(json.dumps(out, indent=1) + "\n")
        print(json.dumps(out, indent=1))
        return 0

    key = a.model
    assert key, "--model"
    arms = tuple(a.arms.split(",")) if a.arms else arms_for(key)
    assert set(arms) <= set(arms_for(key)), (key, arms)
    deadline = time.time() + a.deadline_s if a.deadline_s else None
    if a.cmd == "stage0":
        root, layout_n, sel = Path(a.root or OUT / "laptop"), a.layout or 1, set(FS.stage0_ids())
        split = "W"
    else:
        if a.cmd == "run":
            require_gate(key)
            if not a.freeze or not Path(a.freeze).exists():
                raise SystemExit("run needs --freeze (the committed freeze file); no output before the freeze")
        root, layout_n, sel, split = Path(a.root or OUT / "run"), a.layout, None, a.split
    (root / key).mkdir(parents=True, exist_ok=True)
    meta_p = root / key / ("stage0_meta.json" if a.cmd == "stage0" else f"{a.cmd}_meta.json")
    meta = CM.read_json(meta_p) or {}
    if a.cmd == "run":
        fz_sha = sha_file(Path(a.freeze))
        if meta.get("freeze_sha256") not in (None, fz_sha):
            raise SystemExit(f"refusing to resume {root / key}: freeze sha differs from {meta_p.name}")
        meta["freeze_sha256"] = fz_sha
    e = engine(key, a.device, a.threads, Path(a.weights) if a.weights else None)
    meta.update({"engine": e.fingerprint(), "load_s": round(e.load_s, 1), "code": code_shas(), "device": a.device,
                 "threads": a.threads, "spec": SPEC, "versions": lib_versions()})
    meta.setdefault("invocations", []).append(time.strftime("%Y-%m-%dT%H:%M:%S"))
    CM.write_json(meta_p, meta)
    U = unknown_set(e.tok)
    if a.cmd == "run":                                  # the device's tokenizer + template give the frozen chat ids
        fz = json.loads(Path(a.freeze).read_text())
        if code_shas() != fz["code"]:
            raise SystemExit("code differs from the freeze's code shas")
        assert fz["models"][key]["revision"] == REGISTRY[key]["revision"]
        if a.layout is not None and any(a.layout != fz["models"][key]["arms"][x]["layout"] for x in arms):
            raise SystemExit("--layout differs from the freeze (only the frozen OOM rule may lower it)")
        assert U.get("ids") == fz["models"][key]["unknown_set"].get("ids"), "unknown set differs from the freeze"
        for arm in arms:
            got, _ = chat_ids_sha(e.tok, key, arm, split)
            if got != fz["models"][key]["arms"][arm]["chat_ids_sha256"][split]:
                raise SystemExit(f"{key} {arm}: chat ids differ from the freeze")
    tc = None if a.cmd == "stage0" else CM.t_cities()
    rc = 0
    try:
        for arm in arms:
            rs = rows(split, arm)
            if sel is not None:
                rs = [r for r in rs if r["case_id"] in sel]
            elif a.rows.startswith("first:"):
                rs = rs[:int(a.rows.split(":")[1])]
            elif a.rows.startswith("ids:"):
                want = set(a.rows[4:].split(","))
                rs = [r for r in rs if r["case_id"] in want]
            L = layout_n or (fz["models"][key]["arms"][arm]["layout"] if a.cmd == "run" else layout(key, arm))
            if a.cmd == "run":
                L = min(L, meta.get("oom_layout", {}).get(arm, L))       # a halving persists across resumes

            def on_halve(new, arm=arm):
                meta.setdefault("oom_layout", {})[arm] = new
                meta.setdefault("oom_events", []).append({"arm": arm, "layout": new,
                                                          "at": time.strftime("%Y-%m-%dT%H:%M:%S")})
                CM.write_json(meta_p, meta)
            t0 = time.time()
            if a.cmd == "capture":
                FS.log(f"{key} {arm}: capture {run_capture(e, key, arm, rs, root, L)}")
                continue
            n = run_free(e, key, arm, rs, root, L, tc, deadline, on_halve)
            L = min(L, meta.get("oom_layout", {}).get(arm, L))
            FS.log(f"{key} {arm}: free {n} rows ({len(rs)} planned) in {time.time() - t0:.0f} s; "
                   f"peak RSS {peak_rss_gb():.1f} GB")
            if a.cmd == "run":
                assert U["status"] == "ok", (key, U)
                n = run_step(e, key, arm, rs, root, L, U["ids"], tc, deadline, on_halve)
                L = min(L, meta.get("oom_layout", {}).get(arm, L))
                FS.log(f"{key} {arm}: answer step {n} rows")
                FS.log(f"{key} {arm}: capture {run_capture(e, key, arm, rs, root, L, on_halve)}")
                if a.rows == "all" and all(b0_path(root, key, arm, r["split"], r["case_id"]).exists() and
                                           step_path(root, key, arm, r["split"], r["case_id"]).exists() for r in rs):
                    (root / key / arm / "DONE").write_text(json.dumps({"n": len(rs), "split": split,
                                                                       "at": time.strftime("%Y-%m-%dT%H:%M:%S")}))
    except Deadline:
        FS.log("deadline reached; resumable")
        rc = 9
    meta["peak_rss_gb"] = round(peak_rss_gb(), 2)
    CM.write_json(meta_p, meta)
    return rc


if __name__ == "__main__":
    sys.exit(main())
