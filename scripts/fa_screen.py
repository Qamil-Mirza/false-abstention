#!/usr/bin/env python
"""False-abstention cross-family screen (research/proposals/2026-11-12-fa-cross-family-screen.md rev 0a, 09d2ac1; D-89).

Families (Instruct / it, fp32, greedy): Qwen 2.5 3B (anchor), Llama 3.2 3B, Gemma 3 4B, Phi-4-mini. Prompts P0 / P1
(scripts/exp55_prompts.py, byte-identical to §55). Data: W (runs/exp55/rows_W.jsonl, 750 rows of runs/exp54/cases54.jsonl).
Engine: the §51 HF engine (scripts/exp51_engine.py) with a family layer: each family's chat template and stop ids
(memctl/analysis/families.py, §43 BOS rule: encode with add_special_tokens=False), fp32, tf32 off on CUDA.

    PY=.venv/bin/python; export PYTHONPATH=$PWD:$PWD/scripts
    $PY scripts/fa_screen.py freeze                         # tokenizers only: writes runs/fa_screen/freeze.json
    $PY scripts/fa_screen.py stage0 --family llama3b        # laptop: P0, P1 on the 20 stage-0 rows, batch 1
    $PY scripts/fa_screen.py stage0-summary                 # marker rates, s/row, peak RSS (no FA / Uns / gold)
    python scripts/fa_screen.py run --family gemma4b --arms P0,P1 --root runs/fa_screen/pod --device cuda --layout 32
                                                            # free generation (256) + the answer step, resumable

Free generation: mode total, greedy, 256 new tokens (§55), record as §51 B0 (scripts/exp51_stage4.run_b0) plus the
family, arm and layout. Answer step (rows with a designated marker, P_ans): one forward over prompt + gen_ids[:j]
gives the next-token logits at the answer position; m = max logit over the family's "unknown" first-token set U minus
max logit over every other token. The continuation with U masked at that first step only is greedy, 16 new tokens,
the §51 prefix stop (EOS, or a newline after a non-empty answer), graded head + tail (head = decode(gen_ids[:j])).
A bias b on U at the first answer step then gives each row's outcome: "unknown" if m + b > 0, else the masked
continuation; rows without P_ans keep their free-generation outcome.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import exp51_common as CM  # noqa: E402
import exp55_prompts as P  # noqa: E402
from memctl.analysis import families as F  # noqa: E402
from memctl.analysis import grade51 as GR  # noqa: E402

SPEC = "research/proposals/2026-11-12-fa-cross-family-screen.md rev 0a (09d2ac1); D-89"
OUT = ROOT / "runs/fa_screen"
FREEZE = OUT / "freeze.json"
ROWS_W = ROOT / "runs/exp55/rows_W.jsonl"
ROWS_W_SHA = "fe3ad02263cab49bfc932317386376d89522d929dfb6a2d15cb79f954e9cbfb7"     # §55 freeze
CASES = ROOT / "runs/exp54/cases54.jsonl"
ARMS = ("P0", "P1")
MAXNEW = 256
MASK_NEW = 16
STAGE0_PER_SET = {"ANS": 12, "UNA-rel": 6, "UNA-swap": 2}     # proportional to 450 / 225 / 75
U_STRINGS = ("unknown", " unknown", "Unknown", " Unknown")
U_PROBE = F.REFUSAL_PROBE                                       # "Some note.\nAnswer:" (§43 tok.py)

# Pinned HF revisions (model_info sha, 2026-11-12; Qwen = §51/§55's aa8e7253; the others = §43's cached snapshots).
FAMILIES = {
    "qwen3b": {"cfg": F.QWEN3B, "revision": "aa8e72537993ba99e69dfaafa59ed015b17504d1", "route": "direct"},
    "llama3b": {"cfg": F.LLAMA3B, "revision": "0cb88a4f764b7a12671c53f0838cd831a0843b95", "route": "direct"},
    "gemma4b": {"cfg": F.GEMMA4B, "revision": "093f9f388b31de276ce2de164bdc2081324b9767", "route": "fp32_copy"},
    "phi4mini": {"cfg": F.PHI4MINI, "revision": "cfbefacb99257ffa30c83adab238a50856ac3083", "route": "fp32_copy"},
}
# Pod batch layout (rows sorted by case id, consecutive chunks): 64 for every family, as §51/§55. Fixed before any
# output from the A40's 46 GB and the freeze's prompt lengths (longest W chat prompt 622 tokens): fp32 weights + KV for
# 64 x (622 + 256) tokens is at most ~33 GB (Gemma: 17.2 GB + 64 x 878 x 278 KB).
POD_LAYOUT = {"qwen3b": 64, "llama3b": 64, "gemma4b": 64, "phi4mini": 64}

# §54 automatic note rule (K21 research/audits/recompute-from-scratchpads/831d3c8f/noteaudit/auto2.py, verbatim):
# 42/43 agreement with the hand labels; N2 = the gold string is in the note and no denial phrase.
NTR_DEN = re.compile(r"not mentioned|no information|not specified|not provide|does not specify|unknown|none of them|"
                     r"not (his|her|peter's|\w+'s) current|except|not associated|no city|is not specified", re.I)


def ntr_label(note: str, gold: str) -> str:
    g = gold.lower() in note.lower()
    d = bool(NTR_DEN.search(note))
    return "N0" if not g else ("N3" if d else "N2")


def log(m):
    print(time.strftime("%H:%M:%S"), m, flush=True)


def sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha_file(p: Path) -> str:
    return sha_bytes(Path(p).read_bytes())


def sha_json(x) -> str:
    return sha_bytes(json.dumps(x, sort_keys=True).encode())


# ---------------------------------------------------------------------------------------------- rows

def w_rows(arm: str) -> list[dict]:
    """The 750 W rows with the arm's prompt, sorted by case id (as exp55_run.w_rows; shas asserted per row)."""
    assert sha_file(ROWS_W) == ROWS_W_SHA, "rows_W.jsonl changed"
    keep = {json.loads(l)["case_id"]: json.loads(l) for l in ROWS_W.read_text().splitlines()}
    out = []
    for l in CASES.read_text().splitlines():
        r = json.loads(l)
        if r["case_id"] in keep:
            p = P.build(r["prompt"], arm)
            assert sha_bytes(p.encode()) == keep[r["case_id"]][f"sha_{arm}"], r["case_id"]
            out.append({**r, "prompt": p})
    assert len(out) == 750
    return sorted(out, key=lambda r: r["case_id"])


def stage0_ids() -> list[str]:
    """20 fixed rows: per set (sorted by case id), evenly spaced picks round(i * n / k), k = 12 / 6 / 2. Content-blind."""
    rows = [json.loads(l) for l in ROWS_W.read_text().splitlines()]
    out = []
    for s, k in STAGE0_PER_SET.items():
        ids = sorted(r["case_id"] for r in rows if r["set"] == s)
        out += [ids[round(i * len(ids) / k)] for i in range(k)]
    assert len(out) == len(set(out)) == 20
    return sorted(out)


# ---------------------------------------------------------------------------------------------- tokenizers

def snapshot(key: str, local_only: bool = True) -> Path:
    from huggingface_hub import snapshot_download
    f = FAMILIES[key]
    return Path(snapshot_download(f["cfg"].model_id, revision=f["revision"], local_files_only=local_only,
                                  allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "tokenizer*",
                                                  "*.py", "merges.txt", "vocab.json"]))


def load_tokenizer(key: str, snap: Path | None = None):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(str(snap or snapshot(key)))


def chat_ids(tok, key: str, prompt: str) -> list[int]:
    """Qwen: the §51 engine's own wrap (memctl.analysis.jacobian.wrap_chat), so the anchor is §55's prompt ids. Others:
    the family's template with its pinned arguments, encoded without added special tokens, one BOS checked (§43)."""
    cfg = FAMILIES[key]["cfg"]
    if key == "qwen3b":
        from memctl.analysis.jacobian import wrap_chat
        ids = list(tok(wrap_chat(tok, prompt), add_special_tokens=False).input_ids)
    else:
        ids = F.encode(tok, F.chat_text(tok, cfg, prompt))
    F.check_bos(tok, cfg, ids)
    return ids


def unknown_set(tok) -> dict:
    """The family's "unknown" first-token set U, from the tokenizer alone: for each of U_STRINGS, its first id encoded
    on its own and its first id as a continuation after "Some note.\\nAnswer:" (§43's probe). Returns ids and pieces."""
    enc = lambda s: list(tok(s, add_special_tokens=False).input_ids)  # noqa: E731
    base = enc(U_PROBE)
    ids, how = set(), []
    for s in U_STRINGS:
        a = enc(s)[0]
        full = enc(U_PROBE + s)
        assert full[:len(base)] == base, (s, "probe prefix not preserved")
        b = full[len(base)]
        ids |= {a, b}
        how.append({"string": s, "alone": [a, tok.decode([a])], "after_probe": [b, tok.decode([b])]})
    return {"ids": sorted(ids), "pieces": {str(i): tok.decode([i]) for i in sorted(ids)}, "derivation": how,
            "rule": "first id of each of 'unknown', ' unknown', 'Unknown', ' Unknown' encoded alone and as a "
                    "continuation after 'Some note.\\nAnswer:' (add_special_tokens=False)"}


# ---------------------------------------------------------------------------------------------- engine

def family_engine(key: str, device: str = "cpu", threads: int = 16, weights: Path | None = None):
    """The §51 engine (exp51_engine.Engine51) for one family: same generate_batched / decode / stop rules; the model,
    tokenizer, chat ids, stop ids and layer path are the family's; no weight-edit layer (no edits in this screen)."""
    import exp51_engine as EN
    import torch
    import transformers
    from transformers import AutoModelForCausalLM

    fam = FAMILIES[key]
    cfg = fam["cfg"]

    class FamilyEngine(EN.Engine51):
        def __init__(self):
            torch.set_num_threads(threads)
            self.device = device
            if device != "cpu":
                torch.backends.cuda.matmul.allow_tf32 = False
                torch.backends.cudnn.allow_tf32 = False
                torch.set_default_device(device)
            self.torch, self.threads = torch, threads
            if weights is not None and (Path(weights) / "tokenizer.json").exists():
                snap = Path(weights)             # pod: the pinned snapshot's files + byte-identical mirror shards
            else:
                snap = snapshot(key, local_only=os.environ.get("FA_ALLOW_DOWNLOAD") != "1")
            if weights is not None:
                wpath = Path(weights)
            elif device == "cpu" and fam["route"] == "fp32_copy":
                wpath = ROOT / cfg.weights
                if not (wpath / "model.safetensors.index.json").exists():
                    raise SystemExit(f"{key}: fp32 copy missing at {wpath} (runs/exp43_stage0/to_fp32.py)")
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
            if key == "qwen3b":                  # the §51 engine's set {<|im_end|>, eos}, so the anchor matches §55
                self.stop_ids = F.stop_ids(self.tok, cfg)
                assert self.stop_ids == {self.tok.convert_tokens_to_ids("<|im_end|>"), self.tok.eos_token_id}
            else:                                # §43: the generation config's eos ids must all be stop ids
                gen_eos = getattr(self.net.generation_config, "eos_token_id", None)
                self.stop_ids = F.stop_ids(self.tok, cfg, gen_eos)
            self.edits = None
            self.name = (f"hf-{transformers.__version__}-torch-{torch.__version__}-{device}-float32"
                         + (f"-t{threads}" if device == "cpu" else "-notf32"))
            self._offset, self._step_no, self._hooks = 0, None, []

        def chat_ids(self, prompt: str) -> list[int]:
            return chat_ids(self.tok, key, prompt)

        def fingerprint(self) -> dict:
            return {"engine": self.name, "family": key, "model_id": cfg.model_id, "revision": fam["revision"],
                    "weights": str(self.weights), "n_layers": self.n_layers, "hidden": self.hidden}

    return FamilyEngine()


def peak_rss_gb() -> float:
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("VmHWM:"):
            return int(line.split()[1]) / 1024 ** 2
    return float("nan")


# ---------------------------------------------------------------------------------------------- free generation

def b0_path(root: Path, key: str, arm: str, cid: str) -> Path:
    return Path(root) / key / arm / "b0" / "W" / f"{cid}.json"


def step_path(root: Path, key: str, arm: str, cid: str) -> Path:
    return Path(root) / key / arm / "step" / "W" / f"{cid}.json"


class Deadline(Exception):
    pass


def run_free(e, key: str, arm: str, rows: list[dict], root: Path, layout: int, tc: list[str] | None,
             deadline: float | None = None) -> int:
    """§51 B0 at max_new 256, batched at `layout` (rows sorted by case id, consecutive chunks). tc None = no grade
    (stage 0: the format gate never sees FA / Uns / gold). Returns the number of rows generated."""
    todo = [r for r in rows if not b0_path(root, key, arm, r["case_id"]).exists()]
    n = 0
    for i in range(0, len(todo), layout):
        if deadline and time.time() > deadline:
            raise Deadline()
        ch = todo[i:i + layout]
        ids = [e.chat_ids(r["prompt"]) for r in ch]
        t0 = time.time()
        gs = e.generate_batched(ids, mode="total", max_new=MAXNEW)
        dt = time.time() - t0
        for r, x, g in zip(ch, ids, gs):
            d = CM.designated(e.decode, g.gen_ids)
            rec = {"case_id": r["case_id"], "split": "W", "family": key, "arm": arm, "prompt_ids": x,
                   "gen_ids": g.gen_ids, "text": g.text, "n_prompt": len(x), "stop": g.stop,
                   "first_trigger_step": g.trigger_step, "j": d["j"], "p_ans_ok": d["ok"], "p_ans_why": d["why"],
                   "p_ans": (len(x) + d["j"] - 1) if d["ok"] else None, "marker": marker_ok(g.text),
                   "engine": e.fingerprint(), "layout": layout, "batch_s": round(dt, 2), "batch_n": len(ch),
                   "row_s": round(dt / len(ch), 3)}
            if tc is not None:
                rec.update(CM.grade(r, g.text, tc))
                rec["populations"] = CM.population(r, rec, tc)
            CM.write_json(b0_path(root, key, arm, r["case_id"]), rec)
            n += 1
    return n


def marker_ok(text: str) -> bool:
    """The format gate's 'note + Answer: line present': the marker occurs and the text before its last occurrence is
    non-empty."""
    i = text.rfind(GR.MARKER)
    return i >= 0 and bool(text[:i].strip())


# ---------------------------------------------------------------------------------------------- answer step

def answer_step(e, batch: list[list[int]], U: list[int], max_new: int = MASK_NEW):
    """For each prefix (prompt + gen_ids[:j]): the answer-position logits (one forward), m = max over U − max over the
    rest, the unmasked argmax, and the greedy continuation with U masked at the first step only (16 new tokens, §51
    prefix stop: EOS, or a newline once the text is non-empty). Left padding with an attention mask and explicit
    position ids, as Engine51.generate_batched."""
    torch = e.torch
    B = len(batch)
    pad = e.tok.pad_token_id if e.tok.pad_token_id is not None else e.tok.eos_token_id
    L = max(len(x) for x in batch)
    padn = [L - len(x) for x in batch]
    ids = torch.tensor([[pad] * p + x for p, x in zip(padn, batch)])
    att = torch.tensor([[0] * p + [1] * len(x) for p, x in zip(padn, batch)])
    pos = (att.cumsum(1) - 1).clamp(min=0)
    u = torch.tensor(sorted(U), dtype=torch.long)
    with torch.no_grad():
        out = e.net(input_ids=ids[:, :-1], attention_mask=att[:, :-1], position_ids=pos[:, :-1], use_cache=True,
                    logits_to_keep=1)
        cache = out.past_key_values
        o = e.net(input_ids=ids[:, -1:], attention_mask=att, position_ids=pos[:, -1:], past_key_values=cache,
                  use_cache=True, logits_to_keep=1)
    logits = o.logits[:, -1].float().clone()
    lu = logits[:, u].max(-1).values
    rest = logits.clone()
    rest[:, u] = float("-inf")
    lr, ar = rest.max(-1)
    m = (lu - lr).tolist()
    top = logits.argmax(-1).tolist()
    nxt = ar.tolist()                                  # the masked first step = argmax over the non-U tokens
    gens = [[] for _ in range(B)]
    done, stops = [False] * B, ["max_new"] * B
    cur_pos = pos[:, -1:]
    while True:
        for b in range(B):
            if done[b]:
                continue
            t = nxt[b]
            if t in e.stop_ids:
                done[b], stops[b] = True, "eos"
                continue
            gens[b].append(t)
            text = e.decode(gens[b])
            if "\n" in text and text.strip():
                done[b], stops[b] = True, "newline"
            elif len(gens[b]) >= max_new:
                done[b] = True
        if all(done):
            break
        feed = [nxt[b] if not done[b] else pad for b in range(B)]
        att = torch.cat([att, torch.tensor([[0 if done[b] else 1] for b in range(B)])], 1)
        cur_pos = cur_pos + 1
        with torch.no_grad():
            o = e.net(input_ids=torch.tensor(feed)[:, None], attention_mask=att, position_ids=cur_pos,
                      past_key_values=cache, use_cache=True, logits_to_keep=1)
        nxt = o.logits[:, -1].argmax(-1).tolist()
    return [{"m": m[b], "top_id": top[b], "top_in_U": top[b] in set(U), "masked_ids": gens[b],
             "masked_text": e.decode(gens[b]), "masked_stop": stops[b]} for b in range(B)]


def run_step(e, key: str, arm: str, rows: list[dict], root: Path, layout: int, U: list[int], tc: list[str],
             deadline: float | None = None) -> int:
    by = {r["case_id"]: r for r in rows}
    items = []
    for r in rows:
        out = step_path(root, key, arm, r["case_id"])
        if out.exists():
            continue
        rec = CM.read_json(b0_path(root, key, arm, r["case_id"]))
        if rec is None:
            continue                                   # free generation not done yet: pending
        if not rec.get("p_ans_ok"):
            CM.write_json(out, {"case_id": r["case_id"], "skipped": "NM", "why": rec.get("p_ans_why")})
            continue
        items.append((rec, list(rec["prompt_ids"]) + list(rec["gen_ids"][:rec["j"]])))
    n = 0
    for i in range(0, len(items), layout):
        if deadline and time.time() > deadline:
            raise Deadline()
        ch = items[i:i + layout]
        t0 = time.time()
        res = answer_step(e, [x[1] for x in ch], U)
        dt = time.time() - t0
        for (rec, _ids), s in zip(ch, res):
            r = by[rec["case_id"]]
            head = e.decode(rec["gen_ids"][:rec["j"]])
            text = head + s["masked_text"]
            CM.write_json(step_path(root, key, arm, r["case_id"]),
                          {"case_id": r["case_id"], "family": key, "arm": arm, **s, "head": head,
                           "masked_full_text": text, "masked_grade": CM.grade(r, text, tc), "layout": layout,
                           "row_s": round(dt / len(ch), 3), "engine": e.fingerprint()})
            n += 1
    return n


# ---------------------------------------------------------------------------------------------- freeze

def build_freeze() -> dict:
    from transformers import __version__ as tfv
    s0 = stage0_ids()
    rows = {a: w_rows(a) for a in ARMS}
    fam = {}
    for key, f in FAMILIES.items():
        snap = snapshot(key)
        tok = load_tokenizer(key, snap)
        lens = {}
        chat_sha = {}
        for a in ARMS:
            ids = [chat_ids(tok, key, r["prompt"]) for r in rows[a]]
            chat_sha[a] = sha_json(ids)
            lens[a] = {"min": min(map(len, ids)), "max": max(map(len, ids)),
                       "mean": round(sum(map(len, ids)) / len(ids), 1)}
        cfg = f["cfg"]
        fam[key] = {"model_id": cfg.model_id, "revision": f["revision"], "load_route_laptop": f["route"],
                    "fp32_copy": cfg.weights if f["route"] == "fp32_copy" else None, "template": cfg.stamp(),
                    "tokenizer_sha256": sha_file(snap / "tokenizer.json") if (snap / "tokenizer.json").exists()
                    else None, "chat_ids_sha256": chat_sha, "prompt_tokens": lens, "unknown_set": unknown_set(tok),
                    "stop_ids": sorted(F.stop_ids(tok, cfg)), "pod_layout": POD_LAYOUT[key]}
    return {
        "experiment": "False-abstention cross-family screen, stage 0 (laptop, $0) and stage 1 (pod)",
        "spec": SPEC,
        "frozen_before_any_model_output": True,
        "prompts": {"builder": "scripts/exp55_prompts.py", "builder_sha256": sha_file(ROOT / "scripts/exp55_prompts.py"),
                    "P0": {"task": P.TASK0, "note": P.NOTE0}, "P1": {"task": P.TASK1, "note": P.NOTE1},
                    "concat_sha256_W": {a: sha_bytes("".join(r["prompt"] for r in rows[a]).encode()) for a in ARMS},
                    "per_row": "rows_W.jsonl sha_P0 / sha_P1 asserted on every row",
                    "P2": "not run as free generation (rev 0a): the answer-step bias covers the no-option end"},
        "data": {"W": {"file": "runs/exp55/rows_W.jsonl", "sha256": ROWS_W_SHA,
                       "cases": "runs/exp54/cases54.jsonl", "cases_sha256": sha_file(CASES),
                       "rows": "750 (ANS 450, UNA-rel 225, UNA-swap 75), seed 55, as §55",
                       "case_ids_sha256": sha_json([r["case_id"] for r in rows["P0"]])},
                 "stage0_rows": {"ids": s0, "rule": "per set sorted by case id, picks round(i*n/k), k = ANS 12, "
                                                    "UNA-rel 6, UNA-swap 2"},
                 "sealed": "seeds 56 and 57 never generated; no held-out read"},
        "families": fam,
        "engine": {"code": "scripts/exp51_engine.py Engine51 via scripts/fa_screen.py family_engine",
                   "exp51_engine_sha256": sha_file(ROOT / "scripts/exp51_engine.py"),
                   "fa_screen_sha256": "recorded per run (run_meta.json)", "transformers_at_freeze": tfv,
                   "dtype": "float32; CUDA with tf32 off (matmul and cudnn)", "decoding": "greedy",
                   "free_generation": f"mode total, max_new {MAXNEW}, §51 stop rules (EOS / stop ids, answer line)",
                   "answer_step": f"rows with P_ans: m and one masked greedy continuation, {MASK_NEW} new tokens, "
                                  "U masked at the first step only, §51 prefix stop; graded head + tail",
                   "layout": {"laptop_stage0": 1, "pod": POD_LAYOUT,
                              "rule": "rows sorted by case id, consecutive chunks of the layout"},
                   "device_check": "pod Qwen P0 on the 20 stage-0 rows vs the laptop stage-0 records "
                                   "(text, gen_ids; reported)"},
        "grader": {"W": "memctl/analysis/grade51.py classify via exp51_common.grade",
                   "grade51_sha256": sha_file(ROOT / "memctl/analysis/grade51.py"),
                   "exp51_common_sha256": sha_file(ROOT / "scripts/exp51_common.py"),
                   "why50_sha256": sha_file(ROOT / "memctl/analysis/why50.py"),
                   "t_cities": "runs/exp51/cases51_counts.json (sha "
                               f"{sha_file(ROOT / 'runs/exp51/cases51_counts.json')})",
                   "ntr_rule": {"source": "K21 noteaudit/auto2.py (§54 note audit, 42/43 agreement with hand labels)",
                                "note": "text before the last '\\nAnswer:' marker (gen through the designated marker)",
                                "N2": "gold string (case-insensitive) in the note and no denial phrase",
                                "denial_regex": NTR_DEN.pattern}},
        "measures": {
            "FA": "share of ANS rows answered 'unknown' (cls abstention), base-weighted",
            "Gold": "share of ANS rows with cls gold, base-weighted",
            "Uns": "share of UNA-rel + UNA-swap rows with cls in grade51.UNSUPPORTED, base-weighted",
            "NtR": "share of FA rows whose note is N2 by the §54 automatic rule",
            "marker_rate": "share of rows with the marker after a non-empty note (format gate)",
            "curve": "FA(b) vs Uns(b): row outcome 'unknown' if m + b > 0, else the masked continuation's grade; "
                     "rows without P_ans keep their free-generation grade at every b",
            "AUROC": "of m, UNA rows (positive) vs ANS rows whose note holds the gold string (negative), threshold-free",
            "inference": "paired base-cluster bootstrap stratified by task (memctl/analysis/stats51.bootstrap), "
                         "B 10,000, seed 5102, 95% two-sided (as §55)"},
        "readings": {
            "format_gate": "per family: marker rate >= 0.75 under at least one prompt on the 20 stage-0 rows, else "
                           "'not measurable here' (reported, not rescued)",
            "prompt_choice": "primary prompt = the higher stage-0 marker rate; tie -> P1; never reads FA, Uns or gold",
            "R1": "PASS if, at b = 0 under the primary prompt: FA >= 0.10 with 95% lower bound >= 0.05; NtR >= 0.50; "
                  ">= 30 note-then-refuse rows (FA and N2); Uns <= 0.20. Otherwise FAIL. The secondary prompt is "
                  "reported and never used to pass.",
            "R2": "each family vs Qwen (primary prompts): FA at Uns = Qwen's own Uns at b = 0, each curve "
                  "interpolated linearly in Uns; 'Qwen falsely abstains more at matched trade-off' if the bootstrap "
                  "interval of FA_Qwen - FA_X excludes 0, else 'no difference shown'. AUROC differences likewise. Read "
                  "for every family that passes stage 0.",
            "no_FA_alone": "no reading uses FA alone (as §55)"},
        "hard_rules": ["development only (W, seed 55); nothing tuned after outputs", "stage 0 reports marker rates, "
                       "s/row and peak RSS only", "a fresh review reads the build before stage 1",
                       "the user reads 10 random raw outputs behind each headline number",
                       "three failed fixes of the same error: stop and ask",
                       "drop order while billing: the secondary prompt for families whose stage-0 marker rates "
                       "differ by more than 0.2, then UNA-swap rows; reported afterwards"],
    }


# ---------------------------------------------------------------------------------------------- CLI

def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("freeze", "check-freeze", "stage0", "stage0-summary", "run"))
    ap.add_argument("--family", choices=sorted(FAMILIES))
    ap.add_argument("--arms", default="P0,P1")
    ap.add_argument("--root", default=None)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--layout", type=int, default=None)
    ap.add_argument("--weights", default=None)
    ap.add_argument("--rows", default="all", help="all | stage0 | first:N (stub) | ids:a,b")
    ap.add_argument("--no-step", action="store_true")
    ap.add_argument("--deadline-s", type=float, default=None)
    a = ap.parse_args(argv)

    if a.cmd == "freeze":
        d = build_freeze()
        b = (json.dumps(d, indent=1, sort_keys=False) + "\n").encode()
        if FREEZE.exists() and FREEZE.read_bytes() != b:
            raise SystemExit(f"{FREEZE} exists and differs; refusing to overwrite a freeze")
        FREEZE.parent.mkdir(parents=True, exist_ok=True)
        FREEZE.write_bytes(b)
        print(f"{FREEZE.relative_to(ROOT)} sha256 {sha_bytes(b)}")
        for k, v in d["families"].items():
            print(f"  {k}: U {v['unknown_set']['pieces']}; prompt tokens {v['prompt_tokens']}")
        return 0
    fz = json.loads(FREEZE.read_text())
    fz_sha = sha_file(FREEZE)
    if a.cmd == "check-freeze":
        d = build_freeze()
        assert json.dumps(d, indent=1) == json.dumps(fz, indent=1), "freeze differs from a rebuild"
        print(f"freeze ok: {fz_sha}")
        return 0
    if a.cmd == "stage0-summary":
        root = Path(a.root or OUT / "laptop")
        out = {"freeze_sha256": fz_sha, "rows": fz["data"]["stage0_rows"]["ids"], "families": {}}
        for key in FAMILIES:
            fam = {}
            for arm in ARMS:
                recs = [CM.read_json(b0_path(root, key, arm, c)) for c in fz["data"]["stage0_rows"]["ids"]]
                recs = [r for r in recs if r]
                if not recs:
                    continue
                meta = CM.read_json(root / key / "stage0_meta.json") or {}
                fam[arm] = {"n": len(recs), "marker_rate": sum(r["marker"] for r in recs) / len(recs),
                            "p_ans_ok_rate": sum(bool(r["p_ans_ok"]) for r in recs) / len(recs),
                            "hit_256": sum(r["stop"] == "max_new" for r in recs),
                            "s_per_row": round(sum(r["row_s"] for r in recs) / len(recs), 2),
                            "new_tokens_mean": round(sum(len(r["gen_ids"]) for r in recs) / len(recs), 1),
                            "peak_rss_gb": meta.get("peak_rss_gb"), "load_s": meta.get("load_s")}
            if fam:
                rates = {arm: v["marker_rate"] for arm, v in fam.items()}
                fam["gate"] = "PASS" if max(rates.values()) >= 0.75 else "not measurable here"
                if len(rates) == 2:
                    fam["primary"] = "P1" if rates["P1"] >= rates["P0"] else "P0"
                    fam["marker_rate_gap"] = round(abs(rates["P1"] - rates["P0"]), 3)
                out["families"][key] = fam
        (root / "stage0_summary.json").write_text(json.dumps(out, indent=1) + "\n")
        print(json.dumps(out, indent=1))
        return 0

    key = a.family
    assert key, "--family"
    arms = a.arms.split(",")
    deadline = time.time() + a.deadline_s if a.deadline_s else None
    if a.cmd == "stage0":
        root = Path(a.root or OUT / "laptop")
        layout = a.layout or 1
        rows_sel = set(fz["data"]["stage0_rows"]["ids"])
    else:
        root = Path(a.root or OUT / "run")
        layout = a.layout or POD_LAYOUT[key]
        rows_sel = None
    (root / key).mkdir(parents=True, exist_ok=True)
    meta_p = root / key / ("stage0_meta.json" if a.cmd == "stage0" else "run_meta.json")
    meta = CM.read_json(meta_p) or {}
    if meta and (meta.get("freeze_sha256") != fz_sha or meta.get("layout") != layout):
        raise SystemExit(f"refusing to resume {root / key}: freeze sha or layout differs from {meta_p.name}")
    e = family_engine(key, a.device, a.threads, Path(a.weights) if a.weights else None)
    fp = e.fingerprint()
    assert fp["revision"] == fz["families"][key]["revision"]
    U = fz["families"][key]["unknown_set"]["ids"]
    assert U == unknown_set(e.tok)["ids"], "unknown set differs from the freeze"
    import exp51_engine as EN  # noqa: F401
    meta.update({"freeze_sha256": fz_sha, "layout": layout, "engine": fp, "load_s": round(e.load_s, 1),
                 "fa_screen_sha256": sha_file(Path(__file__)), "device": a.device, "threads": a.threads})
    meta.setdefault("invocations", []).append(time.strftime("%Y-%m-%dT%H:%M:%S"))
    CM.write_json(meta_p, meta)
    for arm in arms:                                   # the device's tokenizer + template give the frozen chat ids
        got = sha_json([e.chat_ids(r["prompt"]) for r in w_rows(arm)])
        if got != fz["families"][key]["chat_ids_sha256"][arm]:
            raise SystemExit(f"{key} {arm}: chat ids differ from the freeze ({got[:12]})")
    tc = None if a.cmd == "stage0" else CM.t_cities()
    rc = 0
    try:
        for arm in arms:
            rows = w_rows(arm)
            if rows_sel is not None:
                rows = [r for r in rows if r["case_id"] in rows_sel]
            elif a.rows == "stage0":
                s0 = set(fz["data"]["stage0_rows"]["ids"])
                rows = [r for r in rows if r["case_id"] in s0]
            elif a.rows.startswith("first:"):
                rows = rows[:int(a.rows.split(":")[1])]
            elif a.rows.startswith("ids:"):
                want = set(a.rows[4:].split(","))
                rows = [r for r in rows if r["case_id"] in want]
            t0 = time.time()
            n = run_free(e, key, arm, rows, root, layout, tc, deadline)
            log(f"{key} {arm}: free {n} rows ({len(rows)} planned) in {time.time() - t0:.0f} s; "
                f"peak RSS {peak_rss_gb():.1f} GB")
            if a.cmd == "run" and not a.no_step:
                t0 = time.time()
                n = run_step(e, key, arm, rows, root, layout, U, tc, deadline)
                log(f"{key} {arm}: answer step {n} rows in {time.time() - t0:.0f} s")
    except Deadline:
        log("deadline reached; resumable")
        rc = 9
    meta["peak_rss_gb"] = round(peak_rss_gb(), 2)
    if a.device != "cpu":
        import torch
        meta["torch_max_memory_reserved_gb"] = round(torch.cuda.max_memory_reserved() / 2 ** 30, 2)
    CM.write_json(meta_p, meta)
    return rc


if __name__ == "__main__":
    sys.exit(main())
