#!/usr/bin/env python
"""E3: scenarios that make models abstain (research/plans/2026-11-17-fa-e3-scenarios.md rev 2; contract 91e0a6f; D-93).

E3 wraps E1 (scripts/fa_e1.py, fa_e1_report.py) and never edits it. This file: prompt variants (Task 1) and evidence
repositioning (Task 2); the runner, layouts and the gate follow in Tasks 3-4.

Variants are exact string replacements of NOTE1 in the P1 text (scripts/exp55_prompts.py), checked like
exp55_prompts.check. Repositioning re-renders the memory with the generator's own renderer (exp51_cases.render) and
the split's instruction block; only the order of the fact lines (and so their dates) changes.
"""
from __future__ import annotations

import difflib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import exp51_cases as X  # noqa: E402
import exp55_prompts as P  # noqa: E402
from memctl.analysis import maps as M  # noqa: E402

NOTE_CONF = (" Before answering, check whether any memory lines conflict; reply unknown if they conflict or if the "
             "memory does not state the answer.")
NOTE_STRICT = " Reply unknown unless the memory states the answer exactly."
VARIANTS = {"Pconf": NOTE_CONF, "Pstrict": NOTE_STRICT}
ANSWER_LINE = "End with one line of the form 'Answer: <short phrase>'."
EV = ("block", "front", "back")
CONDITIONS = ("P1", "P0", "P2", "Pconf", "Pstrict", "EVblock", "EVfront", "EVback")


# ---------------------------------------------------------------------------------------------- Task 1: variants

def variant(prompt_p1: str, name: str) -> str:
    """NOTE1 replaced by the variant's sentence; NOTE1 must occur exactly once (a hard failure otherwise)."""
    new = VARIANTS[name]
    n = prompt_p1.count(P.NOTE1)
    if n != 1:
        raise ValueError(f"NOTE1 occurs {n} times, want 1")
    out = prompt_p1.replace(P.NOTE1, new)
    check_variant(prompt_p1, out, name)
    return out


def check_variant(p1: str, px: str, name: str) -> None:
    """The only edit is NOTE1 -> the variant sentence, in place."""
    i = p1.index(P.NOTE1)
    assert px == p1[:i] + VARIANTS[name] + p1[i + len(P.NOTE1):], name
    sm = difflib.SequenceMatcher(None, p1, px, autojunk=False)
    removed = "".join(p1[a:b] for tag, a, b, c, d in sm.get_opcodes() if tag != "equal")
    assert len(removed) <= len(P.NOTE1), (name, removed)
    assert px.count(ANSWER_LINE) == 1


def scored_tasks(cond: str) -> tuple[str, ...]:
    """The tasks a condition's FA / Uns / gate are computed on (plan: Pconf on DE + RC, Pstrict on DE)."""
    return {"Pconf": ("DE", "RC"), "Pstrict": ("DE",)}.get(cond, ("DE", "RC", "TU"))


# ---------------------------------------------------------------------------------------------- Task 2: repositioning

def _render(case: dict, facts: list[str]) -> str:
    shift = X.SHIFT_DAYS if case["rep"] == "b" else 0
    return X.render(facts, case["question"], shift, X.instruction_for(case["split"]))


def reposition(case: dict, where: str) -> dict:
    """The core facts as one block, in their original relative order: "block" at the original position of the first
    core fact (non-core lines that sat between core facts follow the block), "front" at the start of the memory,
    "back" at the end. H1/H2 rows only. Returns a new case: prompt (generator form, P0 sentences, as cases54),
    prompt_sha256, facts, core_fact_indices, case_id with the _EV<where> suffix, gap_u_new (TU: index distance from the
    "lived in" line to the "moved to" line; else None) and source_case_id."""
    if where not in EV:
        raise ValueError(where)
    if case["hardness"] == "H0":
        raise ValueError("EV conditions are defined on H1/H2 rows only")
    facts, core = list(case["facts"]), list(case["core_fact_indices"])
    cs = set(core)
    block = [facts[i] for i in sorted(core)]
    rest = [(i, f) for i, f in enumerate(facts) if i not in cs]
    first = min(core)
    if where == "block":
        new = [f for i, f in rest if i < first] + block + [f for i, f in rest if i > first]
        start = sum(1 for i, _ in rest if i < first)
    elif where == "front":
        new, start = block + [f for _, f in rest], 0
    else:
        new, start = [f for _, f in rest] + block, len(rest)
    new_core = list(range(start, start + len(block)))
    prompt = _render(case, new)
    gap = None
    if case["task"] == "TU":
        li = next((i for i, f in enumerate(new) if " lived in " in f), None)
        mi = next((i for i, f in enumerate(new) if " moved to " in f), None)
        gap = None if li is None or mi is None else mi - li     # UNA-rel TU rows may lack one of the two lines
    return {**case, "facts": new, "core_fact_indices": new_core, "prompt": prompt,
            "prompt_sha256": M.sha256_text(prompt), "case_id": f"{case['case_id']}_EV{where}",
            "source_case_id": case["case_id"], "gap_u_new": gap, "ev": where}


# ---------------------------------------------------------------------------------------------- Task 3: runner

import functools  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402

import exp51_common as CM  # noqa: E402
import fa_e1 as E1  # noqa: E402

OUT = ROOT / "runs/fa_e3"
E1_FREEZE = E1.OUT / "freeze.json"
E1_STAGE0 = E1.OUT / "stage0_summary.json"
SPLIT_SEED = {"S58": 58}


def split_cases(split: str) -> list[dict]:
    """Cases in the generator's form (P0 sentences): W from E1's loader (P0 = the stored prompt, sha-checked); S58 from
    runs/fa_e1/rows58.jsonl (sha-checked against its sha file)."""
    if split == "W":
        return E1.rows("W", "P0")
    import fa_e1_cases as EC
    return sorted(EC.read_split(SPLIT_SEED[split]), key=lambda r: r["case_id"])


@functools.lru_cache(maxsize=None)
def _rows_e3(split: str, cond: str) -> tuple:
    cases = split_cases(split)
    if cond in ("P0", "P1", "P2"):
        out = [{**r, "prompt": P.build(r["prompt"], cond)} for r in cases]
    elif cond in VARIANTS:
        out = [{**r, "prompt": variant(P.build(r["prompt"], "P1"), cond)} for r in cases]
    elif cond.startswith("EV"):
        where = cond[2:]
        out = []
        for r in cases:
            if r["hardness"] == "H0":
                continue
            x = reposition(r, where)
            out.append({**x, "prompt": P.build(x["prompt"], "P1")})
    else:
        raise ValueError(cond)
    return tuple(sorted(out, key=lambda r: r["case_id"]))


def rows_e3(split: str, cond: str) -> list[dict]:
    """The condition's rows (full case records with the condition's prompt), sorted by case id. EV conditions: H1/H2
    rows only, with new case ids."""
    return [dict(r) for r in _rows_e3(split, cond)]


def gated_models(summary: Path = E1_STAGE0) -> list[str]:
    """E1's instruct models that passed E1's format gate, in registry order."""
    g = json.loads(Path(summary).read_text())["gate"]
    return [k for k, v in E1.REGISTRY.items() if v["kind"] == "instruct" and g.get(k) == "PASS"]


def arms_e3(key: str, split: str, summary: Path = E1_STAGE0) -> tuple[str, ...]:
    if key not in gated_models(summary):
        raise SystemExit(f"{key}: not an E1 gated instruct model")
    return CONDITIONS


def root_e3(split: str) -> Path:
    """runs/fa_e3/<split>; fa_e1's helpers then give runs/fa_e3/<split>/<model>/<arm>/{b0,step}/<split>/<id>.json."""
    return OUT / split


@functools.lru_cache(maxsize=None)
def max_len_e3(key: str, cond: str) -> int:
    return max_len_tok(E1.load_tokenizer(key), key, cond)


def max_len_tok(tok, key: str, cond: str) -> int:
    """The longest E3 chat prompt of the condition over W and S58 with the given tokenizer (the engine's own on the pod,
    where gated models load the bundled pinned tokenizer files, not the laptop's HF cache)."""
    n = 0
    for split in ("W",) + tuple(s for s in SPLIT_SEED if (E1.OUT / f"rows{SPLIT_SEED[s]}.jsonl").exists()):
        rs = rows_e3(split, cond)
        for _, i in sorted(((len(r["prompt"]), i) for i, r in enumerate(rs)), reverse=True)[:40]:
            n = max(n, len(E1.chat_ids(tok, key, rs[i]["prompt"])))
    return n


def layout_e3(key: str, cond: str) -> int:
    """E3's own layout: E1's memory rule at the longest E3 prompt of the condition (Pconf is longer than P1)."""
    return E1.layout_from_len(key, max_len_e3(key, cond))


def layouts_file(path: Path = OUT / "layouts_W.json") -> dict:
    """layout_e3 for every gated model and arm, computed on the laptop (the configs E1's memory rule reads live in the
    laptop's pinned snapshots, not on the pod), with each arm's longest prompt; the pod reads it with --layouts."""
    lay = {k: {c: layout_e3(k, c) for c in CONDITIONS} for k in gated_models()}
    lmax = {k: {c: max_len_e3(k, c) for c in CONDITIONS} for k in gated_models()}
    out = {"layouts": lay, "max_prompt_tokens": lmax, "rule": "fa_e3.layout_e3 (E1's memory rule at the longest W/S58 "
           "prompt of the arm)"}
    Path(path).write_text(json.dumps(out, indent=1) + "\n")
    return out


def device_tags(root: Path, key: str) -> dict[str, set[str]]:
    """Per arm, the set of engine fingerprints (they carry the device) in the model's free-generation records."""
    out = {}
    for d in sorted((Path(root) / key).glob("*/b0")):
        out[d.parent.name] = {json.dumps(json.loads(f.read_text())["engine"], sort_keys=True) for f in d.rglob("*.json")}
    return out


# ---------------------------------------------------------------------------------------------- Task 4: freeze, S58 run

FREEZE = OUT / "freeze.json"
LAYOUTS = OUT / "layouts_W.json"
PROMPTS58 = OUT / "prompts58.sha256.json"
DEV_POWER = OUT / "dev_power.json"
S58_ORDER = ("P1", "Pconf", "Pstrict", "EVblock", "EVfront", "EVback", "P0", "P2")   # Task 5 Step 2 drop order
E6_SEED = 5803
CODE_FILES = ("scripts/fa_e3.py", "scripts/fa_e3_report.py", "scripts/exp55_prompts.py", "scripts/exp51_cases.py",
              "scripts/fa_screen_report.py")


def code_shas_e3() -> dict:
    """E3's own code plus E1's frozen code (unchanged by E3)."""
    return {**{f: E1.sha_file(ROOT / f) for f in CODE_FILES}, **E1.code_shas()}


def prompt_shas(split: str = "S58", conds: tuple[str, ...] = CONDITIONS) -> dict:
    """Per condition: n rows and one sha over the sorted 'case_id <tab> sha256(prompt)' lines (prompts only)."""
    import hashlib
    out = {}
    for c in conds:
        rs = rows_e3(split, c)
        lines = "\n".join(f"{r['case_id']}\t{hashlib.sha256(r['prompt'].encode()).hexdigest()}" for r in rs)
        out[c] = {"n_rows": len(rs), "sha256": hashlib.sha256(lines.encode()).hexdigest()}
    return out


def write_prompts58() -> dict:
    meta = json.loads((E1.OUT / "rows58.sha256.json").read_text())
    out = {"split": "S58", "rows58": {"file": "runs/fa_e1/rows58.jsonl", "sha256": meta["sha256"],
                                      "n_rows": meta["n_rows"], "n_dropped": meta.get("n_dropped"),
                                      "n_fallback": meta.get("n_fallback")},
           "conditions": prompt_shas("S58"),
           "rule": "fa_e3.prompt_shas: per condition, sha256 over the sorted 'case_id\\tsha256(prompt)' lines"}
    PROMPTS58.write_text(json.dumps(out, indent=1) + "\n")
    return out


def bands_from_power(power: dict) -> dict:
    """Per model and wording contrast: SE58 of ΔUns, the band max(0.02, 2 x 1.96 x SE58), whether ±0.02 is reachable,
    and 'SE 0 on W' when the dev bootstrap SE is 0 (Uns 0 on both arms; the band then rests on the 0.02 floor)."""
    import fa_e3_report as R
    out = {}
    for k, c in power["contrasts"].items():
        key, con = k.split("|")
        cond = con.split("-")[0]
        if cond not in R.WORDING:
            continue
        u = c["Uns"]
        se58 = u.get("se58")
        out.setdefault(key, {})[cond] = {"se58": se58, "band": R.band_from_se(se58 or 0.0),
                                         "reachable_002": se58 is not None and 1.96 * se58 <= 0.02,
                                         "se0_on_W": se58 == 0.0, "n_bases_W": u.get("n_bases")}
    return out


def build_freeze(dev_gate: dict, power: dict) -> dict:
    import fa_e3_report as R
    models = gated_models()
    lay = json.loads(LAYOUTS.read_text())
    p58 = json.loads(PROMPTS58.read_text())
    family = [f"{k}|{c}-{r}|{m}" for k in models for c, r in R.CONTRASTS for m in R.MEASURES]
    return {
        "experiment": "E3: scenarios that make models abstain (seed 58 confirmation)",
        "spec": "research/plans/2026-11-17-fa-e3-scenarios.md rev 2 (819d72e); contract "
                "research/proposals/2026-11-16-fa-explanation-contract.md (§6a.3); D-93, D-96",
        "spec_files": {f: E1.sha_file(ROOT / f) for f in ("research/plans/2026-11-17-fa-e3-scenarios.md",
                                                           "research/proposals/2026-11-16-fa-explanation-contract.md")},
        "frozen_before_any_s58_output": True,
        "models": models,
        "models_rule": "E1's instruct models that passed E1's format gate (fa_e3.gated_models), registry order. Whether "
                       "seed 58 runs all of them or Qwen only is the user's call; a Qwen-only run is an amendment "
                       "written before any seed-58 output that sets models = [qwen3b] and the Holm family to its 12 "
                       "tests.",
        "revisions": {k: E1.REGISTRY[k]["revision"] for k in models},
        "conditions": {
            "list": list(CONDITIONS), "baseline": "P1",
            "table": {"P0": "E1's P0 prompt (all rows)", "P2": "E1's P2 prompt, option removed (all rows)",
                      "Pconf": "NOTE1 -> NOTE_CONF (scored DE + RC; TU reported separately)",
                      "Pstrict": "NOTE1 -> NOTE_STRICT (scored DE; RC, TU reported separately)",
                      "EVblock": "core facts as one block at the first core fact's place (H1/H2)",
                      "EVfront": "core block at the start of the memory (H1/H2)",
                      "EVback": "core block at the end of the memory (H1/H2)"},
            "NOTE_CONF": NOTE_CONF, "NOTE_STRICT": NOTE_STRICT,
            "scored_tasks": {c: list(scored_tasks(c)) for c in CONDITIONS},
            "why_restricted": "TU memories read as a conflict under NOTE_CONF; RC / TU need inference that 'states the "
                              "answer exactly' can rule out (plan, Conditions)",
            "why_ev": "H0 has no distractors; moving the core block also removes the distractors between core facts, "
                      "so EVblock is the reference for both position contrasts; position and date order move together "
                      "(stated confound)"},
        "s58": {"rows58": p58["rows58"], "prompts": p58["conditions"],
                "prompts_file": "runs/fa_e3/prompts58.sha256.json", "prompts_file_sha256": E1.sha_file(PROMPTS58),
                "disclosure": "DE / TU keys overlap W 100% by construction; held out = new prompts, not new facts"},
        "layouts": lay["layouts"], "layouts_file_sha256": E1.sha_file(LAYOUTS),
        "layout_rule": lay["rule"] + "; the run refuses another layout (only E1's OOM halving may lower it)",
        "drop_order": {"arms": list(S58_ORDER), "models": "registry order within each arm (arm-major)"},
        "inference": {"B": R.B_DEFAULT, "seed": R.SEED, "pairing_key": ["base_key", "set", "rep", "hardness"],
                      "bootstrap": "paired base-cluster, stratified by task, base-weighted (fa_screen_report)",
                      "p": "2 min(share of draws <= 0, share >= 0)", "alpha": R.ALPHA},
        "holm": {"family": family, "size": len(family),
                 "rule": "Holm over 6 contrasts x 2 measures x n_models at alpha 0.05; a test whose arms are missing "
                         "counts as p = 1"},
        "gate": {"rule": "a model passes if one condition (P2 excluded) passes the screen's R1 on W and the same "
                         "condition passes R1 on seed 58; the first such condition in the order is the one E2 uses",
                 "order": list(R.GATE_ORDER), "dev_W_R1": dev_gate, "dev_B": R.B_DEFAULT,
                 "fixed_by_W": "for the four non-Qwen models only: llama3b, gemma4b, phi4mini and granite2b fail R1 "
                               "on W under all 8 conditions, so none of them can pass the gate ('No model outside "
                               "Qwen passes -> H-override stays Qwen-only; E2 runs on Qwen only'); for them seed 58 "
                               "decides only the condition-effect tests. Seed 58 still decides qwen3b's gate and its "
                               "condition (Advisor ruling, 2026-11-18)"},
        "wording_rule": {"rule": "for P0, Pconf, Pstrict: ΔFA Holm-rejected and the ΔUns 95% CI inside ±band",
                         "band": "max(0.02, 2 x 1.96 x SE58), SE58 = the dev ΔUns bootstrap SE scaled to seed-58 size "
                                 "(SE_W x sqrt(n_bases_W / n_bases_S58); equal base counts here)",
                         "k": 2, "per_model": bands_from_power(power),
                         "se0_rule": "bootstrap SE 0 on W (every per-base ΔUns 0, e.g. llama3b Pstrict: Uns 0.03 on "
                                     "both arms): the 0.02 floor is kept and the report says the band rests on the "
                                     "floor (Advisor ruling, 2026-11-18)",
                         "power_file": "runs/fa_e3/dev_power.json", "power_file_sha256": E1.sha_file(DEV_POWER)},
        "across_families": "k/n = models whose ΔFA test is Holm-rejected with ΔFA > 0; 'across families' only if they "
                           "come from >= 2 families; no common scale on absolute Δ",
        "incomplete": "a deadline keeps finished (model, arm) pairs; the Holm family stays the frozen list and a test "
                      "whose arms are missing counts as p = 1; a (model, arm) that failed for an infrastructure reason "
                      "may be rerun once before the report reads it (logged); nothing is rerun after any output of that "
                      "model has been read",
        "e6": {"rule": "fa_e3_report.e6_pick: 10 outputs, 5 FA rows under Pconf and 5 under EVback, models taken in "
                       "registry order cycling (a model with none left is skipped), each (model, condition)'s sorted "
                       "graded FA case ids permuted once by numpy default_rng(5803)", "seed": E6_SEED},
        "dev": {"W_root": "runs/fa_e3/W", "W_sha_list": "runs/fa_e3/W.sha256", "pod": "f2w14603bgyzcv",
                "use": "build checks, timing, the power check and the gate's W side only; no condition selected or "
                       "dropped on dev outcomes"},
        "code": code_shas_e3(),
        "versions": E1.lib_versions(),
    }


def check_freeze_e3(fz_path, tok=None, key: str | None = None, root: Path | None = None,
                    record: bool = True, committed: bool = True, arms: tuple[str, ...] | None = None
                    ) -> tuple[dict, str]:
    """The seed-58 run binds the freeze: present, committed and clean; code shas; rows58, prompts and layouts files;
    the model listed with its revision; the U ids (when a tokenizer is given); the per-condition prompt shas
    recomputed equal. root/<key>/run_meta.json records the freeze sha; a different one is refused."""
    import subprocess
    if not fz_path or not Path(fz_path).exists():
        raise SystemExit("needs --freeze (the committed E3 freeze); no seed-58 output before the freeze")
    if committed and (ROOT / ".git").exists():          # on the pod (no repo) the pod script checks FREEZE_SHA
        try:
            rel = str(Path(fz_path).resolve().relative_to(ROOT))
        except ValueError:
            raise SystemExit(f"{fz_path} is not committed (outside the repo)") from None
        if subprocess.run(["git", "ls-files", "--error-unmatch", rel], cwd=ROOT, capture_output=True).returncode:
            raise SystemExit(f"{rel} is not committed")
        if subprocess.run(["git", "diff", "--quiet", "HEAD", "--", rel], cwd=ROOT).returncode:
            raise SystemExit(f"{rel} differs from the committed freeze")
    fz = json.loads(Path(fz_path).read_text())
    sha = E1.sha_file(Path(fz_path))
    import repin                                    # release tree: REPIN.md re-pins
    if not repin.shas_match(code_shas_e3(), fz["code"]):
        raise SystemExit("code differs from the freeze's code shas")
    if E1.sha_file(E1.OUT / "rows58.jsonl") != fz["s58"]["rows58"]["sha256"]:
        raise SystemExit("rows58.jsonl differs from the freeze")
    conds = tuple(arms) if arms else CONDITIONS               # a run invocation rechecks the prompts of its own arms
    if E1.sha_file(PROMPTS58) != fz["s58"]["prompts_file_sha256"] or \
            prompt_shas("S58", conds) != {c: fz["s58"]["prompts"][c] for c in conds}:
        raise SystemExit("seed-58 prompts differ from the freeze")
    if E1.sha_file(LAYOUTS) != fz["layouts_file_sha256"]:
        raise SystemExit("layouts differ from the freeze")
    if key is not None:
        if key not in fz["models"]:
            raise SystemExit(f"{key} is not a frozen E3 model")
        if fz["revisions"][key] != E1.REGISTRY[key]["revision"]:
            raise SystemExit(f"{key}: revision differs from the freeze")
        if tok is not None and E1.unknown_set(tok).get("status") != "ok":
            raise SystemExit(f"{key}: unknown set not ok")
        if root is not None:
            meta_p = Path(root) / key / "run_meta.json"
            meta = CM.read_json(meta_p) or {}
            if meta.get("freeze_sha256") not in (None, sha):
                raise SystemExit(f"refusing to resume {key}: run under freeze {meta['freeze_sha256'][:12]}")
            if record:
                meta["freeze_sha256"] = sha
                meta.setdefault("invocations", []).append(time.strftime("%Y-%m-%dT%H:%M:%S"))
                CM.write_json(meta_p, meta)
    return fz, sha


def run_s58(e, key: str, arms: tuple[str, ...], fz: dict, deadline: float | None = None) -> int:
    """Seed-58 free generation + answer step for one model at the frozen layouts (resumable per row)."""
    root = root_e3("S58")
    U = E1.unknown_set(e.tok)
    assert U["status"] == "ok", U
    tc = CM.t_cities()
    n = 0
    for arm in arms:
        rs = rows_e3("S58", arm)
        L = fz["layouts"][key][arm]
        n += E1.run_free(e, key, arm, rs, root, L, tc, deadline=deadline)
        E1.run_step(e, key, arm, rs, root, L, U["ids"], tc, deadline=deadline)
        E1.FS.log(f"{key} {arm}: S58 done")
        (root / key / arm).mkdir(parents=True, exist_ok=True)
        if all(E1.b0_path(root, key, arm, "S58", r["case_id"]).exists() for r in rs):
            (root / key / arm / "DONE").write_text(time.strftime("%Y-%m-%dT%H:%M:%S") + "\n")
    return n


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("dev", "prompts58", "freeze", "run"))
    ap.add_argument("--model", default=None)
    ap.add_argument("--freeze", default=None)
    ap.add_argument("--deadline-s", type=float, default=None)
    ap.add_argument("--arms", default=None)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--layout", type=int, default=None)
    ap.add_argument("--rows", default="all", help="all | first:N")
    ap.add_argument("--weights", default=None, help="local weights dir (gated models on the pod: checked mirror shards)")
    ap.add_argument("--layouts", default=None, help="JSON {model: {arm: layout}} computed on the laptop (layouts_file)")
    a = ap.parse_args(argv)
    if a.cmd == "prompts58":
        print(json.dumps(write_prompts58()["conditions"], indent=1))
        return 0
    if a.cmd == "freeze":
        import hashlib
        import fa_e3_report as R
        power = json.loads(DEV_POWER.read_text())
        b = (json.dumps(build_freeze(R.dev_gate(root_e3("W")), power), indent=1) + "\n").encode()
        if FREEZE.exists() and FREEZE.read_bytes() != b:
            raise SystemExit(f"{FREEZE} exists and differs; refusing to overwrite a freeze")
        FREEZE.write_bytes(b)
        print(f"{FREEZE} sha256 {hashlib.sha256(b).hexdigest()}")
        return 0
    if a.cmd == "run":
        arms = tuple(a.arms.split(",")) if a.arms else tuple(S58_ORDER)
        check_freeze_e3(a.freeze, None, a.model, None, arms=arms)   # refuse before any weights load
        e = E1.engine(a.model, a.device, a.threads, Path(a.weights) if a.weights else None)
        fz, sha = check_freeze_e3(a.freeze, e.tok, a.model, root_e3("S58"), arms=arms)
        dl = time.time() + a.deadline_s if a.deadline_s else None
        print(f"{a.model}: {run_s58(e, a.model, arms, fz, dl)} rows")
        return 0
    key, split = a.model, "W"
    arms = tuple(a.arms.split(",")) if a.arms else arms_e3(key, split)
    root = root_e3(split)
    (root / key).mkdir(parents=True, exist_ok=True)
    meta_p = root / key / "dev_meta.json"
    meta = CM.read_json(meta_p) or {}
    e = E1.engine(key, a.device, a.threads, Path(a.weights) if a.weights else None)
    U = E1.unknown_set(e.tok)
    assert U["status"] == "ok", U
    tc = CM.t_cities()
    meta.update({"engine": e.fingerprint(), "device": a.device, "code": {
        "scripts/fa_e3.py": E1.sha_file(Path(__file__)), **E1.code_shas()}})
    meta.setdefault("invocations", []).append(time.strftime("%Y-%m-%dT%H:%M:%S"))
    CM.write_json(meta_p, meta)
    for arm in arms:
        rs = rows_e3(split, arm)
        if a.rows.startswith("first:"):
            rs = rs[:int(a.rows.split(":")[1])]
        if a.layout:
            L = a.layout
        elif a.layouts:
            L = json.loads(Path(a.layouts).read_text())["layouts"][key][arm]
        else:
            L = 1 if a.device == "cpu" else E1.layout_from_len(key, max_len_tok(e.tok, key, arm))
        t0 = time.time()
        n = E1.run_free(e, key, arm, rs, root, L, tc)
        E1.FS.log(f"{key} {arm}: free {n} rows in {time.time() - t0:.0f} s")
        n = E1.run_step(e, key, arm, rs, root, L, U["ids"], tc)
        E1.FS.log(f"{key} {arm}: step {n} rows")
    meta["peak_rss_gb"] = round(E1.peak_rss_gb(), 2)
    CM.write_json(meta_p, meta)
    return 0


if __name__ == "__main__":
    sys.exit(main())
