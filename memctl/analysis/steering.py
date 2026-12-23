"""§38: cached generation, output classes and row records for the answer-direction experiments."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass

import numpy as np

from memctl.analysis import answer_selection as sel

N_LAYERS = 36                       # Qwen2.5-3B-Instruct
HIDDEN = 2048
UNITS = ("vnorm", "residnorm")
MAX_NEW_TOKENS_LAPTOP = 16
SANITY_FINAL_GATE = 0.9
DEGENERATE_REPEAT = 8
DAMAGE_N = 8
SAMPLING = {"temperature": 0.0, "top_p": 1.0, "seed": 0, "greedy": True, "stop": "eos or newline"}
CLASSIFIER_VERSION = "v2: refusal = §23 rule on the phrase; degenerate = empty / no alnum / a run of >= 8 identical ids"


def wording(max_new_tokens: int = MAX_NEW_TOKENS_LAPTOP) -> dict:
    return {"answer_marker": sel.ANSWER_MARKER, "b_instruction": sel.B_INSTRUCTION, "exp35_wording": sel.wording_sha256(),
            "cut": "ablate_evidence + N-cut note (split_note of generated, byte-exact; no marker -> no note) + Answer:",
            "position": "':' of Answer:, prefix cache excludes it", "residual": "decoder layer output, pre final norm",
            "sampling": SAMPLING, "max_new_tokens": max_new_tokens, "classifier": CLASSIFIER_VERSION}


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def wording_sha256(max_new_tokens: int = MAX_NEW_TOKENS_LAPTOP) -> str:
    return sha256(json.dumps(wording(max_new_tokens), sort_keys=True))


@dataclass
class Population:
    R: list[str]
    pairs: list[str]
    unseen: list[str]
    C: list[str]
    damage: list[str]
    b_outcome: dict[str, str]          # R rows: cached B 'correct' / 'wrong' / 'refusal'


def populations(data, damage_n: int = DAMAGE_N) -> Population:
    """`data`: a scripts/exp35_report.ReaderData for the 3B. Marked rows after the token check (`data.frozen`)."""
    frozen = sorted(q for q in data.frozen if q in data.rows["A"])
    R = [q for q in frozen if data.rows["A"][q]["refusal"]]
    pairs = [q for q in R if q in data.rows["B"] and not data.rows["B"][q]["refusal"]]
    C = [q for q in frozen if data.correct("A", q)]
    b_outcome = {}
    for q in R:
        row = data.rows["B"].get(q)
        b_outcome[q] = ("refusal" if row is None or row["refusal"] else
                        "correct" if data.correct("B", q) else "wrong")
    return Population(R, pairs, [q for q in R if q not in pairs], C, sorted(C)[:damage_n], b_outcome)


@dataclass(frozen=True)
class SteerInput:
    kind: str                  # 'A', 'B' or 'cut'
    question_id: str
    fold: int
    prompt: str                # user message, chat-formatted by the engine
    continuation: str          # appended after the chat text's ids
    input_sha256: str          # sha256 of json [prompt, continuation]
    intact_prompt_sha256: str
    cut_no_marker: bool = False


def _make(kind: str, record, prompt: str, continuation: str, no_marker: bool = False) -> SteerInput:
    return SteerInput(kind, record.question_id, record.fold, prompt, continuation,
                      sha256(json.dumps([prompt, continuation])), sha256(record.prompt), no_marker)


def arm_input(record, arm: str) -> SteerInput:
    """§35 arm A or B for one PromptRecord (raises ValueError if the cached output has no marker)."""
    item = sel.build_arm_input(record, arm)
    if item is None:
        raise ValueError(f"{record.question_id}: no Answer: marker, not a frozen-note row")
    return _make(arm, record, item.prompt, item.continuation)


def vector_sha(v: np.ndarray | None) -> str | None:
    return None if v is None else hashlib.sha256(np.ascontiguousarray(v, dtype=np.float32).tobytes()).hexdigest()


@dataclass(frozen=True)
class Setting:
    mode: str                  # 'none', 'steer', 'random', 'reverse', 'zero', 'overwrite_B', 'overwrite_self'
    layer: int | None = None
    alpha: float | None = None
    unit: str | None = None
    steps: tuple | None = None  # §39: the add acts only at these steps (0 = the ':' token); None = every step (§38)

    @property
    def key(self) -> str:
        if self.mode == "none":
            return "none"
        if self.alpha is None:
            base = f"{self.mode}:L{self.layer}"
        else:
            base = f"{self.mode}:L{self.layer}:a{self.alpha:g}:{self.unit}"
        return base if self.steps is None else f"{base}:{steps_label(self.steps)}"

    def to_dict(self) -> dict:
        out = {"mode": self.mode, "layer": self.layer, "alpha": self.alpha, "unit": self.unit, "key": self.key}
        if self.steps is not None:      # §38 rows (every step) keep their exact dict
            out["steps"] = list(self.steps)
        return out


def steps_label(steps) -> str:
    """(0,) -> 's0'; (0, 1, 2) -> 's0-2'; a non-contiguous set -> 's0,3'. Every step (None) has no label."""
    s = sorted(set(int(x) for x in steps))
    if not s:
        raise ValueError("an empty step set acts nowhere; use Setting('none')")
    if len(s) == 1:
        return f"s{s[0]}"
    if s == list(range(s[0], s[-1] + 1)):
        return f"s{s[0]}-{s[-1]}"
    return "s" + ",".join(str(x) for x in s)


def phrase_of(generated: str) -> str:
    """The generated phrase: the first line, stripped (generation already stops at a newline)."""
    return generated.split("\n", 1)[0].strip()


def is_degenerate(phrase: str, token_ids: list[int] | None = None) -> bool:
    p = (phrase or "").strip()
    if not p or not re.search(r"[A-Za-z0-9]", p):
        return True
    run, prev = 0, None
    for t in token_ids or []:
        run = run + 1 if t == prev else 1
        prev = t
        if run >= DEGENERATE_REPEAT:
            return True
    return False


def classify(phrase: str, token_ids: list[int] | None = None) -> str:
    if sel.is_refusal_answer(phrase):
        return "refusal"
    if is_degenerate(phrase, token_ids):
        return "degenerate"
    return "answer"


def provisional_gold(phrase: str, gold: str, cls: str) -> bool:
    """Laptop gold, PROVISIONAL (never a claim): the §35 D1 string rule on the generated phrase, answers only."""
    return cls == "answer" and sel.d1(phrase, gold) is True


SECONDARY = (29, 2.0, "vnorm")      # amendment 2: L29 alpha 2 (vnorm), disclosed secondary setting


def sanity_summary(final_first_match: list[bool], zero_exact: list[bool], self_exact: list[bool],
                   shallow_first_match: list[bool]) -> dict:
    def rate(x):
        return sum(x) / len(x) if x else None
    out = {"final_overwrite_rate": rate(final_first_match), "n_final": len(final_first_match),
           "zero_exact_all": bool(zero_exact) and all(zero_exact), "n_zero": len(zero_exact),
           "self_exact_all": bool(self_exact) and all(self_exact), "n_self": len(self_exact),
           "shallow_overwrite_rate": rate(shallow_first_match), "n_shallow": len(shallow_first_match),
           "shallow_note": "descriptive only (amendment 1.6)"}
    out["final_pass"] = out["final_overwrite_rate"] is not None and out["final_overwrite_rate"] >= SANITY_FINAL_GATE
    out["pass"] = out["final_pass"] and out["zero_exact_all"] and out["self_exact_all"]
    return out


@dataclass
class Prepared:
    ids: list[int]
    last_id: int
    cache: object             # KV cache over ids[:-1] (everything before the ':' token)
    n_prefix: int
    prefill_s: float


@dataclass
class Generation:
    generated: str
    gen_ids: list[int]
    first_token: int | None
    captured: dict            # layer -> np.ndarray at the ':' position
    first_step_s: float
    decode_s: float
    copy_s: float
    forced: int | None = None          # §39b: the token fed as the first generated token (None: not forced)
    natural_first: int | None = None   # §39b: the argmax at ':' on the unpushed cache, recorded and not used
    logits0: np.ndarray | None = None  # §41: the step-0 logits (at ':'), float32, only with run(return_logits=True)

    @property
    def n_new(self) -> int:
        return len(self.gen_ids)


def continuation_first_id(engine, continuation: str, text: str) -> int:
    """First token id of `text` after `continuation`; raises if appending it re-tokenises the continuation."""
    a = engine.encode(continuation)
    b = engine.encode(continuation + text)
    if b[:len(a)] != a or len(b) <= len(a):
        raise ValueError(f"appending {text!r} changes the tokens of the continuation; no first id")
    return b[len(a)]


def make_row(stage: str, pop: str, item: SteerInput, setting: Setting, gen: Generation, engine, prepared: Prepared,
             vector: np.ndarray | None, max_new_tokens: int, gold: str, reader: str = "qwen3b") -> dict:
    """One generation row, sha-stamped (input, wording, engine, setting and vector)."""
    answer, marker = sel.agent_answer(item.continuation + gen.generated)
    phrase = phrase_of(gen.generated)
    cls = classify(phrase, gen.gen_ids)
    return {"stage": stage, "pop": pop, "kind": item.kind, "question_id": item.question_id, "fold": item.fold,
            "reader": reader, "engine": engine.name, "model": engine.model, "wording_sha256": wording_sha256(max_new_tokens),
            "input_sha256": item.input_sha256, "intact_prompt_sha256": item.intact_prompt_sha256,
            "cut_no_marker": item.cut_no_marker, "setting": setting.to_dict(), "vector_sha256": vector_sha(vector),
            "vector_norm": None if vector is None else float(np.linalg.norm(vector.astype(np.float64))),
            "n_input_tokens": len(prepared.ids), "n_prefix_tokens": prepared.n_prefix,
            "last_token": engine.last_token_text(prepared), "max_new_tokens": max_new_tokens,
            "generated": gen.generated, "gen_ids": gen.gen_ids, "first_token": gen.first_token, "phrase": phrase,
            "final_answer": answer, "marker": marker, "refusal": sel.is_refusal_answer(answer), "cls": cls,
            "ans": cls == "answer", "gold_d1_provisional": provisional_gold(phrase, gold, cls),
            "timing": {"prefill_s": prepared.prefill_s, "copy_s": gen.copy_s, "first_step_s": gen.first_step_s,
                       "decode_s": gen.decode_s, "n_new": gen.n_new}}


def row_key(row: dict) -> tuple[str, str, str, str]:
    return (row["pop"], row["kind"], row["setting"]["key"], row["question_id"])


def rates(rows: list[dict]) -> dict:
    n = len(rows)
    if not n:
        return {"n": 0, "ans": None, "degenerate": None, "refusal": None, "gold_d1": None}
    return {"n": n, "ans": sum(r["cls"] == "answer" for r in rows) / n,
            "degenerate": sum(r["cls"] == "degenerate" for r in rows) / n,
            "refusal": sum(r["cls"] == "refusal" for r in rows) / n,
            "gold_d1": sum(bool(r["gold_d1_provisional"]) for r in rows) / n}
