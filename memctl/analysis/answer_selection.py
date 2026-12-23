"""§35: prompts and arms that separate deriving an answer from selecting it."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass

from memctl.analysis.jacobian import ablate_evidence
from memctl.metrics import is_refusal

ANSWER_MARKER = "Answer:"
B_INSTRUCTION = "Based on the note above, give the answer as a short phrase. Do not reply unknown."
# Arm F's textual transformation of the §23 prompt, applied in order; each original must occur exactly once.
# 1. The goal line's clause (the LongMemEval task goal; same words as agents/llm.py DEFAULT_INSTRUCTIONS).
# 2. The reasoning line's sentence (agents/llm.py REASONING_INSTRUCTIONS).
F_REPLACEMENTS: tuple[tuple[str, str], ...] = (
    ("If the memory does not contain the answer, reply: unknown",
     "Always answer with your best guess, even if the memory does not contain the answer; never reply unknown"),
    ("Reply unknown only if the memory has nothing at all on the topic.",
     "Never reply unknown; if the memory has little on the topic, give your best guess anyway."),
)
ARMS = ("N", "A", "B", "F", "Fcut", "Ncut")
FROZEN_NOTE_ARMS = ("A", "B")
# §23 gave the whole note + answer 256 new tokens; A and B only write the phrase after "Answer:".
MAX_NEW_TOKENS = {"N": 256, "A": 64, "B": 64, "F": 256, "Fcut": 256, "Ncut": 256}
SAMPLING = {"temperature": 0.0, "top_p": 1.0, "seed": 0, "greedy": True}


def wording() -> dict:
    return {"answer_marker": ANSWER_MARKER, "b_instruction": B_INSTRUCTION, "f_replacements": [list(p) for p in F_REPLACEMENTS],
            "max_new_tokens": MAX_NEW_TOKENS}


def wording_sha256() -> str:
    return sha256(json.dumps(wording(), sort_keys=True))


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def split_note(output: str) -> tuple[str | None, str]:
    """(note, answer) around the last 'Answer:'; note is None when the output has no marker. Byte-exact."""
    i = output.rfind(ANSWER_MARKER)
    return (output[:i], output[i + len(ANSWER_MARKER):]) if i >= 0 else (None, output)


def _tokens(text: str) -> list[str]:
    return [t for t in re.sub(r"[^a-z0-9 ]", " ", text.lower()).split() if t]


def d1(note: str | None, gold: str) -> bool | None:
    """Whether the gold string or all its tokens occur in the note; None without a note or gold token."""
    gold_tokens = _tokens(gold)
    if note is None or not gold_tokens:
        return None
    words = _tokens(note)
    return (" ".join(gold_tokens) in " ".join(words)) or all(t in words for t in gold_tokens)


def gold_in_note(record) -> bool | None:
    """D1 for a PromptRecord's cached output."""
    return d1(split_note(record.output)[0], record.gold)


def final_answer(output: str) -> str | None:
    """memctl/agents/llm.py final_answer, copied (analysis may not import agents; a test keeps the two equal)."""
    marker = output.lower().rfind("answer:")
    if marker < 0:
        return None
    rest = output[marker + len("answer:"):].strip()
    return rest.splitlines()[0].strip() if rest else ""


def agent_answer(output: str) -> tuple[str, bool]:
    """(graded answer, marker present): the text after the last 'Answer:', or the whole output."""
    output = output.strip()
    parsed = final_answer(output)
    if parsed is None:
        return output, False
    return (parsed or "unknown"), True


def is_refusal_answer(answer: str) -> bool:
    """Whether the graded answer starts with 'unknown' (the §23 rule)."""
    return (answer or "").strip().lower().startswith("unknown")


def is_refusal_list(answer: str) -> bool:
    """memctl/metrics.py REFUSALS substring rule; descriptive only, not the §35 rule."""
    return is_refusal(answer or "")


def outcome(correct: bool, answer: str) -> str:
    """Three-way label: judged correct, else a refusal (§23 rule), else wrong."""
    if correct:
        return "correct"
    return "refusal" if is_refusal_answer(answer) else "wrong"


def forced_prompt(prompt: str) -> str:
    """Arm F's prompt. Raises ValueError unless every replaced string occurs exactly once."""
    for old, new in F_REPLACEMENTS:
        count = prompt.count(old)
        if count != 1:
            raise ValueError(f"arm F: {old!r} occurs {count} times in the prompt (need exactly 1)")
        prompt = prompt.replace(old, new)
    return prompt


def frozen_continuation(arm: str, note: str) -> str:
    """Text appended after the chat text for arms A and B: the exact note, then the arm's suffix."""
    if arm == "A":
        return note + ANSWER_MARKER
    if arm == "B":
        return note + "\n" + B_INSTRUCTION + "\n" + ANSWER_MARKER
    raise ValueError(f"not a frozen-note arm: {arm!r}")


@dataclass(frozen=True)
class ArmInput:
    arm: str
    question_id: str
    fold: int
    reader: str
    prompt: str            # the user message (chat-formatted by the engine)
    continuation: str      # appended after the chat text; "" for the regenerated arms
    max_new_tokens: int
    intact_prompt_sha256: str
    prompt_sha256: str     # sha256 of `prompt` (for F: the arm-F prompt hash)
    input_sha256: str      # sha256 of json [prompt, continuation]: what was generated from, engine-independent
    note: str | None = None  # A and B: the cached note (byte-exact)


def build_arm_input(record, arm: str) -> ArmInput | None:
    """One arm's input for a prompt; None for A and B when the cached output has no marker."""
    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm!r} (known: {ARMS})")
    continuation = ""
    if arm in FROZEN_NOTE_ARMS:
        note, _ = split_note(record.output)
        if note is None:
            return None
        prompt, continuation = record.prompt, frozen_continuation(arm, note)
    elif arm == "N":
        prompt = record.prompt
    elif arm == "F":
        prompt = forced_prompt(record.prompt)
    else:
        cut = ablate_evidence(record.prompt, record.memory_lines, record.evidence_lines)
        if record.evidence_lines and cut == record.prompt:
            raise ValueError("evidence cut changed nothing")
        prompt = forced_prompt(cut) if arm == "Fcut" else cut
    return ArmInput(arm, record.question_id, record.fold, record.reader, prompt, continuation, MAX_NEW_TOKENS[arm],
                    sha256(record.prompt), sha256(prompt), sha256(json.dumps([prompt, continuation])),
                    split_note(record.output)[0] if arm in FROZEN_NOTE_ARMS else None)


def full_output(arm_input: ArmInput, generated: str) -> str:
    """The text the answer is parsed from: note, suffix and generation for A and B, generation alone otherwise."""
    if arm_input.continuation:
        return arm_input.continuation + generated
    return generated.strip()


@dataclass
class GenerationRow:
    question_id: str
    fold: int
    reader: str
    arm: str
    engine: str            # e.g. "vllm-0.8.5", "hf-transformers-5.17.0", "stub"
    model: str
    sampling: dict         # SAMPLING plus max_new_tokens
    wording_sha256: str
    input_sha256: str
    prompt_sha256: str
    intact_prompt_sha256: str
    raw_input_sha256: str  # sha256 of the raw text: chat text + continuation
    n_input_tokens: int | None      # ids(chat text) + ids(continuation); None when the engine has no tokenizer
    n_teacher_forced: int | None    # ids(continuation): the teacher-forced tokens of A and B (0 otherwise)
    n_prefix_tokens: int | None     # A, B: ids(chat text) + ids(note), the note's own tokenisation
    max_new_tokens: int
    generated: str
    final_answer: str
    marker: bool
    refusal: bool          # the §23 rule
    refusal_list: bool     # the REFUSALS substring rule, descriptive

    def to_dict(self) -> dict:
        return asdict(self)


def make_row(arm_input: ArmInput, generated: str, engine: str, model: str, raw_text: str,
             counts: tuple[int | None, int | None, int | None] = (None, None, None)) -> GenerationRow:
    """`raw_text`: chat text + continuation as the engine built it; `counts`: (input, teacher-forced, prefix) tokens."""
    answer, marker = agent_answer(full_output(arm_input, generated))
    return GenerationRow(arm_input.question_id, arm_input.fold, arm_input.reader, arm_input.arm, engine, model,
                         {**SAMPLING, "max_new_tokens": arm_input.max_new_tokens}, wording_sha256(),
                         arm_input.input_sha256, arm_input.prompt_sha256, arm_input.intact_prompt_sha256,
                         sha256(raw_text), *counts, arm_input.max_new_tokens, generated, answer, marker,
                         is_refusal_answer(answer), is_refusal_list(answer))


def population(records_by_reader: dict[str, list]) -> tuple[list[str], list[str]]:
    """(question ids, prompt mismatches): answerable questions judged for every reader with the same prompt."""
    keep = []
    by_reader = {r: {x.question_id: x for x in rows} for r, rows in records_by_reader.items()}
    sets = [{q for q, x in rows.items() if x.answerable and x.all_in_view and x.evidence_lines and x.correct is not None}
            for rows in by_reader.values()]
    mismatched = []
    for q in sorted(set.intersection(*sets)) if sets else []:
        prompts = {by_reader[r][q].prompt for r in by_reader}
        (keep if len(prompts) == 1 else mismatched).append(q)
    return keep, mismatched


