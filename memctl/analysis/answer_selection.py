"""§35: split a reply into note and answer, and read the graded answer."""

from __future__ import annotations

import re


ANSWER_MARKER = "Answer:"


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


def final_answer(output: str) -> str | None:
    """The first line after the last "Answer:" (any case); None without one."""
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
