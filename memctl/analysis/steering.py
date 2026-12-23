"""§38: the first token id of a continuation."""

from __future__ import annotations


def continuation_first_id(engine, continuation: str, text: str) -> int:
    """First token id of `text` after `continuation`; raises if appending it re-tokenises the continuation."""
    a = engine.encode(continuation)
    b = engine.encode(continuation + text)
    if b[:len(a)] != a or len(b) <= len(a):
        raise ValueError(f"appending {text!r} changes the tokens of the continuation; no first id")
    return b[len(a)]
