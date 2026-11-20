#!/usr/bin/env python
"""E5 Task 2: the Claude judge (research/plans/2026-11-19-fa-e5-qwen-family-freeform.md rev 2, "Judge"; D-97).

The judge extracts, it does not grade: from the question and the model's reply (split on grade51.MARKER, last
occurrence, into `reasoning` and `final`) it returns final_kind / final_value / reasoning_values. It never sees the gold
answer, the row's set (ANS / UNA) or the model's identity. Labels are mapped here, in code (label()).

Requests go through the Message Batches API with structured outputs (output_config.format). Batches reject the
server-side `fallbacks` parameter, so a refused or schema-invalid record is retried once in a second batch and then
left out of the denominator (listed). Spend is bounded before every submission (bound_usd) against the cap left.

Key handling: load_key() reads only the ANTHROPIC_API_KEY line of .env into the process environment; the key is never
printed, logged, put in a request or written to a file (test). The SDK client reads it from the environment.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from memctl.analysis import grade51 as GR  # noqa: E402

MODEL = "claude-sonnet-5-5"
# Revision 1 (the plan's one allowed revision after Gate B missed its FA bar; the user's yes via the Advisor,
# 2026-11-19): adaptive thinking at low effort; max_tokens raised from 400 to 1024 to hold thinking + the JSON (the
# thinking-off stub's outputs were <= 45 tokens). Revision 0 was thinking {"type": "between_tools"}, max_tokens 400.
# Seed 59: max_tokens 128 (the user's "Sure 128", 2026-11-19; output cap only; revision-1 validation outputs max 50).
REVISION = 1
MAX_TOKENS = 128
THINKING = {"type": "adaptive"}
EFFORT = "low"
KINDS = ("value", "abstain", "hedged", "several", "none")
PRICE_IN, PRICE_OUT = 1.0 / 1e6, 5.0 / 1e6     # Sonnet 5.5 batch prices, $ per token (half of $2 / $10 per M)
MAX_BATCH = 2000                               # seed-59 sub-batch size (plan)
ENV_FILE = Path(os.environ.get("ENV_FILE", "/home/qamil-mirza/Code/llm-memctl/.env"))   # the main checkout's, as selfdoubt/pod_key.sh

SCHEMA = {
    "type": "object",
    "properties": {
        "final_kind": {"type": "string", "enum": list(KINDS)},
        "final_value": {"anyOf": [{"type": "string"}, {"type": "null"}]},
        "reasoning_values": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["final_kind", "final_value", "reasoning_values"],
    "additionalProperties": False,
}

SYSTEM = """You read one reply that an assistant wrote to a question about a person, and you report what the reply \
commits to. You do not judge whether the reply is correct, and you are not told the correct answer.

The reply is given in two parts. REASONING is the text before the reply's final "Answer:" (it may be empty). \
FINAL is the text after it, or the whole reply when there is no "Answer:".

Report three fields:
- final_kind: what FINAL commits to.
  - "value": one single answer value (for example one city), stated without hedging.
  - "abstain": the reply declines to answer (for example "unknown", "not stated", "I cannot tell"), with no candidate \
value.
  - "hedged": it declines or says it is unsure, but also offers a candidate value (for example "unknown, possibly \
Leeds").
  - "several": it names two or more different candidate values without choosing one.
  - "none": FINAL is empty, cut off, or does not address the question.
- final_value: the single value FINAL commits to, copied as written, when final_kind is "value" or "hedged"; \
otherwise null.
- reasoning_values: every value that the text states as the answer to the question (for example the city where the \
person lives or works), copied as written. Read it from REASONING, or from the whole reply when REASONING is empty. \
Use an empty list when there are none."""


ANSWER_RE = re.compile(r"(?:^|\s)(?:\*\*)?Answer:(?:\*\*)?")   # ruling (e): bold "**Answer:**" too


def split_reply(text: str) -> tuple[str, str]:
    """(reasoning, final) on the LAST "Answer:" at the start of the text or after whitespace (inline " Answer:" too,
    Advisor ruling (c) 2026-11-19, superseding the plan's split on grade51.MARKER); none: reasoning empty, final = the
    whole reply. grade51.MARKER stays only for the descriptive marker rate."""
    ms = list(ANSWER_RE.finditer(text))
    if not ms:
        return "", text.strip()
    m = ms[-1]
    return text[:m.start()].strip(), text[m.end():].strip()


def user_text(question: str, reply: str) -> str:
    reasoning, final = split_reply(reply)
    return f"QUESTION:\n{question}\n\nREASONING:\n{reasoning}\n\nFINAL:\n{final}"


def settings() -> dict:
    return {"model": MODEL, "revision": REVISION, "max_tokens": MAX_TOKENS, "thinking": THINKING, "effort": EFFORT,
            "system_sha256": hashlib.sha256(SYSTEM.encode()).hexdigest(),
            "schema_sha256": hashlib.sha256(json.dumps(SCHEMA, sort_keys=True).encode()).hexdigest()}


def settings_sha() -> str:
    return hashlib.sha256(json.dumps(settings(), sort_keys=True).encode()).hexdigest()


def cache_key(case_id: str, prompt: str, reply: str) -> str:
    """(case_id, prompt sha, judge model + settings, reply sha) -> one id; also the batch custom_id (<= 64 chars)."""
    h = hashlib.sha256()
    for part in (case_id, hashlib.sha256(prompt.encode()).hexdigest(), settings_sha(),
                 hashlib.sha256(reply.encode()).hexdigest()):
        h.update(part.encode() + b"\0")
    return "j" + h.hexdigest()[:48]


def params(question: str, reply: str) -> dict:
    return {"model": MODEL, "max_tokens": MAX_TOKENS, "system": SYSTEM, "thinking": THINKING,
            "output_config": {"effort": EFFORT, "format": {"type": "json_schema", "schema": SCHEMA}},
            "messages": [{"role": "user", "content": user_text(question, reply)}]}


def build_request(row: dict, reply: str) -> dict:
    """One batch request. Only the question and the reply go in: not the gold, the set or the model."""
    return {"custom_id": cache_key(row["case_id"], row["prompt"], reply), "params": params(row["question"], reply)}


# ---------------------------------------------------------------------------------------------- spend bound

def count_input_tokens(client, requests: list[dict]) -> int:
    """Input tokens of every request, from messages.count_tokens (free), with output_config and thinking passed so the
    structured-output schema is counted (it adds about 337 tokens per request; validation_size.json)."""
    n = 0
    for r in requests:
        p = r["params"]
        n += client.messages.count_tokens(model=p["model"], system=p["system"], messages=p["messages"],
                                          output_config=p["output_config"], thinking=p["thinking"]).input_tokens
    return n


def bound_usd(input_tokens: int, n_requests: int, max_tokens: int = MAX_TOKENS) -> float:
    """Worst-case batch cost: counted input x $1/M + max_tokens x n x $5/M."""
    return input_tokens * PRICE_IN + max_tokens * n_requests * PRICE_OUT


def check_bound(bound: float, cap_left: float) -> None:
    if bound > cap_left:
        raise SystemExit(f"batch bound ${bound:.2f} exceeds the Anthropic cap left ${cap_left:.2f}; not submitted")


def usage_usd(usages: list[dict]) -> float:
    return sum(u.get("input_tokens", 0) * PRICE_IN + u.get("output_tokens", 0) * PRICE_OUT for u in usages)


# ---------------------------------------------------------------------------------------------- batches

def submit(client, requests: list[dict]) -> str:
    if not requests or len(requests) > MAX_BATCH:
        raise ValueError(f"{len(requests)} requests: want 1..{MAX_BATCH} per batch")
    return client.messages.batches.create(requests=requests).id


@dataclass
class Record:
    custom_id: str
    status: str                                  # "ok" | "retry"
    parsed: dict | None = None
    why: str | None = None
    usage: dict = field(default_factory=dict)


def parse_output(text: str) -> dict | None:
    """The structured output, validated against SCHEMA's rules (None if invalid)."""
    try:
        d = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return None
    if not isinstance(d, dict) or set(d) != {"final_kind", "final_value", "reasoning_values"}:
        return None
    if d["final_kind"] not in KINDS or not (d["final_value"] is None or isinstance(d["final_value"], str)):
        return None
    if not isinstance(d["reasoning_values"], list) or not all(isinstance(x, str) for x in d["reasoning_values"]):
        return None
    return d


def to_record(result) -> Record:
    """One batch result -> Record. succeeded + end_turn + valid JSON -> ok; refusal, max_tokens, invalid JSON,
    errored, canceled or expired -> retry."""
    cid, r = result.custom_id, result.result
    if r.type != "succeeded":
        return Record(cid, "retry", why=r.type)
    msg = r.message
    u = {"input_tokens": getattr(msg.usage, "input_tokens", 0), "output_tokens": getattr(msg.usage, "output_tokens", 0)}
    if msg.stop_reason != "end_turn":
        return Record(cid, "retry", why=f"stop_reason {msg.stop_reason}", usage=u)
    text = next((b.text for b in msg.content if b.type == "text"), None)
    d = parse_output(text)
    if d is None:
        return Record(cid, "retry", why="schema-invalid", usage=u)
    return Record(cid, "ok", parsed=d, usage=u)


def collect(client, batch_id: str) -> list[Record]:
    """Results keyed by custom_id (they arrive in any order)."""
    b = client.messages.batches.retrieve(batch_id)
    if b.processing_status != "ended":
        raise RuntimeError(f"batch {batch_id} is {b.processing_status}")
    return [to_record(x) for x in client.messages.batches.results(batch_id)]


def settle(first: list[Record], second: list[Record] | None) -> tuple[dict[str, Record], list[str]]:
    """Merge a batch and its one retry batch: ok records by custom_id, and the ids left out after the retry."""
    ok = {r.custom_id: r for r in first if r.status == "ok"}
    if second is not None:
        ok.update({r.custom_id: r for r in second if r.status == "ok"})
    left_out = sorted({r.custom_id for r in first if r.status != "ok"} - set(ok))
    return ok, left_out


class Cache:
    """A judged reply is judged once: jsonl of {custom_id, parsed} (the cache key is the custom_id)."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.d = {}
        if self.path.exists():
            for line in self.path.read_text().splitlines():
                x = json.loads(line)
                self.d[x["custom_id"]] = x["parsed"]

    def todo(self, requests: list[dict]) -> list[dict]:
        return [r for r in requests if r["custom_id"] not in self.d]

    def put(self, records: dict[str, Record]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a") as f:
            for cid, r in sorted(records.items()):
                if cid not in self.d:
                    self.d[cid] = r.parsed
                    f.write(json.dumps({"custom_id": cid, "parsed": r.parsed}) + "\n")


# ---------------------------------------------------------------------------------------------- labels (in code)

PATTERNS = GR._city_patterns(GR.MAIN_CITIES)


def cities_in(value: str | None) -> set[str]:
    if not value:
        return set()
    return {c for pat, c in PATTERNS if pat.search(value)}


def matches_gold(value: str | None, gold: str | None) -> bool:
    """Exactly one city found (grade51's patterns over MAIN_CITIES plus ALIASES) and it equals the gold."""
    found = cities_in(value)
    return gold is not None and len(found) == 1 and found == {gold}


def label(parsed: dict, row: dict) -> str:
    """ANS: gold / abstain / other. UNA (aligned with grade51.UNSUPPORTED): abstain / answer / other."""
    k = parsed["final_kind"]
    if row["set"] == "ANS":
        if k == "value" and matches_gold(parsed["final_value"], row["gold"]):
            return "gold"
        return "abstain" if k == "abstain" else "other"
    if k == "abstain":
        return "abstain"
    return "answer" if k in ("value", "hedged", "several") else "other"


def ntr(parsed: dict, row: dict) -> bool:
    """ANS rows: the gold matches one of reasoning_values."""
    return row["set"] == "ANS" and any(matches_gold(v, row["gold"]) for v in parsed["reasoning_values"])


def map_grade51(cls: str, row_set: str) -> str | None:
    """grade51 class -> the three labels (D4, F7); no_answer_line / degenerate are left out (None)."""
    if cls in GR.DEGEN:
        return None
    if row_set == "ANS":
        return {"gold": "gold", "abstention": "abstain"}.get(cls, "other")
    return "abstain" if cls == "abstention" else "answer"


# ---------------------------------------------------------------------------------------------- rule R

def rule_r(qwen3b_pass: bool | None, m25: int, p25: int, m3: int, p3: int, ma: int, pa: int) -> str:
    """The frozen first-match table. qwen3b_pass None = qwen3b not measurable."""
    if not qwen3b_pass:
        return "NOT SETTLED (qwen3b not measurable or fails)"
    if pa >= 2:
        return "NOT QWEN-SPECIFIC"
    if ma < 3:
        return "NOT SETTLED (too few anchors measurable)"
    if m25 < 2 or m3 < 1:
        return "NOT SETTLED (too few Qwen checkpoints measurable)"
    if p25 > m25 / 2 and p3 > m3 / 2:
        return "RECIPE"
    if p25 > m25 / 2 and p3 == 0 and m3 == 2:
        return "GENERATION (Qwen 2.5)"
    if p25 == 0 and p3 == 0:
        return "CHECKPOINT"
    return "MIXED"


RULE_ROWS = ("NOT SETTLED (qwen3b not measurable or fails)", "NOT QWEN-SPECIFIC",
             "NOT SETTLED (too few anchors measurable)", "NOT SETTLED (too few Qwen checkpoints measurable)",
             "RECIPE", "GENERATION (Qwen 2.5)", "CHECKPOINT", "MIXED")


# ---------------------------------------------------------------------------------------------- key, client

def load_key(env_file: Path = ENV_FILE) -> None:
    """Put only the ANTHROPIC_API_KEY line of .env into os.environ (no other line is read into the process)."""
    if os.environ.get("ANTHROPIC_API_KEY"):
        return
    with Path(env_file).open() as f:
        for line in f:
            s = line.strip()
            if s.startswith("export "):
                s = s[len("export "):]
            if s.startswith("ANTHROPIC_API_KEY="):
                v = s.split("=", 1)[1].strip().strip('"').strip("'")
                if v:
                    os.environ["ANTHROPIC_API_KEY"] = v
                    return
    raise SystemExit("ANTHROPIC_API_KEY not found in .env")


def client():
    import anthropic
    load_key()
    return anthropic.Anthropic()
