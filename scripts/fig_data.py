"""Numbers for the paper's figures and table, read from the saved reports and checked before use."""
from __future__ import annotations

import csv
import functools
import json
from pathlib import Path

from check_numbers import matches
from export_tables import SUMMARIES, pointer_get

ROOT = Path(__file__).resolve().parents[1]
TABLES = {rel: ROOT / f"results/tables/{name}.csv" for name, rel in SUMMARIES.items()}


class Drift(ValueError):
    """A saved report disagrees with the paper's recorded numbers, or a number cannot be checked."""


@functools.lru_cache(maxsize=None)
def load(rel: str):
    return json.loads((ROOT / rel).read_text())


@functools.lru_cache(maxsize=None)
def recorded() -> dict:
    """(file, pointer) -> number as printed in results/paper_numbers.json."""
    return {(n["file"], n["pointer"].replace("\\|", "|")): n["text"] for n in load("results/paper_numbers.json")}


@functools.lru_cache(maxsize=None)
def table(rel: str) -> dict:
    if rel not in TABLES:
        return {}
    with TABLES[rel].open() as f:
        return {r["source"].partition("#")[2]: r for r in csv.DictReader(f)}


def value(rel: str, ptr: str) -> float:
    """One number from a report, equal to paper_numbers.json and to results/tables wherever they list it."""
    v, checks = pointer_get(load(rel), ptr), 0
    if text := recorded().get((rel, ptr)):
        checks += 1
        if not matches(text.rstrip("%"), float(v), text.endswith("%")):
            raise Drift(f"{rel}#{ptr} is {v}, paper_numbers.json has {text}")
    if row := table(rel).get(ptr):
        checks += 1
        if float(row["value"]) != float(v):
            raise Drift(f"{rel}#{ptr} is {v}, {TABLES[rel].name} has {row['value']}")
    if not checks:
        raise Drift(f"{rel}#{ptr} is in neither paper_numbers.json nor results/tables")
    return v


def interval(rel: str, node: str, est: str = "bw") -> tuple[float, float, float]:
    """Estimate and 95% interval of one node, checked like `value`."""
    v = value(rel, f"{node}/{est}")
    lo, hi = pointer_get(load(rel), f"{node}/ci95")
    row = table(rel)[f"{node}/{est}"]
    if (float(row["ci_lo"]), float(row["ci_hi"])) != (lo, hi):
        raise Drift(f"{rel}#{node}/ci95 is {(lo, hi)}, {TABLES[rel].name} has {(row['ci_lo'], row['ci_hi'])}")
    return v, lo, hi


def count(share: float, n: int) -> int:
    """The k of a row share k/n."""
    k = round(share * n)
    if abs(k / n - share) > 1e-3:
        raise Drift(f"{share} is not a whole number of {n} rows")
    return k
