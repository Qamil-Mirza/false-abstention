#!/usr/bin/env python
"""Table 1: scope and negative results, as a booktabs LaTeX table."""
from __future__ import annotations

from pathlib import Path

import fig_data as D

OUT = D.ROOT / "results/tables/table1_scope.tex"
E1, E3, E5 = "results/fa_e1/report.json", "results/fa_e3/report.json", "runs/fa_e5/report.json"
E7, E9 = "runs/fa_e7/report.json", "runs/fa_e9/report_confirm.json"
E10, E11 = "runs/fa_e10/report.json", "runs/fa_e11/report.json"
E13, E20 = "runs/fa_e13/S63/report.json", "runs/fa_e20/report.json"
FAMILIES = ("llama", "gemma", "phi", "granite")


def others(rel: str) -> list[str]:
    """Instruct models outside the Qwen family in one report."""
    names = [m for m in D.load(rel)["models"] if not m.startswith("qwen")]
    if left := [m for m in names if not m.startswith(FAMILIES)]:
        raise D.Drift(f"{rel}: unlisted models {left}")
    return [m for m in names if not m.endswith("_base")]


def e5(model: str) -> str:
    """FA under P1 in E5, marked when the model fails E5's measurability test."""
    measurable = D.load(E5)["models"][model]["P1"]["measurable"]
    return f"{D.value(E5, f'/models/{model}/P1/FA/bw'):.3f}" + ("" if measurable else r"$^{\dagger}$")


def rows() -> list[tuple[str, str, str]]:
    e1 = max(D.value(E1, f"/models/{m}/P1/measures/FA/bw") for m in others(E1))
    prompts = {m: list(D.load(E3)["models"][m]) for m in others(E3)}
    e3 = max(D.value(E3, f"/models/{m}/{p}/measures/FA/bw") for m, ps in prompts.items() for p in ps)
    e5_max = max(D.value(E5, f"/models/{m}/P1/FA/bw") for m in others(E5))
    n_prompts = {len(ps) for ps in prompts.values()}
    if len(n_prompts) != 1:
        raise D.Drift(f"{E3}: models have different numbers of prompts")
    e7 = {m: D.value(E7, f"/models/{m}/P1/FA/bw") for m in ("qwen3b", "qwen3b_base", "qwen7b", "qwen7b_base")}
    share = {d: D.interval(E13, f"/partA/found/{d}/share", "est")[0] for d in ("I2B", "B2I")}
    e20 = D.load(E20)["overall_P1"]
    if e20["qwen_like"]:
        raise D.Drift(f"{E20}: a tune is now Qwen-like")
    measurable, tunes = len(e20["measurable"]), D.value(E20, "/overall_P1/n_tunes")
    return [
        ("Other families, P1 (E1, E5)$^{a}$", f"{len(others(E1))} and {len(others(E5))} Instruct models",
         rf"FA $\leq$ {e1:.3f} and {e5_max:.3f}"),
        (f"Other families, {n_prompts.pop()} prompts (E3)", f"{len(prompts)} Instruct models", rf"FA $\leq$ {e3:.3f}"),
        ("Llama 3B, other prompts (E10, E11)$^{b}$", "30 filler lines; P1-NOTE",
         f"FA {D.value(E10, '/fresh/measures/both/FA/bw'):.3f}; {D.value(E11, '/fresh/measures/pn/FA/bw'):.3f}"),
        ("Qwen sizes, P1 (E5)", "0.5B; 1.5B; 3B; 7B",
         "FA " + "; ".join(e5(m) for m in ("qwen05b", "qwen15b", "qwen3b", "qwen7b"))),
        ("Qwen Base / Instruct, P1 (E7)", "3B; 7B", f"FA {e7['qwen3b_base']:.3f} / {e7['qwen3b']:.3f}; "
         f"{e7['qwen7b_base']:.3f} / {e7['qwen7b']:.3f}"),
        ("P1 / comparison prompt (E9)$^{c}$", "Qwen 3B Instruct",
         f"FA {D.value(E9, '/datasets/task/P1/FA/est'):.3f} / {D.value(E9, '/datasets/task/CN/FA/est'):.3f}"),
        ("Swapping late-head weights (E13)", r"Into Base; into Instruct",
         rf"{share['I2B']:.2%}; {share['B2I']:.2%} of logit gap".replace("%", r"\%")),
        ("Outside tunes of Qwen 3B (E20)", f"{tunes} tunes, P1",
         f"{measurable} measurable, 0 Qwen-like"),
    ]


HEAD = r"""% Written by scripts/table1_scope.py. Needs \usepackage{booktabs}.
\begin{table}[t]
\centering
\small
\caption{Scope and negative results. FA is the false-abstention rate on answerable questions. Qwen is Qwen 2.5 and Llama 3B is Llama 3.2.}
\label{tab:scope}
\setlength{\tabcolsep}{4pt}
\begin{tabular}{@{}lll@{}}
\toprule
Check & Models or setting & Result \\
\midrule
"""
FOOT = r"""\bottomrule
\end{tabular}

\vspace{3pt}
\begin{minipage}{\linewidth}
\footnotesize
$^{\dagger}$ Not measurable: the model answers most unanswerable questions.
$^{a}$ Llama 3.2 3B Base was run only with few-shot P1, where its FA is @LLAMA_BASE@.
$^{b}$ P1-NOTE uses direct lookups and updates only. Every refused question is answered correctly once the
``unknown'' option is removed.
$^{c}$ The question text in the comparison prompt was garbled. The gap holds on SQuAD, where that prompt is clean.
% TODO(author): final wording of the E9 disclosure.
\end{minipage}
\end{table}
"""


def foot() -> str:
    for rel, node in ((E10, "/fresh/measures/both/rec/share"), (E11, "/fresh/measures/pn/rec/share")):
        if D.value(rel, node) != 1:
            raise D.Drift(f"{rel}#{node}: not every refusal is recovered")
    return FOOT.replace("@LLAMA_BASE@", f"{D.value(E1, '/models/llama3b_base/P1fs/measures/FA/bw'):.3f}")


def write(out: Path = OUT) -> Path:
    out.write_text(HEAD + "".join(" & ".join(r) + r" \\" + "\n" for r in rows()) + foot())
    return out


if __name__ == "__main__":
    print(write())
