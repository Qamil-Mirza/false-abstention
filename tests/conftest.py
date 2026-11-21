"""Skip, with a message, the tests whose inputs are not in this tree (gitignored run data that ships in the data
tarballs, the SQuAD 2.0 dev file, the Llama base mirror, or the plan files that only the private repository holds).
Test logic is not changed: a test is skipped only when one of its listed inputs is missing.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

SQUAD = ["cache/fa_a3/dev-v2.0.json"]
SCREEN = ["runs/fa_screen/pod/run/qwen3b/P1/b0/W"]
LLAMA_BASE = ["cache/fa_e1/llama3b_base/tokenizer.json"]
E2_PLAN = ["research/plans/2026-11-17-fa-e2-qwen-heads.md", "research/proposals/2026-11-16-fa-explanation-contract.md"]
E3_PLAN = ["research/plans/2026-11-17-fa-e3-scenarios.md", "research/proposals/2026-11-16-fa-explanation-contract.md"]


def _old_cases() -> list[str]:
    sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
    import exp51_cases as X
    return [str(p) for p in X.OLD_CASES]


NEEDS = {
    "test_fa_a3.py": {t: SQUAD for t in ("test_draw_counts_seed_one_per_passage", "test_draw_matches_dev_file",
                                         "test_render_option_present_absent", "test_slice_file_sha_if_written")},
    "test_fa_a4.py": {t: SCREEN for t in ("test_populations", "test_clean_note_templates", "test_wrong_city_is_a_city",
                                          "test_wrong_note", "test_twins")},
    "test_fa_e1.py": {t: LLAMA_BASE for t in ("test_llama_base_has_bos", "test_p1fs_instruct_equals_base_input",
                                              "test_template_kwargs_pinned", "test_unknown_set_tokenizer_only",
                                              "test_layout_is_a_fixed_power_of_two")},
    "test_fa_e1_cases.py": "OLD_CASES",
    "test_fa_e2_heads.py": {"test_classes_from_screen_records": SCREEN, "test_nm_rows_excluded": SCREEN,
                            "test_s57_disjoint_prompts": "OLD_CASES", "test_key_overlap_s57": "OLD_CASES"},
    "test_fa_e2_report.py": {t: E2_PLAN for t in ("test_check_freeze_passes_and_records", "test_check_freeze_refuses",
                                                  "test_check_freeze_u_ids_and_resume")},
    "test_fa_e3_report.py": {"test_check_freeze_e3_refuses": E3_PLAN},
}


def _missing(req) -> list[str]:
    paths = _old_cases() if req == "OLD_CASES" else req
    return [p for p in paths if not (ROOT / p).exists()]


def pytest_collection_modifyitems(config, items):
    cache = {}
    for item in items:
        spec = NEEDS.get(Path(str(item.fspath)).name)
        if spec is None:
            continue
        req = spec if isinstance(spec, str) else spec.get(item.originalname or item.name)
        if req is None:
            continue
        key = req if isinstance(req, str) else tuple(req)
        if key not in cache:
            cache[key] = _missing(req)
        if cache[key]:
            where = ("plan files kept in the authors' record, not in this tree" if all(m.startswith("research/")
                     for m in cache[key]) else "from the data tarballs")
            item.add_marker(pytest.mark.skip(reason=f"needs {', '.join(cache[key][:3])} ({where})"))
