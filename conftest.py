"""Test guards that cannot live in the test files, because those files (and tests/conftest.py) are pinned by the
experiments' freezes and must not change. Three things, and nothing else:

1. NEEDS: skip a test whose raw data is not in this checkout, and say which archive holds it.
2. STALE: skip three tests that assert a state from before their experiment ran. tests/test_fa_after_freeze.py checks
   the same code against today's state.
3. test_fa_e16_heldout.py checks after every test that the seed-67 rows do not exist. They are committed now, so the
   check becomes: the rows are the committed ones, and seed 69 (the fallback, never used) still does not exist.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent

# input -> the archive in archive/fa-raw/ that holds it
ARCHIVE = {
    "runs/exp49/cases49.jsonl": "exp49",
    "runs/exp50/cases50.jsonl": "exp50",
    "runs/exp51/cases51.jsonl": "exp51",
    "runs/exp53/cases53.jsonl": "exp53",
    "runs/fa_e1/pod_files/llama3b": "fa_e1",
    "runs/fa_e8b/gen/W/llama3b/DIhi/b0/W": "fa_e8",
    "runs/fa_e9/gen/W/llama3b/P1/b0/W": "fa_e9",
    "runs/fa_e9/gen/W/qwen3b/P1/b0/W": "fa_e9",
    "runs/fa_e9_a6/inputs": "fa_e9_a6",
    "runs/fa_e10/inputs/W": "fa_e10",
    "runs/fa_e11/gen/W/llama3b/PN/b0/W": "fa_e11",
    "runs/fa_e13/W/arms": "fa_e13",
}
OLD_CASES = ["runs/exp49/cases49.jsonl", "runs/exp50/cases50.jsonl", "runs/exp51/cases51.jsonl",
             "runs/exp53/cases53.jsonl"]
E8B_LLAMA = "runs/fa_e8b/gen/W/llama3b/DIhi/b0/W"
E9_LLAMA = "runs/fa_e9/gen/W/llama3b/P1/b0/W"
E9_QWEN = "runs/fa_e9/gen/W/qwen3b/P1/b0/W"
A6_INPUTS = "runs/fa_e9_a6/inputs"
E10_INPUTS = "runs/fa_e10/inputs/W"
E11_LLAMA = "runs/fa_e11/gen/W/llama3b/PN/b0/W"
E1_LLAMA_FILES = "runs/fa_e1/pod_files/llama3b"

NEEDS = {
    "test_fa_e9_a7.py": [
        ([A6_INPUTS], "test_freeze_roundtrip test_rerender_base_ends_with_answer test_rerender_qwen3b_identity "
                      "test_rerender_skips_bad_pans")],
    "test_fa_e10.py": [
        ([E8B_LLAMA], "test_both_matches_e8b test_w_both_measures test_w_both_reproduces_e8b"),
        ([E9_LLAMA], "test_plain_matches_e9 test_w_plain_counts"),
        ([E8B_LLAMA, E9_LLAMA], "test_inputs_manifest"),
        ([E10_INPUTS], "test_freeze_roundtrip test_w_saved_twins_from_inputs"),
        ([A6_INPUTS], "test_qwen_label_check")],
    "test_fa_e11.py": [
        ([E10_INPUTS], "test_freeze_roundtrip test_w_p1_counts test_w_plain_twins_from_e10_inputs")],
    "test_fa_e12_heads.py": [
        ([E10_INPUTS, E11_LLAMA], "test_device_pick_seeded test_freeze_roundtrip test_ids_mismatch_raises "
                                  "test_ids_rerendered test_nm_rows_excluded test_ranking_synthetic test_w_classes "
                                  "test_w_rows_de_tu"),
        (["runs/exp53/cases53.jsonl"], "test_key_overlap_written"),
        (OLD_CASES, "test_s66_disjoint_prompts")],
    "test_fa_e13_transplant.py": [
        ([E9_QWEN], "test_arms_runner_and_readout_tiny test_gen63_tiny test_ids_identical_across_models "
                    "test_nm_rows_excluded_counted test_prep63_tiny test_render_uses_instruct_template_only "
                    "test_s63_readout_tiny test_s63_sealed_when_machinery_fails test_stub_tiny"),
        ([E9_QWEN, "runs/fa_e13/W/arms"], "test_W_report_unchanged_by_readout")],
    "test_fa_e14_judge.py": [
        ([E9_QWEN], "test_cli_uses_fake_client test_count_quote_fake_client test_readout_on_judge_labels "
                    "test_readout_stub_with_judge_not_read test_requests_filtered_to_models "
                    "test_requests_refused_when_stale test_requests_stub_exactly_e5 test_split_compare_synthetic "
                    "test_submit_flow_subbatches_retry_spend_and_resume test_submit_refuses_over_cap")],
    "test_fa_e14_screen.py": [
        ([E9_QWEN], "test_fp32_reference_regraded test_grade_cases test_l_arms_one_sentence test_n400_number_only "
                    "test_prompts_stub test_r80_ids_equal_e9 test_r_arms_one_sentence test_readout "
                    "test_readout_stub_engine_informational test_render_qwen3_thinking test_w_rows")],
    "test_fa_e15_screen.py": [
        ([E11_LLAMA], "test_e11_reference_regraded test_grade_cases test_judge_count_submit_fake "
                      "test_judge_requests_carry_each_arms_prompt test_note_words_counts_note_text_without_marker "
                      "test_paired_delta test_pn_arms_one_sentence test_pn_ids_equal_e11 "
                      "test_primary_population_de_tu test_prompts_stub test_raw_files_refuses_unknown "
                      "test_readout_engine_fail_not_read test_readout_grade51_then_judge "
                      "test_readout_prefix_short_l400 test_readout_stub_not_read test_stub_ids test_w_rows"),
        ([E1_LLAMA_FILES], "test_revision_and_stop_ids test_weights_source_is_e11s_mirror")],
    "test_fa_e16_fp32.py": [
        ([E9_QWEN], "test_canary_rev2 test_canary_rev2_and_machinery_failures_seal test_fp32_path_matches_e9_settings "
                    "test_freeze2_after_stub test_ids_equal_chat_ids test_quote "
                    "test_readout2_reads_when_machinery_passes test_run_arm_equals_run_free_on_r80 "
                    "test_stub_report")],
    "test_fa_e16_heldout.py": [
        ([E9_QWEN], "test_arms_equal_e14 test_arms_render_e14_subset test_build67_fallback_and_prompts "
                    "test_build67_refuses_uncommitted test_check_freeze_refuses test_freeze_contents test_seed_rule "
                    "test_canary_agreement_on_matching_rows test_canary_excluded_from_judge_and_numbers "
                    "test_canary_failure_seals test_canary_pick_deterministic_proportional "
                    "test_judge_requests_equal_e14 test_not_measurable_not_read test_not_settled_no_numbers "
                    "test_read_once test_rules_e16 test_sealed_judge_check test_sealed_on_failure")],
    "test_fa_e18_battery.py": [(OLD_CASES, "test_rows70_recorded_and_disjoint")],
    "test_fa_e19_fallback.py": [(OLD_CASES, "test_rows71_built_once_and_disjoint")],
    "test_fa_e20_tunes.py": [(OLD_CASES, "test_rows72_built_once_and_disjoint")],
    "test_fa_after_freeze.py": [([E9_QWEN], "test_e16_rebuild67_stops_on_any_difference")],
}

STALE = {
    ("test_fa_e12_heads.py", "test_pod2_files"):
        "expects FREEZE_SHA=PENDING in the pod settings; the freeze's sha was filled in for the seed-66 run",
    ("test_fa_e13_transplant.py", "test_s63_refuses_without_committed_freeze"):
        "expects no committed E13 freeze; it was committed before the seed-63 run",
    ("test_fa_e16_fp32.py", "test_rows67_rebuilt_equal"):
        "expects no committed rev-2 freeze; it was committed before the fp32 run of seed 67",
}


def _needs(file: str, test: str) -> list[str]:
    return [p for paths, tests in NEEDS.get(file, []) if test in tests.split() for p in paths]


def _use_e8b_in_this_tree() -> None:
    """fa_e10.py (pinned) reads E8b's replies from a sibling worktree, ../fa-e8. The archive unpacks them here."""
    e10 = sys.modules.get("fa_e10")
    if e10 is not None and not e10.SRC["both"].exists() and (ROOT / E8B_LLAMA).exists():
        e10.SRC["both"] = ROOT / E8B_LLAMA


def pytest_collection_modifyitems(config, items):
    _use_e8b_in_this_tree()
    for item in items:
        file, test = Path(str(item.fspath)).name, getattr(item, "originalname", None) or item.name
        if (file, test) in STALE:
            item.add_marker(pytest.mark.skip(reason=f"stale: {STALE[file, test]}; see test_fa_after_freeze.py"))
            continue
        missing = [p for p in _needs(file, test) if not (ROOT / p).exists()]
        if missing:
            arch = ", ".join(dict.fromkeys(f"archive/fa-raw/{ARCHIVE[p]}.tar.zst" for p in missing))
            item.add_marker(pytest.mark.skip(reason=f"needs raw data: unpack {arch} at the repository root "
                                                    f"(archive/README.md); missing {missing[0]}"))


def _seed67_unchanged() -> None:
    d = ROOT / "runs/fa_e1"
    want = json.loads((d / "rows67.sha256.json").read_text())["sha256"]
    assert hashlib.sha256((d / "rows67.jsonl").read_bytes()).hexdigest() == want, "a test changed the seed-67 rows"
    assert not (d / "rows69.jsonl").exists(), "a test built seed 69"


def _e16_fixture():
    """test_fa_e16_heldout._no_seed67 with its last check brought up to date; the traps are the same. Built in a
    function so that it is not an autouse fixture for the other test files."""
    @pytest.fixture(autouse=True)
    def _no_seed67(monkeypatch):
        import fa_e1_cases as EC

        def boom(*a, **k):
            raise AssertionError("fa_e1_cases called for real in a test")
        monkeypatch.setattr(EC, "build_heldout", boom)
        monkeypatch.setattr(EC, "write_split", boom)
        yield
        _seed67_unchanged()
    return _no_seed67


@pytest.hookimpl(wrapper=True)
def pytest_pycollect_makemodule(module_path, parent):
    mod = yield
    if module_path.name == "test_fa_e16_heldout.py":
        mod.obj._no_seed67 = _e16_fixture()          # before pytest reads the module's fixtures
    return mod
