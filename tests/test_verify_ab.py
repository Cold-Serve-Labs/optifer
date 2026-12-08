"""Tests for scripts/verify_ab.py (paired ABBA / ctl-cand-ctl analyzer).

Copyright (c) 2026 Cold-Serve Labs
Licensed under the Apache License, Version 2.0 (Apache-2.0).
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

import verify_ab  # noqa: E402


def _make_clean_payload(n_scored: int = 10) -> dict:
    pairs = [{"pair_id": 0, "ctl": 98.0, "cand": 81.0, "ctl_temp_c": 70.0, "cand_temp_c": 70.2}]
    for i in range(1, n_scored + 1):
        pairs.append({
            "pair_id": i,
            "ctl": 78.5 + (i % 3) * 0.1,
            "cand": 75.8 + (i % 3) * 0.1,
            "ctl_temp_c": 79.0 + (i % 2) * 0.3,
            "cand_temp_c": 79.4 + (i % 2) * 0.3,
            "ctl_clock_mhz": 1700.0,
            "cand_clock_mhz": 1705.0,
            "ctl_text": f"Unique control answer number {i} explaining memory bandwidth roofs cleanly without repetition.",
            "cand_text": f"Unique candidate answer number {i} explaining memory bandwidth roofs cleanly without repetition.",
        })
    return {
        "metric_name": "ms_per_round",
        "direction": "lower_is_better",
        "order": "ABBA",
        "declared_diff": ["LEVER_A"],
        "arm_ctl_env": {"LEVER_A": "0", "KV": "turbo6"},
        "arm_cand_env": {"LEVER_A": "1", "KV": "turbo6"},
        "pairs": pairs,
    }


def test_self_test_cli_passes() -> None:
    res = subprocess.run(
        [sys.executable, str(SCRIPTS_DIR / "verify_ab.py"), "--self-test"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr
    assert "PASS" in res.stdout


def test_clean_abba_win_drops_warmup_pair_1() -> None:
    payload = _make_clean_payload(10)
    rep = verify_ab.verify_ab_run(payload)
    assert rep.passed
    assert rep.verdict == "PASS_WIN"
    assert rep.total_pairs == 11
    assert rep.dropped_warmup_pairs == 1
    assert rep.scored_pairs == 10
    assert rep.ci95_low > 0.0
    assert rep.d_over_se >= 2.0


def test_zero_variance_sign_preserved_on_win_regression_and_tie() -> None:
    # Regression with zero variance -> negative d_over_se and negative welch_t
    p_reg = {
        "metric_name": "ms_per_round",
        "direction": "lower_is_better",
        "order": "ABBA",
        "pairs": [{"ctl": 50.0, "cand": 60.0} for _ in range(10)],
    }
    r_reg = verify_ab.verify_ab_run(p_reg)
    assert not r_reg.passed and r_reg.verdict == "FAIL_REGRESSION"
    assert r_reg.d_over_se == -999999.0 and r_reg.welch_t == -999999.0

    # Win with zero variance -> positive d_over_se
    p_win = {
        "metric_name": "ms_per_round",
        "direction": "lower_is_better",
        "order": "ABBA",
        "pairs": [{"ctl": 60.0, "cand": 50.0} for _ in range(10)],
    }
    r_win = verify_ab.verify_ab_run(p_win)
    assert r_win.passed and r_win.verdict == "PASS_WIN" and r_win.d_over_se == 999999.0

    # Exact tie -> 0.0
    p_tie = {
        "metric_name": "ms_per_round",
        "direction": "lower_is_better",
        "order": "ABBA",
        "pairs": [{"ctl": 50.0, "cand": 50.0} for _ in range(10)],
    }
    r_tie = verify_ab.verify_ab_run(p_tie)
    assert not r_tie.passed and r_tie.d_over_se == 0.0 and r_tie.welch_t == 0.0


def test_warmup_pair_0_thermal_abort_is_enforced() -> None:
    payload = _make_clean_payload(10)
    payload["pairs"][0]["cand_temp_c"] = 98.0
    rep = verify_ab.verify_ab_run(payload)
    assert not rep.passed and rep.verdict == "FAIL_GATE"
    assert rep.max_temp_c == 98.0
    assert any("Thermal abort" in f for f in rep.failures)


def test_fail_closed_metric_name_one_sided_env_zero_clock_and_gates(tmp_path: Path) -> None:
    # metric_name None / blank / non-string
    for bad_metric in (None, "", "   ", 123):
        p = _make_clean_payload(10)
        p["metric_name"] = bad_metric
        with pytest.raises(ValueError):
            verify_ab.verify_ab_run(p)

    # One-sided arm_ctl_env without arm_cand_env (and vice versa)
    p1 = _make_clean_payload(10)
    p1["arm_cand_env"] = None
    with pytest.raises(ValueError):
        verify_ab.verify_ab_run(p1)

    p2 = _make_clean_payload(10)
    del p2["arm_ctl_env"]
    with pytest.raises(ValueError):
        verify_ab.verify_ab_run(p2)

    # Zero or negative clock rejected fail-closed
    p_clk0 = _make_clean_payload(10)
    p_clk0["pairs"][2]["ctl_clock_mhz"] = 0.0
    with pytest.raises(ValueError):
        verify_ab.verify_ab_run(p_clk0)

    p_clkneg = _make_clean_payload(10)
    p_clkneg["pairs"][0]["cand_clock_mhz"] = -100.0
    with pytest.raises(ValueError):
        verify_ab.verify_ab_run(p_clkneg)

    # Non-list declared_diff rejected by schema validation
    p_decl = _make_clean_payload(10)
    p_decl["declared_diff"] = "LEVER_A"
    with pytest.raises(ValueError):
        verify_ab.verify_ab_run(p_decl)

    # Missing or malformed gates.yaml fails closed
    with pytest.raises(FileNotFoundError):
        verify_ab.verify_ab_run(_make_clean_payload(10), gates_path=tmp_path / "missing_gates.yaml")

    bad_gates = tmp_path / "bad_gates.yaml"
    bad_gates.write_text("ab_gate:\n  min_scored_pairs: 9\n", encoding="utf-8")
    with pytest.raises(ValueError):
        verify_ab.verify_ab_run(_make_clean_payload(10), gates_path=bad_gates)


def test_insufficient_scored_pairs_fails_gate() -> None:
    payload = _make_clean_payload(5)  # 6 total -> 5 scored < 9 required
    rep = verify_ab.verify_ab_run(payload)
    assert not rep.passed
    assert rep.verdict == "FAIL_GATE"
    assert any("Insufficient scored pairs" in f for f in rep.failures)


def test_arm_contamination_caught() -> None:
    payload = _make_clean_payload(10)
    payload["arm_cand_env"]["UNDECLARED_FLAG"] = "1"
    rep = verify_ab.verify_ab_run(payload)
    assert not rep.passed
    assert any("Arm contamination" in f for f in rep.failures)


def test_thermal_abort_and_drift_caught() -> None:
    p_abort = _make_clean_payload(10)
    p_abort["pairs"][3]["cand_temp_c"] = 96.0
    r_abort = verify_ab.verify_ab_run(p_abort)
    assert not r_abort.passed and any("Thermal abort" in f for f in r_abort.failures)

    p_drift = _make_clean_payload(10)
    for p in p_drift["pairs"][1:]:
        p["cand_temp_c"] = p["ctl_temp_c"] + 7.5
    r_drift = verify_ab.verify_ab_run(p_drift)
    assert not r_drift.passed and any("Thermal drift" in f for f in r_drift.failures)


def test_clock_drift_and_shingle_loop_caught() -> None:
    p_clk = _make_clean_payload(10)
    for p in p_clk["pairs"][1:]:
        p["cand_clock_mhz"] = 1900.0
    r_clk = verify_ab.verify_ab_run(p_clk)
    assert not r_clk.passed and any("Clock drift" in f for f in r_clk.failures)

    p_loop = _make_clean_payload(10)
    p_loop["pairs"][4]["cand_text"] = ("looping output stuck on exact same tokens " * 12).strip()
    r_loop = verify_ab.verify_ab_run(p_loop)
    assert not r_loop.passed and any("Shingle repetition loop" in f for f in r_loop.failures)


def test_fail_closed_nan_inf_empty_and_missing_schema(tmp_path: Path) -> None:
    p_nan = _make_clean_payload(10)
    p_nan["pairs"][2]["cand"] = float("nan")
    with pytest.raises(ValueError):
        verify_ab.verify_ab_run(p_nan)

    p_inf = _make_clean_payload(10)
    p_inf["pairs"][0]["ctl"] = float("inf")  # even in warm-up pair!
    with pytest.raises(ValueError):
        verify_ab.verify_ab_run(p_inf)

    p_empty = _make_clean_payload(10)
    p_empty["pairs"] = []
    with pytest.raises(ValueError):
        verify_ab.verify_ab_run(p_empty)

    with pytest.raises(FileNotFoundError):
        verify_ab.verify_ab_run(_make_clean_payload(10), schema_path=tmp_path / "missing.schema.json")


def test_cli_json_invocation(tmp_path: Path) -> None:
    f = tmp_path / "ab.json"
    f.write_text(json.dumps(_make_clean_payload(10)), encoding="utf-8")
    res = subprocess.run(
        [sys.executable, str(SCRIPTS_DIR / "verify_ab.py"), str(f), "--json"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0
    obj = json.loads(res.stdout)
    assert obj["passed"] is True and obj["verdict"] == "PASS_WIN"


@pytest.mark.parametrize("raw_json", ["null", "[]", "123", '"str"'])
def test_non_dict_root_json_fails_closed_exit_2(tmp_path: Path, raw_json: str) -> None:
    parsed = json.loads(raw_json)
    with pytest.raises(ValueError, match="Input JSON root must be an object"):
        verify_ab.verify_ab_run(parsed)  # type: ignore[arg-type]

    p = tmp_path / "bad_root.json"
    p.write_text(raw_json, encoding="utf-8")
    res = subprocess.run(
        [sys.executable, str(SCRIPTS_DIR / "verify_ab.py"), str(p)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 2
    assert "Traceback" not in res.stderr
    assert "Input JSON root must be an object" in res.stderr


def test_gates_yaml_space_plus_tab_indent_rejected(tmp_path: Path) -> None:
    bad_gates = tmp_path / "tab_gates.yaml"
    bad_gates.write_text("ab_gate:\n  \tmin_scored_pairs: 9\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Tabs not allowed"):
        verify_ab.load_gates_section_fail_closed("ab_gate", bad_gates)
