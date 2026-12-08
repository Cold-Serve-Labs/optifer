"""Tests for scripts/check_uma_env.py (read-only Linux/UMA preflight probe).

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

import check_uma_env  # noqa: E402


def _clean_snapshot() -> dict:
    return {
        "mem_total_gib": 31.2,
        "mem_available_gib": 24.5,
        "gtt_used_gib": 0.8,
        "gtt_total_gib": 24.0,
        "drm_fdinfo_unique_gib": 0.7,
        "power_profile": "quiet",
        "klog_lines": [],
        "temps_c": {"amdgpu:edge": 56.0, "k10temp:Tctl": 60.0},
        "threads": [
            {"pid": 1001, "tid": 1002, "name": "worker", "cpu_pct": 12.0, "state": "S", "wchan": "futex"},
        ],
    }


def test_self_test_cli_passes() -> None:
    res = subprocess.run(
        [sys.executable, str(SCRIPTS_DIR / "check_uma_env.py"), "--self-test"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr
    assert "PASS" in res.stdout


def test_clean_fixture_passes_with_model_formula(tmp_path: Path) -> None:
    fp = tmp_path / "env.json"
    fp.write_text(json.dumps(_clean_snapshot()), encoding="utf-8")
    res = subprocess.run(
        [
            sys.executable,
            str(SCRIPTS_DIR / "check_uma_env.py"),
            "--fixture", str(fp),
            "--model-gib", "14.1",
            "--kv-gib", "2.0",
            "--drafter",
            "--json",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr
    obj = json.loads(res.stdout)
    assert obj["passed"] is True and obj["status"] == "PASS" and obj["klog_status"] == "clean"
    assert obj["estimated_need_gib"] == pytest.approx(14.1 * 1.05 + 0.67 + 0.50 + 2.0, abs=1e-3)


@pytest.mark.parametrize("fault_line", [
    "amdgpu 0000:65:00.0: Memory access fault by GPU node-1",
    "amdgpu 0000:65:00.0: GPU reset begin!",
    "mce: [Hardware Error]: CPU 0: Machine Check Exception",
    "kernel: MCE fault bank 4 uncorrectable",
    "kernel: ECC uncorrectable error on DIMM A1",
    "RAS ECC uncorrectable error (ECC enabled)",
    "amdgpu 0000:65:00.0: [gfxhub] page fault (src_id:0 ring:88)",
    "amdgpu: ring gfx_0.0.0 timeout, signaled seq=12",
])
def test_klog_fault_detection_fails_closed(fault_line: str) -> None:
    snap = _clean_snapshot()
    snap["klog_lines"] = [fault_line]
    rep = check_uma_env.evaluate_uma_env(snap)
    assert not rep.passed and rep.status == "FAIL"
    assert rep.klog_status == "fault" and len(rep.klog_faults) == 1
    assert any("klog" in f.lower() for f in rep.failures)


def test_klog_clean_boot_banner_and_unreadable_warning() -> None:
    # Standard Linux boot banner must NOT false-positive
    snap_boot = _clean_snapshot()
    snap_boot["klog_lines"] = ["MCE: In-kernel MCE decoding enabled.", "RAS: ECC disabled"]
    rep_boot = check_uma_env.evaluate_uma_env(snap_boot)
    assert rep_boot.passed and rep_boot.status == "PASS" and rep_boot.klog_status == "clean"

    # Missing / unreadable klog must emit explicit WARN by default, and FAIL with --require-klog
    snap_unreadable = _clean_snapshot()
    del snap_unreadable["klog_lines"]
    rep_un = check_uma_env.evaluate_uma_env(snap_unreadable)
    assert rep_un.passed and rep_un.status == "WARN" and rep_un.klog_status == "unreadable"
    assert any("klog_unreadable" in w for w in rep_un.warnings)

    rep_req = check_uma_env.evaluate_uma_env(snap_unreadable, require_klog=True)
    assert not rep_req.passed and rep_req.status == "FAIL" and rep_req.klog_status == "unreadable"
    assert any("klog_unreadable" in f for f in rep_req.failures)


def test_require_klog_cli_fails_closed(tmp_path: Path) -> None:
    snap = _clean_snapshot()
    del snap["klog_lines"]
    fp = tmp_path / "noklog.json"
    fp.write_text(json.dumps(snap), encoding="utf-8")
    res = subprocess.run(
        [sys.executable, str(SCRIPTS_DIR / "check_uma_env.py"), "--fixture", str(fp), "--require-klog"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 1
    assert "klog_unreadable" in res.stdout


@pytest.mark.parametrize("raw_json", ["null", "[]", "123", '"str"'])
def test_non_dict_root_json_fails_closed_exit_2(tmp_path: Path, raw_json: str) -> None:
    parsed = json.loads(raw_json)
    with pytest.raises(ValueError, match="Input JSON root must be an object"):
        check_uma_env.evaluate_uma_env(parsed)  # type: ignore[arg-type]

    fp = tmp_path / "bad_root.json"
    fp.write_text(raw_json, encoding="utf-8")
    res = subprocess.run(
        [sys.executable, str(SCRIPTS_DIR / "check_uma_env.py"), "--fixture", str(fp)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 2
    assert "Traceback" not in res.stderr
    assert "Input JSON root must be an object" in res.stderr


def test_gates_yaml_space_plus_tab_indent_rejected(tmp_path: Path) -> None:
    bad_gates = tmp_path / "tab_gates.yaml"
    bad_gates.write_text("uma_thermal_memory_gate:\n  \ttemp_abort_c: 95.0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Tabs not allowed"):
        check_uma_env.load_gates_section_fail_closed("uma_thermal_memory_gate", bad_gates)


def test_gtt_used_plus_est_need_overcommit_caught() -> None:
    # gtt_used (12 GiB) + est_need (~18.47 GiB) = 30.47 GiB > 95% of 24 GiB (22.8 GiB)
    snap = _clean_snapshot()
    snap["mem_total_gib"] = 64.0
    snap["mem_available_gib"] = 40.0
    snap["gtt_used_gib"] = 12.0
    snap["gtt_total_gib"] = 24.0
    rep = check_uma_env.evaluate_uma_env(snap, model_filesize_gib=16.0, kv_gib=1.0)
    assert not rep.passed and rep.status == "FAIL"
    assert any("GTT" in f for f in rep.failures)


def test_empty_temps_warns_by_default_and_fails_with_require_thermal(tmp_path: Path) -> None:
    snap = _clean_snapshot()
    snap["temps_c"] = {}
    r_warn = check_uma_env.evaluate_uma_env(snap)
    assert r_warn.passed and r_warn.status == "WARN"
    assert any("no_thermal_sensors_reported" in w for w in r_warn.warnings)

    r_fail = check_uma_env.evaluate_uma_env(snap, require_thermal=True)
    assert not r_fail.passed and r_fail.status == "FAIL"
    assert any("no_thermal_sensors_reported" in f for f in r_fail.failures)

    # CLI --require-thermal exits 1
    fp = tmp_path / "notemp.json"
    fp.write_text(json.dumps(snap), encoding="utf-8")
    res = subprocess.run(
        [sys.executable, str(SCRIPTS_DIR / "check_uma_env.py"), "--fixture", str(fp), "--require-thermal"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 1


def test_thermal_caution_and_96c_bitflip_abort() -> None:
    caution = _clean_snapshot()
    caution["temps_c"]["amdgpu:edge"] = 91.5
    r_warn = check_uma_env.evaluate_uma_env(caution)
    assert r_warn.passed and r_warn.status == "WARN"

    hot = _clean_snapshot()
    hot["temps_c"]["amdgpu:edge"] = 96.0
    r_fail = check_uma_env.evaluate_uma_env(hot)
    assert not r_fail.passed and r_fail.status == "FAIL"
    assert any("THERMAL ABORT" in f for f in r_fail.failures)


def test_rocm_asynceventsloop_spinner_and_performance_profile_warning() -> None:
    snap = _clean_snapshot()
    snap["power_profile"] = "performance"
    snap["threads"].append(
        {"pid": 2000, "tid": 2005, "name": "AsyncEventsLoop", "cpu_pct": 94.8, "state": "R", "wchan": "0"}
    )
    rep = check_uma_env.evaluate_uma_env(snap)
    assert rep.passed and rep.status == "WARN"
    assert len(rep.spinning_threads) == 1
    assert any("AMD_DIRECT_DISPATCH=0" in w for w in rep.warnings)
    assert any("performance" in w for w in rep.warnings)


def test_memory_floor_and_gtt_overcommit_fail_closed() -> None:
    low = _clean_snapshot()
    low["mem_available_gib"] = 0.4
    r_low = check_uma_env.evaluate_uma_env(low)
    assert not r_low.passed and r_low.status == "FAIL"

    r_gtt = check_uma_env.evaluate_uma_env(_clean_snapshot(), model_filesize_gib=20.0, kv_gib=3.0)
    assert not r_gtt.passed and any("GTT pool" in f for f in r_gtt.failures)


def test_fail_closed_nan_zero_total_inconsistent_mem_and_missing_schema_or_gates(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        check_uma_env.evaluate_uma_env(dict(_clean_snapshot(), mem_available_gib=float("nan")))

    with pytest.raises(ValueError):
        check_uma_env.evaluate_uma_env(dict(_clean_snapshot(), mem_total_gib=0.0))

    with pytest.raises(ValueError):
        check_uma_env.evaluate_uma_env(dict(_clean_snapshot(), mem_available_gib=40.0, mem_total_gib=32.0))

    with pytest.raises(ValueError):
        check_uma_env.evaluate_uma_env(dict(_clean_snapshot(), gtt_used_gib=26.0, gtt_total_gib=24.0))

    with pytest.raises(FileNotFoundError):
        check_uma_env.evaluate_uma_env(_clean_snapshot(), schema_path=tmp_path / "missing.schema.json")

    with pytest.raises(FileNotFoundError):
        check_uma_env.evaluate_uma_env(_clean_snapshot(), gates_path=tmp_path / "missing_gates.yaml")
