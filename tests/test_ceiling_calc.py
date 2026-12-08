"""Tests for scripts/ceiling_calc.py (physics roofline calculator).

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

import ceiling_calc  # noqa: E402


def test_self_test_cli_passes() -> None:
    res = subprocess.run(
        [sys.executable, str(SCRIPTS_DIR / "ceiling_calc.py"), "--self-test"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr
    assert "PASS" in res.stdout


def test_dense_dflash2_turbo6_roofline() -> None:
    r = ceiling_calc.compute_roofline(
        dram_bw_gbs=256.0,
        model_type="dense",
        active_weight_gib=13.12,
        lm_head_gib=1.04,
        n_kv_layers=16,
        n_kv_heads=8,
        head_dim=128,
        kv_codec="turbo6",
        context_tokens=32768,
        draft_tokens=7,
        expected_accept=2.25,
        drafter_weight_gib=0.50,
        launch_overhead_ms=1.5,
    )
    assert r.verify_rows == 8
    assert abs(r.expected_tokens_per_round - 3.25) < 1e-9
    # LM head read twice (target verify + drafter)
    assert abs(r.lm_head_bytes_per_round - 2.08 * ceiling_calc.GIB) < 1.0
    assert r.target_82pct_ms > r.round_floor_ms
    assert r.target_95pct_ms < r.target_82pct_ms


def test_dense_includes_shared_weights_when_both_positive() -> None:
    r = ceiling_calc.compute_roofline(
        dram_bw_gbs=256.0,
        model_type="dense",
        active_weight_gib=10.0,
        shared_weight_gib=2.5,
    )
    assert abs(r.target_weight_bytes_per_round - 12.5 * ceiling_calc.GIB) < 1.0

    # CLI with only --shared-weight-gib does not inject default 14 GiB active weight
    res = subprocess.run(
        [
            sys.executable,
            str(SCRIPTS_DIR / "ceiling_calc.py"),
            "--dram-bw-gbs", "256",
            "--model-type", "dense",
            "--shared-weight-gib", "10.0",
            "--json",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0
    obj = json.loads(res.stdout)
    assert abs(obj["target_weight_bytes_per_round"] - 10.0 * ceiling_calc.GIB) < 1.0


def test_moe_active_expert_union_and_override_bounds() -> None:
    # Uniform coupon-collector check for 128 experts, k=8, 4 rows
    e_u = ceiling_calc.expected_moe_active_experts(128, 8, 4)
    expected = 128.0 * (1.0 - (120.0 / 128.0) ** 4)
    assert abs(e_u - expected) < 1e-9

    r_uniform = ceiling_calc.compute_roofline(
        dram_bw_gbs=256.0,
        model_type="moe",
        shared_weight_gib=1.2,
        lm_head_gib=0.38,
        n_experts=128,
        active_k=8,
        expert_set_1tok_gib=2.0,
        draft_tokens=3,
        expected_accept=1.8,
        drafter_weight_gib=0.25,
    )
    r_emp = ceiling_calc.compute_roofline(
        dram_bw_gbs=256.0,
        model_type="moe",
        shared_weight_gib=1.2,
        lm_head_gib=0.38,
        n_experts=128,
        active_k=8,
        expert_set_1tok_gib=2.0,
        union_multiplier_override=2.56,
        draft_tokens=3,
        expected_accept=1.8,
        drafter_weight_gib=0.25,
    )
    assert r_emp.total_round_bytes < r_uniform.total_round_bytes
    assert r_emp.ceiling_tok_s > r_uniform.ceiling_tok_s

    # Physically impossible MoE union_multiplier_override outside [1.0, n_experts / active_k] must fail closed
    for bad_mult in (0.001, 0.99, 16.01, 100.0):
        with pytest.raises(ValueError):
            ceiling_calc.compute_roofline(
                dram_bw_gbs=256.0,
                model_type="moe",
                shared_weight_gib=1.2,
                n_experts=128,
                active_k=8,
                expert_set_1tok_gib=2.0,
                union_multiplier_override=bad_mult,
            )


def test_kv_codec_exact_byte_math() -> None:
    fp16 = ceiling_calc.kv_bytes_per_token(8, 8, 128, "fp16")
    t6 = ceiling_calc.kv_bytes_per_token(8, 8, 128, "turbo6")
    t5 = ceiling_calc.kv_bytes_per_token(8, 8, 128, "turbo5")
    t4 = ceiling_calc.kv_bytes_per_token(8, 8, 128, "turbo4")
    assert fp16 == 32768.0
    assert t6 == 12544.0
    assert t5 == 10496.0
    assert t4 == 8448.0


def test_launch_last_round_fill_and_gates_yaml_threshold(tmp_path: Path) -> None:
    # 3.4 rounds on 40 slots = 136 workgroups -> 136 / 160 = 0.85 == min_last_round_fill -> ok
    r_ok = ceiling_calc.compute_roofline(
        dram_bw_gbs=256.0,
        active_weight_gib=10.0,
        n_workgroups=136,
        resident_slots=40,
    )
    assert abs(r_ok.last_round_fill - 0.85) < 1e-9
    assert r_ok.last_round_fill_ok is True and r_ok.warnings == []

    # 130 / 160 = 0.8125 < 0.85 -> last_round_fill_ok == False + warning
    r_bad = ceiling_calc.compute_roofline(
        dram_bw_gbs=256.0,
        active_weight_gib=10.0,
        n_workgroups=130,
        resident_slots=40,
    )
    assert r_bad.last_round_fill_ok is False and len(r_bad.warnings) == 1

    # Custom gates.yaml overrides min_last_round_fill dynamically
    custom_gates = tmp_path / "gates.yaml"
    custom_gates.write_text(
        "roofline_gate:\n"
        "  decode_target_bw_efficiency: 0.80\n"
        "  stretch_target_bw_efficiency: 0.90\n"
        "  min_last_round_fill: 0.80\n",
        encoding="utf-8",
    )
    r_custom = ceiling_calc.compute_roofline(
        dram_bw_gbs=256.0,
        active_weight_gib=10.0,
        n_workgroups=130,
        resident_slots=40,
        gates_path=custom_gates,
    )
    assert r_custom.last_round_fill_ok is True
    assert r_custom.decode_target_bw_efficiency == 0.80

    # Missing gates.yaml fails closed
    with pytest.raises(FileNotFoundError):
        ceiling_calc.compute_roofline(
            dram_bw_gbs=256.0,
            active_weight_gib=10.0,
            gates_path=tmp_path / "missing_gates.yaml",
        )


@pytest.mark.parametrize("kwargs", [
    {"dram_bw_gbs": float("nan"), "active_weight_gib": 10.0},
    {"dram_bw_gbs": float("inf"), "active_weight_gib": 10.0},
    {"dram_bw_gbs": -10.0, "active_weight_gib": 10.0},
    {"dram_bw_gbs": 0.0, "active_weight_gib": 10.0},
    {"dram_bw_gbs": 256.0, "active_weight_gib": 0.0},
    {"dram_bw_gbs": 256.0, "active_weight_gib": 10.0, "kv_codec": "invalid_codec"},
    {"dram_bw_gbs": 256.0, "active_weight_gib": 10.0, "draft_tokens": 0, "expected_accept": 1.0},
    {"dram_bw_gbs": 256.0, "active_weight_gib": 10.0, "draft_tokens": 3, "expected_accept": 4.0},
    {"dram_bw_gbs": 256.0, "active_weight_gib": 10.0, "n_workgroups": 100},
])
def test_fail_closed_invalid_inputs(kwargs: dict) -> None:
    with pytest.raises(ValueError):
        ceiling_calc.compute_roofline(**kwargs)


def test_cli_json_output() -> None:
    res = subprocess.run(
        [
            sys.executable,
            str(SCRIPTS_DIR / "ceiling_calc.py"),
            "--dram-bw-gbs", "256",
            "--active-weight-gib", "14.16",
            "--kv-codec", "turbo6",
            "--context", "32768",
            "--json",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0
    obj = json.loads(res.stdout)
    assert obj["dram_bw_gbs"] == 256.0
    assert obj["ceiling_tok_s"] > 0.0
    assert obj["min_last_round_fill"] == 0.85
