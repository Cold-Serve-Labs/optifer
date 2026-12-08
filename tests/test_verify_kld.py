"""Tests for scripts/verify_kld.py (fail-closed exactness, KLD, and batch-invariance gate).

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

import verify_kld  # noqa: E402


def _ref_logits(n: int = 224) -> list[list[float]]:
    return [[3.2 + (i % 4) * 0.1, 1.1, -0.4, 0.2] for i in range(n)]


def test_self_test_cli_passes() -> None:
    res = subprocess.run(
        [sys.executable, str(SCRIPTS_DIR / "verify_kld.py"), "--self-test"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr
    assert "PASS" in res.stdout


def test_exact_mode_passes_identical_and_fails_tiny_drift() -> None:
    ref = _ref_logits(32)
    rep_ok = verify_kld.verify_kld_payload({
        "mode": "exact",
        "n_positions": 32,
        "ref_logits": ref,
        "cand_logits": ref,
        "ref_token_ids": [0] * 32,
        "cand_token_ids": [0] * 32,
        "b1_logits": ref[:8],
        "b4_logits": ref[:8],
        "b8_logits": ref[:8],
    })
    assert rep_ok.passed and rep_ok.exact_match and rep_ok.bit_identical
    assert rep_ok.mean_kld == 0.0 and rep_ok.batch_invariance_max_abs_diff == 0.0

    # Plant 1e-4 ULP drift in exact mode -> must FAIL
    cand_ulp = [list(r) for r in ref]
    cand_ulp[5][0] += 1e-4
    rep_fail = verify_kld.verify_kld_payload({
        "mode": "exact",
        "n_positions": 32,
        "ref_logits": ref,
        "cand_logits": cand_ulp,
    })
    assert not rep_fail.passed and not rep_fail.exact_match and not rep_fail.bit_identical
    assert any("max_abs_diff" in f for f in rep_fail.failures)


def test_exact_mode_rejects_top1_only_and_batch_inv_only() -> None:
    rep_top1 = verify_kld.verify_kld_payload({"mode": "exact", "n_positions": 8, "top1_agreement": 1.0})
    assert not rep_top1.passed and not rep_top1.exact_match and not rep_top1.bit_identical

    rep_binv = verify_kld.verify_kld_payload({
        "mode": "exact",
        "n_positions": 8,
        "batch_invariance_max_abs_diff": 0.0,
    })
    assert not rep_binv.passed and not rep_binv.exact_match and not rep_binv.bit_identical

    # Exact token IDs of matching length == n_positions with batch invariance passes and exposes exact_match/bit_identical
    rep_tok = verify_kld.verify_kld_payload({
        "mode": "exact",
        "n_positions": 4,
        "ref_token_ids": [10, 20, 30, 40],
        "cand_token_ids": [10, 20, 30, 40],
        "batch_invariance_max_abs_diff": 0.0,
    })
    assert rep_tok.passed and rep_tok.exact_match and rep_tok.bit_identical


def test_exact_mode_requires_batch_invariance_unless_allow_single_batch(tmp_path: Path) -> None:
    ref = _ref_logits(8)
    payload_no_binv = {
        "mode": "exact",
        "n_positions": 8,
        "ref_logits": ref,
        "cand_logits": ref,
    }
    rep_fail = verify_kld.verify_kld_payload(payload_no_binv)
    assert not rep_fail.passed
    assert any("batch-invariance" in f for f in rep_fail.failures)

    rep_optin = verify_kld.verify_kld_payload(payload_no_binv, allow_single_batch=True)
    assert rep_optin.passed and rep_optin.exact_match and rep_optin.bit_identical

    p = tmp_path / "single_batch.json"
    p.write_text(json.dumps(payload_no_binv), encoding="utf-8")
    res_fail = subprocess.run(
        [sys.executable, str(SCRIPTS_DIR / "verify_kld.py"), str(p)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_fail.returncode == 1
    res_ok = subprocess.run(
        [sys.executable, str(SCRIPTS_DIR / "verify_kld.py"), str(p), "--allow-single-batch", "--json"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_ok.returncode == 0
    assert json.loads(res_ok.stdout)["passed"] is True


def test_exact_mode_rejects_signed_zero_mismatch_opt16() -> None:
    # -0.0 vs +0.0 in ref/cand logits must NOT be bit_identical and must fail exact mode
    rep_rc = verify_kld.verify_kld_payload(
        {
            "mode": "exact",
            "n_positions": 1,
            "ref_logits": [[-0.0, 1.0]],
            "cand_logits": [[0.0, 1.0]],
            "batch_invariance_max_abs_diff": 0.0,
        }
    )
    assert not rep_rc.passed
    assert not rep_rc.bit_identical
    assert not rep_rc.exact_match
    assert any("signed-zero" in f for f in rep_rc.failures)

    # -0.0 vs +0.0 in B1 vs B8 batch-invariance logits must also fail exact mode
    rep_bi = verify_kld.verify_kld_payload(
        {
            "mode": "exact",
            "n_positions": 1,
            "ref_logits": [[0.0, 1.0]],
            "cand_logits": [[0.0, 1.0]],
            "b1_logits": [[-0.0, 1.0]],
            "b8_logits": [[0.0, 1.0]],
        }
    )
    assert not rep_bi.passed
    assert not rep_bi.bit_identical
    assert any("signed-zero" in f for f in rep_bi.failures)


def test_token_id_validation_rejects_floats_bools_and_wrong_length() -> None:
    with pytest.raises(ValueError):
        verify_kld.verify_kld_payload({
            "mode": "exact",
            "n_positions": 224,
            "ref_token_ids": [1],
            "cand_token_ids": [1],
        })

    with pytest.raises(ValueError):
        verify_kld.verify_kld_payload({
            "mode": "exact",
            "n_positions": 1,
            "ref_token_ids": [1.9],
            "cand_token_ids": [1.1],
        })

    with pytest.raises(ValueError):
        verify_kld.verify_kld_payload({
            "mode": "exact",
            "n_positions": 1,
            "ref_token_ids": [True],
            "cand_token_ids": [1],
        })


def test_null_logits_and_partial_batch_invariance_fail_closed(tmp_path: Path) -> None:
    # Null logits must raise clean ValueError (and CLI exit code 2, never uncaught TypeError)
    bad_null = {
        "mode": "kld",
        "n_positions": 224,
        "ref_logits": None,
        "cand_logits": None,
        "mean_kld": 0.0,
        "top1_agreement": 1.0,
    }
    with pytest.raises(ValueError):
        verify_kld.verify_kld_payload(bad_null)

    p = tmp_path / "null_logits.json"
    p.write_text(json.dumps(bad_null), encoding="utf-8")
    res = subprocess.run(
        [sys.executable, str(SCRIPTS_DIR / "verify_kld.py"), str(p)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 2
    assert "Traceback" not in res.stderr

    # Partial batch invariance: b8_logits without b1_logits, or b1_logits alone
    with pytest.raises(ValueError):
        verify_kld.verify_kld_payload({
            "mode": "exact",
            "n_positions": 1,
            "max_abs_diff": 0.0,
            "b8_logits": [[1.0, 2.0]],
        })
    with pytest.raises(ValueError):
        verify_kld.verify_kld_payload({
            "mode": "exact",
            "n_positions": 1,
            "max_abs_diff": 0.0,
            "b1_logits": [[1.0, 2.0]],
        })


def test_nan_and_negative_cli_thresholds_rejected_fail_closed(tmp_path: Path) -> None:
    p = tmp_path / "summary.json"
    p.write_text(
        json.dumps({"mode": "kld", "n_positions": 224, "mean_kld": 99.0, "top1_agreement": 1.0}),
        encoding="utf-8",
    )
    for bad_args in (
        ["--max-kld", "nan"],
        ["--max-kld", "inf"],
        ["--max-kld", "-0.001"],
        ["--min-top1", "nan"],
        ["--min-top1", "-0.1"],
    ):
        res = subprocess.run(
            [sys.executable, str(SCRIPTS_DIR / "verify_kld.py"), str(p), *bad_args],
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 2, f"Expected rc=2 for {bad_args}, got {res.returncode}"


def test_allow_lossy_as_default_enforced_from_gates_yaml(tmp_path: Path) -> None:
    ref = _ref_logits(8)
    # Candidate requesting fast/lossy mode fails in exact mode without --mode fast
    rep_fail = verify_kld.verify_kld_payload({
        "mode": "exact",
        "n_positions": 8,
        "ref_logits": ref,
        "cand_logits": ref,
        "speed_mode": "fast",
    })
    assert not rep_fail.passed and any("allow_lossy_as_default" in f for f in rep_fail.failures)

    # KLD payload cannot approve default serving when --mode exact/default
    rep_kld_def = verify_kld.verify_kld_payload(
        {"mode": "kld", "n_positions": 224, "mean_kld": 1e-4, "top1_agreement": 1.0},
        serving_mode="exact",
    )
    assert not rep_kld_def.passed and any("allow_lossy_as_default" in f for f in rep_kld_def.failures)

    # Same KLD payload passes with explicit opt-in --mode fast
    rep_kld_fast = verify_kld.verify_kld_payload(
        {"mode": "kld", "n_positions": 224, "mean_kld": 1e-4, "top1_agreement": 1.0},
        serving_mode="fast",
    )
    assert rep_kld_fast.passed

    # Missing or malformed gates.yaml fails closed
    with pytest.raises(FileNotFoundError):
        verify_kld.verify_kld_payload(
            {"mode": "exact", "n_positions": 8, "ref_logits": ref, "cand_logits": ref},
            gates_path=tmp_path / "missing_gates.yaml",
        )
    bad_gates = tmp_path / "bad_gates.yaml"
    bad_gates.write_text("kld_gate:\n  max_mean_kld: 0.0005\n", encoding="utf-8")
    with pytest.raises(ValueError):
        verify_kld.verify_kld_payload(
            {"mode": "exact", "n_positions": 8, "ref_logits": ref, "cand_logits": ref},
            gates_path=bad_gates,
        )


def test_kld_mode_catches_planted_kld_drift_and_top1_flip() -> None:
    ref = _ref_logits(224)

    # Planted KLD > 5e-4
    drift = [[r[0] - 0.5, r[1] + 0.4, r[2], r[3]] for r in ref]
    r_drift = verify_kld.verify_kld_payload({
        "mode": "kld",
        "n_positions": 224,
        "ref_logits": ref,
        "cand_logits": drift,
    })
    assert not r_drift.passed and any("mean_kld" in f for f in r_drift.failures)

    # Planted top-1 flip on 5/224 positions (~97.7% < 99%)
    flip = [list(r) for r in ref]
    for i in range(5):
        flip[i][0], flip[i][1] = flip[i][1], flip[i][0]
    r_flip = verify_kld.verify_kld_payload({
        "mode": "kld",
        "n_positions": 224,
        "ref_logits": ref,
        "cand_logits": flip,
    })
    assert not r_flip.passed and any("top1_agreement" in f for f in r_flip.failures)


def test_batch_invariance_b1_vs_b4_b8_break_caught() -> None:
    ref = _ref_logits(16)
    b8 = [list(r) for r in ref[:8]]
    b8[7][2] += 0.002
    rep = verify_kld.verify_kld_payload({
        "mode": "exact",
        "n_positions": 16,
        "ref_logits": ref,
        "cand_logits": ref,
        "b1_logits": ref[:8],
        "b4_logits": ref[:8],
        "b8_logits": b8,
    })
    assert not rep.passed
    assert rep.batch_invariance_max_abs_diff is not None and rep.batch_invariance_max_abs_diff > 0.0
    assert any("Batch invariance" in f for f in rep.failures)


def test_fail_closed_nan_inf_empty_zero_n_and_missing_schema(tmp_path: Path) -> None:
    ref = _ref_logits(8)

    bad_nan = [list(r) for r in ref]
    bad_nan[2][1] = float("nan")
    with pytest.raises(ValueError):
        verify_kld.verify_kld_payload({"mode": "exact", "n_positions": 8, "ref_logits": ref, "cand_logits": bad_nan})

    bad_inf = [list(r) for r in ref]
    bad_inf[0][0] = float("inf")
    with pytest.raises(ValueError):
        verify_kld.verify_kld_payload({"mode": "exact", "n_positions": 8, "ref_logits": ref, "cand_logits": bad_inf})

    with pytest.raises(ValueError):
        verify_kld.verify_kld_payload({"mode": "kld", "n_positions": 0, "mean_kld": 0.0, "top1_agreement": 1.0})

    with pytest.raises(ValueError):
        verify_kld.verify_kld_payload({"mode": "exact", "n_positions": 8})

    with pytest.raises(FileNotFoundError):
        verify_kld.verify_kld_payload(
            {"mode": "exact", "n_positions": 8, "ref_logits": ref, "cand_logits": ref},
            schema_path=tmp_path / "missing.schema.json",
        )


def test_cli_json_invocation(tmp_path: Path) -> None:
    ref = _ref_logits(8)
    p = tmp_path / "kld.json"
    p.write_text(
        json.dumps({
            "mode": "exact",
            "n_positions": 8,
            "ref_logits": ref,
            "cand_logits": ref,
            "b1_logits": ref,
            "b8_logits": ref,
        }),
        encoding="utf-8",
    )
    res = subprocess.run(
        [sys.executable, str(SCRIPTS_DIR / "verify_kld.py"), str(p), "--json"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0
    obj = json.loads(res.stdout)
    assert obj["passed"] is True and obj["exact_match"] is True and obj["bit_identical"] is True and obj["mean_kld"] == 0.0


@pytest.mark.parametrize("raw_json", ["null", "[]", "123", '"str"'])
def test_non_dict_root_json_fails_closed_exit_2(tmp_path: Path, raw_json: str) -> None:
    parsed = json.loads(raw_json)
    with pytest.raises(ValueError, match="Input JSON root must be an object"):
        verify_kld.verify_kld_payload(parsed)  # type: ignore[arg-type]

    p = tmp_path / "bad_root.json"
    p.write_text(raw_json, encoding="utf-8")
    res = subprocess.run(
        [sys.executable, str(SCRIPTS_DIR / "verify_kld.py"), str(p)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 2
    assert "Traceback" not in res.stderr
    assert "Input JSON root must be an object" in res.stderr


def test_gates_yaml_space_plus_tab_indent_rejected(tmp_path: Path) -> None:
    bad_gates = tmp_path / "tab_gates.yaml"
    bad_gates.write_text("kld_gate:\n  \tmax_mean_kld: 0.0005\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Tabs not allowed"):
        verify_kld.load_gates_section_fail_closed("kld_gate", bad_gates)
