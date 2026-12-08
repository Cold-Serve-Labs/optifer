#!/usr/bin/env python3
"""Fail-closed exactness, KLD, and batch-invariance gate for Cold-Serve Optifer v2.

Copyright (c) 2026 Cold-Serve Labs
Licensed under the Apache License, Version 2.0 (Apache-2.0).

Zero external dependencies (Python 3.10+ stdlib only).

Enforces:
- Mandatory schema presence (`scripts/schemas/kld_report.schema.json`) and basic type validation
- Programmatic threshold loading from `reference/gates.yaml` (`kld_gate`) — fail-closed if missing/malformed
- Strict rejection of NaN/Inf, negative/non-finite CLI thresholds, null/non-list payloads, or n_positions == 0
- Exact float64 KL(ref || cand) computation via numerically stable log-sum-exp
- Top-1 agreement >= 99% and mean KLD < 5e-4 (from gates.yaml, configurable)
- Genuine bit-exact proof in `exact` mode (never passing on top1_agreement or batch invariance alone)
- Strict integer token-ID match verification with length == n_positions
- Width-independent batch invariance (B1 vs B4 / B8 max abs logit diff == 0.0; partial inputs rejected)
- Lossy-as-default prohibition (`allow_lossy_as_default: false` unless explicit opt-in `--mode fast`)
- Built-in planted-error `--self-test` proving the gate fires on every fault class
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Sequence

DEFAULT_SCHEMA_PATH = Path(__file__).resolve().parent / "schemas" / "kld_report.schema.json"
DEFAULT_GATES_PATH = Path(__file__).resolve().parent.parent / "reference" / "gates.yaml"

_REQUIRED_GATE_KEYS: tuple[str, ...] = (
    "max_mean_kld",
    "min_top1_agreement",
    "min_eval_positions",
    "exact_requires_bit_identical",
    "max_batch_invariance_max_abs_diff",
    "allow_lossy_as_default",
)


def _check_finite(name: str, val: Any) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{name} must be a finite number (got {val!r})")
    f = float(val)
    if not math.isfinite(f):
        raise ValueError(f"{name} must be finite (got {val!r})")
    return f


def _check_int(name: str, val: Any, *, min_val: int | None = None) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"{name} must be an integer (got {val!r})")
    if min_val is not None and val < min_val:
        raise ValueError(f"{name} must be >= {min_val} (got {val})")
    return val


def _parse_gate_scalar(raw: str, line_no: int) -> Any:
    s = raw.strip()
    if not s:
        return None
    if s in ("true", "True", "TRUE"):
        return True
    if s in ("false", "False", "FALSE"):
        return False
    if s in ("null", "Null", "NULL", "~"):
        return None
    if len(s) >= 2 and s[0] == '"' and s[-1] == '"':
        return json.loads(s)
    if len(s) >= 2 and s[0] == "'" and s[-1] == "'":
        return s[1:-1].replace("''", "'")
    if ": " in s or s.endswith(":"):
        raise ValueError(f"Invalid YAML plain scalar containing ': ' at line {line_no}: {s!r}")
    if re.fullmatch(r"[-+]?\d+", s):
        return int(s)
    if re.fullmatch(r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?", s) and ("." in s or "e" in s or "E" in s):
        val = float(s)
        if not math.isfinite(val):
            raise ValueError(f"Non-finite number in gates.yaml at line {line_no}: {s!r}")
        return val
    return s


def load_gates_section_fail_closed(section: str, gates_path: Path | None = None) -> dict[str, Any]:
    """Load a named gate section from `reference/gates.yaml` using stdlib only (fail-closed)."""
    path = gates_path or DEFAULT_GATES_PATH
    if not path.is_file():
        raise FileNotFoundError(f"Required gates config missing (fail-closed): {path}")
    text = path.read_text(encoding="utf-8")
    sections: dict[str, dict[str, Any]] = {}
    cur_section: str | None = None
    for line_no, raw_line in enumerate(text.splitlines(), start=1):
        # Strip unquoted trailing comments
        line = re.sub(r"(?:^|\s)#.*$", "", raw_line).rstrip()
        if not line.strip():
            continue
        lead_ws = line[: len(line) - len(line.lstrip(" \t"))]
        if "\t" in lead_ws:
            raise ValueError(f"Tabs not allowed in {path}:{line_no}")
        indent = len(lead_ws)
        stripped = line.lstrip(" ")
        if ":" not in stripped:
            raise ValueError(f"Malformed YAML line in {path}:{line_no}: {raw_line!r}")
        key, rest = stripped.split(":", 1)
        key = key.strip()
        if not key:
            raise ValueError(f"Empty key in {path}:{line_no}")
        if indent == 0:
            if rest.strip():
                raise ValueError(f"Expected mapping section at {path}:{line_no}")
            cur_section = key
            sections[cur_section] = {}
        else:
            if cur_section is None:
                raise ValueError(f"Unexpected indented key outside section at {path}:{line_no}")
            sections[cur_section][key] = _parse_gate_scalar(rest, line_no)

    if section not in sections or not isinstance(sections[section], dict) or not sections[section]:
        raise ValueError(f"Missing required gate section {section!r} in {path}")
    cfg = sections[section]
    for req_k in _REQUIRED_GATE_KEYS:
        if req_k not in cfg:
            raise ValueError(f"Missing required gate key '{section}.{req_k}' in {path}")
    return cfg


def load_schema_fail_closed(schema_path: Path | None = None) -> dict[str, Any]:
    path = schema_path or DEFAULT_SCHEMA_PATH
    if not path.is_file():
        raise FileNotFoundError(f"Required schema missing (fail-closed): {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or "required" not in data:
        raise ValueError(f"Invalid JSON schema at {path}")
    return data


def _matches_json_type(val: Any, jtype: str) -> bool:
    if jtype == "null":
        return val is None
    if jtype == "boolean":
        return isinstance(val, bool)
    if jtype == "integer":
        return isinstance(val, int) and not isinstance(val, bool)
    if jtype == "number":
        return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))
    if jtype == "string":
        return isinstance(val, str)
    if jtype == "array":
        return isinstance(val, list)
    if jtype == "object":
        return isinstance(val, dict)
    return True


def validate_payload_against_schema(payload: dict[str, Any], schema: dict[str, Any]) -> None:
    if not isinstance(payload, dict):
        raise ValueError("Input JSON root must be an object")
    for req_key in schema.get("required", []):
        if req_key not in payload:
            raise ValueError(f"Missing required field {req_key!r} per {schema.get('title', 'schema')}")
    props = schema.get("properties")
    if not isinstance(props, dict):
        return
    for key, spec in props.items():
        if key not in payload or not isinstance(spec, dict):
            continue
        val = payload[key]
        expected = spec.get("type")
        if expected is not None:
            allowed = [expected] if isinstance(expected, str) else list(expected)
            if not any(_matches_json_type(val, t) for t in allowed):
                raise ValueError(f"Field {key!r} failed schema type check (expected {allowed}, got {type(val).__name__})")
        if "enum" in spec and val not in spec["enum"]:
            raise ValueError(f"Field {key!r} value {val!r} not in allowed enum {spec['enum']}")
        if "minimum" in spec and isinstance(val, (int, float)) and not isinstance(val, bool):
            if float(val) < float(spec["minimum"]):
                raise ValueError(f"Field {key!r} value {val} < minimum {spec['minimum']}")


def _validate_logit_matrix(name: str, mat: Any) -> list[list[float]]:
    if not isinstance(mat, list) or len(mat) == 0:
        raise ValueError(f"{name} must be a non-empty list of logit rows (got {type(mat).__name__})")
    clean: list[list[float]] = []
    for r_idx, row in enumerate(mat):
        if not isinstance(row, list) or len(row) == 0:
            raise ValueError(f"{name}[{r_idx}] must be a non-empty list of finite numbers")
        clean.append([_check_finite(f"{name}[{r_idx}][{c_idx}]", x) for c_idx, x in enumerate(row)])
    return clean


def _log_softmax_row(row: Sequence[float], label: str) -> list[float]:
    if not row:
        raise ValueError(f"{label} logit row is empty")
    vals = [_check_finite(f"{label}[{i}]", x) for i, x in enumerate(row)]
    m = max(vals)
    lse = m + math.log(sum(math.exp(v - m) for v in vals))
    return [v - lse for v in vals]


def _argmax_row(row: Sequence[float]) -> int:
    best_i = 0
    best_v = row[0]
    for i in range(1, len(row)):
        if row[i] > best_v:
            best_v = row[i]
            best_i = i
    return best_i


def compute_logits_metrics(
    ref_logits: Sequence[Sequence[float]],
    cand_logits: Sequence[Sequence[float]],
) -> tuple[float, float, float, float]:
    """Compute `(mean_kld, max_kld, top1_agreement, max_abs_diff)` in float64."""
    ref_clean = _validate_logit_matrix("ref_logits", ref_logits)
    cand_clean = _validate_logit_matrix("cand_logits", cand_logits)
    if len(ref_clean) != len(cand_clean):
        raise ValueError(f"Row count mismatch: ref={len(ref_clean)} vs cand={len(cand_clean)}")

    klds: list[float] = []
    top1_hits = 0
    max_abs_diff = 0.0

    for r_idx, (r_row, c_row) in enumerate(zip(ref_clean, cand_clean)):
        if len(r_row) != len(c_row) or len(r_row) == 0:
            raise ValueError(f"Vocab size mismatch or empty row at position {r_idx}")
        log_p = _log_softmax_row(r_row, f"ref_logits[{r_idx}]")
        log_q = _log_softmax_row(c_row, f"cand_logits[{r_idx}]")

        kl = 0.0
        for rv, cv, lp, lq in zip(r_row, c_row, log_p, log_q):
            diff = abs(float(rv) - float(cv))
            if diff > max_abs_diff:
                max_abs_diff = diff
            p = math.exp(lp)
            if p > 0.0:
                kl += p * (lp - lq)
        # Guard against tiny negative float rounding (-1e-16)
        if kl < 0.0 and kl > -1e-12:
            kl = 0.0
        if not math.isfinite(kl):
            raise ValueError(f"Non-finite KLD at position {r_idx}: {kl}")
        klds.append(kl)
        if _argmax_row(r_row) == _argmax_row(c_row):
            top1_hits += 1

    mean_kld = sum(klds) / float(len(klds))
    max_kld = max(klds)
    top1 = top1_hits / float(len(klds))
    return mean_kld, max_kld, top1, max_abs_diff


def _has_signed_zero_mismatch(a: float, b: float) -> bool:
    """Return True when a and b are opposite-sign IEEE-754 zeros (-0.0 vs +0.0)."""
    return a == 0.0 and b == 0.0 and math.copysign(1.0, a) != math.copysign(1.0, b)


def _matrix_has_signed_zero_mismatch(
    mat_a: Sequence[Sequence[float]],
    mat_b: Sequence[Sequence[float]],
) -> bool:
    """Return True if any corresponding element differs in IEEE-754 zero sign bit."""
    for row_a, row_b in zip(mat_a, mat_b):
        for va, vb in zip(row_a, row_b):
            if _has_signed_zero_mismatch(float(va), float(vb)):
                return True
    return False


def compute_batch_invariance_diff(
    b1_logits: Sequence[Sequence[float]],
    other_logits: Sequence[Sequence[float]],
    label: str,
) -> float:
    """Return maximum absolute logit difference between B1 and another verify width (B4 or B8)."""
    b1_clean = _validate_logit_matrix("b1_logits", b1_logits)
    other_clean = _validate_logit_matrix(label, other_logits)
    if len(b1_clean) != len(other_clean):
        raise ValueError(f"Batch-invariance row count mismatch for {label}: {len(b1_clean)} vs {len(other_clean)}")
    max_diff = 0.0
    for r_idx, (r1, r2) in enumerate(zip(b1_clean, other_clean)):
        if len(r1) != len(r2) or len(r1) == 0:
            raise ValueError(f"Batch-invariance vocab mismatch at row {r_idx} for {label}")
        for f1, f2 in zip(r1, r2):
            d = abs(f1 - f2)
            if d > max_diff:
                max_diff = d
    return max_diff


@dataclass
class KLDGateReport:
    passed: bool
    mode: str
    n_positions: int
    exact_match: bool
    bit_identical: bool
    mean_kld: float | None
    max_kld: float | None
    top1_agreement: float | None
    max_abs_diff: float | None
    token_id_exact_match: bool | None
    batch_invariance_max_abs_diff: float | None
    failures: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def verify_kld_payload(
    payload: dict[str, Any],
    *,
    schema_path: Path | None = None,
    gates_path: Path | None = None,
    max_mean_kld: float | None = None,
    min_top1_agreement: float | None = None,
    min_positions: int | None = None,
    max_batch_inv_diff: float | None = None,
    exact_requires_bit_identical: bool | None = None,
    allow_lossy_as_default: bool | None = None,
    serving_mode: str | None = None,
    allow_single_batch: bool = False,
) -> KLDGateReport:
    """Validate and evaluate exactness, KLD, token-ID parity, and batch invariance."""
    if not isinstance(payload, dict):
        raise ValueError("Input JSON root must be an object")
    if not isinstance(allow_single_batch, bool):
        raise ValueError(f"allow_single_batch must be a boolean (got {allow_single_batch!r})")
    schema = load_schema_fail_closed(schema_path)
    gate_cfg = load_gates_section_fail_closed("kld_gate", gates_path)

    eff_max_kld = _check_finite("max_mean_kld", gate_cfg["max_mean_kld"] if max_mean_kld is None else max_mean_kld)
    if eff_max_kld <= 0.0:
        raise ValueError(f"max_mean_kld must be > 0.0 (got {eff_max_kld})")

    eff_min_top1 = _check_finite(
        "min_top1_agreement",
        gate_cfg["min_top1_agreement"] if min_top1_agreement is None else min_top1_agreement,
    )
    if not (0.0 <= eff_min_top1 <= 1.0):
        raise ValueError(f"min_top1_agreement must be in [0.0, 1.0] (got {eff_min_top1})")

    eff_min_pos = _check_int(
        "min_positions",
        gate_cfg["min_eval_positions"] if min_positions is None else min_positions,
        min_val=1,
    )

    eff_max_batch_inv = _check_finite(
        "max_batch_inv_diff",
        gate_cfg["max_batch_invariance_max_abs_diff"] if max_batch_inv_diff is None else max_batch_inv_diff,
    )
    if eff_max_batch_inv < 0.0:
        raise ValueError(f"max_batch_inv_diff must be >= 0.0 (got {eff_max_batch_inv})")

    eff_exact_bit = (
        gate_cfg["exact_requires_bit_identical"]
        if exact_requires_bit_identical is None
        else exact_requires_bit_identical
    )
    if not isinstance(eff_exact_bit, bool):
        raise ValueError(f"exact_requires_bit_identical must be a boolean (got {eff_exact_bit!r})")

    eff_allow_lossy = (
        gate_cfg["allow_lossy_as_default"]
        if allow_lossy_as_default is None
        else allow_lossy_as_default
    )
    if not isinstance(eff_allow_lossy, bool):
        raise ValueError(f"allow_lossy_as_default must be a boolean (got {eff_allow_lossy!r})")

    norm_serving_mode: str | None = None
    if serving_mode is not None:
        if not isinstance(serving_mode, str) or serving_mode.strip().lower() not in ("default", "exact", "fast"):
            raise ValueError(f"Invalid serving_mode {serving_mode!r}; expected 'default', 'exact', or 'fast'")
        norm_serving_mode = serving_mode.strip().lower()

    validate_payload_against_schema(payload, schema)

    mode = payload["mode"].strip().lower()
    if mode not in ("exact", "kld"):
        raise ValueError(f"Invalid mode {mode!r}; expected 'exact' or 'kld'")

    n_pos = _check_int("n_positions", payload["n_positions"], min_val=1)

    failures: list[str] = []
    mean_kld: float | None = None
    max_kld: float | None = None
    top1: float | None = None
    max_abs_diff: float | None = None
    token_match: bool | None = None
    batch_inv_diff: float | None = None
    signed_zero_mismatch = False
    batch_signed_zero_mismatch = False

    has_logits = "ref_logits" in payload or "cand_logits" in payload
    if has_logits:
        if "ref_logits" not in payload or "cand_logits" not in payload:
            raise ValueError("Both ref_logits and cand_logits must be provided together")
        ref_l = _validate_logit_matrix("ref_logits", payload["ref_logits"])
        cand_l = _validate_logit_matrix("cand_logits", payload["cand_logits"])
        if len(ref_l) != n_pos:
            raise ValueError(f"ref_logits length ({len(ref_l)}) does not match n_positions ({n_pos})")
        if len(cand_l) != n_pos:
            raise ValueError(f"cand_logits length ({len(cand_l)}) does not match n_positions ({n_pos})")
        mean_kld, max_kld, top1, max_abs_diff = compute_logits_metrics(ref_l, cand_l)
        signed_zero_mismatch = _matrix_has_signed_zero_mismatch(ref_l, cand_l)
    else:
        # Summary-metric mode: validate provided summary fields strictly
        if payload.get("mean_kld") is not None:
            mean_kld = _check_finite("mean_kld", payload["mean_kld"])
            if mean_kld < 0.0:
                raise ValueError(f"mean_kld cannot be negative: {mean_kld}")
        if payload.get("top1_agreement") is not None:
            top1 = _check_finite("top1_agreement", payload["top1_agreement"])
            if not (0.0 <= top1 <= 1.0):
                raise ValueError(f"top1_agreement must be in [0, 1]: {top1}")
        if payload.get("max_abs_diff") is not None:
            max_abs_diff = _check_finite("max_abs_diff", payload["max_abs_diff"])
            if max_abs_diff < 0.0:
                raise ValueError(f"max_abs_diff cannot be negative: {max_abs_diff}")

    # Strict token-ID exact match check
    if "ref_token_ids" in payload or "cand_token_ids" in payload:
        if "ref_token_ids" not in payload or "cand_token_ids" not in payload:
            raise ValueError("Both ref_token_ids and cand_token_ids must be provided together")
        r_ids = payload["ref_token_ids"]
        c_ids = payload["cand_token_ids"]
        if not isinstance(r_ids, list) or not isinstance(c_ids, list) or len(r_ids) == 0:
            raise ValueError("ref_token_ids and cand_token_ids must be non-empty lists of integers")
        if len(r_ids) != len(c_ids):
            raise ValueError(f"Token ID length mismatch: {len(r_ids)} vs {len(c_ids)}")
        if len(r_ids) != n_pos:
            raise ValueError(f"Token ID length ({len(r_ids)}) does not match n_positions ({n_pos})")
        for idx, (a, b) in enumerate(zip(r_ids, c_ids)):
            if isinstance(a, bool) or not isinstance(a, int):
                raise ValueError(f"ref_token_ids[{idx}] must be an integer (got {a!r})")
            if isinstance(b, bool) or not isinstance(b, int):
                raise ValueError(f"cand_token_ids[{idx}] must be an integer (got {b!r})")
        token_match = all(a == b for a, b in zip(r_ids, c_ids))

    # Batch-invariance B1 vs B4/B8 check (fail-closed on partial inputs)
    has_b1 = "b1_logits" in payload
    has_b4 = "b4_logits" in payload
    has_b8 = "b8_logits" in payload
    if has_b1 or has_b4 or has_b8:
        if not has_b1 or payload["b1_logits"] is None:
            raise ValueError("b4_logits/b8_logits provided without valid b1_logits (fail-closed)")
        b1_l = _validate_logit_matrix("b1_logits", payload["b1_logits"])
        diffs: list[float] = []
        for width_key in ("b4_logits", "b8_logits"):
            if width_key in payload:
                if payload[width_key] is None:
                    raise ValueError(f"{width_key} cannot be null when present")
                other_l = _validate_logit_matrix(width_key, payload[width_key])
                diffs.append(compute_batch_invariance_diff(b1_l, other_l, width_key))
                if _matrix_has_signed_zero_mismatch(b1_l, other_l):
                    batch_signed_zero_mismatch = True
        if not diffs:
            raise ValueError("b1_logits provided without b4_logits or b8_logits (fail-closed)")
        batch_inv_diff = max(diffs)
    elif payload.get("batch_invariance_max_abs_diff") is not None:
        batch_inv_diff = _check_finite("batch_invariance_max_abs_diff", payload["batch_invariance_max_abs_diff"])
        if batch_inv_diff < 0.0:
            raise ValueError(f"batch_invariance_max_abs_diff cannot be negative: {batch_inv_diff}")

    # Require at least one real measurement (never silently pass empty/no-op payload)
    if mean_kld is None and top1 is None and max_abs_diff is None and token_match is None and batch_inv_diff is None:
        raise ValueError("No logits, token IDs, or summary exactness metrics provided (fail-closed)")

    # Enforce allow_lossy_as_default policy from gates.yaml
    payload_speed_mode = payload.get("speed_mode")
    payload_lossy = payload.get("lossy")
    payload_is_default = payload.get("is_default_serving")
    requests_lossy = (payload_lossy is True) or (
        isinstance(payload_speed_mode, str) and payload_speed_mode.strip().lower() == "fast"
    )
    if not eff_allow_lossy:
        if mode == "exact" and requests_lossy and norm_serving_mode != "fast":
            failures.append(
                "Exact/default mode rejects lossy/fast candidate (allow_lossy_as_default=false); "
                "pass --mode fast for opt-in fast-mode evaluation"
            )
        if mode == "kld" and (payload_is_default is True or norm_serving_mode in ("default", "exact")):
            failures.append(
                "Lossy KLD mode cannot approve default serving (allow_lossy_as_default=false); "
                "require opt-in --mode fast"
            )

    # Genuine reference-vs-candidate bit-exact proof check
    any_signed_zero_mismatch = signed_zero_mismatch or batch_signed_zero_mismatch
    has_exact_proof = has_logits or (token_match is not None) or (max_abs_diff is not None)
    exact_checks_ok = (
        has_exact_proof
        and not any_signed_zero_mismatch
        and (token_match is not False)
        and (max_abs_diff is None or max_abs_diff == 0.0)
        and (mean_kld is None or mean_kld == 0.0)
        and (top1 is None or top1 == 1.0)
        and (batch_inv_diff is None or batch_inv_diff <= eff_max_batch_inv)
    )
    exact_match = bool(exact_checks_ok)
    bit_identical = bool(exact_checks_ok and (batch_inv_diff is None or batch_inv_diff == 0.0))

    if mode == "exact":
        if not has_exact_proof:
            failures.append(
                "Exact mode requires genuine bit-exact proof (ref_logits+cand_logits, "
                "ref_token_ids+cand_token_ids, or max_abs_diff); top1_agreement or batch invariance alone is insufficient"
            )
        if signed_zero_mismatch:
            failures.append(
                "Exact mode requires IEEE-754 signed-zero parity (-0.0 vs +0.0 mismatch detected in ref/cand logits; OPT-16)"
            )
        if batch_signed_zero_mismatch:
            failures.append(
                "Batch invariance failed: IEEE-754 signed-zero parity (-0.0 vs +0.0 mismatch between B1 and B4/B8; OPT-16)"
            )
        if token_match is False:
            failures.append("Exact token-ID match failed")
        if max_abs_diff is not None and max_abs_diff > 0.0:
            failures.append(f"Exact mode requires max_abs_diff == 0.0 (got {max_abs_diff:.3e})")
        if mean_kld is not None and mean_kld > 0.0:
            failures.append(f"Exact mode requires mean_kld == 0.0 (got {mean_kld:.3e})")
        if top1 is not None and top1 < 1.0:
            failures.append(f"Exact mode requires top1_agreement == 1.0 (got {top1:.4f})")
        if batch_inv_diff is None:
            if not allow_single_batch:
                failures.append(
                    "Exact mode requires batch-invariance evidence (b1_logits+b4_logits/b8_logits or "
                    "batch_invariance_max_abs_diff) unless --allow-single-batch is explicitly passed"
                )
        elif batch_inv_diff > eff_max_batch_inv:
            failures.append(
                f"Batch invariance failed: B1 vs B4/B8 max_abs_diff={batch_inv_diff:.3e} > {eff_max_batch_inv:.3e}"
            )
        if eff_exact_bit and not bit_identical and not failures:
            failures.append("Exact mode requires bit_identical == true")
    else:
        # KLD gate mode
        if n_pos < eff_min_pos:
            failures.append(f"Insufficient evaluation positions: {n_pos} < required {eff_min_pos}")
        if mean_kld is None:
            failures.append("KLD mode requires mean_kld (from logits or summary)")
        elif mean_kld >= eff_max_kld:
            failures.append(f"mean_kld {mean_kld:.6e} >= threshold {eff_max_kld:.6e}")
        if top1 is None:
            failures.append("KLD mode requires top1_agreement (from logits or summary)")
        elif top1 < eff_min_top1:
            failures.append(f"top1_agreement {top1:.4f} < threshold {eff_min_top1:.4f}")
        if batch_inv_diff is not None and batch_inv_diff > eff_max_batch_inv:
            failures.append(
                f"Batch invariance failed: B1 vs B4/B8 max_abs_diff={batch_inv_diff:.3e} > {eff_max_batch_inv:.3e}"
            )

    return KLDGateReport(
        passed=(len(failures) == 0),
        mode=mode,
        n_positions=n_pos,
        exact_match=exact_match,
        bit_identical=bit_identical,
        mean_kld=mean_kld,
        max_kld=max_kld,
        top1_agreement=top1,
        max_abs_diff=max_abs_diff,
        token_id_exact_match=token_match,
        batch_invariance_max_abs_diff=batch_inv_diff,
        failures=failures,
    )


def run_self_test() -> int:
    # Build deterministic 224-position reference logits
    ref_224 = [[3.0 + (i % 5) * 0.1, 1.0, -0.5, 0.2] for i in range(224)]
    ids_224 = [0] * 224

    # 1. Exact self-control must PASS with KLD == 0.0, exact_match/bit_identical == True, batch_inv == 0.0
    rep_exact = verify_kld_payload({
        "mode": "exact",
        "n_positions": 224,
        "ref_logits": ref_224,
        "cand_logits": ref_224,
        "ref_token_ids": ids_224,
        "cand_token_ids": ids_224,
        "b1_logits": ref_224[:8],
        "b4_logits": ref_224[:8],
        "b8_logits": ref_224[:8],
    })
    assert (
        rep_exact.passed
        and rep_exact.exact_match
        and rep_exact.bit_identical
        and rep_exact.mean_kld == 0.0
        and rep_exact.batch_invariance_max_abs_diff == 0.0
    )

    # 2. Planted small noise within KLD < 5e-4 and top-1 == 1.0 passes KLD gate (not bit_identical)
    tiny_cand = [[r[0] + 0.005, r[1] - 0.002, r[2], r[3]] for r in ref_224]
    rep_kld_ok = verify_kld_payload({
        "mode": "kld",
        "n_positions": 224,
        "ref_logits": ref_224,
        "cand_logits": tiny_cand,
    })
    assert rep_kld_ok.passed and not rep_kld_ok.bit_identical and rep_kld_ok.mean_kld is not None and rep_kld_ok.mean_kld < 5e-4

    # 3. Planted KLD drift > 5e-4 must FAIL
    drift_cand = [[r[0] - 0.6, r[1] + 0.4, r[2], r[3]] for r in ref_224]
    rep_drift = verify_kld_payload({
        "mode": "kld",
        "n_positions": 224,
        "ref_logits": ref_224,
        "cand_logits": drift_cand,
    })
    assert not rep_drift.passed and any("mean_kld" in f for f in rep_drift.failures)

    # 4. Planted B1 vs B8 batch-invariance break must FAIL
    b8_bad = [list(r) for r in ref_224[:8]]
    b8_bad[3][0] += 0.001
    rep_binv = verify_kld_payload({
        "mode": "exact",
        "n_positions": 8,
        "ref_logits": ref_224[:8],
        "cand_logits": ref_224[:8],
        "b1_logits": ref_224[:8],
        "b8_logits": b8_bad,
    })
    assert not rep_binv.passed and any("Batch invariance" in f for f in rep_binv.failures)

    # 5. Exact mode without batch-invariance evidence, with -0.0 vs +0.0, top1 alone, or lossy candidate must FAIL
    rep_no_binv = verify_kld_payload({
        "mode": "exact",
        "n_positions": 8,
        "ref_logits": ref_224[:8],
        "cand_logits": ref_224[:8],
    })
    assert not rep_no_binv.passed and any("batch-invariance" in f for f in rep_no_binv.failures)
    rep_single_ok = verify_kld_payload(
        {"mode": "exact", "n_positions": 8, "ref_logits": ref_224[:8], "cand_logits": ref_224[:8]},
        allow_single_batch=True,
    )
    assert rep_single_ok.passed and rep_single_ok.bit_identical

    rep_negzero = verify_kld_payload(
        {"mode": "exact", "n_positions": 1, "ref_logits": [[-0.0, 1.0]], "cand_logits": [[0.0, 1.0]]},
        allow_single_batch=True,
    )
    assert not rep_negzero.passed and not rep_negzero.bit_identical and any("signed-zero" in f for f in rep_negzero.failures)

    rep_top1_only = verify_kld_payload({"mode": "exact", "n_positions": 8, "top1_agreement": 1.0})
    assert not rep_top1_only.passed and not rep_top1_only.bit_identical

    rep_lossy_exact = verify_kld_payload({
        "mode": "exact",
        "n_positions": 8,
        "ref_logits": ref_224[:8],
        "cand_logits": ref_224[:8],
        "b1_logits": ref_224[:8],
        "b8_logits": ref_224[:8],
        "speed_mode": "fast",
    })
    assert not rep_lossy_exact.passed and any("allow_lossy_as_default" in f for f in rep_lossy_exact.failures)

    # 6. Planted NaN, non-dict root, null logits, partial b8_logits, float token IDs, n_positions==0, missing schema/gates fail-closed
    nan_cand = [list(r) for r in ref_224]
    nan_cand[10][1] = float("nan")
    for bad_fn in (
        lambda: verify_kld_payload(None),  # type: ignore[arg-type]
        lambda: verify_kld_payload([]),  # type: ignore[arg-type]
        lambda: verify_kld_payload({"mode": "kld", "n_positions": 224, "ref_logits": ref_224, "cand_logits": nan_cand}),
        lambda: verify_kld_payload({"mode": "kld", "n_positions": 8, "ref_logits": None, "cand_logits": None, "mean_kld": 0.0, "top1_agreement": 1.0}),
        lambda: verify_kld_payload({"mode": "exact", "n_positions": 1, "ref_token_ids": [1.9], "cand_token_ids": [1.1]}),
        lambda: verify_kld_payload({"mode": "exact", "n_positions": 1, "max_abs_diff": 0.0, "b8_logits": [[1.0, 2.0]]}),
        lambda: verify_kld_payload({"mode": "kld", "n_positions": 224, "mean_kld": 0.0, "top1_agreement": 1.0}, max_mean_kld=float("nan")),
        lambda: verify_kld_payload({"mode": "exact", "n_positions": 0}),
    ):
        try:
            bad_fn()
        except ValueError:
            pass
        else:
            raise AssertionError("Expected ValueError on planted fail-closed fault")

    for missing_fn in (
        lambda: verify_kld_payload(
            {"mode": "exact", "n_positions": 8, "ref_logits": ref_224[:8], "cand_logits": ref_224[:8]},
            schema_path=Path("/nonexistent/kld_report.schema.json"),
        ),
        lambda: verify_kld_payload(
            {"mode": "exact", "n_positions": 8, "ref_logits": ref_224[:8], "cand_logits": ref_224[:8]},
            gates_path=Path("/nonexistent/gates.yaml"),
        ),
    ):
        try:
            missing_fn()
        except FileNotFoundError:
            pass
        else:
            raise AssertionError("Expected FileNotFoundError on missing schema or gates.yaml")

    print("verify_kld.py --self-test: PASS (6/6 checks, planted faults caught)")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Optifer v2 fail-closed exactness & KLD gate")
    p.add_argument("input_json", nargs="?", help="Path to KLD / exactness JSON payload")
    p.add_argument("--self-test", action="store_true", help="Run built-in planted-error self-tests")
    p.add_argument("--json", action="store_true", help="Output JSON report")
    p.add_argument("--schema", type=Path, default=None, help="Override schema path")
    p.add_argument("--gates", type=Path, default=None, help="Override reference/gates.yaml path")
    p.add_argument("--mode", choices=["default", "exact", "fast"], default=None, help="Serving mode context (pass --mode fast for opt-in lossy candidates)")
    p.add_argument("--allow-single-batch", action="store_true", help="Allow exact mode without B1 vs B4/B8 batch-invariance evidence")
    p.add_argument("--max-kld", type=float, default=None)
    p.add_argument("--min-top1", type=float, default=None)
    p.add_argument("--min-positions", type=int, default=None)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.self_test:
        return run_self_test()
    if not args.input_json:
        print("ERROR: Provide input_json or --self-test", file=sys.stderr)
        return 2
    try:
        payload = json.loads(Path(args.input_json).read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("Input JSON root must be an object")
        rep = verify_kld_payload(
            payload,
            schema_path=args.schema,
            gates_path=args.gates,
            max_mean_kld=args.max_kld,
            min_top1_agreement=args.min_top1,
            min_positions=args.min_positions,
            serving_mode=args.mode,
            allow_single_batch=args.allow_single_batch,
        )
    except (FileNotFoundError, ValueError, json.JSONDecodeError) as exc:
        print(f"ERROR (fail-closed): {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(rep.to_dict(), indent=2))
    else:
        status = "PASS" if rep.passed else "FAIL"
        print(
            f"[{status}] mode={rep.mode} n={rep.n_positions} exact_match={rep.exact_match} "
            f"bit_identical={rep.bit_identical} mean_kld={rep.mean_kld} "
            f"top1={rep.top1_agreement} max_abs_diff={rep.max_abs_diff} "
            f"batch_inv={rep.batch_invariance_max_abs_diff}"
        )
        for f in rep.failures:
            print(f"  FAIL: {f}")
    return 0 if rep.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
