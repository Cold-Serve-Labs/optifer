#!/usr/bin/env python3
"""Fail-closed paired ABBA / ctl-cand-ctl A/B verifier for Cold-Serve Optifer v2.

Copyright (c) 2026 Cold-Serve Labs
Licensed under the Apache License, Version 2.0 (Apache-2.0).

Zero external dependencies (Python 3.10+ stdlib only).

Enforces:
- Mandatory schema presence (`scripts/schemas/ab_run.schema.json`) and schema type/enum validation
- Programmatic threshold loading from `reference/gates.yaml` (`ab_gate`) — fail-closed if missing/malformed
- Warm-up pair 1 drop (`drop_warmup_pairs=1`) and minimum scored pairs (`>= 9` by default)
- Paired Student-t 95% CI excluding zero AND `|d| / SE >= 2.0` (with signed zero-variance handling)
- Welch two-sample t-statistic cross-check
- Thermal abort (`< 95.0 C`) across ALL pairs including warm-up, thermal drift (`<= 5.0 C`), and clock drift (`<= 5.0%`, rejecting `<= 0` MHz clocks)
- Shingle n-gram repetition-loop detector across arm outputs
- Undeclared environment / arm-contamination check (rejecting one-sided arm env payloads fail-closed)
- Strict fail-closed rejection of NaN, Inf, non-string metric_name, or empty inputs
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

DEFAULT_SCHEMA_PATH = Path(__file__).resolve().parent / "schemas" / "ab_run.schema.json"
DEFAULT_GATES_PATH = Path(__file__).resolve().parent.parent / "reference" / "gates.yaml"

_REQUIRED_GATE_KEYS: tuple[str, ...] = (
    "drop_warmup_pairs",
    "min_scored_pairs",
    "ci_level",
    "min_abs_d_over_se",
    "require_ci_excludes_zero",
    "max_temp_drift_c",
    "temp_abort_c",
    "max_clock_drift_pct",
    "shingle_n",
    "max_shingle_repeat_ratio",
)

# Two-sided 95% Student-t critical values (alpha = 0.05) for df = 1..30, plus asymptotic formula for df > 30
_T_CRIT_95: dict[int, float] = {
    1: 12.7062, 2: 4.3027, 3: 3.1824, 4: 2.7764, 5: 2.5706,
    6: 2.4469, 7: 2.3646, 8: 2.3060, 9: 2.2622, 10: 2.2281,
    11: 2.2010, 12: 2.1788, 13: 2.1604, 14: 2.1448, 15: 2.1314,
    16: 2.1199, 17: 2.1098, 18: 2.1009, 19: 2.0930, 20: 2.0860,
    21: 2.0796, 22: 2.0739, 23: 2.0687, 24: 2.0639, 25: 2.0595,
    26: 2.0555, 27: 2.0518, 28: 2.0484, 29: 2.0452, 30: 2.0423,
}


def t_critical_95(df: int) -> float:
    """Return two-sided 95% Student-t critical value for integer df >= 1."""
    if df < 1:
        raise ValueError(f"df must be >= 1 (got {df})")
    if df in _T_CRIT_95:
        return _T_CRIT_95[df]
    # Cornish-Fisher expansion around z = 1.959963984540054 for df > 30 (accurate < 1e-4)
    z = 1.959963984540054
    z3 = z**3
    z5 = z**5
    return z + (z3 + z) / (4.0 * df) + (5.0 * z5 + 16.0 * z3 + 3.0 * z) / (96.0 * df * df)


def _check_finite(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number (got {value!r})")
    f = float(value)
    if not math.isfinite(f):
        raise ValueError(f"{name} must be finite (got {value!r})")
    return f


def _check_int(name: str, value: Any, *, min_val: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer (got {value!r})")
    if min_val is not None and value < min_val:
        raise ValueError(f"{name} must be >= {min_val} (got {value})")
    return value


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


def _validate_value_schema(name: str, val: Any, spec: dict[str, Any]) -> None:
    expected = spec.get("type")
    if expected is not None:
        allowed = [expected] if isinstance(expected, str) else list(expected)
        if not any(_matches_json_type(val, t) for t in allowed):
            raise ValueError(f"Field {name!r} failed schema type check (expected {allowed}, got {type(val).__name__})")
    if "enum" in spec and val not in spec["enum"]:
        raise ValueError(f"Field {name!r} value {val!r} not in allowed enum {spec['enum']}")
    if isinstance(val, str) and "minLength" in spec and len(val) < int(spec["minLength"]):
        raise ValueError(f"Field {name!r} length {len(val)} < minLength {spec['minLength']}")
    if isinstance(val, list):
        if "minItems" in spec and len(val) < int(spec["minItems"]):
            raise ValueError(f"Field {name!r} length {len(val)} < minItems {spec['minItems']}")
        item_spec = spec.get("items")
        if isinstance(item_spec, dict):
            for idx, elem in enumerate(val):
                _validate_value_schema(f"{name}[{idx}]", elem, item_spec)
                if isinstance(elem, dict) and "required" in item_spec:
                    for rk in item_spec["required"]:
                        if rk not in elem:
                            raise ValueError(f"Field '{name}[{idx}]' missing required key {rk!r}")
                if isinstance(elem, dict) and isinstance(item_spec.get("properties"), dict):
                    for pk, pspec in item_spec["properties"].items():
                        if pk in elem and isinstance(pspec, dict):
                            _validate_value_schema(f"{name}[{idx}].{pk}", elem[pk], pspec)


_UNSET: Any = object()


def load_schema_fail_closed(
    schema_path: Path | None = None,
    payload: Any = _UNSET,
) -> dict[str, Any]:
    """Load JSON schema fail-closed and, when payload is supplied, validate required keys and field types."""
    path = schema_path or DEFAULT_SCHEMA_PATH
    if not path.is_file():
        raise FileNotFoundError(f"Required schema missing (fail-closed): {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or "required" not in data:
        raise ValueError(f"Invalid JSON schema at {path}")
    if payload is not _UNSET:
        if not isinstance(payload, dict):
            raise ValueError("Input JSON root must be an object")
        for req_key in data["required"]:
            if req_key not in payload:
                raise ValueError(f"Missing required field {req_key!r} per {data.get('title', 'schema')}")
        props = data.get("properties")
        if isinstance(props, dict):
            for key, spec in props.items():
                if key in payload and isinstance(spec, dict):
                    # Allow explicit null for optional arm env dicts here; one-sided check handles them strictly below
                    if key in ("arm_ctl_env", "arm_cand_env", "declared_diff") and payload[key] is None:
                        continue
                    _validate_value_schema(key, payload[key], spec)
    return data


def detect_shingle_loops(text: str, *, n: int = 5, max_repeat_ratio: float = 0.25) -> tuple[bool, float]:
    """Detect degenerate repetition loops via word-level n-gram shingle repeat ratio.

    Returns `(has_loop, repeat_ratio)` where `repeat_ratio = 1 - unique_shingles / total_shingles`.
    """
    if n < 2:
        raise ValueError(f"shingle n must be >= 2 (got {n})")
    tokens = re.findall(r"\S+", text.lower())
    if len(tokens) < n + 4:
        return False, 0.0
    shingles = [tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]
    total = len(shingles)
    unique = len(set(shingles))
    repeat_ratio = 1.0 - (unique / float(total))
    return (repeat_ratio > max_repeat_ratio), repeat_ratio


@dataclass
class ABReport:
    passed: bool
    verdict: str  # "PASS_WIN" | "FAIL_NULL" | "FAIL_REGRESSION" | "FAIL_GATE"
    metric_name: str
    direction: str
    order: str
    total_pairs: int
    dropped_warmup_pairs: int
    scored_pairs: int
    ctl_mean: float
    cand_mean: float
    mean_gain: float  # positive = improvement according to direction
    pct_gain: float
    sd_gain: float
    se_gain: float
    d_over_se: float
    ci95_low: float
    ci95_high: float
    welch_t: float
    wins: int
    losses: int
    ties: int
    max_temp_c: float | None
    temp_drift_c: float | None
    clock_drift_pct: float | None
    max_shingle_repeat_ratio: float
    failures: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def verify_ab_run(
    payload: dict[str, Any],
    *,
    schema_path: Path | None = None,
    gates_path: Path | None = None,
    drop_warmup_pairs: int | None = None,
    min_scored_pairs: int | None = None,
    min_d_over_se: float | None = None,
    require_ci_excludes_zero: bool | None = None,
    max_temp_drift_c: float | None = None,
    temp_abort_c: float | None = None,
    max_clock_drift_pct: float | None = None,
    shingle_n: int | None = None,
    max_shingle_repeat_ratio: float | None = None,
) -> ABReport:
    """Validate and statistically analyze a paired ABBA / ctl-cand-ctl benchmark payload."""
    if not isinstance(payload, dict):
        raise ValueError("Input JSON root must be an object")
    gate_cfg = load_gates_section_fail_closed("ab_gate", gates_path)

    ci_level = _check_finite("ci_level", gate_cfg["ci_level"])
    if abs(ci_level - 0.95) > 1e-9:
        raise ValueError(f"Unsupported ci_level {ci_level} in gates.yaml (only 0.95 is supported)")

    eff_drop_warmup = _check_int(
        "drop_warmup_pairs",
        gate_cfg["drop_warmup_pairs"] if drop_warmup_pairs is None else drop_warmup_pairs,
        min_val=0,
    )
    eff_min_scored = _check_int(
        "min_scored_pairs",
        gate_cfg["min_scored_pairs"] if min_scored_pairs is None else min_scored_pairs,
        min_val=2,
    )
    eff_min_d_over_se = _check_finite(
        "min_d_over_se",
        gate_cfg["min_abs_d_over_se"] if min_d_over_se is None else min_d_over_se,
    )
    if eff_min_d_over_se < 0.0:
        raise ValueError(f"min_d_over_se must be >= 0.0 (got {eff_min_d_over_se})")

    eff_require_ci = (
        gate_cfg["require_ci_excludes_zero"]
        if require_ci_excludes_zero is None
        else require_ci_excludes_zero
    )
    if not isinstance(eff_require_ci, bool):
        raise ValueError(f"require_ci_excludes_zero must be a boolean (got {eff_require_ci!r})")

    eff_max_temp_drift = _check_finite(
        "max_temp_drift_c",
        gate_cfg["max_temp_drift_c"] if max_temp_drift_c is None else max_temp_drift_c,
    )
    if eff_max_temp_drift < 0.0:
        raise ValueError(f"max_temp_drift_c must be >= 0.0 (got {eff_max_temp_drift})")

    eff_temp_abort = _check_finite(
        "temp_abort_c",
        gate_cfg["temp_abort_c"] if temp_abort_c is None else temp_abort_c,
    )
    if eff_temp_abort <= 0.0:
        raise ValueError(f"temp_abort_c must be > 0.0 (got {eff_temp_abort})")

    eff_max_clk_drift = _check_finite(
        "max_clock_drift_pct",
        gate_cfg["max_clock_drift_pct"] if max_clock_drift_pct is None else max_clock_drift_pct,
    )
    if eff_max_clk_drift < 0.0:
        raise ValueError(f"max_clock_drift_pct must be >= 0.0 (got {eff_max_clk_drift})")

    eff_shingle_n = _check_int(
        "shingle_n",
        gate_cfg["shingle_n"] if shingle_n is None else shingle_n,
        min_val=2,
    )
    eff_max_shingle = _check_finite(
        "max_shingle_repeat_ratio",
        gate_cfg["max_shingle_repeat_ratio"] if max_shingle_repeat_ratio is None else max_shingle_repeat_ratio,
    )
    if not (0.0 <= eff_max_shingle <= 1.0):
        raise ValueError(f"max_shingle_repeat_ratio must be in [0.0, 1.0] (got {eff_max_shingle})")

    load_schema_fail_closed(schema_path, payload=payload)

    raw_metric = payload["metric_name"]
    if not isinstance(raw_metric, str) or not raw_metric.strip():
        raise ValueError(f"metric_name must be a non-empty string (got {raw_metric!r})")
    metric_name = raw_metric.strip()

    raw_direction = payload["direction"]
    if not isinstance(raw_direction, str):
        raise ValueError(f"direction must be a string (got {raw_direction!r})")
    direction = raw_direction.strip()
    if direction not in ("lower_is_better", "higher_is_better"):
        raise ValueError(f"Invalid direction {direction!r}")

    raw_order = payload["order"]
    if not isinstance(raw_order, str):
        raise ValueError(f"order must be a string (got {raw_order!r})")
    order = raw_order.strip()
    if order not in ("ABBA", "BAAB", "ctl-cand-ctl", "interleaved"):
        raise ValueError(f"Invalid order {order!r}")

    pairs = payload["pairs"]
    if not isinstance(pairs, list) or len(pairs) == 0:
        raise ValueError("pairs must be a non-empty list")

    # Validate ALL pairs (including warm-up) for finiteness and positive clocks so faults never hide in pair 0
    ctl_all: list[float] = []
    cand_all: list[float] = []
    all_temps_including_warmup: list[float] = []
    for idx, p in enumerate(pairs):
        if not isinstance(p, dict) or "ctl" not in p or "cand" not in p:
            raise ValueError(f"Pair {idx} must be an object with 'ctl' and 'cand'")
        ctl_all.append(_check_finite(f"pairs[{idx}].ctl", p["ctl"]))
        cand_all.append(_check_finite(f"pairs[{idx}].cand", p["cand"]))
        for t_key in ("ctl_temp_c", "cand_temp_c"):
            if t_key in p and p[t_key] is not None:
                all_temps_including_warmup.append(_check_finite(f"pairs[{idx}].{t_key}", p[t_key]))
        for clk_key in ("ctl_clock_mhz", "cand_clock_mhz"):
            if clk_key in p and p[clk_key] is not None:
                clk_val = _check_finite(f"pairs[{idx}].{clk_key}", p[clk_key])
                if clk_val <= 0.0:
                    raise ValueError(f"pairs[{idx}].{clk_key} must be > 0 MHz (got {clk_val})")

    scored_raw = pairs[eff_drop_warmup:]
    n = len(scored_raw)
    if n < 2:
        raise ValueError(
            f"Too few scored pairs after dropping {eff_drop_warmup} warm-up pair(s): got {n} (need >= {max(2, eff_min_scored)})"
        )

    failures: list[str] = []
    warnings: list[str] = []

    if n < eff_min_scored:
        failures.append(
            f"Insufficient scored pairs: {n} < required {eff_min_scored} (after dropping {eff_drop_warmup} warm-up)"
        )

    # Check declared arm environment parity (fail-closed on one-sided arm env or invalid declared_diff)
    ctl_env = payload.get("arm_ctl_env")
    cand_env = payload.get("arm_cand_env")
    raw_declared = payload.get("declared_diff")
    if raw_declared is not None:
        if not isinstance(raw_declared, list) or any(not isinstance(x, str) for x in raw_declared):
            raise ValueError("declared_diff must be a list of strings")
    declared = set(raw_declared or [])

    if (ctl_env is not None) != (cand_env is not None):
        raise ValueError(
            "One-sided arm environment rejected (fail-closed): both arm_ctl_env and arm_cand_env must be provided together"
        )
    if ctl_env is not None and cand_env is not None:
        if not isinstance(ctl_env, dict) or not isinstance(cand_env, dict):
            raise ValueError("arm_ctl_env and arm_cand_env must be JSON objects")
        all_keys = set(ctl_env.keys()) | set(cand_env.keys())
        undeclared = [k for k in sorted(all_keys) if ctl_env.get(k) != cand_env.get(k) and k not in declared]
        if undeclared:
            failures.append(f"Arm contamination: undeclared env/config differences in {undeclared}")

    ctl_vals = [float(p["ctl"]) for p in scored_raw]
    cand_vals = [float(p["cand"]) for p in scored_raw]

    # Positive gain = candidate is better than control
    if direction == "lower_is_better":
        gains = [c - x for c, x in zip(ctl_vals, cand_vals)]
    else:
        gains = [x - c for c, x in zip(ctl_vals, cand_vals)]

    ctl_mean = sum(ctl_vals) / n
    cand_mean = sum(cand_vals) / n
    mean_gain = sum(gains) / n
    pct_gain = (mean_gain / abs(ctl_mean) * 100.0) if ctl_mean != 0.0 else 0.0

    var_gain = sum((g - mean_gain) ** 2 for g in gains) / float(n - 1)
    sd_gain = math.sqrt(var_gain)
    se_gain = sd_gain / math.sqrt(float(n))
    t_crit = t_critical_95(n - 1)
    half_width = t_crit * se_gain
    ci_low = mean_gain - half_width
    ci_high = mean_gain + half_width

    if se_gain == 0.0:
        d_over_se = math.copysign(float("inf"), mean_gain) if mean_gain != 0.0 else 0.0
    else:
        d_over_se = mean_gain / se_gain

    # Welch two-sample t cross-check
    var_ctl = sum((v - ctl_mean) ** 2 for v in ctl_vals) / float(n - 1)
    var_cand = sum((v - cand_mean) ** 2 for v in cand_vals) / float(n - 1)
    welch_denom = math.sqrt((var_ctl / n) + (var_cand / n))
    if welch_denom > 0.0:
        welch_t = mean_gain / welch_denom
    elif mean_gain != 0.0:
        welch_t = math.copysign(999999.0, mean_gain)
    else:
        welch_t = 0.0

    wins = sum(1 for g in gains if g > 0.0)
    losses = sum(1 for g in gains if g < 0.0)
    ties = sum(1 for g in gains if g == 0.0)

    # Thermal checks: abort across ALL pairs (including warm-up pair 0); drift across scored pairs
    max_temp_c = max(all_temps_including_warmup) if all_temps_including_warmup else None
    temp_drift_c: float | None = None
    if max_temp_c is not None and max_temp_c >= eff_temp_abort:
        failures.append(f"Thermal abort exceeded: peak {max_temp_c:.1f} C >= {eff_temp_abort:.1f} C")

    ctl_temps = [float(p["ctl_temp_c"]) for p in scored_raw if p.get("ctl_temp_c") is not None]
    cand_temps = [float(p["cand_temp_c"]) for p in scored_raw if p.get("cand_temp_c") is not None]
    if ctl_temps and cand_temps:
        temp_drift_c = abs((sum(cand_temps) / len(cand_temps)) - (sum(ctl_temps) / len(ctl_temps)))
        if temp_drift_c > eff_max_temp_drift:
            failures.append(f"Thermal drift between arms: {temp_drift_c:.2f} C > {eff_max_temp_drift:.2f} C")

    # Clock drift checks (all clocks already validated > 0 MHz above)
    ctl_clks = [float(p["ctl_clock_mhz"]) for p in scored_raw if p.get("ctl_clock_mhz") is not None]
    cand_clks = [float(p["cand_clock_mhz"]) for p in scored_raw if p.get("cand_clock_mhz") is not None]
    clock_drift_pct: float | None = None
    if ctl_clks and cand_clks:
        c_mean = sum(ctl_clks) / len(ctl_clks)
        x_mean = sum(cand_clks) / len(cand_clks)
        clock_drift_pct = abs(x_mean - c_mean) / c_mean * 100.0
        if clock_drift_pct > eff_max_clk_drift:
            failures.append(f"Clock drift between arms: {clock_drift_pct:.2f}% > {eff_max_clk_drift:.2f}%")

    # Shingle repetition-loop detector
    max_repeat = 0.0
    for idx, p in enumerate(scored_raw):
        for arm_key in ("ctl_text", "cand_text"):
            txt = p.get(arm_key)
            if isinstance(txt, str) and txt.strip():
                has_loop, ratio = detect_shingle_loops(txt, n=eff_shingle_n, max_repeat_ratio=eff_max_shingle)
                if ratio > max_repeat:
                    max_repeat = ratio
                if has_loop:
                    failures.append(
                        f"Shingle repetition loop detected in scored pair {idx} ({arm_key}): repeat_ratio={ratio:.3f} > {eff_max_shingle}"
                    )

    # Statistical deploy gate
    ci_excludes_zero = (ci_low > 0.0) or (ci_high < 0.0)
    win_ci_ok = (ci_low > 0.0) if eff_require_ci else (mean_gain > 0.0)
    reg_ci_ok = (ci_high < 0.0) if eff_require_ci else (mean_gain < 0.0)

    if failures:
        passed = False
        verdict = "FAIL_GATE"
    elif win_ci_ok and d_over_se >= eff_min_d_over_se:
        passed = True
        verdict = "PASS_WIN"
    elif reg_ci_ok and abs(d_over_se) >= eff_min_d_over_se:
        passed = False
        verdict = "FAIL_REGRESSION"
        failures.append(f"Statistically significant regression: mean_gain={mean_gain:.4f}, 95% CI=[{ci_low:.4f}, {ci_high:.4f}]")
    else:
        passed = False
        verdict = "FAIL_NULL"
        if eff_require_ci and not ci_excludes_zero:
            failures.append(f"95% CI includes 0: [{ci_low:.4f}, {ci_high:.4f}]")
        if abs(d_over_se) < eff_min_d_over_se:
            failures.append(f"|d|/SE = {abs(d_over_se):.2f} < required {eff_min_d_over_se:.2f}")

    if math.isfinite(d_over_se):
        d_over_se_out = d_over_se
    elif mean_gain > 0.0:
        d_over_se_out = 999999.0
    elif mean_gain < 0.0:
        d_over_se_out = -999999.0
    else:
        d_over_se_out = 0.0

    return ABReport(
        passed=passed,
        verdict=verdict,
        metric_name=metric_name,
        direction=direction,
        order=order,
        total_pairs=len(pairs),
        dropped_warmup_pairs=eff_drop_warmup,
        scored_pairs=n,
        ctl_mean=ctl_mean,
        cand_mean=cand_mean,
        mean_gain=mean_gain,
        pct_gain=pct_gain,
        sd_gain=sd_gain,
        se_gain=se_gain,
        d_over_se=d_over_se_out,
        ci95_low=ci_low,
        ci95_high=ci_high,
        welch_t=welch_t,
        wins=wins,
        losses=losses,
        ties=ties,
        max_temp_c=max_temp_c,
        temp_drift_c=temp_drift_c,
        clock_drift_pct=clock_drift_pct,
        max_shingle_repeat_ratio=max_repeat,
        failures=failures,
        warnings=warnings,
    )


def run_self_test() -> int:
    # 1. Clean 10-pair ABBA win (warm-up pair 0 intentionally noisy & dropped)
    clean_pairs = [{"pair_id": 0, "ctl": 99.0, "cand": 80.0, "ctl_temp_c": 70.0, "cand_temp_c": 70.5}]
    for i in range(1, 11):
        clean_pairs.append({
            "pair_id": i,
            "ctl": 78.8 + (i % 3) * 0.15,
            "cand": 76.1 + (i % 3) * 0.15,
            "ctl_temp_c": 79.0 + (i % 2) * 0.4,
            "cand_temp_c": 79.3 + (i % 2) * 0.4,
            "ctl_clock_mhz": 1700.0,
            "cand_clock_mhz": 1702.0,
            "cand_text": f"The quick brown fox #{i} jumps over a lazy dog with distinct tokens every step in this normal answer.",
        })
    rep_win = verify_ab_run({
        "metric_name": "ms_per_round",
        "direction": "lower_is_better",
        "order": "ABBA",
        "declared_diff": ["OPT_LEVER"],
        "arm_ctl_env": {"OPT_LEVER": "0", "COMMON": "1"},
        "arm_cand_env": {"OPT_LEVER": "1", "COMMON": "1"},
        "pairs": clean_pairs,
    })
    assert rep_win.passed and rep_win.verdict == "PASS_WIN" and rep_win.scored_pairs == 10

    # 2. Zero-variance regression preserves negative sign on d_over_se
    reg_pairs = [{"ctl": 50.0, "cand": 60.0} for _ in range(10)]
    rep_reg = verify_ab_run({
        "metric_name": "ms_per_round",
        "direction": "lower_is_better",
        "order": "ABBA",
        "pairs": reg_pairs,
    })
    assert not rep_reg.passed and rep_reg.verdict == "FAIL_REGRESSION" and rep_reg.d_over_se == -999999.0

    # 3. Null / CI crossing 0 must FAIL
    null_pairs = [{"ctl": 50.0, "cand": 49.0}] + [
        {"ctl": 50.0 + (0.5 if i % 2 else -0.5), "cand": 50.0 + (-0.5 if i % 2 else 0.5)}
        for i in range(9)
    ]
    rep_null = verify_ab_run({
        "metric_name": "tok_s",
        "direction": "higher_is_better",
        "order": "ctl-cand-ctl",
        "pairs": null_pairs,
    })
    assert not rep_null.passed and rep_null.verdict == "FAIL_NULL"

    # 4. Thermal abort (>= 95 C) in warm-up pair 0 AND scored pair must FAIL_GATE
    hot_pairs = [dict(p) for p in clean_pairs]
    hot_pairs[0]["cand_temp_c"] = 98.0
    rep_hot_warmup = verify_ab_run({
        "metric_name": "ms_per_round",
        "direction": "lower_is_better",
        "order": "ABBA",
        "pairs": hot_pairs,
    })
    assert not rep_hot_warmup.passed and rep_hot_warmup.verdict == "FAIL_GATE" and rep_hot_warmup.max_temp_c == 98.0

    # 5. Shingle repetition loop must FAIL_GATE
    loop_pairs = [dict(p) for p in clean_pairs]
    loop_pairs[2]["cand_text"] = ("the model repeats this exact phrase over and over " * 12).strip()
    rep_loop = verify_ab_run({
        "metric_name": "ms_per_round",
        "direction": "lower_is_better",
        "order": "ABBA",
        "pairs": loop_pairs,
    })
    assert not rep_loop.passed and any("Shingle" in f for f in rep_loop.failures)

    # 6. NaN, zero clock, one-sided arm env, null metric_name, missing schema/gates fail-closed
    nan_pairs = [dict(p) for p in clean_pairs]
    nan_pairs[4]["cand"] = float("nan")
    bad_clk_pairs = [dict(p) for p in clean_pairs]
    bad_clk_pairs[2]["ctl_clock_mhz"] = 0.0
    for bad_fn in (
        lambda: verify_ab_run(None),  # type: ignore[arg-type]
        lambda: verify_ab_run([]),  # type: ignore[arg-type]
        lambda: verify_ab_run({"metric_name": "ms", "direction": "lower_is_better", "order": "ABBA", "pairs": nan_pairs}),
        lambda: verify_ab_run({"metric_name": "ms", "direction": "lower_is_better", "order": "ABBA", "pairs": bad_clk_pairs}),
        lambda: verify_ab_run({"metric_name": None, "direction": "lower_is_better", "order": "ABBA", "pairs": clean_pairs}),
        lambda: verify_ab_run({"metric_name": "ms", "direction": "lower_is_better", "order": "ABBA", "arm_ctl_env": {"A": "1"}, "pairs": clean_pairs}),
    ):
        try:
            bad_fn()
        except ValueError:
            pass
        else:
            raise AssertionError("Expected ValueError on planted fail-closed fault")

    for missing_fn in (
        lambda: verify_ab_run(
            {"metric_name": "ms", "direction": "lower_is_better", "order": "ABBA", "pairs": clean_pairs},
            schema_path=Path("/nonexistent/ab_run.schema.json"),
        ),
        lambda: verify_ab_run(
            {"metric_name": "ms", "direction": "lower_is_better", "order": "ABBA", "pairs": clean_pairs},
            gates_path=Path("/nonexistent/gates.yaml"),
        ),
    ):
        try:
            missing_fn()
        except FileNotFoundError:
            pass
        else:
            raise AssertionError("Expected FileNotFoundError on missing schema or gates.yaml")

    print("verify_ab.py --self-test: PASS (6/6 checks)")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Optifer v2 fail-closed paired ABBA verifier")
    p.add_argument("input_json", nargs="?", help="Path to AB run JSON file")
    p.add_argument("--self-test", action="store_true", help="Run built-in fail-closed self-tests")
    p.add_argument("--json", action="store_true", help="Output JSON report")
    p.add_argument("--schema", type=Path, default=None, help="Override schema path")
    p.add_argument("--gates", type=Path, default=None, help="Override reference/gates.yaml path")
    p.add_argument("--drop-warmup", type=int, default=None)
    p.add_argument("--min-pairs", type=int, default=None)
    p.add_argument("--min-d-over-se", type=float, default=None)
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
        rep = verify_ab_run(
            payload,
            schema_path=args.schema,
            gates_path=args.gates,
            drop_warmup_pairs=args.drop_warmup,
            min_scored_pairs=args.min_pairs,
            min_d_over_se=args.min_d_over_se,
        )
    except (FileNotFoundError, ValueError, json.JSONDecodeError) as exc:
        print(f"ERROR (fail-closed): {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(rep.to_dict(), indent=2))
    else:
        print(
            f"[{rep.verdict}] {rep.metric_name} ({rep.direction}, {rep.order}, n={rep.scored_pairs} scored): "
            f"ctl={rep.ctl_mean:.4f} cand={rep.cand_mean:.4f} gain={rep.mean_gain:+.4f} ({rep.pct_gain:+.2f}%) "
            f"95% CI=[{rep.ci95_low:+.4f}, {rep.ci95_high:+.4f}] d/SE={rep.d_over_se:.2f}"
        )
        for fail in rep.failures:
            print(f"  FAIL: {fail}")
    return 0 if rep.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
