#!/usr/bin/env python3
"""Physics roofline calculator for Cold-Serve Optifer v2.

Copyright (c) 2026 Cold-Serve Labs
Licensed under the Apache License, Version 2.0 (Apache-2.0).

Zero external dependencies (Python 3.10+ stdlib only).

Computes single-bus decode and speculative-verify ceilings across:
- Programmatic threshold loading from `reference/gates.yaml` (`roofline_gate`) — fail-closed
- Dense and sparse MoE models (analytical active-expert union across verify rows, bounded override)
- LM head bytes (including speculative drafter double-read)
- FP16 vs Hadamard-rotated scalar KV codecs (turbo4, turbo5, turbo6, q8_0)
- Single-bus speculative verify rounds (DFlash2 / N-row verify)
- Launch-geometry last-round fill efficiency checked against `min_last_round_fill` from `gates.yaml`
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

DEFAULT_GATES_PATH = Path(__file__).resolve().parent.parent / "reference" / "gates.yaml"

_REQUIRED_GATE_KEYS: tuple[str, ...] = (
    "decode_target_bw_efficiency",
    "stretch_target_bw_efficiency",
    "min_last_round_fill",
)

KV_CODEC_BITS_PER_VALUE: dict[str, float] = {
    "fp16": 16.0,
    "bf16": 16.0,
    "q8_0": 8.5,
    "turbo6": 6.125,  # 98 B per 128 values
    "turbo5": 5.125,  # 82 B per 128 values
    "turbo4": 4.125,  # 66 B per 128 values
}

GIB = float(1024**3)


def _require_finite(name: str, val: float, *, min_val: float | None = None, strict_gt: float | None = None) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{name} must be a finite number (got {val!r})")
    f = float(val)
    if not math.isfinite(f):
        raise ValueError(f"{name} must be finite (got {val!r})")
    if min_val is not None and f < min_val:
        raise ValueError(f"{name} must be >= {min_val} (got {f})")
    if strict_gt is not None and f <= strict_gt:
        raise ValueError(f"{name} must be > {strict_gt} (got {f})")
    return f


def _require_int(name: str, val: int, *, min_val: int = 0) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"{name} must be an integer (got {val!r})")
    if val < min_val:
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


def expected_moe_active_experts(n_experts: int, active_k: int, verify_rows: int) -> float:
    """Expected number of distinct experts activated across `verify_rows` tokens under uniform routing.

    Formula: E[union] = E * (1 - ((E - k) / E)^r).
    Real text exhibits routing locality (fewer unique experts than uniform); callers may pass
    an empirical `union_multiplier` override to model real overlap.
    """
    n_experts = _require_int("n_experts", n_experts, min_val=1)
    active_k = _require_int("active_k", active_k, min_val=1)
    verify_rows = _require_int("verify_rows", verify_rows, min_val=1)
    if active_k > n_experts:
        raise ValueError(f"active_k ({active_k}) cannot exceed n_experts ({n_experts})")
    p_not_picked = (n_experts - active_k) / float(n_experts)
    return float(n_experts) * (1.0 - (p_not_picked**verify_rows))


def kv_bytes_per_token(
    n_kv_layers: int,
    n_kv_heads: int,
    head_dim: int,
    codec: str = "fp16",
) -> float:
    """Compute K+V storage bytes per token across full-attention KV layers."""
    n_kv_layers = _require_int("n_kv_layers", n_kv_layers, min_val=0)
    n_kv_heads = _require_int("n_kv_heads", n_kv_heads, min_val=0)
    head_dim = _require_int("head_dim", head_dim, min_val=0)
    codec_key = codec.strip().lower()
    if codec_key not in KV_CODEC_BITS_PER_VALUE:
        raise ValueError(
            f"Unknown kv_codec {codec!r}; expected one of {sorted(KV_CODEC_BITS_PER_VALUE)}"
        )
    bits = KV_CODEC_BITS_PER_VALUE[codec_key]
    return float(n_kv_layers * n_kv_heads * head_dim * 2) * (bits / 8.0)


def launch_last_round_fill(n_workgroups: int, resident_slots: int) -> float:
    """Compute last-round launch-geometry fill efficiency in (0, 1].

    A launch of N workgroups on S resident GPU slots takes ceil(N / S) waves;
    efficiency is N / (ceil(N / S) * S).
    """
    n_workgroups = _require_int("n_workgroups", n_workgroups, min_val=1)
    resident_slots = _require_int("resident_slots", resident_slots, min_val=1)
    rounds = math.ceil(n_workgroups / resident_slots)
    return float(n_workgroups) / float(rounds * resident_slots)


@dataclass
class RooflineResult:
    model_type: str
    dram_bw_gbs: float
    kv_codec: str
    context_tokens: int
    draft_tokens: int
    verify_rows: int
    expected_accept: float
    expected_tokens_per_round: float
    kv_bytes_per_tok: float
    kv_bytes_per_read: float
    target_weight_bytes_per_round: float
    lm_head_bytes_per_round: float
    drafter_bytes_per_round: float
    total_round_bytes: float
    launch_overhead_ms: float
    bytes_floor_ms: float
    round_floor_ms: float
    ceiling_tok_s: float
    decode_target_bw_efficiency: float
    stretch_target_bw_efficiency: float
    target_82pct_ms: float
    target_82pct_tok_s: float
    target_95pct_ms: float
    target_95pct_tok_s: float
    moe_union_multiplier: float
    last_round_fill: float | None
    min_last_round_fill: float
    last_round_fill_ok: bool | None
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_roofline(
    *,
    dram_bw_gbs: float,
    model_type: str = "dense",
    active_weight_gib: float = 0.0,
    shared_weight_gib: float = 0.0,
    lm_head_gib: float = 0.0,
    n_experts: int = 1,
    active_k: int = 1,
    expert_set_1tok_gib: float = 0.0,
    union_multiplier_override: float | None = None,
    n_kv_layers: int = 16,
    n_kv_heads: int = 8,
    head_dim: int = 128,
    kv_codec: str = "fp16",
    kv_bytes_per_tok_override: float | None = None,
    context_tokens: int = 0,
    kv_read_rows_factor: float = 1.0,
    draft_tokens: int = 0,
    expected_accept: float = 0.0,
    drafter_weight_gib: float = 0.0,
    drafter_reads_lm_head: bool = True,
    launch_overhead_ms: float = 0.0,
    n_workgroups: int | None = None,
    resident_slots: int | None = None,
    gates_path: Path | None = None,
    decode_target_bw_efficiency: float | None = None,
    stretch_target_bw_efficiency: float | None = None,
    min_last_round_fill: float | None = None,
) -> RooflineResult:
    """Compute single-bus decode or speculative-verify roofline floor."""
    gate_cfg = load_gates_section_fail_closed("roofline_gate", gates_path)

    eff_decode_target = _require_finite(
        "decode_target_bw_efficiency",
        gate_cfg["decode_target_bw_efficiency"] if decode_target_bw_efficiency is None else decode_target_bw_efficiency,
        strict_gt=0.0,
    )
    if eff_decode_target > 1.0:
        raise ValueError(f"decode_target_bw_efficiency must be <= 1.0 (got {eff_decode_target})")

    eff_stretch_target = _require_finite(
        "stretch_target_bw_efficiency",
        gate_cfg["stretch_target_bw_efficiency"] if stretch_target_bw_efficiency is None else stretch_target_bw_efficiency,
        strict_gt=0.0,
    )
    if eff_stretch_target > 1.0:
        raise ValueError(f"stretch_target_bw_efficiency must be <= 1.0 (got {eff_stretch_target})")

    eff_min_fill = _require_finite(
        "min_last_round_fill",
        gate_cfg["min_last_round_fill"] if min_last_round_fill is None else min_last_round_fill,
        strict_gt=0.0,
    )
    if eff_min_fill > 1.0:
        raise ValueError(f"min_last_round_fill must be <= 1.0 (got {eff_min_fill})")

    bw = _require_finite("dram_bw_gbs", dram_bw_gbs, strict_gt=0.0)
    mtype = model_type.strip().lower()
    if mtype not in ("dense", "moe"):
        raise ValueError(f"model_type must be 'dense' or 'moe' (got {model_type!r})")

    act_w_gib = _require_finite("active_weight_gib", active_weight_gib, min_val=0.0)
    shared_w_gib = _require_finite("shared_weight_gib", shared_weight_gib, min_val=0.0)
    lm_gib = _require_finite("lm_head_gib", lm_head_gib, min_val=0.0)
    exp_1tok_gib = _require_finite("expert_set_1tok_gib", expert_set_1tok_gib, min_val=0.0)
    ctx = _require_int("context_tokens", context_tokens, min_val=0)
    kv_factor = _require_finite("kv_read_rows_factor", kv_read_rows_factor, strict_gt=0.0)
    draft_n = _require_int("draft_tokens", draft_tokens, min_val=0)
    exp_acc = _require_finite("expected_accept", expected_accept, min_val=0.0)
    draft_w_gib = _require_finite("drafter_weight_gib", drafter_weight_gib, min_val=0.0)
    overhead_ms = _require_finite("launch_overhead_ms", launch_overhead_ms, min_val=0.0)

    if draft_n == 0 and exp_acc > 0.0:
        raise ValueError("expected_accept must be 0 when draft_tokens == 0")
    if exp_acc > float(draft_n):
        raise ValueError(f"expected_accept ({exp_acc}) cannot exceed draft_tokens ({draft_n})")

    verify_rows = draft_n + 1
    expected_toks = exp_acc + 1.0

    # KV bytes
    if kv_bytes_per_tok_override is not None:
        kv_bpt = _require_finite("kv_bytes_per_tok_override", kv_bytes_per_tok_override, min_val=0.0)
    else:
        kv_bpt = kv_bytes_per_token(n_kv_layers, n_kv_heads, head_dim, kv_codec)
    kv_read_bytes = float(ctx) * kv_bpt * kv_factor

    # Weight bytes per round
    if mtype == "dense":
        if act_w_gib <= 0.0 and shared_w_gib <= 0.0:
            raise ValueError("dense model requires active_weight_gib > 0 (or shared_weight_gib > 0)")
        # Include both active_weight_gib and shared_weight_gib (never silently drop shared weights)
        base_w_gib = act_w_gib + shared_w_gib
        moe_mult = 1.0
        target_weight_bytes = base_w_gib * GIB
    else:
        n_exp = _require_int("n_experts", n_experts, min_val=1)
        act_k = _require_int("active_k", active_k, min_val=1)
        if act_k > n_exp:
            raise ValueError(f"active_k ({act_k}) cannot exceed n_experts ({n_exp})")
        max_union_mult = float(n_exp) / float(act_k)
        if union_multiplier_override is not None:
            moe_mult = _require_finite("union_multiplier_override", union_multiplier_override, strict_gt=0.0)
            if moe_mult < 1.0 or moe_mult > max_union_mult:
                raise ValueError(
                    f"union_multiplier_override ({moe_mult}) out of physical MoE bounds [1.0, {max_union_mult:.4f}] "
                    f"(n_experts={n_exp}, active_k={act_k})"
                )
        else:
            e_union = expected_moe_active_experts(n_exp, act_k, verify_rows)
            moe_mult = e_union / float(act_k)
        if shared_w_gib + exp_1tok_gib + lm_gib <= 0.0:
            raise ValueError("moe model requires shared_weight_gib + expert_set_1tok_gib + lm_head_gib > 0")
        target_weight_bytes = (shared_w_gib + exp_1tok_gib * moe_mult) * GIB

    # LM head accounting: target verify reads LM head once; trained drafter may also read LM head
    head_reads = 2 if (draft_n > 0 and drafter_reads_lm_head and lm_gib > 0.0) else (1 if lm_gib > 0.0 else 0)
    lm_head_bytes = lm_gib * GIB * float(head_reads)
    drafter_bytes = (draft_w_gib * GIB) if draft_n > 0 else 0.0

    total_bytes = target_weight_bytes + lm_head_bytes + drafter_bytes + kv_read_bytes
    if total_bytes <= 0.0:
        raise ValueError("total_round_bytes must be > 0")

    bytes_floor_ms = (total_bytes / (bw * 1e9)) * 1000.0
    round_floor_ms = bytes_floor_ms + overhead_ms
    ceiling_tok_s = expected_toks / (round_floor_ms / 1000.0)

    target_82_ms = round_floor_ms / eff_decode_target
    target_82_tok_s = expected_toks / (target_82_ms / 1000.0)
    target_95_ms = round_floor_ms / eff_stretch_target
    target_95_tok_s = expected_toks / (target_95_ms / 1000.0)

    fill: float | None = None
    fill_ok: bool | None = None
    warnings: list[str] = []
    if n_workgroups is not None or resident_slots is not None:
        if n_workgroups is None or resident_slots is None:
            raise ValueError("Both n_workgroups and resident_slots must be provided together")
        fill = launch_last_round_fill(n_workgroups, resident_slots)
        fill_ok = fill >= eff_min_fill
        if not fill_ok:
            warnings.append(
                f"Launch geometry last_round_fill {fill * 100.0:.2f}% < gates.yaml min_last_round_fill "
                f"{eff_min_fill * 100.0:.2f}% ({n_workgroups} workgroups on {resident_slots} resident slots)"
            )

    return RooflineResult(
        model_type=mtype,
        dram_bw_gbs=bw,
        kv_codec=kv_codec.strip().lower(),
        context_tokens=ctx,
        draft_tokens=draft_n,
        verify_rows=verify_rows,
        expected_accept=exp_acc,
        expected_tokens_per_round=expected_toks,
        kv_bytes_per_tok=kv_bpt,
        kv_bytes_per_read=kv_read_bytes,
        target_weight_bytes_per_round=target_weight_bytes,
        lm_head_bytes_per_round=lm_head_bytes,
        drafter_bytes_per_round=drafter_bytes,
        total_round_bytes=total_bytes,
        launch_overhead_ms=overhead_ms,
        bytes_floor_ms=bytes_floor_ms,
        round_floor_ms=round_floor_ms,
        ceiling_tok_s=ceiling_tok_s,
        decode_target_bw_efficiency=eff_decode_target,
        stretch_target_bw_efficiency=eff_stretch_target,
        target_82pct_ms=target_82_ms,
        target_82pct_tok_s=target_82_tok_s,
        target_95pct_ms=target_95_ms,
        target_95pct_tok_s=target_95_tok_s,
        moe_union_multiplier=moe_mult,
        last_round_fill=fill,
        min_last_round_fill=eff_min_fill,
        last_round_fill_ok=fill_ok,
        warnings=warnings,
    )


def format_human_table(res: RooflineResult) -> str:
    rows = [
        ("Model type", res.model_type),
        ("DRAM BW denominator", f"{res.dram_bw_gbs:.2f} GB/s"),
        ("KV codec / ctx", f"{res.kv_codec} @ {res.context_tokens:,} tok ({res.kv_bytes_per_tok:,.1f} B/tok)"),
        ("Speculative round", f"draft={res.draft_tokens}, verify_rows={res.verify_rows}, E[tok/round]={res.expected_tokens_per_round:.2f}"),
        ("MoE union multiplier", f"{res.moe_union_multiplier:.3f}x"),
        ("Target weights / round", f"{res.target_weight_bytes_per_round / GIB:.3f} GiB"),
        ("LM head / round", f"{res.lm_head_bytes_per_round / GIB:.3f} GiB"),
        ("Drafter / round", f"{res.drafter_bytes_per_round / GIB:.3f} GiB"),
        ("KV read / round", f"{res.kv_bytes_per_read / GIB:.3f} GiB"),
        ("Total bytes / round", f"{res.total_round_bytes / GIB:.3f} GiB"),
        ("Bytes floor / overhead", f"{res.bytes_floor_ms:.2f} ms + {res.launch_overhead_ms:.2f} ms = {res.round_floor_ms:.2f} ms"),
        ("100% Roofline ceiling", f"{res.ceiling_tok_s:.2f} tok/s ({res.round_floor_ms:.2f} ms/round)"),
        (
            f"{res.decode_target_bw_efficiency * 100.0:.0f}% Band target",
            f"{res.target_82pct_tok_s:.2f} tok/s ({res.target_82pct_ms:.2f} ms/round)",
        ),
        (
            f"{res.stretch_target_bw_efficiency * 100.0:.0f}% Stretch target",
            f"{res.target_95pct_tok_s:.2f} tok/s ({res.target_95pct_ms:.2f} ms/round)",
        ),
    ]
    if res.last_round_fill is not None:
        tag = "PASS" if res.last_round_fill_ok else "WARN (< min_last_round_fill)"
        rows.append(("Launch last-round fill", f"{res.last_round_fill * 100.0:.2f}% [{tag}]"))
    w = max(len(k) for k, _ in rows)
    lines = ["Optifer Physics Roofline Summary", "=" * (w + 32)]
    for k, v in rows:
        lines.append(f"{k:<{w}} : {v}")
    for warn in res.warnings:
        lines.append(f"WARN: {warn}")
    return "\n".join(lines)


def run_self_test() -> int:
    # 1. Dense hybrid + DFlash2 + turbo6 check (including min_last_round_fill gate)
    r_dense = compute_roofline(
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
        expected_accept=2.5,
        drafter_weight_gib=0.50,
        launch_overhead_ms=2.0,
        n_workgroups=136,
        resident_slots=40,
    )
    assert r_dense.verify_rows == 8
    assert r_dense.ceiling_tok_s > 40.0 and r_dense.ceiling_tok_s < 80.0
    assert r_dense.last_round_fill is not None and abs(r_dense.last_round_fill - (136.0 / 160.0)) < 1e-9
    assert r_dense.last_round_fill_ok is True and not r_dense.warnings

    # Low last-round fill (< 0.85) triggers warning and last_round_fill_ok == False
    r_low_fill = compute_roofline(
        dram_bw_gbs=256.0,
        model_type="dense",
        active_weight_gib=10.0,
        shared_weight_gib=2.0,
        n_workgroups=130,
        resident_slots=40,
    )
    assert abs(r_low_fill.target_weight_bytes_per_round - 12.0 * GIB) < 1.0
    assert r_low_fill.last_round_fill_ok is False and len(r_low_fill.warnings) == 1

    # 2. MoE active-expert union check (128 experts, k=8, 4 verify rows)
    e_union = expected_moe_active_experts(128, 8, 4)
    assert 28.0 < e_union < 30.5, f"Unexpected uniform union: {e_union}"
    r_moe = compute_roofline(
        dram_bw_gbs=256.0,
        model_type="moe",
        shared_weight_gib=1.5,
        lm_head_gib=0.38,
        n_experts=128,
        active_k=8,
        expert_set_1tok_gib=2.0,
        union_multiplier_override=2.56,
        n_kv_layers=8,
        n_kv_heads=8,
        head_dim=128,
        kv_codec="turbo6",
        context_tokens=16384,
        draft_tokens=3,
        expected_accept=1.5,
        drafter_weight_gib=0.30,
    )
    assert abs(r_moe.moe_union_multiplier - 2.56) < 1e-9
    assert r_moe.round_floor_ms > 20.0

    # 3. KV codec ratio check: turbo6 vs fp16 (6.125 / 16.0)
    b_fp16 = kv_bytes_per_token(8, 8, 128, "fp16")
    b_t6 = kv_bytes_per_token(8, 8, 128, "turbo6")
    assert abs(b_fp16 - 32768.0) < 1e-6
    assert abs(b_t6 - 12544.0) < 1e-6

    # 4. Fail-closed checks: NaN, Inf, zero BW, invalid codec, out-of-bounds MoE override, missing gates.yaml
    for bad_kwargs in (
        {"dram_bw_gbs": float("nan"), "active_weight_gib": 10.0},
        {"dram_bw_gbs": float("inf"), "active_weight_gib": 10.0},
        {"dram_bw_gbs": 0.0, "active_weight_gib": 10.0},
        {"dram_bw_gbs": 256.0, "active_weight_gib": 0.0},
        {"dram_bw_gbs": 256.0, "active_weight_gib": 10.0, "kv_codec": "bogus"},
        {"dram_bw_gbs": 256.0, "active_weight_gib": 10.0, "draft_tokens": 2, "expected_accept": 5.0},
        {"dram_bw_gbs": 256.0, "model_type": "moe", "n_experts": 128, "active_k": 8, "expert_set_1tok_gib": 2.0, "union_multiplier_override": 0.5},
        {"dram_bw_gbs": 256.0, "model_type": "moe", "n_experts": 128, "active_k": 8, "expert_set_1tok_gib": 2.0, "union_multiplier_override": 17.0},
    ):
        try:
            compute_roofline(**bad_kwargs)
        except ValueError:
            pass
        else:
            raise AssertionError(f"Expected ValueError for {bad_kwargs}")

    try:
        compute_roofline(dram_bw_gbs=256.0, active_weight_gib=10.0, gates_path=Path("/nonexistent/gates.yaml"))
    except FileNotFoundError:
        pass
    else:
        raise AssertionError("Expected FileNotFoundError on missing gates.yaml")

    print("ceiling_calc.py --self-test: PASS (4/4 checks)")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Optifer v2 physics roofline calculator (stdlib-only)")
    p.add_argument("--self-test", action="store_true", help="Run built-in deterministic self-tests")
    p.add_argument("--json", action="store_true", help="Emit structured JSON output")
    p.add_argument("--gates", type=Path, default=None, help="Override reference/gates.yaml path")
    p.add_argument("--dram-bw-gbs", type=float, default=256.0, help="Memory bandwidth denominator in GB/s")
    p.add_argument("--model-type", choices=["dense", "moe"], default="dense")
    p.add_argument("--active-weight-gib", type=float, default=None)
    p.add_argument("--shared-weight-gib", type=float, default=0.0)
    p.add_argument("--lm-head-gib", type=float, default=0.0)
    p.add_argument("--n-experts", type=int, default=1)
    p.add_argument("--active-k", type=int, default=1)
    p.add_argument("--expert-set-1tok-gib", type=float, default=0.0)
    p.add_argument("--union-multiplier", type=float, default=None)
    p.add_argument("--n-kv-layers", type=int, default=16)
    p.add_argument("--n-kv-heads", type=int, default=8)
    p.add_argument("--head-dim", type=int, default=128)
    p.add_argument("--kv-codec", default="fp16", choices=sorted(KV_CODEC_BITS_PER_VALUE))
    p.add_argument("--kv-bytes-per-tok", type=float, default=None)
    p.add_argument("--context", type=int, default=0)
    p.add_argument("--kv-read-rows-factor", type=float, default=1.0)
    p.add_argument("--draft-tokens", type=int, default=0)
    p.add_argument("--expected-accept", type=float, default=0.0)
    p.add_argument("--drafter-weight-gib", type=float, default=0.0)
    p.add_argument("--no-drafter-lm-head", action="store_true")
    p.add_argument("--launch-overhead-ms", type=float, default=0.0)
    p.add_argument("--n-workgroups", type=int, default=None)
    p.add_argument("--resident-slots", type=int, default=None)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.self_test:
        return run_self_test()
    active_w = args.active_weight_gib
    if active_w is None:
        active_w = 14.0 if (args.model_type == "dense" and args.shared_weight_gib == 0.0) else 0.0
    try:
        res = compute_roofline(
            dram_bw_gbs=args.dram_bw_gbs,
            model_type=args.model_type,
            active_weight_gib=active_w,
            shared_weight_gib=args.shared_weight_gib,
            lm_head_gib=args.lm_head_gib,
            n_experts=args.n_experts,
            active_k=args.active_k,
            expert_set_1tok_gib=args.expert_set_1tok_gib,
            union_multiplier_override=args.union_multiplier,
            n_kv_layers=args.n_kv_layers,
            n_kv_heads=args.n_kv_heads,
            head_dim=args.head_dim,
            kv_codec=args.kv_codec,
            kv_bytes_per_tok_override=args.kv_bytes_per_tok,
            context_tokens=args.context,
            kv_read_rows_factor=args.kv_read_rows_factor,
            draft_tokens=args.draft_tokens,
            expected_accept=args.expected_accept,
            drafter_weight_gib=args.drafter_weight_gib,
            drafter_reads_lm_head=not args.no_drafter_lm_head,
            launch_overhead_ms=args.launch_overhead_ms,
            n_workgroups=args.n_workgroups,
            resident_slots=args.resident_slots,
            gates_path=args.gates,
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"ERROR (fail-closed): {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(res.to_dict(), indent=2))
    else:
        print(format_human_table(res))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
