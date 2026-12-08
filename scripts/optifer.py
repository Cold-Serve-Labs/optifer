#!/usr/bin/env python3
"""Stdlib-only CLI, SQLite FTS5 L0-L3 persistent-memory DB, and CI linter for Cold-Serve Optifer v2.

Copyright (c) 2026 Cold-Serve Labs
Licensed under the Apache License, Version 2.0 (Apache-2.0).

Zero external dependencies: uses only Python 3.10+ stdlib (`sqlite3` + FTS5, `json`, `re`, `hashlib`)
plus a self-contained YAML subset parser.

Subcommands:
  build      Compile L3/L2/L1/L0 files into `build/optifer.db` + regenerate `queries/by-*.md`
  search     BM25 + exact SQL scope/tier/level search with hard `--max-bytes` cap and active-only default
  get        Fetch an exact rule (`OPT-*`), fact, dead-end (`DEAD-*`), gate, or doc node card
  trace      Walk provenance edges (rule -> facts / dead-ends -> source chapters & hashes)
  triage     Return symptom triage chain (`T1..T6` or keyword) + relevant rules, dead-ends, and gates
  fact       Fetch a specific fact record by ID
  dead-ends  List and filter measured dead ends from `reference/dead_ends.jsonl`
  lint       Mechanically enforce Writing Rules (`R01..R16`) with `--strict` and `--phase1-only`
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sqlite3
import sys
from collections import deque
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

SCHEMA_VERSION = "2.0"
DEFAULT_REPO_ROOT = Path(__file__).resolve().parent.parent
MIN_MAX_BYTES = 64

VALID_LAYERS: frozenset[str] = frozenset({"L0", "L1", "L2", "L3"})
VALID_TIERS: frozenset[str] = frozenset({"T1:UNIV", "T2:HW_DIFF", "T3:ENGINE", "T4:CASE_STUDY"})
VALID_SCOPES: frozenset[str] = frozenset(
    {
        "any",
        "uma",
        "amd_rdna35_uma",
        "apple_metal_uma",
        "nvidia_cuda",
        "intel_xpu",
        "moe",
        "dense_hybrid",
        "spec_decode",
        "kv_codec",
        "energy_thermal",
    }
)
VALID_FACT_KINDS: frozenset[str] = frozenset({"measured", "derived", "method", "retraction", "design", "external"})
VALID_STRENGTHS: frozenset[str] = frozenset({"high", "medium", "low", "retracted"})
VALID_DEAD_CATEGORIES: frozenset[str] = frozenset(
    {
        "decode_kernel",
        "attention_kv",
        "spec_decode",
        "prefill",
        "serving_memory",
        "energy_thermal",
        "measurement_retraction",
    }
)
REQUIRED_SCHEMA_FILES: tuple[str, ...] = (
    "fact.schema.json",
    "dead_end.schema.json",
    "ab_run.schema.json",
    "kld_report.schema.json",
    "uma_env.schema.json",
)
EXPECTED_CORE_DOCS: tuple[str, ...] = (
    "core/01_hardware_ceilings.md",
    "core/02_measurement_and_ab.md",
    "core/03_exactness_and_kld_gates.md",
    "core/04_memory_bound_decode.md",
    "core/05_attention_and_kv_codecs.md",
    "core/06_speculative_decoding.md",
    "core/07_compute_bound_prefill.md",
    "core/08_serving_energy_and_thermals.md",
)
EXPECTED_HARDWARE_DOCS: tuple[str, ...] = (
    "hardware/amd_rdna35_uma.md",
    "hardware/apple_silicon_uma.md",
    "hardware/discrete_nvidia_cuda.md",
    "hardware/intel_arc_xpu.md",
)

SKIP_WALK_DIRS: frozenset[str] = frozenset(
    {".git", "build", "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache", "node_modules"}
)

ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
ID_PATTERN_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{1,63}$")
DEAD_ID_RE = re.compile(r"^DEAD-[0-9]{2,3}$")
OPT_RULE_ID_RE = re.compile(r"\bOPT-\d{2,3}\b")
SCRIPT_REF_RE = re.compile(r"\bscripts/([A-Za-z0-9_.-]+\.py)\b")
PANDOC_HEADING_ID_RE = re.compile(r"^#{1,6}\s+.+\{#[A-Za-z0-9_.-]+\}\s*$")
HTML_ANCHOR_ID_RE = re.compile(
    r"""<(?:a|span|div|h[1-6])\b[^>]*\b(?:id|name)\s*=\s*["']([^"']+)["']""",
    re.IGNORECASE,
)
MD_LINK_RE = re.compile(r"""!?\[[^\]]*\]\(([^)\s]+)(?:\s+"[^"]*")?\)""")
UNESCAPED_PIPE_RE = re.compile(r"(?:^|[^\\])(?:\\\\)*\|")

# Generic public-hygiene patterns (zero personal/internal identifiers in tracked code).
# Additional custom denylist regexes can be passed via `--private-denylist` or `OPTIFER_PRIVATE_DENYLIST`.
# optifer:hygiene-table-start
PUBLIC_HYGIENE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "private_local_path",
        re.compile(
            r"(?:/(?:home|Users|mnt)/[A-Za-z0-9._-]+(?:/|(?=\s|['\"]|$))|"
            r"~/[A-Za-z0-9._-]+/|C:\\Users\\[A-Za-z0-9._-]+\\|\bS:[A-Za-z0-9_]+/)"
        ),
    ),
    (
        "internal_issue_id",
        re.compile(r"\b(?:LLM|INF|FTUN|GOV|TIX)-\d+\b"),
    ),
    (
        "dollar_compute_cost",
        re.compile(r"(?:(?<![A-Za-z0-9_])\$\s*\d[\d,]*(?:\.\d+)?|\b\d[\d,]*(?:\.\d+)?\s*USD\b)"),
    ),
    (
        "credential_shape",
        re.compile(
            r"(?:sk-[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{20,}|hf_[A-Za-z0-9]{20,}|"
            r"AIza[A-Za-z0-9_-]{30,}|"
            r"(?:OPENAI|ANTHROPIC|HF|GITHUB|WANDB|API)_API_KEY\s*=\s*['\"]?[A-Za-z0-9_.-]{12,}|"
            r"-----BEGIN (?:RSA |OPENSSH |EC )?PRIVATE KEY-----)"
        ),
    ),
    (
        "internal_todo_marker",
        re.compile(r"\bTODO\(internal\)", re.IGNORECASE),
    ),
    (
        "internal_agent_model_leak",
        re.compile(
            r"(?:\bOpus\s+(?:MAX|high|medium|low|5(?:\.\d+)?)\b|"
            r"\bFable\s+5(?:\.\d+)?\b|"
            r"\b(?:after|by|from|reviewer|codex|lane|audit|with|vs\.?)\s+Sol\b|"
            r"\bSol\s+(?:review|audit|judge|lane|check)\b|\(Sol\))"
        ),
    ),
    (
        "internal_harness_leak",
        re.compile(
            r"(?:\bClaude\s+Code\b(?!,\s*Codex,\s*Gemini\s+CLI)|"
            r"\banother\s+Claude\s+session\b|\bClaude\s+sessions?\b)",
            re.IGNORECASE,
        ),
    ),
    (
        "personal_desktop_leak",
        re.compile(r"\b(?:Helium|Hyprland)\b", re.IGNORECASE),
    ),
    (
        "internal_workspace_diary_leak",
        re.compile(
            r"(?:\bgufo-wt-[A-Za-z0-9_.-]+|"
            r"\bnight_11\d\d[a-z]?\b|"
            r"\bBRIEF\.md\b|"
            r"\bprev_\d{4}\b|"
            r"Subagents should return|"
            r"sums are mine|"
            r"my caveat|"
            r"\bdarling\b)",
            re.IGNORECASE,
        ),
    ),
    (
        "internal_table_jargon_leak",
        re.compile(r"\bTHE TABLE\b"),
    ),
)
# optifer:hygiene-table-end

# Symptom triage catalog (T1..T6)
TRIAGE_CATALOG: dict[str, dict[str, Any]] = {
    "T1": {
        "id": "T1",
        "title": "Decode Below Bandwidth Ceiling",
        "doc_path": "playbooks/triage/T1_decode_below_ceiling.md",
        "aliases": ("t1", "decode_slow", "decode_below_ceiling", "bandwidth", "gemv", "launch_fill", "vgpr", "spill"),
        "rule_ids": ("OPT-01", "OPT-02", "OPT-03", "OPT-17", "OPT-18", "OPT-19", "OPT-20", "OPT-21", "OPT-22", "OPT-23"),
        "dead_categories": ("decode_kernel",),
        "gate_refs": ("scripts/ceiling_calc.py", "scripts/verify_ab.py"),
    },
    "T2": {
        "id": "T2",
        "title": "Prefill or TTFT Slow",
        "doc_path": "playbooks/triage/T2_prefill_or_ttft_slow.md",
        "aliases": ("t2", "prefill_slow", "ttft", "prefill", "wmma", "turbo6_prefill", "chunk", "npu"),
        "rule_ids": ("OPT-04", "OPT-27", "OPT-36", "OPT-37", "OPT-38", "OPT-39", "OPT-40"),
        "dead_categories": ("prefill",),
        "gate_refs": ("scripts/ceiling_calc.py", "scripts/verify_ab.py", "scripts/verify_kld.py"),
    },
    "T3": {
        "id": "T3",
        "title": "Speculative Decode Regression",
        "doc_path": "playbooks/triage/T3_spec_decode_regression.md",
        "aliases": ("t3", "spec_regression", "spec_decode", "drafter", "dflash2", "dspark", "acceptance", "verify_width", "lookup"),
        "rule_ids": ("OPT-11", "OPT-30", "OPT-31", "OPT-32", "OPT-33", "OPT-34", "OPT-35"),
        "dead_categories": ("spec_decode",),
        "gate_refs": ("scripts/ceiling_calc.py", "scripts/verify_ab.py", "scripts/verify_kld.py"),
    },
    "T4": {
        "id": "T4",
        "title": "Exactness, KLD, or Batch-Invariance Failure",
        "doc_path": "playbooks/triage/T4_exactness_or_kld_fail.md",
        "aliases": ("t4", "kld_fail", "exactness", "kld", "batch_invariance", "bit_flip", "signed_zero", "drift", "ulp"),
        "rule_ids": ("OPT-12", "OPT-13", "OPT-14", "OPT-15", "OPT-16", "OPT-26", "OPT-42"),
        "dead_categories": ("attention_kv", "measurement_retraction"),
        "gate_refs": ("scripts/verify_kld.py", "scripts/check_uma_env.py"),
    },
    "T5": {
        "id": "T5",
        "title": "OOM, GTT Pool Exhaustion, or UMA Thrash",
        "doc_path": "playbooks/triage/T5_oom_or_uma_thrash.md",
        "aliases": ("t5", "oom", "uma_thrash", "gtt", "vmm", "load_fault", "memory", "kv_pool", "cgroup"),
        "rule_ids": ("OPT-26", "OPT-28", "OPT-29", "OPT-41", "OPT-46", "OPT-49", "OPT-55"),
        "dead_categories": ("serving_memory", "attention_kv"),
        "gate_refs": ("scripts/check_uma_env.py",),
    },
    "T6": {
        "id": "T6",
        "title": "Thermal Cliff, Fan Pumping, or Host CPU Spinner",
        "doc_path": "playbooks/triage/T6_thermal_noise_or_spin.md",
        "aliases": ("t6", "thermal", "noise", "fan", "spinner", "asynceventsloop", "blockingsync", "quiet", "j_per_tok", "energy", "power"),
        "rule_ids": ("OPT-09", "OPT-42", "OPT-43", "OPT-44", "OPT-45", "OPT-48", "OPT-50"),
        "dead_categories": ("energy_thermal",),
        "gate_refs": ("scripts/check_uma_env.py", "scripts/verify_ab.py"),
    },
}


# ---------------------------------------------------------------------------
# Pure-Python Stdlib YAML Subset Parser (Zero External Dependencies)
# ---------------------------------------------------------------------------
class YAMLParseError(ValueError):
    """Raised when YAML frontmatter or reference YAML cannot be parsed."""


def _strip_yaml_comment(line: str) -> str:
    in_single = False
    in_double = False
    escaped = False
    for idx, ch in enumerate(line):
        if escaped:
            escaped = False
            continue
        if in_double and ch == "\\":
            escaped = True
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == "#" and not in_single and not in_double:
            if idx == 0 or line[idx - 1].isspace():
                return line[:idx].rstrip()
    return line.rstrip()


def _find_yaml_colon(text: str) -> int:
    in_single = False
    in_double = False
    escaped = False
    depth_sq = 0
    depth_cu = 0
    n = len(text)
    for idx, ch in enumerate(text):
        if escaped:
            escaped = False
            continue
        if in_double and ch == "\\":
            escaped = True
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif not in_single and not in_double:
            if ch == "[":
                depth_sq += 1
            elif ch == "]":
                depth_sq = max(0, depth_sq - 1)
            elif ch == "{":
                depth_cu += 1
            elif ch == "}":
                depth_cu = max(0, depth_cu - 1)
            elif ch == ":" and depth_sq == 0 and depth_cu == 0:
                if idx + 1 == n or text[idx + 1].isspace():
                    return idx
    return -1


def _split_flow_items(inner: str) -> list[str]:
    items: list[str] = []
    cur: list[str] = []
    in_single = False
    in_double = False
    escaped = False
    depth_sq = 0
    depth_cu = 0
    for ch in inner:
        if escaped:
            cur.append(ch)
            escaped = False
            continue
        if in_double and ch == "\\":
            cur.append(ch)
            escaped = True
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
            cur.append(ch)
        elif ch == '"' and not in_single:
            in_double = not in_double
            cur.append(ch)
        elif not in_single and not in_double:
            if ch == "[":
                depth_sq += 1
                cur.append(ch)
            elif ch == "]":
                depth_sq = max(0, depth_sq - 1)
                cur.append(ch)
            elif ch == "{":
                depth_cu += 1
                cur.append(ch)
            elif ch == "}":
                depth_cu = max(0, depth_cu - 1)
                cur.append(ch)
            elif ch == "," and depth_sq == 0 and depth_cu == 0:
                items.append("".join(cur).strip())
                cur = []
            else:
                cur.append(ch)
        else:
            cur.append(ch)
    tail = "".join(cur).strip()
    if tail:
        items.append(tail)
    return items


def _parse_yaml_scalar(raw: str, *, strict_yaml: bool = True, line_no: int = 0) -> Any:
    s = raw.strip()
    if not s:
        return None
    if s in ("null", "Null", "NULL", "~"):
        return None
    if s in ("true", "True", "TRUE"):
        return True
    if s in ("false", "False", "FALSE"):
        return False
    if len(s) >= 2 and s[0] == '"' and s[-1] == '"':
        try:
            return json.loads(s)
        except json.JSONDecodeError:
            return s[1:-1]
    if len(s) >= 2 and s[0] == "'" and s[-1] == "'":
        return s[1:-1].replace("''", "'")
    if s.startswith("[") and s.endswith("]"):
        inner = s[1:-1].strip()
        if not inner:
            return []
        return [_parse_yaml_scalar(item, strict_yaml=strict_yaml, line_no=line_no) for item in _split_flow_items(inner)]
    if s.startswith("{") and s.endswith("}"):
        inner = s[1:-1].strip()
        if not inner:
            return {}
        out: dict[str, Any] = {}
        for item in _split_flow_items(inner):
            c_idx = _find_yaml_colon(item)
            if c_idx < 0:
                raise YAMLParseError(f"Invalid flow mapping entry: {item!r}")
            k = str(_parse_yaml_scalar(item[:c_idx], strict_yaml=strict_yaml, line_no=line_no))
            v = _parse_yaml_scalar(item[c_idx + 1 :], strict_yaml=strict_yaml, line_no=line_no)
            out[k] = v
        return out
    if strict_yaml and (": " in s or s.endswith(":")):
        loc = f" at line {line_no}" if line_no else ""
        raise YAMLParseError(
            f"Invalid YAML 1.2 plain scalar containing unquoted ': '{loc}: {s!r} (quote the value)"
        )
    if re.fullmatch(r"[-+]?\d+", s):
        return int(s)
    if re.fullmatch(r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?", s):
        if "." in s or "e" in s or "E" in s:
            return float(s)
    return s


def parse_yaml_subset(
    text: str,
    *,
    strict_yaml: bool = True,
    track_lines: bool = False,
) -> Any:
    """Parse block/flow mappings, lists, and scalars without PyYAML."""
    raw_lines = text.splitlines()
    tokens: list[tuple[int, str, int]] = []
    for line_no, raw in enumerate(raw_lines, start=1):
        stripped_comment = _strip_yaml_comment(raw)
        if not stripped_comment.strip():
            continue
        lead_ws = stripped_comment[: len(stripped_comment) - len(stripped_comment.lstrip(" \t"))]
        if "\t" in lead_ws:
            raise YAMLParseError(f"Tabs not allowed in YAML indentation at line {line_no}")
        indent = len(lead_ws)
        tokens.append((indent, stripped_comment.lstrip(" "), line_no))

    if not tokens:
        return None

    def _parse_block(idx: int, min_indent: int) -> tuple[Any, int]:
        if idx >= len(tokens):
            return None, idx
        indent, content, line_no = tokens[idx]
        if content == "-" or content.startswith("- "):
            return _parse_list(idx, indent)
        if _find_yaml_colon(content) >= 0:
            return _parse_map(idx, indent)
        return _parse_yaml_scalar(content, strict_yaml=strict_yaml, line_no=line_no), idx + 1

    def _parse_list(idx: int, list_indent: int) -> tuple[list[Any], int]:
        items: list[Any] = []
        while idx < len(tokens):
            indent, content, line_no = tokens[idx]
            if indent < list_indent:
                break
            if indent > list_indent:
                raise YAMLParseError(f"Unexpected indentation in list at line {line_no}")
            if not (content == "-" or content.startswith("- ")):
                break
            rest = content[1:].strip()
            idx += 1
            if not rest:
                if idx < len(tokens) and tokens[idx][0] > list_indent:
                    val, idx = _parse_block(idx, tokens[idx][0])
                    if track_lines and isinstance(val, dict):
                        val["_line"] = line_no
                    items.append(val)
                else:
                    items.append(None)
                continue
            c_idx = _find_yaml_colon(rest)
            if c_idx >= 0:
                entry: dict[str, Any] = {}
                if track_lines:
                    entry["_line"] = line_no
                key = str(_parse_yaml_scalar(rest[:c_idx], strict_yaml=strict_yaml, line_no=line_no))
                v_str = rest[c_idx + 1 :].strip()
                item_indent = list_indent + 2
                if v_str:
                    entry[key] = _parse_yaml_scalar(v_str, strict_yaml=strict_yaml, line_no=line_no)
                elif idx < len(tokens) and tokens[idx][0] > list_indent:
                    val, idx = _parse_block(idx, tokens[idx][0])
                    entry[key] = val
                else:
                    entry[key] = None
                while idx < len(tokens) and tokens[idx][0] >= item_indent:
                    sub_indent, sub_content, sub_ln = tokens[idx]
                    if sub_indent != item_indent:
                        break
                    sc_idx = _find_yaml_colon(sub_content)
                    if sc_idx < 0:
                        break
                    sk = str(_parse_yaml_scalar(sub_content[:sc_idx], strict_yaml=strict_yaml, line_no=sub_ln))
                    sv_str = sub_content[sc_idx + 1 :].strip()
                    idx += 1
                    if sv_str:
                        entry[sk] = _parse_yaml_scalar(sv_str, strict_yaml=strict_yaml, line_no=sub_ln)
                    elif idx < len(tokens) and tokens[idx][0] > item_indent:
                        val, idx = _parse_block(idx, tokens[idx][0])
                        entry[sk] = val
                    else:
                        entry[sk] = None
                items.append(entry)
            else:
                items.append(_parse_yaml_scalar(rest, strict_yaml=strict_yaml, line_no=line_no))
        return items, idx

    def _parse_map(idx: int, map_indent: int) -> tuple[dict[str, Any], int]:
        mapping: dict[str, Any] = {}
        while idx < len(tokens):
            indent, content, line_no = tokens[idx]
            if indent < map_indent:
                break
            if indent > map_indent:
                raise YAMLParseError(f"Unexpected indentation in mapping at line {line_no}")
            if content == "-" or content.startswith("- "):
                break
            c_idx = _find_yaml_colon(content)
            if c_idx < 0:
                raise YAMLParseError(f"Expected key: value at line {line_no}: {content!r}")
            key = str(_parse_yaml_scalar(content[:c_idx], strict_yaml=strict_yaml, line_no=line_no))
            v_str = content[c_idx + 1 :].strip()
            idx += 1
            if v_str:
                mapping[key] = _parse_yaml_scalar(v_str, strict_yaml=strict_yaml, line_no=line_no)
            elif idx < len(tokens) and tokens[idx][0] > map_indent:
                val, idx = _parse_block(idx, tokens[idx][0])
                mapping[key] = val
            else:
                mapping[key] = None
        return mapping, idx

    result, _ = _parse_block(0, tokens[0][0])
    return result


def validate_standard_yaml_text(raw_text: str) -> list[tuple[int, str]]:
    """Validate YAML text against both stdlib strict-plain-scalar rules and PyYAML (if installed)."""
    errors: list[tuple[int, str]] = []
    # 1. Zero-dep stdlib check (catches unquoted ': ' inside plain scalars with line numbers)
    try:
        parse_yaml_subset(raw_text, strict_yaml=True)
    except YAMLParseError as exc:
        ln_m = re.search(r"at line (\d+)", str(exc))
        ln = int(ln_m.group(1)) if ln_m else 1
        errors.append((ln, str(exc)))

    # 2. Full PyYAML safe_load cross-check when PyYAML is available in the environment
    try:
        import yaml  # type: ignore[import-untyped]
    except ImportError:
        yaml = None
    if yaml is not None:
        try:
            yaml.safe_load(raw_text)
        except Exception as exc:  # noqa: BLE001
            mark = getattr(exc, "problem_mark", None)
            ln = int(mark.line) + 1 if mark is not None and hasattr(mark, "line") else 1
            msg = f"Standard YAML parser (PyYAML safe_load) error: {exc}"
            if not any(e_ln == ln for e_ln, _ in errors):
                errors.append((ln, msg))
    return errors


def parse_frontmatter(md_text: str) -> tuple[dict[str, Any], str]:
    lines = md_text.splitlines()
    if not lines or lines[0].strip() != "---":
        return {}, md_text
    end_idx = -1
    for i in range(1, len(lines)):
        if lines[i].strip() == "---":
            end_idx = i
            break
    if end_idx < 0:
        return {}, md_text
    fm_raw = "\n".join(lines[1:end_idx])
    fm = parse_yaml_subset(fm_raw)
    body = "\n".join(lines[end_idx + 1 :])
    return (fm if isinstance(fm, dict) else {}), body


# ---------------------------------------------------------------------------
# Helpers: Hashing, Validation, Denylist, Bounded Serialization
# ---------------------------------------------------------------------------
def _validate_max_bytes(max_bytes: int) -> int:
    if isinstance(max_bytes, bool) or int(max_bytes) < MIN_MAX_BYTES:
        raise ValueError(f"--max-bytes must be >= {MIN_MAX_BYTES} (got {max_bytes})")
    return int(max_bytes)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()[:16]


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def load_private_denylist(denylist_path: str | Path | None = None) -> list[tuple[str, re.Pattern[str]]]:
    raw_path = denylist_path if denylist_path is not None else os.environ.get("OPTIFER_PRIVATE_DENYLIST")
    if not raw_path:
        return []
    p = Path(raw_path)
    if not p.is_file():
        raise FileNotFoundError(f"Private denylist file not found: {p}")
    patterns: list[tuple[str, re.Pattern[str]]] = []
    for line_no, raw in enumerate(p.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if "::" in line:
            label, expr = line.split("::", 1)
            label = label.strip() or f"private_denylist_L{line_no}"
            expr = expr.strip()
        else:
            label = f"private_denylist_L{line_no}"
            expr = line
        if expr:
            try:
                patterns.append((label, re.compile(expr, re.IGNORECASE)))
            except re.error as exc:
                raise ValueError(f"Invalid regex in private denylist {p}:{line_no}: {exc}") from exc
    return patterns


def _bounded_json_list(items: list[dict[str, Any]], max_bytes: int, wrapper_key: str = "results") -> str:
    """Serialize a JSON wrapper with a list of items guaranteed <= max_bytes and always valid JSON."""
    max_bytes = _validate_max_bytes(max_bytes)
    kept: list[dict[str, Any]] = []
    truncated = False
    for item in items:
        candidate = json.dumps({wrapper_key: kept + [item], "truncated": False}, ensure_ascii=False)
        if len(candidate.encode("utf-8")) <= max_bytes:
            kept.append(item)
        else:
            truncated = True
            break
    payload = {wrapper_key: kept, "truncated": truncated}
    out = json.dumps(payload, ensure_ascii=False)
    while len(out.encode("utf-8")) > max_bytes and kept:
        kept.pop()
        payload = {wrapper_key: kept, "truncated": True}
        out = json.dumps(payload, ensure_ascii=False)
    if len(out.encode("utf-8")) > max_bytes:
        # Ultra-tight floor fallback (valid minimal JSON <= 64 B)
        out = json.dumps({wrapper_key: [], "truncated": True}, ensure_ascii=False)
    return out


def _bounded_text(text: str, max_bytes: int) -> str:
    max_bytes = _validate_max_bytes(max_bytes)
    raw = text.encode("utf-8")
    if len(raw) <= max_bytes:
        return text
    suffix = "\n...[truncated]"
    budget = max(1, max_bytes - len(suffix.encode("utf-8")))
    clipped = raw[:budget].decode("utf-8", errors="ignore").rstrip()
    return clipped + suffix


def _gfm_slug(heading: str) -> str:
    s = heading.strip().lower()
    s = re.sub(r"`([^`]*)`", r"\1", s)
    s = re.sub(r"[^\w\s-]", "", s)
    s = re.sub(r"\s+", "-", s)
    return s


def _collect_md_anchors(md_text: str) -> set[str]:
    anchors: set[str] = set()
    slug_counts: dict[str, int] = {}
    in_fence = False
    for line in md_text.splitlines():
        if line.strip().startswith("```"):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        for m in HTML_ANCHOR_ID_RE.finditer(line):
            anchors.add(m.group(1))
        hm = re.match(r"^#{1,6}\s+(.*)$", line)
        if hm:
            base = _gfm_slug(hm.group(1))
            if base:
                cnt = slug_counts.get(base, 0)
                slug_counts[base] = cnt + 1
                anchors.add(base if cnt == 0 else f"{base}-{cnt}")
    return anchors


# ---------------------------------------------------------------------------
# Reference Loaders
# ---------------------------------------------------------------------------
def load_facts(repo_root: Path) -> list[dict[str, Any]]:
    p = repo_root / "reference" / "facts.jsonl"
    if not p.is_file():
        return []
    out: list[dict[str, Any]] = []
    for ln, raw in enumerate(p.read_text(encoding="utf-8").splitlines(), start=1):
        s = raw.strip()
        if not s:
            continue
        obj = json.loads(s)
        obj["_line"] = ln
        out.append(obj)
    return out


def load_dead_ends(repo_root: Path) -> list[dict[str, Any]]:
    p = repo_root / "reference" / "dead_ends.jsonl"
    if not p.is_file():
        return []
    out: list[dict[str, Any]] = []
    for ln, raw in enumerate(p.read_text(encoding="utf-8").splitlines(), start=1):
        s = raw.strip()
        if not s:
            continue
        obj = json.loads(s)
        obj["_line"] = ln
        out.append(obj)
    return out


def load_rules(repo_root: Path) -> list[dict[str, Any]]:
    p = repo_root / "reference" / "rules.yaml"
    if not p.is_file():
        return []
    parsed = parse_yaml_subset(p.read_text(encoding="utf-8"), strict_yaml=True, track_lines=True)
    return parsed if isinstance(parsed, list) else []


def load_gates(repo_root: Path) -> dict[str, Any]:
    p = repo_root / "reference" / "gates.yaml"
    if not p.is_file():
        return {}
    parsed = parse_yaml_subset(p.read_text(encoding="utf-8"), strict_yaml=True)
    return parsed if isinstance(parsed, dict) else {}


def _gate_section_lines(repo_root: Path) -> dict[str, int]:
    p = repo_root / "reference" / "gates.yaml"
    lines_map: dict[str, int] = {}
    if not p.is_file():
        return lines_map
    for ln, raw in enumerate(p.read_text(encoding="utf-8").splitlines(), start=1):
        m = re.match(r"^([A-Za-z0-9_.-]+):\s*(?:#.*)?$", raw)
        if m:
            lines_map[m.group(1)] = ln
    return lines_map


def _compute_sources_fingerprint(repo_root: Path) -> str:
    """Compute a fast deterministic hash of all source files indexed into build/optifer.db."""
    hasher = hashlib.sha256()
    hasher.update(f"schema:{SCHEMA_VERSION}\n".encode("utf-8"))
    for rel in (
        "reference/facts.jsonl",
        "reference/dead_ends.jsonl",
        "reference/rules.yaml",
        "reference/gates.yaml",
    ):
        p = repo_root / rel
        if p.is_file():
            hasher.update(f"{rel}:{_sha256_file(p)}\n".encode("utf-8"))
        else:
            hasher.update(f"{rel}:MISSING\n".encode("utf-8"))
    for p in sorted(repo_root.rglob("*.md")):
        rel_parts = p.relative_to(repo_root).parts
        if any(part in SKIP_WALK_DIRS for part in rel_parts):
            continue
        rel = p.relative_to(repo_root).as_posix()
        if rel.startswith("queries/"):
            continue
        hasher.update(f"{rel}:{_sha256_file(p)}\n".encode("utf-8"))
    return hasher.hexdigest()[:16]


# ---------------------------------------------------------------------------
# SQLite FTS5 L0-L3 Builder & Query Index Generator
# ---------------------------------------------------------------------------
def _doc_layer_and_tier(rel: str) -> tuple[str, str]:
    if rel in ("SKILL.md", "00_mental_model.md", "PROMPT.md", "README.md", "WRITING_RULES.md"):
        return "L3", "T1:UNIV"
    if rel.startswith("core/"):
        return "L2", "T1:UNIV"
    if rel.startswith("hardware/"):
        return "L2", "T2:HW_DIFF"
    if rel.startswith(("playbooks/", "skills/")):
        return "L2", "T1:UNIV"
    if rel.startswith("ops/"):
        return "L0", "T3:ENGINE"
    if rel.startswith("case_studies/"):
        return "L0", "T4:CASE_STUDY"
    return "L1", "T1:UNIV"


def _init_db_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(
        """
        DROP TABLE IF EXISTS meta;
        DROP TABLE IF EXISTS edges;
        DROP TABLE IF EXISTS nodes;
        DROP TABLE IF EXISTS fts_nodes;

        CREATE TABLE meta (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        );

        CREATE TABLE nodes (
            node_id TEXT PRIMARY KEY,
            node_type TEXT NOT NULL,
            layer TEXT NOT NULL,
            tier TEXT NOT NULL,
            scopes TEXT NOT NULL,
            kind TEXT NOT NULL,
            strength TEXT NOT NULL,
            status TEXT NOT NULL,
            wrong_if TEXT NOT NULL,
            source_path TEXT NOT NULL,
            source_line INTEGER NOT NULL,
            source_hash TEXT NOT NULL,
            title TEXT NOT NULL,
            metadata_json TEXT NOT NULL,
            text TEXT NOT NULL
        );

        CREATE TABLE edges (
            src_id TEXT NOT NULL,
            rel TEXT NOT NULL,
            dst_id TEXT NOT NULL,
            PRIMARY KEY (src_id, rel, dst_id)
        );

        CREATE VIRTUAL TABLE fts_nodes USING fts5(
            node_id,
            title,
            text,
            wrong_if,
            scopes,
            tokenize='unicode61'
        );
        """
    )


def _write_query_indices(
    repo_root: Path,
    rules: list[dict[str, Any]],
    facts: list[dict[str, Any]],
    dead_ends: list[dict[str, Any]],
) -> None:
    qdir = repo_root / "queries"
    qdir.mkdir(parents=True, exist_ok=True)

    # 1. queries/by-hardware.md
    hw_scopes = [
        ("any", "Universal (All Hardware)", "core/"),
        ("uma", "Unified Memory (Shared Bus & Shared TDP)", "core/08_serving_energy_and_thermals.md"),
        ("amd_rdna35_uma", "AMD RDNA 3.5 UMA (gfx1151 / ROCm)", "hardware/amd_rdna35_uma.md"),
        ("apple_metal_uma", "Apple Silicon UMA (Metal / MLX)", "hardware/apple_silicon_uma.md"),
        ("nvidia_cuda", "Discrete NVIDIA CUDA", "hardware/discrete_nvidia_cuda.md"),
        ("intel_xpu", "Intel Arc XPU / iGPU", "hardware/intel_arc_xpu.md"),
    ]
    hw_lines = [
        "# Query Index — By Hardware",
        "",
        "Auto-generated by `scripts/optifer.py build`. Do not edit by hand.",
        "",
        "| Scope Tag | Platform | Primary Doc | Active Rules | Active Facts | Dead Ends |",
        "|---|---|---|---:|---:|---:|",
    ]
    for sc, label, doc in hw_scopes:
        r_ids = [r["id"] for r in rules if sc in (r.get("scope") or [])]
        f_cnt = sum(1 for f in facts if f.get("strength") != "retracted" and sc in (f.get("scope") or []))
        d_cnt = sum(1 for d in dead_ends if sc in (d.get("scope") or []))
        hw_lines.append(f"| `{sc}` | {label} | `{doc}` | {len(r_ids)} | {f_cnt} | {d_cnt} |")
    hw_lines.append("")
    hw_lines.append("## Hardware Diff Rules (`T2:HW_DIFF`)")
    hw_lines.append("")
    hw_lines.append("| Rule ID | Scope | Doc | Title |")
    hw_lines.append("|---|---|---|---|")
    for r in rules:
        if r.get("tier") == "T2:HW_DIFF":
            sc_str = ", ".join(r.get("scope") or [])
            title_clean = str(r.get("title", "")).replace("|", "\\|")
            hw_lines.append(f"| `{r['id']}` | `{sc_str}` | `{r['doc_path']}` | {title_clean} |")
    hw_lines.append("")
    (qdir / "by-hardware.md").write_text("\n".join(hw_lines), encoding="utf-8")

    # 2. queries/by-bottleneck.md
    bn_groups = [
        ("Hardware Ceilings & Roofline", "core/01_hardware_ceilings.md"),
        ("Measurement & ABBA Discipline", "core/02_measurement_and_ab.md"),
        ("Exactness, Batch Invariance & KLD", "core/03_exactness_and_kld_gates.md"),
        ("Memory-Bound Decode & Quant Kernels", "core/04_memory_bound_decode.md"),
        ("Attention & Rotated KV Codecs", "core/05_attention_and_kv_codecs.md"),
        ("Single-Bus Speculative Decoding", "core/06_speculative_decoding.md"),
        ("Compute-Bound Prefill & Accelerator Split", "core/07_compute_bound_prefill.md"),
        ("UMA Memory, Energy, Thermals & Spinners", "core/08_serving_energy_and_thermals.md"),
    ]
    bn_lines = [
        "# Query Index — By Bottleneck",
        "",
        "Auto-generated by `scripts/optifer.py build`. Do not edit by hand.",
        "",
        "| Bottleneck Area | Core Chapter | Rule IDs | Executable Gates |",
        "|---|---|---|---|",
    ]
    for label, doc in bn_groups:
        grp_rules = [r for r in rules if r.get("doc_path") == doc]
        r_str = ", ".join(r["id"] for r in grp_rules) if grp_rules else "—"
        gates = sorted({str(r["gate_ref"]) for r in grp_rules if r.get("gate_ref")})
        g_str = ", ".join(f"`{g}`" for g in gates) if gates else "—"
        bn_lines.append(f"| {label} | `{doc}` | {r_str} | {g_str} |")
    bn_lines.append("")
    bn_lines.append("## Dead-End Categories (`reference/dead_ends.jsonl`)")
    bn_lines.append("")
    bn_lines.append("| Category | Count | Sample IDs |")
    bn_lines.append("|---|---:|---|")
    for cat in sorted(VALID_DEAD_CATEGORIES):
        cat_rows = [d["id"] for d in dead_ends if d.get("category") == cat]
        sample = ", ".join(cat_rows[:6]) + (f" (+{len(cat_rows) - 6})" if len(cat_rows) > 6 else "")
        bn_lines.append(f"| `{cat}` | {len(cat_rows)} | {sample or '—'} |")
    bn_lines.append("")
    (qdir / "by-bottleneck.md").write_text("\n".join(bn_lines), encoding="utf-8")

    # 3. queries/by-symptom.md
    sym_lines = [
        "# Query Index — By Symptom",
        "",
        "Auto-generated by `scripts/optifer.py build`. Do not edit by hand.",
        "",
        "| Symptom ID | Focus | Triage Playbook | Primary Rules | Executable Gates |",
        "|---|---|---|---|---|",
    ]
    for tid in sorted(TRIAGE_CATALOG):
        info = TRIAGE_CATALOG[tid]
        r_str = ", ".join(info["rule_ids"][:5]) + (f" (+{len(info['rule_ids']) - 5})" if len(info["rule_ids"]) > 5 else "")
        g_str = ", ".join(f"`{g}`" for g in info["gate_refs"])
        sym_lines.append(
            f"| `{tid}` | {info['title']} | `{info['doc_path']}` | {r_str} | {g_str} |"
        )
    sym_lines.append("")
    (qdir / "by-symptom.md").write_text("\n".join(sym_lines), encoding="utf-8")


def build_database(repo_root: Path, *, write_queries: bool = True) -> dict[str, Any]:
    db_path = repo_root / "build" / "optifer.db"
    db_path.parent.mkdir(parents=True, exist_ok=True)

    facts = load_facts(repo_root)
    dead_ends = load_dead_ends(repo_root)
    rules = load_rules(repo_root)
    gates = load_gates(repo_root)

    conn = sqlite3.connect(str(db_path))
    try:
        _init_db_schema(conn)
        hasher = hashlib.sha256()

        def _insert_node(
            node_id: str,
            node_type: str,
            layer: str,
            tier: str,
            scopes: Sequence[str],
            kind: str,
            strength: str,
            status: str,
            wrong_if: str,
            source_path: str,
            source_line: int,
            source_hash: str,
            title: str,
            metadata: dict[str, Any],
            text: str,
        ) -> None:
            sc_str = ",".join(scopes)
            meta_json = json.dumps(metadata, ensure_ascii=False, sort_keys=True)
            conn.execute(
                """
                INSERT OR REPLACE INTO nodes
                (node_id, node_type, layer, tier, scopes, kind, strength, status, wrong_if,
                 source_path, source_line, source_hash, title, metadata_json, text)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    node_id, node_type, layer, tier, sc_str, kind, strength, status, wrong_if,
                    source_path, source_line, source_hash, title, meta_json, text,
                ),
            )
            conn.execute(
                "INSERT INTO fts_nodes (node_id, title, text, wrong_if, scopes) VALUES (?, ?, ?, ?, ?)",
                (node_id, title, text, wrong_if, " ".join(scopes)),
            )
            hasher.update(f"{node_id}:{source_hash}\n".encode("utf-8"))

        def _insert_edge(src_id: str, rel: str, dst_id: str) -> None:
            conn.execute(
                "INSERT OR IGNORE INTO edges (src_id, rel, dst_id) VALUES (?, ?, ?)",
                (src_id, rel, dst_id),
            )

        # 1. Index facts.jsonl (L1)
        facts_path = repo_root / "reference" / "facts.jsonl"
        facts_hash = _sha256_file(facts_path) if facts_path.is_file() else "none"
        for f in facts:
            fid = str(f["id"])
            ln = int(f.get("_line", 1))
            f_clean = {k: v for k, v in f.items() if not k.startswith("_")}
            status = "retracted" if f.get("strength") == "retracted" else "active"
            scopes = list(f.get("scope") or ["any"])
            src_ch = str(f.get("source_chapter", ""))
            tier = "T2:HW_DIFF" if src_ch.startswith("hardware/") else ("T4:CASE_STUDY" if src_ch.startswith("case_studies/") else "T1:UNIV")
            _insert_node(
                node_id=fid,
                node_type="fact",
                layer="L1",
                tier=tier,
                scopes=scopes,
                kind=str(f.get("kind", "measured")),
                strength=str(f.get("strength", "medium")),
                status=status,
                wrong_if=str(f.get("wrong_if", "")),
                source_path="reference/facts.jsonl",
                source_line=ln,
                source_hash=facts_hash,
                title=f"Fact {fid}",
                metadata=f_clean,
                text=str(f.get("claim", "")),
            )
            if src_ch:
                _insert_edge(fid, "documented_in", f"doc:{src_ch}")
            if f.get("supersedes"):
                _insert_edge(fid, "supersedes", str(f["supersedes"]))

        # 2. Index dead_ends.jsonl (L1)
        de_path = repo_root / "reference" / "dead_ends.jsonl"
        de_hash = _sha256_file(de_path) if de_path.is_file() else "none"
        for d in dead_ends:
            did = str(d["id"])
            ln = int(d.get("_line", 1))
            d_clean = {k: v for k, v in d.items() if not k.startswith("_")}
            scopes = list(d.get("scope") or ["any"])
            body = (
                f"Lever: {d.get('lever', '')} | Delta: {d.get('measured_delta', '')} | "
                f"Why failed: {d.get('why_failed', '')} | Revisit when: {d.get('revisit_when', '')}"
            )
            _insert_node(
                node_id=did,
                node_type="dead_end",
                layer="L1",
                tier="T1:UNIV",
                scopes=scopes,
                kind=str(d.get("category", "decode_kernel")),
                strength="high",
                status="active",
                wrong_if=str(d.get("revisit_when", "")),
                source_path="reference/dead_ends.jsonl",
                source_line=ln,
                source_hash=de_hash,
                title=str(d.get("lever", did)),
                metadata=d_clean,
                text=body,
            )
            if d.get("fact_id"):
                _insert_edge(did, "derived_from", str(d["fact_id"]))

        # 3. Index rules.yaml (L1)
        rules_path = repo_root / "reference" / "rules.yaml"
        rules_hash = _sha256_file(rules_path) if rules_path.is_file() else "none"
        for idx, r in enumerate(rules, start=1):
            rid = str(r["id"])
            r_line = int(r.get("_line", idx))
            r_clean = {k: v for k, v in r.items() if not k.startswith("_")}
            scopes = list(r_clean.get("scope") or ["any"])
            _insert_node(
                node_id=rid,
                node_type="rule",
                layer="L1",
                tier=str(r_clean.get("tier", "T1:UNIV")),
                scopes=scopes,
                kind="rule",
                strength="high",
                status="active",
                wrong_if=str(r_clean.get("wrong_if", "")),
                source_path="reference/rules.yaml",
                source_line=r_line,
                source_hash=rules_hash,
                title=str(r_clean.get("title", rid)),
                metadata=r_clean,
                text=str(r_clean.get("rule", "")),
            )
            if r_clean.get("doc_path"):
                _insert_edge(rid, "documented_in", f"doc:{r_clean['doc_path']}")
            for ev_id in r_clean.get("evidence_ids") or []:
                _insert_edge(rid, "supported_by", str(ev_id))
            if r_clean.get("gate_ref"):
                _insert_edge(rid, "verified_by", str(r_clean["gate_ref"]))

        # 4. Index gates.yaml (L1)
        gates_path = repo_root / "reference" / "gates.yaml"
        gates_hash = _sha256_file(gates_path) if gates_path.is_file() else "none"
        gate_lines = _gate_section_lines(repo_root)
        for g_name, g_cfg in gates.items():
            gid = f"GATE:{g_name}"
            _insert_node(
                node_id=gid,
                node_type="gate",
                layer="L1",
                tier="T1:UNIV",
                scopes=["any"],
                kind="gate",
                strength="high",
                status="active",
                wrong_if="Thresholds apply unless explicitly overridden with written justification.",
                source_path="reference/gates.yaml",
                source_line=gate_lines.get(g_name, 1),
                source_hash=gates_hash,
                title=f"Gate {g_name}",
                metadata=g_cfg if isinstance(g_cfg, dict) else {"value": g_cfg},
                text=json.dumps(g_cfg, ensure_ascii=False),
            )

        # 5. Index all present Markdown documents (L3/L2/L0) gracefully (full body, zero truncation)
        md_count = 0
        for p in sorted(repo_root.rglob("*.md")):
            rel = p.relative_to(repo_root).as_posix()
            if any(part in SKIP_WALK_DIRS for part in p.relative_to(repo_root).parts):
                continue
            if rel.startswith("queries/"):
                continue
            raw_text = p.read_text(encoding="utf-8")
            fm, body = parse_frontmatter(raw_text)
            layer, default_tier = _doc_layer_and_tier(rel)
            tier = str(fm.get("tier") or default_tier)
            raw_sc = fm.get("scope")
            if isinstance(raw_sc, list) and raw_sc:
                scopes = [str(s) for s in raw_sc]
            elif isinstance(raw_sc, str) and raw_sc in VALID_SCOPES:
                scopes = [raw_sc]
            else:
                scopes = ["any"]
            title_m = re.search(r"^#\s+(.+)$", body, re.MULTILINE)
            title = title_m.group(1).strip() if title_m else rel
            doc_id = f"doc:{rel}"
            _insert_node(
                node_id=doc_id,
                node_type="doc",
                layer=layer,
                tier=tier,
                scopes=scopes,
                kind="doc",
                strength="high",
                status="active",
                wrong_if="",
                source_path=rel,
                source_line=1,
                source_hash=_sha256_bytes(raw_text.encode("utf-8")),
                title=title,
                metadata={"frontmatter": fm, "doc_path": rel},
                text=body,
            )
            md_count += 1

        gen_hash = hasher.hexdigest()[:16]
        sources_fp = _compute_sources_fingerprint(repo_root)
        built_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        conn.executemany(
            "INSERT INTO meta (key, value) VALUES (?, ?)",
            [
                ("schema_version", SCHEMA_VERSION),
                ("generation_hash", gen_hash),
                ("sources_fingerprint", sources_fp),
                ("built_at", built_at),
                ("facts_count", str(len(facts))),
                ("dead_ends_count", str(len(dead_ends))),
                ("rules_count", str(len(rules))),
                ("docs_count", str(md_count)),
            ],
        )
        conn.commit()
    finally:
        conn.close()

    if write_queries:
        _write_query_indices(repo_root, rules, facts, dead_ends)

    return {
        "db_path": str(db_path),
        "generation_hash": gen_hash,
        "sources_fingerprint": sources_fp,
        "facts": len(facts),
        "dead_ends": len(dead_ends),
        "rules": len(rules),
        "gates": len(gates),
        "docs": md_count,
        "queries_written": write_queries,
    }


def _open_or_build_db(repo_root: Path) -> sqlite3.Connection:
    db_path = repo_root / "build" / "optifer.db"
    cur_fp = _compute_sources_fingerprint(repo_root)
    needs_rebuild = not db_path.is_file()
    if not needs_rebuild:
        try:
            probe = sqlite3.connect(str(db_path))
            try:
                row = probe.execute("SELECT value FROM meta WHERE key = 'sources_fingerprint'").fetchone()
                stored_fp = row[0] if row is not None else None
                if stored_fp != cur_fp:
                    needs_rebuild = True
            finally:
                probe.close()
        except sqlite3.Error:
            needs_rebuild = True
    if needs_rebuild:
        build_database(repo_root, write_queries=False)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    return conn


# ---------------------------------------------------------------------------
# Query Commands: search, get, trace, triage, fact, dead-ends
# ---------------------------------------------------------------------------
def _sanitize_fts_query(raw: str) -> str:
    tokens = re.findall(r"[A-Za-z0-9_]+", raw)
    if not tokens:
        raise ValueError("Search query contains no searchable terms")
    return " OR ".join(f'"{t}"' for t in tokens[:16])


def search_db(
    repo_root: Path,
    query: str,
    *,
    scope: str | None = None,
    tier: str | None = None,
    level: str | None = None,
    include_retracted: bool = False,
    limit: int = 20,
) -> list[dict[str, Any]]:
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 0:
        raise ValueError(f"--limit must be an integer >= 0 (got {limit!r})")
    fts_q = _sanitize_fts_query(query)
    scopes_filter = [s.strip() for s in scope.split(",") if s.strip()] if scope else []
    tiers_filter = [t.strip() for t in tier.split(",") if t.strip()] if tier else []
    levels_filter = [lv.strip().upper() for lv in level.split(",") if lv.strip()] if level else []

    for s in scopes_filter:
        if s not in VALID_SCOPES:
            raise ValueError(f"Unknown scope {s!r}; valid: {sorted(VALID_SCOPES)}")
    for t in tiers_filter:
        if t not in VALID_TIERS:
            raise ValueError(f"Unknown tier {t!r}; valid: {sorted(VALID_TIERS)}")
    for lv in levels_filter:
        if lv not in VALID_LAYERS:
            raise ValueError(f"Unknown level {lv!r}; valid: {sorted(VALID_LAYERS)}")

    if limit == 0:
        return []

    conn = _open_or_build_db(repo_root)
    try:
        sql = """
            SELECT n.node_id, n.node_type, n.layer, n.tier, n.scopes, n.kind, n.strength,
                   n.status, n.wrong_if, n.source_path, n.source_line, n.title, n.text,
                   bm25(fts_nodes) AS score
            FROM fts_nodes
            JOIN nodes n ON n.node_id = fts_nodes.node_id
            WHERE fts_nodes MATCH ?
        """
        params: list[Any] = [fts_q]
        if not include_retracted:
            sql += " AND n.status != 'retracted'"
        if scopes_filter:
            scope_clauses = ["(',' || n.scopes || ',') LIKE ?" for _ in scopes_filter]
            sql += f" AND ({' OR '.join(scope_clauses)})"
            params.extend(f"%,{s},%" for s in scopes_filter)
        if tiers_filter:
            sql += f" AND n.tier IN ({','.join('?' for _ in tiers_filter)})"
            params.extend(tiers_filter)
        if levels_filter:
            sql += f" AND n.layer IN ({','.join('?' for _ in levels_filter)})"
            params.extend(levels_filter)
        sql += " ORDER BY score ASC LIMIT ?"
        params.append(limit)

        rows = conn.execute(sql, params).fetchall()
    finally:
        conn.close()

    results: list[dict[str, Any]] = []
    for row in rows:
        row_scopes = [x for x in row["scopes"].split(",") if x]
        results.append(
            {
                "id": row["node_id"],
                "type": row["node_type"],
                "layer": row["layer"],
                "tier": row["tier"],
                "scope": row_scopes,
                "kind": row["kind"],
                "strength": row["strength"],
                "status": row["status"],
                "title": row["title"],
                "snippet": row["text"][:280],
                "wrong_if": row["wrong_if"][:180],
                "source": f"{row['source_path']}:{row['source_line']}",
            }
        )
    return results


def get_node(repo_root: Path, node_id: str) -> dict[str, Any] | None:
    conn = _open_or_build_db(repo_root)
    try:
        candidates = [node_id, f"doc:{node_id}", f"GATE:{node_id}"]
        row = None
        for cid in candidates:
            row = conn.execute("SELECT * FROM nodes WHERE node_id = ?", (cid,)).fetchone()
            if row is not None:
                break
        if row is None:
            return None
        out_edges = [
            {"rel": r["rel"], "target": r["dst_id"]}
            for r in conn.execute("SELECT rel, dst_id FROM edges WHERE src_id = ? ORDER BY rel, dst_id", (row["node_id"],))
        ]
        in_edges = [
            {"rel": r["rel"], "source": r["src_id"]}
            for r in conn.execute("SELECT rel, src_id FROM edges WHERE dst_id = ? ORDER BY rel, src_id", (row["node_id"],))
        ]
        return {
            "id": row["node_id"],
            "type": row["node_type"],
            "layer": row["layer"],
            "tier": row["tier"],
            "scope": [s for s in row["scopes"].split(",") if s],
            "kind": row["kind"],
            "strength": row["strength"],
            "status": row["status"],
            "title": row["title"],
            "text": row["text"],
            "wrong_if": row["wrong_if"],
            "source_path": row["source_path"],
            "source_line": row["source_line"],
            "source_hash": row["source_hash"],
            "metadata": json.loads(row["metadata_json"]),
            "outgoing_edges": out_edges,
            "incoming_edges": in_edges,
        }
    finally:
        conn.close()


def trace_node(repo_root: Path, node_id: str, *, include_history: bool = False) -> dict[str, Any] | None:
    root = get_node(repo_root, node_id)
    if root is None:
        return None
    repo_root_resolved = repo_root.resolve()
    conn = _open_or_build_db(repo_root)
    try:
        visited: set[str] = {root["id"]}
        queue: deque[tuple[str, int]] = deque([(root["id"], 0)])
        chain: list[dict[str, Any]] = []
        while queue:
            cur_id, depth = queue.popleft()
            if depth >= 3:
                continue
            edges = conn.execute(
                "SELECT rel, dst_id FROM edges WHERE src_id = ? ORDER BY rel, dst_id", (cur_id,)
            ).fetchall()
            for e in edges:
                dst = e["dst_id"]
                rel = e["rel"]
                target_row = conn.execute("SELECT * FROM nodes WHERE node_id = ?", (dst,)).fetchone()
                if target_row is None:
                    # Resolve filesystem gate_ref / script paths relative to repo_root
                    cand_path = (repo_root_resolved / dst).resolve()
                    try:
                        inside_repo = cand_path.is_relative_to(repo_root_resolved)
                    except ValueError:
                        inside_repo = False
                    if inside_repo and cand_path.is_file():
                        chain.append(
                            {
                                "from": cur_id,
                                "rel": rel,
                                "to": dst,
                                "type": "script" if dst.startswith("scripts/") else "file",
                                "layer": "L1",
                                "status": "active",
                                "title": dst,
                                "source": f"{dst}:1",
                                "source_hash": _sha256_file(cand_path),
                                "exists_in_db": False,
                                "exists_on_disk": True,
                            }
                        )
                    else:
                        chain.append(
                            {
                                "from": cur_id,
                                "rel": rel,
                                "to": dst,
                                "exists_in_db": False,
                                "exists_on_disk": False,
                            }
                        )
                    continue
                if not include_history and target_row["status"] == "retracted" and rel != "derived_from":
                    continue
                chain.append(
                    {
                        "from": cur_id,
                        "rel": rel,
                        "to": dst,
                        "type": target_row["node_type"],
                        "layer": target_row["layer"],
                        "status": target_row["status"],
                        "title": target_row["title"],
                        "source": f"{target_row['source_path']}:{target_row['source_line']}",
                        "source_hash": target_row["source_hash"],
                    }
                )
                if dst not in visited:
                    visited.add(dst)
                    queue.append((dst, depth + 1))
        return {"root": root, "edges_walked": chain}
    finally:
        conn.close()


_TRIAGE_STOPWORDS: frozenset[str] = frozenset(
    {"the", "and", "for", "not", "too", "low", "bad", "with", "from", "that", "this", "are", "was", "has", "have"}
)


def triage_symptom(
    repo_root: Path,
    symptom: str,
    *,
    scope: str | None = None,
) -> dict[str, Any]:
    scopes_filter = {s.strip() for s in scope.split(",") if s.strip()} if scope else set()
    for s in scopes_filter:
        if s not in VALID_SCOPES:
            raise ValueError(f"Unknown scope {s!r}; valid: {sorted(VALID_SCOPES)}")

    key = re.sub(r"[\s-]+", "_", symptom.strip().lower()).strip("_")
    matched_entry = None
    for tid, info in TRIAGE_CATALOG.items():
        if key == tid.lower() or key in info["aliases"]:
            matched_entry = info
            break
    if matched_entry is None:
        # Word-boundary and token scoring (prevents raw substring hijacks like "a", "no", "in")
        phrase = re.sub(r"[^a-z0-9]+", " ", symptom.lower()).strip()
        query_tokens = [t for t in phrase.split() if len(t) >= 3 and t not in _TRIAGE_STOPWORDS]
        best_score = 0
        best_entry = None
        for tid, info in TRIAGE_CATALOG.items():
            score = 0
            alias_token_set: set[str] = set()
            for alias in info["aliases"]:
                alias_phrase = alias.replace("_", " ")
                if len(alias_phrase) >= 3 and re.search(rf"\b{re.escape(alias_phrase)}\b", phrase):
                    score += 3
                for tok in alias_phrase.split():
                    if len(tok) >= 3 and tok not in _TRIAGE_STOPWORDS:
                        alias_token_set.add(tok)
            title_tokens = {
                t for t in re.findall(r"[a-z0-9]+", info["title"].lower()) if len(t) >= 3 and t not in _TRIAGE_STOPWORDS
            }
            for qt in query_tokens:
                if qt in alias_token_set:
                    score += 2
                elif qt in title_tokens:
                    score += 1
            if score > best_score:
                best_score = score
                best_entry = info
        if best_score > 0:
            matched_entry = best_entry
    if matched_entry is None:
        raise ValueError(
            f"Unknown symptom {symptom!r}; expected one of T1..T6 or keywords like "
            "'decode_slow', 'prefill_slow', 'spec_regression', 'kld_fail', 'oom', 'thermal', 'spinner'"
        )

    rules = [r for r in load_rules(repo_root) if r["id"] in matched_entry["rule_ids"]]
    if scopes_filter:
        rules = [r for r in rules if set(r.get("scope") or []) & (scopes_filter | {"any"})]

    dead_ends = [
        d for d in load_dead_ends(repo_root) if d.get("category") in matched_entry["dead_categories"]
    ]
    if scopes_filter:
        dead_ends = [d for d in dead_ends if set(d.get("scope") or []) & (scopes_filter | {"any"})]

    doc_exists = (repo_root / matched_entry["doc_path"]).is_file()
    return {
        "symptom_id": matched_entry["id"],
        "title": matched_entry["title"],
        "triage_playbook": matched_entry["doc_path"],
        "playbook_present": doc_exists,
        "gate_refs": list(matched_entry["gate_refs"]),
        "rules": [
            {"id": r["id"], "title": r["title"], "rule": r["rule"], "wrong_if": r["wrong_if"], "gate_ref": r.get("gate_ref")}
            for r in rules
        ],
        "dead_ends": [
            {"id": d["id"], "lever": d["lever"], "measured_delta": d["measured_delta"], "revisit_when": d["revisit_when"]}
            for d in dead_ends
        ],
    }


# ---------------------------------------------------------------------------
# Strict CI Linter (R01..R16)
# ---------------------------------------------------------------------------
@dataclass
class LintViolation:
    rule: str
    path: str
    line: int
    message: str
    severity: str = "error"  # "error" | "warning"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


_DEAD_END_ALLOWED_KEYS: frozenset[str] = frozenset(
    {"id", "lever", "category", "scope", "measured_delta", "why_failed", "revisit_when", "fact_id"}
)


def _count_mermaid_flowchart_nodes(body: str) -> int:
    m = re.search(r"```mermaid\s*\n(.*?)```", body, re.DOTALL)
    if not m:
        return 0
    nodes: set[str] = set()
    for raw_line in m.group(1).splitlines():
        s = re.sub(r'"[^"]*"', '""', raw_line)
        s = re.sub(r"\|[^|]*\|", "", s)
        for nm in re.finditer(r"\b([A-Za-z][A-Za-z0-9_]*)\s*(?:\[|\{|\()", s):
            nodes.add(nm.group(1))
    return len(nodes)


def lint_repo(
    repo_root: Path,
    *,
    strict: bool = False,
    phase1_only: bool = False,
    private_denylist: str | Path | None = None,
) -> list[LintViolation]:
    """Enforce Optifer v2 Writing Rules R01..R16.

    When `strict=False`, advisory P2 checks emit `severity='warning'` and do not fail the CLI exit code.
    When `strict=True`, any violation (error or warning) fails the CLI with exit code 1.
    """
    repo_root_resolved = repo_root.resolve()
    violations: list[LintViolation] = []

    def add(rule: str, rel_path: str, line: int, msg: str, *, severity: str = "error") -> None:
        violations.append(LintViolation(rule=rule, path=rel_path, line=line, message=msg, severity=severity))

    # --- R16: Required JSON schemas exist and parse cleanly ---
    schemas_dir = repo_root / "scripts" / "schemas"
    for sname in REQUIRED_SCHEMA_FILES:
        sp = schemas_dir / sname
        if not sp.is_file():
            add("R16", f"scripts/schemas/{sname}", 1, f"Missing required schema file: {sname}")
        else:
            try:
                parsed = json.loads(sp.read_text(encoding="utf-8"))
                if not isinstance(parsed, dict) or "required" not in parsed:
                    add("R16", f"scripts/schemas/{sname}", 1, "Schema missing 'required' key")
            except json.JSONDecodeError as exc:
                add("R16", f"scripts/schemas/{sname}", 1, f"Invalid JSON schema: {exc}")

    # --- Load ledgers ---
    facts: list[dict[str, Any]] = []
    facts_by_id: dict[str, dict[str, Any]] = {}
    facts_p = repo_root / "reference" / "facts.jsonl"
    if not facts_p.is_file():
        add("R01", "reference/facts.jsonl", 1, "Missing reference/facts.jsonl")
    else:
        for ln, raw in enumerate(facts_p.read_text(encoding="utf-8").splitlines(), start=1):
            s = raw.strip()
            if not s:
                continue
            try:
                f = json.loads(s)
            except json.JSONDecodeError as exc:
                add("R01", "reference/facts.jsonl", ln, f"Invalid JSON: {exc}")
                continue
            f["_line"] = ln
            facts.append(f)
            fid = f.get("id")
            if not isinstance(fid, str) or not ID_PATTERN_RE.match(fid):
                add("R01", "reference/facts.jsonl", ln, f"Invalid fact id: {fid!r}")
                continue
            if fid in facts_by_id:
                add("R01", "reference/facts.jsonl", ln, f"Duplicate fact id: {fid}")
            facts_by_id[fid] = f

            for req in ("id", "kind", "scope", "strength", "claim", "wrong_if", "source_chapter"):
                if req not in f or f[req] in (None, "", []):
                    add("R02", "reference/facts.jsonl", ln, f"Fact {fid} missing required non-empty field {req!r}")
            if f.get("kind") not in VALID_FACT_KINDS:
                add("R02", "reference/facts.jsonl", ln, f"Fact {fid} invalid kind {f.get('kind')!r}")
            if f.get("strength") not in VALID_STRENGTHS:
                add("R02", "reference/facts.jsonl", ln, f"Fact {fid} invalid strength {f.get('strength')!r}")
            # R16 strength calibration
            if (f.get("kind") == "retraction") != (f.get("strength") == "retracted"):
                add("R16", "reference/facts.jsonl", ln, f"Fact {fid} kind/strength mismatch ({f.get('kind')}/{f.get('strength')})")
            sc = f.get("scope")
            if not isinstance(sc, list) or not sc or any(x not in VALID_SCOPES for x in sc):
                add("R02", "reference/facts.jsonl", ln, f"Fact {fid} invalid scope list: {sc!r}")
            if isinstance(f.get("wrong_if"), str) and len(f["wrong_if"].strip()) < 8:
                add("R02", "reference/facts.jsonl", ln, f"Fact {fid} wrong_if too short")
            if f.get("date") is not None and not ISO_DATE_RE.match(str(f["date"])):
                add("R02", "reference/facts.jsonl", ln, f"Fact {fid} non-ISO date {f.get('date')!r}", severity="warning")
            src_ch = str(f.get("source_chapter", ""))
            if src_ch:
                if src_ch.startswith(("/", "\\")):
                    add("R14", "reference/facts.jsonl", ln, f"Fact {fid} source_chapter escapes repository root: {src_ch}")
                else:
                    src_resolved = (repo_root_resolved / src_ch).resolve()
                    try:
                        src_in_repo = src_resolved.is_relative_to(repo_root_resolved)
                    except ValueError:
                        src_in_repo = False
                    if not src_in_repo:
                        add("R14", "reference/facts.jsonl", ln, f"Fact {fid} source_chapter escapes repository root: {src_ch}")
                    elif not phase1_only and not src_resolved.is_file():
                        add("R14", "reference/facts.jsonl", ln, f"Fact {fid} source_chapter missing on disk: {src_ch}", severity="warning")

        # Validate supersedes pointers (R14)
        for f in facts:
            sup = f.get("supersedes")
            if sup and sup not in facts_by_id:
                add("R14", "reference/facts.jsonl", int(f["_line"]), f"Fact {f['id']} supersedes unknown id {sup!r}")

    # --- R07: dead_ends.jsonl integrity ---
    dead_ends: list[dict[str, Any]] = []
    dead_by_id: dict[str, dict[str, Any]] = {}
    de_p = repo_root / "reference" / "dead_ends.jsonl"
    if not de_p.is_file():
        add("R07", "reference/dead_ends.jsonl", 1, "Missing reference/dead_ends.jsonl")
    else:
        for ln, raw in enumerate(de_p.read_text(encoding="utf-8").splitlines(), start=1):
            s = raw.strip()
            if not s:
                continue
            try:
                d = json.loads(s)
            except json.JSONDecodeError as exc:
                add("R01", "reference/dead_ends.jsonl", ln, f"Invalid JSON: {exc}")
                continue
            d["_line"] = ln
            dead_ends.append(d)
            did = d.get("id")
            if not isinstance(did, str) or not DEAD_ID_RE.match(did):
                add("R07", "reference/dead_ends.jsonl", ln, f"Invalid dead-end id: {did!r}")
                continue
            if did in dead_by_id or did in facts_by_id:
                add("R01", "reference/dead_ends.jsonl", ln, f"Duplicate ID across ledgers: {did}")
            dead_by_id[did] = d
            for req in ("id", "lever", "category", "scope", "measured_delta", "why_failed", "revisit_when", "fact_id"):
                if req not in d or d[req] in (None, "", []):
                    add("R07", "reference/dead_ends.jsonl", ln, f"Dead-end {did} missing required field {req!r}")
            if d.get("category") not in VALID_DEAD_CATEGORIES:
                add("R07", "reference/dead_ends.jsonl", ln, f"Dead-end {did} invalid category {d.get('category')!r}")
            sc = d.get("scope")
            if not isinstance(sc, list) or not sc or any(x not in VALID_SCOPES for x in sc):
                add("R02", "reference/dead_ends.jsonl", ln, f"Dead-end {did} invalid scope list: {sc!r}")
            fid = d.get("fact_id")
            if fid and fid not in facts_by_id:
                add("R14", "reference/dead_ends.jsonl", ln, f"Dead-end {did} references unknown fact_id {fid!r}")
            extra_keys = sorted(k for k in d.keys() if not k.startswith("_") and k not in _DEAD_END_ALLOWED_KEYS)
            if extra_keys:
                add("R07", "reference/dead_ends.jsonl", ln, f"Dead-end {did} has disallowed extra fields: {extra_keys}", severity="warning")
            for k_min, min_len in (("lever", 5), ("measured_delta", 4), ("why_failed", 10), ("revisit_when", 10)):
                if isinstance(d.get(k_min), str) and len(d[k_min].strip()) < min_len:
                    add("R07", "reference/dead_ends.jsonl", ln, f"Dead-end {did} field {k_min!r} shorter than {min_len} chars", severity="warning")

    # --- R01, R02, R05, R08, R12, R14: rules.yaml ---
    rules_p = repo_root / "reference" / "rules.yaml"
    rules: list[dict[str, Any]] = []
    rules_by_id: dict[str, dict[str, Any]] = {}
    if not rules_p.is_file():
        add("R01", "reference/rules.yaml", 1, "Missing reference/rules.yaml")
    else:
        rules_raw = rules_p.read_text(encoding="utf-8")
        yaml_errs = validate_standard_yaml_text(rules_raw)
        for y_ln, y_msg in yaml_errs:
            add("R01", "reference/rules.yaml", y_ln, f"Invalid standard YAML: {y_msg}")
        try:
            parsed_rules = parse_yaml_subset(rules_raw, strict_yaml=False, track_lines=True)
        except YAMLParseError as exc:
            if not yaml_errs:
                add("R01", "reference/rules.yaml", 1, f"YAML parse error: {exc}")
            parsed_rules = []
        if not isinstance(parsed_rules, list) or not parsed_rules:
            add("R01", "reference/rules.yaml", 1, "reference/rules.yaml must be a non-empty YAML list")
        else:
            rules = parsed_rules
            for idx, r in enumerate(rules, start=1):
                r_ln = int(r.get("_line", idx)) if isinstance(r, dict) else idx
                if not isinstance(r, dict):
                    add("R01", "reference/rules.yaml", r_ln, "Rule entry must be a mapping")
                    continue
                rid = r.get("id")
                if not isinstance(rid, str) or not re.fullmatch(r"OPT-\d{2,3}", rid):
                    add("R01", "reference/rules.yaml", r_ln, f"Invalid rule id: {rid!r}")
                    continue
                if rid in rules_by_id or rid in facts_by_id or rid in dead_by_id:
                    add("R01", "reference/rules.yaml", r_ln, f"Duplicate rule id: {rid}")
                rules_by_id[rid] = r
                for req in ("id", "title", "tier", "scope", "doc_path", "rule", "wrong_if", "evidence_ids"):
                    if req not in r or r[req] in (None, "", []):
                        add("R05", "reference/rules.yaml", r_ln, f"Rule {rid} missing required field {req!r}")
                if r.get("tier") not in ("T1:UNIV", "T2:HW_DIFF"):
                    add("R02", "reference/rules.yaml", r_ln, f"Rule {rid} tier must be T1:UNIV or T2:HW_DIFF")
                sc = r.get("scope")
                if not isinstance(sc, list) or not sc or any(x not in VALID_SCOPES for x in sc):
                    add("R02", "reference/rules.yaml", r_ln, f"Rule {rid} invalid scope list: {sc!r}")
                # Check evidence_ids resolve and do NOT cite retracted facts directly (R12/R14)
                ev_ids = r.get("evidence_ids") or []
                if isinstance(ev_ids, list):
                    for ev in ev_ids:
                        if ev not in facts_by_id and ev not in dead_by_id:
                            add("R14", "reference/rules.yaml", r_ln, f"Rule {rid} cites dangling evidence_id {ev!r}")
                        elif ev in facts_by_id and facts_by_id[ev].get("strength") == "retracted":
                            add("R12", "reference/rules.yaml", r_ln, f"Active rule {rid} cites retracted fact {ev!r} directly")
                # Check gate_ref stays inside repo and exists (R14/R08)
                gref = r.get("gate_ref")
                if gref:
                    gref_s = str(gref)
                    if gref_s.startswith(("/", "\\")):
                        add("R14", "reference/rules.yaml", r_ln, f"Rule {rid} gate_ref escapes repository root: {gref!r}")
                    else:
                        gref_p = (repo_root_resolved / gref_s).resolve()
                        try:
                            gref_in_repo = gref_p.is_relative_to(repo_root_resolved)
                        except ValueError:
                            gref_in_repo = False
                        if not gref_in_repo:
                            add("R14", "reference/rules.yaml", r_ln, f"Rule {rid} gate_ref escapes repository root: {gref!r}")
                        elif not gref_p.is_file():
                            add("R08", "reference/rules.yaml", r_ln, f"Rule {rid} references missing gate_ref {gref!r}")

    # --- R09: gates.yaml standard YAML & finite sanity & script_ref check ---
    gates_p = repo_root / "reference" / "gates.yaml"
    if not gates_p.is_file():
        add("R09", "reference/gates.yaml", 1, "Missing reference/gates.yaml")
    else:
        gates_raw = gates_p.read_text(encoding="utf-8")
        g_yaml_errs = validate_standard_yaml_text(gates_raw)
        for y_ln, y_msg in g_yaml_errs:
            add("R09", "reference/gates.yaml", y_ln, f"Invalid standard YAML: {y_msg}")
        try:
            gates_obj = parse_yaml_subset(gates_raw, strict_yaml=False)
        except YAMLParseError as exc:
            if not g_yaml_errs:
                add("R09", "reference/gates.yaml", 1, f"YAML parse error: {exc}")
            gates_obj = {}
        if not isinstance(gates_obj, dict) or not gates_obj:
            add("R09", "reference/gates.yaml", 1, "reference/gates.yaml must be a non-empty mapping")
        else:
            for gname, gcfg in gates_obj.items():
                if not isinstance(gcfg, dict):
                    continue
                for k, v in gcfg.items():
                    if isinstance(v, (int, float)) and not isinstance(v, bool) and not math.isfinite(float(v)):
                        add("R09", "reference/gates.yaml", 1, f"Non-finite gate value {gname}.{k}={v!r}")
                sref = gcfg.get("script_ref")
                if sref:
                    sref_s = str(sref)
                    if sref_s.startswith(("/", "\\")):
                        add("R14", "reference/gates.yaml", 1, f"Gate {gname} script_ref escapes repository root: {sref!r}")
                    else:
                        sref_p = (repo_root_resolved / sref_s).resolve()
                        try:
                            sref_in_repo = sref_p.is_relative_to(repo_root_resolved)
                        except ValueError:
                            sref_in_repo = False
                        if not sref_in_repo:
                            add("R14", "reference/gates.yaml", 1, f"Gate {gname} script_ref escapes repository root: {sref!r}")
                        elif not sref_p.is_file():
                            add("R08", "reference/gates.yaml", 1, f"Gate {gname} script_ref missing: {sref}")

    # --- Full-repo completeness checks (skipped when --phase1-only) ---
    if not phase1_only:
        for req_doc in EXPECTED_CORE_DOCS + EXPECTED_HARDWARE_DOCS:
            if not (repo_root / req_doc).is_file():
                add("R04", req_doc, 1, f"Missing required chapter in full build: {req_doc}")
        for req_ref in ("reference/glossary.md", "reference/bibliography.md"):
            if not (repo_root / req_ref).is_file():
                add("R10", req_ref, 1, f"Missing required reference doc: {req_ref}")

    # --- R06: 1:1 rules.yaml SSOT parity against present prose & missing doc_path check ---
    rules_by_doc: dict[str, set[str]] = {}
    for r in rules:
        dp = str(r.get("doc_path", ""))
        if dp:
            rules_by_doc.setdefault(dp, set()).add(str(r["id"]))
    for dp, expected_ids in sorted(rules_by_doc.items()):
        p = (repo_root_resolved / dp).resolve()
        try:
            in_repo = p.is_relative_to(repo_root_resolved)
        except ValueError:
            in_repo = False
        if not in_repo:
            add("R06", dp, 1, f"rules.yaml doc_path escapes repository root: {dp}")
        elif p.is_file():
            txt = p.read_text(encoding="utf-8")
            present_ids = set(OPT_RULE_ID_RE.findall(txt))
            missing = sorted(expected_ids - present_ids)
            if missing:
                add("R06", dp, 1, f"Chapter missing rules.yaml SSOT IDs: {missing}")
        elif not phase1_only:
            add("R06", dp, 1, f"rules.yaml doc_path does not exist on disk: {dp} (referenced by {sorted(expected_ids)})")

    # --- Walk all text files in repo for R03, R04, R06, R08, R09, R10, R11, R12, R13, R14, R15 ---
    extra_deny = load_private_denylist(private_denylist)
    all_hygiene = list(PUBLIC_HYGIENE_PATTERNS) + extra_deny

    md_anchor_cache: dict[Path, set[str]] = {}

    def _anchors_for(p: Path) -> set[str]:
        if p not in md_anchor_cache:
            md_anchor_cache[p] = _collect_md_anchors(p.read_text(encoding="utf-8"))
        return md_anchor_cache[p]

    for p in sorted(repo_root.rglob("*")):
        if not p.is_file():
            continue
        rel_parts = p.relative_to(repo_root).parts
        if any(part in SKIP_WALK_DIRS for part in rel_parts):
            continue
        rel = p.relative_to(repo_root).as_posix()
        if p.suffix.lower() not in (".md", ".yaml", ".yml", ".jsonl", ".json", ".py", ".txt", ".sh"):
            continue

        raw_text = p.read_text(encoding="utf-8", errors="replace")
        lines = raw_text.splitlines()

        # R12: Public-hygiene / anti-leak check (skip only the regex-definition table inside scripts/optifer.py)
        is_linter_self = (rel == "scripts/optifer.py")
        in_self_hygiene_table = False
        for ln, line in enumerate(lines, start=1):
            if is_linter_self:
                if "# optifer:hygiene-table-start" in line:
                    in_self_hygiene_table = True
                    continue
                if "# optifer:hygiene-table-end" in line:
                    in_self_hygiene_table = False
                    continue
                if in_self_hygiene_table:
                    continue
            for label, pat in all_hygiene:
                m = pat.search(line)
                if m:
                    add("R12", rel, ln, f"Public-hygiene leak ({label}): matched {m.group(0)!r}")

        # R11: evals.json validation when present
        if rel == "skills/evals/evals.json":
            try:
                ev_data = json.loads(raw_text)
                if not isinstance(ev_data, dict):
                    add("R11", rel, 1, "evals.json must be an object mapping skill -> {positive, negative}")
                else:
                    for sk, cases in ev_data.items():
                        pos = cases.get("positive", []) if isinstance(cases, dict) else []
                        neg = cases.get("negative", []) if isinstance(cases, dict) else []
                        if len(pos) < 3 or len(neg) < 2:
                            add("R11", rel, 1, f"Skill {sk!r} needs >= 3 positive and >= 2 negative cases")
            except json.JSONDecodeError as exc:
                add("R11", rel, 1, f"Invalid evals.json: {exc}")

        if p.suffix.lower() != ".md":
            continue

        # R11: Line budgets
        if rel == "README.md" and len(lines) > 120:
            add("R11", rel, len(lines), f"README.md exceeds 120-line budget ({len(lines)} lines)")
        if (rel == "SKILL.md" or (rel.startswith("skills/") and rel.endswith("/SKILL.md"))) and len(lines) > 300:
            add("R11", rel, len(lines), f"{rel} exceeds 300-line budget ({len(lines)} lines)")

        fm, body = parse_frontmatter(raw_text)

        # R04: Mandatory chapter anatomy on present core/ & hardware/ docs
        if rel.startswith(("core/", "hardware/")):
            for fmk in ("doc_id", "tier", "scope", "last_verified"):
                if fmk not in fm:
                    add("R04", rel, 1, f"Chapter missing frontmatter key {fmk!r}")
            required_headings = (
                "Crux",
                "Mental Model",
                "Decision",
                "What to Do",
                "What NOT to Do",
                "What to Check",
                "Common Traps",
            )
            for rh in required_headings:
                if not re.search(rf"^##\s+.*{re.escape(rh)}", body, re.MULTILINE | re.IGNORECASE):
                    add("R04", rel, 1, f"Chapter missing mandatory section containing {rh!r}")

        # R03: Tier-1 quarantine on core/ docs
        if rel.startswith("core/"):
            if re.search(r"\bStep-\d+\s+(?:crash|collapse|run)\b|\brun_v\d+\b", body, re.IGNORECASE):
                add("R03", rel, 1, "Tier-1 core chapter contains raw run-log terminology")

        # R10: ops/*.md version pinning
        if rel.startswith("ops/"):
            if "versions" not in fm or "reverify_by" not in fm:
                add("R10", rel, 1, "ops/ errata must carry 'versions' and 'reverify_by' in frontmatter")
            elif not ISO_DATE_RE.match(str(fm.get("reverify_by", ""))):
                add("R10", rel, 1, "ops/ reverify_by must be YYYY-MM-DD")

        # R09: Triage playbooks dual-format check + <= 15 Mermaid node advisory cap
        if rel.startswith("playbooks/triage/T") and rel.endswith(".md"):
            if "```mermaid" not in body or "flowchart TD" not in body:
                add("R09", rel, 1, "Triage playbook missing Mermaid 'flowchart TD'")
            else:
                n_nodes = _count_mermaid_flowchart_nodes(body)
                if n_nodes > 15:
                    add(
                        "R09",
                        rel,
                        1,
                        f"Triage playbook Mermaid flowchart has {n_nodes} nodes (advisory limit <= 15)",
                        severity="warning",
                    )
            if not re.search(r"\|\s*State\s*\|", body, re.IGNORECASE):
                add("R09", rel, 1, "Triage playbook missing Markdown State-Transition Table")

        # Per-line Markdown checks: R06 unknown OPT IDs, R08 phantom scripts, R11 bullet len, R13 Pandoc, R14 links, R15 pipes
        in_fence = False
        for ln, line in enumerate(lines, start=1):
            if line.strip().startswith("```"):
                in_fence = not in_fence
                continue
            if in_fence:
                continue

            # R13: Pandoc heading IDs
            if PANDOC_HEADING_ID_RE.match(line):
                add("R13", rel, ln, "Pandoc {#id} heading suffix is banned; use GFM headings or <a id>")

            # R11: Bullet line length <= 600 chars (advisory warning in non-strict, error in --strict)
            if re.match(r"^\s*[-*+]\s+", line) and len(line) > 600:
                add("R11", rel, ln, f"Bullet line exceeds 600 characters ({len(line)})", severity="warning")

            # R06: Unknown OPT-XX IDs in prose (skip WRITING_RULES.md template examples)
            if rel != "WRITING_RULES.md" and rules_by_id:
                for m_opt in OPT_RULE_ID_RE.finditer(line):
                    oid = m_opt.group(0)
                    if oid not in rules_by_id:
                        add("R06", rel, ln, f"Unknown rule ID cited in prose: {oid}")

            # R08: Phantom scripts/*.py references
            for m_sc in SCRIPT_REF_RE.finditer(line):
                sc_name = m_sc.group(1)
                if not (repo_root / "scripts" / sc_name).is_file():
                    add("R08", rel, ln, f"Phantom script reference: scripts/{sc_name}")

            # R14: Relative Markdown links & images, file:// ban, path-traversal guard, and anchors
            for m_lnk in MD_LINK_RE.finditer(line):
                href = m_lnk.group(1).strip()
                if not href or href.startswith(("http://", "https://", "mailto:")):
                    continue
                if href.lower().startswith("file:"):
                    add("R14", rel, ln, f"file:// URI forbidden in repository links: {href}")
                    continue
                if href.startswith("#"):
                    anc = href[1:]
                    if anc and anc not in _anchors_for(p):
                        add("R14", rel, ln, f"Broken same-file anchor: {href}")
                else:
                    file_part, _, anc = href.partition("#")
                    if file_part.startswith(("/", "\\")):
                        add("R14", rel, ln, f"Absolute/host-escaping link forbidden: {href}")
                        continue
                    target_p = (p.parent / file_part).resolve()
                    try:
                        inside_repo = target_p.is_relative_to(repo_root_resolved)
                    except ValueError:
                        inside_repo = False
                    if not inside_repo:
                        add("R14", rel, ln, f"Path traversal link escapes repository root: {href}")
                    elif not target_p.exists():
                        add("R14", rel, ln, f"Broken relative link: {href}")
                    elif anc and target_p.is_file() and target_p.suffix.lower() == ".md":
                        if anc not in _anchors_for(target_p):
                            add("R14", rel, ln, f"Broken anchor in {href}")

            # R15: Unescaped pipes inside inline code within Markdown table rows
            if line.lstrip().startswith("|") and line.rstrip().endswith("|"):
                for m_code in re.finditer(r"`([^`]+)`", line):
                    if UNESCAPED_PIPE_RE.search(m_code.group(1)):
                        add("R15", rel, ln, "Unescaped '|' inside inline code in Markdown table cell (use \\|)")

    return violations


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Cold-Serve Optifer v2 CLI, FTS5 DB, and strict CI linter")
    p.add_argument("--repo-root", type=Path, default=DEFAULT_REPO_ROOT, help="Override repository root")
    sub = p.add_subparsers(dest="cmd", required=True)

    pb = sub.add_parser("build", help="Build build/optifer.db and regenerate queries/by-*.md")
    pb.add_argument("--no-write-queries", action="store_true")
    pb.add_argument("--json", action="store_true")

    ps = sub.add_parser("search", help="BM25 + SQL scoped search over L0-L3 nodes")
    ps.add_argument("query", help="Search query string")
    ps.add_argument("--scope", default=None, help="Comma-separated scope filter")
    ps.add_argument("--tier", default=None, help="Comma-separated tier filter")
    ps.add_argument("--level", default=None, help="Comma-separated layer filter (L0..L3)")
    ps.add_argument("--include-retracted", action="store_true")
    ps.add_argument("--limit", type=int, default=15)
    ps.add_argument("--max-bytes", type=int, default=4096)
    ps.add_argument("--json", action="store_true")

    pg = sub.add_parser("get", help="Fetch exact rule, fact, dead-end, gate, or doc node")
    pg.add_argument("id")
    pg.add_argument("--json", action="store_true")

    pt = sub.add_parser("trace", help="Walk provenance edges for an ID")
    pt.add_argument("id")
    pt.add_argument("--history", action="store_true")
    pt.add_argument("--json", action="store_true")

    ptr = sub.add_parser("triage", help="Return symptom triage chain (T1..T6 or keyword)")
    ptr.add_argument("--symptom", required=True)
    ptr.add_argument("--scope", default=None)
    ptr.add_argument("--max-bytes", type=int, default=8192)
    ptr.add_argument("--json", action="store_true")

    pf = sub.add_parser("fact", help="Fetch a fact by ID")
    pf.add_argument("id")
    pf.add_argument("--json", action="store_true")

    pde = sub.add_parser("dead-ends", help="List measured dead ends")
    pde.add_argument("--category", default=None)
    pde.add_argument("--scope", default=None)
    pde.add_argument("--json", action="store_true")

    pl = sub.add_parser("lint", help="Enforce Writing Rules R01..R16")
    pl.add_argument("--strict", action="store_true")
    pl.add_argument("--phase1-only", action="store_true")
    pl.add_argument("--private-denylist", type=Path, default=None)
    pl.add_argument("--json", action="store_true")

    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    repo_root: Path = args.repo_root.resolve()

    try:
        if args.cmd == "build":
            res = build_database(repo_root, write_queries=not args.no_write_queries)
            if args.json:
                print(json.dumps(res, indent=2))
            else:
                print(
                    f"Built {res['db_path']} (hash={res['generation_hash']}): "
                    f"rules={res['rules']} facts={res['facts']} dead_ends={res['dead_ends']} "
                    f"gates={res['gates']} docs={res['docs']} queries_written={res['queries_written']}"
                )
            return 0

        if args.cmd == "search":
            max_b = _validate_max_bytes(args.max_bytes)
            hits = search_db(
                repo_root,
                args.query,
                scope=args.scope,
                tier=args.tier,
                level=args.level,
                include_retracted=args.include_retracted,
                limit=args.limit,
            )
            if args.json:
                print(_bounded_json_list(hits, max_b, "results"))
            else:
                lines = [
                    f"[{h['id']}] ({h['type']} {h['layer']} {h['tier']} scope={','.join(h['scope'])}): "
                    f"{h['title']} — {h['snippet']}"
                    for h in hits
                ]
                print(_bounded_text("\n".join(lines) if lines else "No matches.", max_b))
            return 0

        if args.cmd == "get":
            node = get_node(repo_root, args.id)
            if node is None:
                print(f"Not found: {args.id}", file=sys.stderr)
                return 1
            if args.json:
                print(json.dumps(node, indent=2, ensure_ascii=False))
            else:
                print(f"[{node['id']}] {node['title']} ({node['type']} {node['layer']} {node['tier']})")
                print(f"  scope:    {', '.join(node['scope'])}")
                print(f"  status:   {node['status']} ({node['kind']}/{node['strength']})")
                print(f"  source:   {node['source_path']}:{node['source_line']} ({node['source_hash']})")
                print(f"  text:     {node['text']}")
                if node["wrong_if"]:
                    print(f"  wrong_if: {node['wrong_if']}")
            return 0

        if args.cmd == "trace":
            tr = trace_node(repo_root, args.id, include_history=args.history)
            if tr is None:
                print(f"Not found: {args.id}", file=sys.stderr)
                return 1
            if args.json:
                print(json.dumps(tr, indent=2, ensure_ascii=False))
            else:
                r = tr["root"]
                print(f"TRACE {r['id']} ({r['type']} {r['layer']} @ {r['source_path']}:{r['source_line']})")
                for e in tr["edges_walked"]:
                    print(f"  {e['from']} --{e['rel']}--> {e['to']} ({e.get('source', 'missing')})")
            return 0

        if args.cmd == "triage":
            max_b = _validate_max_bytes(args.max_bytes)
            tr = triage_symptom(repo_root, args.symptom, scope=args.scope)
            if args.json:
                raw_j = json.dumps(tr, ensure_ascii=False)
                if len(raw_j.encode("utf-8")) <= max_b:
                    print(raw_j)
                else:
                    compact = {
                        "symptom_id": tr["symptom_id"],
                        "title": tr["title"],
                        "triage_playbook": tr["triage_playbook"],
                        "gate_refs": tr["gate_refs"],
                        "rule_ids": [r["id"] for r in tr["rules"]],
                        "dead_end_ids": [d["id"] for d in tr["dead_ends"]],
                        "truncated": True,
                    }
                    raw_c = json.dumps(compact, ensure_ascii=False)
                    print(raw_c if len(raw_c.encode("utf-8")) <= max_b else json.dumps({"symptom_id": tr["symptom_id"], "truncated": True}))
            else:
                lines = [
                    f"=== Triage {tr['symptom_id']}: {tr['title']} ===",
                    f"Playbook: {tr['triage_playbook']} (present={tr['playbook_present']})",
                    f"Gates:    {', '.join(tr['gate_refs'])}",
                    "Rules:",
                ]
                for r in tr["rules"]:
                    lines.append(f"  - {r['id']}: {r['title']} -> {r['rule']}")
                lines.append("Dead Ends (DO NOT RETRY blindly):")
                for d in tr["dead_ends"]:
                    lines.append(f"  - {d['id']}: {d['lever']} ({d['measured_delta']})")
                print(_bounded_text("\n".join(lines), max_b))
            return 0

        if args.cmd == "fact":
            node = get_node(repo_root, args.id)
            if node is None or node["type"] != "fact":
                print(f"Fact not found: {args.id}", file=sys.stderr)
                return 1
            if args.json:
                print(json.dumps(node["metadata"], indent=2, ensure_ascii=False))
            else:
                m = node["metadata"]
                print(f"[{m['id']}] ({m['kind']}/{m['strength']} scope={','.join(m['scope'])})")
                print(f"  claim:    {m['claim']}")
                print(f"  wrong_if: {m['wrong_if']}")
                print(f"  chapter:  {m['source_chapter']}")
            return 0

        if args.cmd == "dead-ends":
            rows = load_dead_ends(repo_root)
            if args.category:
                if args.category not in VALID_DEAD_CATEGORIES:
                    raise ValueError(f"Unknown category {args.category!r}; valid: {sorted(VALID_DEAD_CATEGORIES)}")
                rows = [r for r in rows if r.get("category") == args.category]
            if args.scope:
                sc_set = {s.strip() for s in args.scope.split(",") if s.strip()}
                for sc in sc_set:
                    if sc not in VALID_SCOPES:
                        raise ValueError(f"Unknown scope {sc!r}; valid: {sorted(VALID_SCOPES)}")
                rows = [r for r in rows if set(r.get("scope") or []) & sc_set]
            clean_rows = [{k: v for k, v in r.items() if not k.startswith("_")} for r in rows]
            if args.json:
                print(json.dumps(clean_rows, indent=2, ensure_ascii=False))
            else:
                for r in clean_rows:
                    print(f"[{r['id']}] ({r['category']}) {r['lever']} -> {r['measured_delta']} [fact:{r['fact_id']}]")
            return 0

        if args.cmd == "lint":
            viols = lint_repo(
                repo_root,
                strict=args.strict,
                phase1_only=args.phase1_only,
                private_denylist=args.private_denylist,
            )
            errors = [v for v in viols if v.severity == "error"]
            warnings = [v for v in viols if v.severity == "warning"]
            failed = bool(viols) if args.strict else bool(errors)
            if args.json:
                print(
                    json.dumps(
                        {
                            "violations": [v.to_dict() for v in viols],
                            "count": len(viols),
                            "errors": len(errors),
                            "warnings": len(warnings),
                            "strict": bool(args.strict),
                        },
                        indent=2,
                    )
                )
            else:
                if not viols:
                    print("optifer lint: PASS (0 violations)")
                else:
                    for v in viols:
                        tag = "WARN" if v.severity == "warning" else "ERROR"
                        print(f"[{tag}][{v.rule}] {v.path}:{v.line}: {v.message}")
                    if failed:
                        print(f"optifer lint: FAIL ({len(errors)} errors, {len(warnings)} warnings)")
                    else:
                        print(f"optifer lint: PASS WITH WARNINGS (0 errors, {len(warnings)} warnings; rerun with --strict to fail on warnings)")
            return 1 if failed else 0

    except (ValueError, FileNotFoundError, YAMLParseError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
