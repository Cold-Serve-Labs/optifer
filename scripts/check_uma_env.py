#!/usr/bin/env python3
"""Read-only Linux / UMA preflight probe for Cold-Serve Optifer v2.

Copyright (c) 2026 Cold-Serve Labs
Licensed under the Apache License, Version 2.0 (Apache-2.0).

Zero external dependencies (Python 3.10+ stdlib only).

Inspects (read-only) or evaluates from a deterministic `--fixture <json>`:
- Programmatic threshold loading from `reference/gates.yaml` (`uma_thermal_memory_gate`) — fail-closed
- `/proc/meminfo` (total & available RAM + optional empirical RAM-gate formula check)
- Optional DRM GTT (`gtt_used_gib + est_need <= 95%` of `gtt_total_gib`) & `/proc/*/fdinfo/*` deduplicated UMA accounting
- `/sys/class/hwmon/hwmon*/temp*_input` thermal sensors (90 C caution, 95 C hard abort, warn/fail on empty sensors)
- Kernel log (`klog`) inspection via fixture `klog_lines` or read-only `dmesg`/`journalctl -k` probe (`clean` | `fault` | `unreadable`)
- `/sys/firmware/acpi/platform_profile` power profile (`quiet`/`balanced` vs `performance` cliff)
- Spinning host CPU threads `> 85%` (e.g., ROCm `AsyncEventsLoop` with `wchan=0`, warning against `AMD_DIRECT_DISPATCH=0`)
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import re
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

DEFAULT_SCHEMA_PATH = Path(__file__).resolve().parent / "schemas" / "uma_env.schema.json"
DEFAULT_GATES_PATH = Path(__file__).resolve().parent.parent / "reference" / "gates.yaml"
GIB = float(1024**3)

_REQUIRED_GATE_KEYS: tuple[str, ...] = (
    "temp_caution_c",
    "temp_abort_c",
    "min_available_mem_gib",
    "max_gpu_pool_fraction",
    "spinner_cpu_pct_threshold",
    "require_clean_klog",
)

KLOG_FAULT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("memory_access_fault", re.compile(r"Memory access fault", re.IGNORECASE)),
    ("gpu_reset", re.compile(r"GPU reset", re.IGNORECASE)),
    ("hardware_error", re.compile(r"Hardware Error", re.IGNORECASE)),
    ("mce", re.compile(r"\bMCE\b", re.IGNORECASE)),
    (
        "ecc",
        re.compile(
            r"(?:\bECC\b[^\n]*\b(?:error|fault|uncorrectable|correctable|fail(?:ed|ure)?|mismatch|poison|corrupt(?:ed|ion)?|bit[- ]?flip)\b|"
            r"\b(?:error|fault|uncorrectable|correctable|fail(?:ed|ure)?|mismatch|poison|corrupt(?:ed|ion)?|bit[- ]?flip)\b[^\n]*\bECC\b)",
            re.IGNORECASE,
        ),
    ),
    (
        "amdgpu_error",
        re.compile(r"amdgpu[^:\n]*:.*(?:error|page fault|ring[^\n]*timeout|MES failed)", re.IGNORECASE),
    ),
    ("ring_timeout", re.compile(r"ring[^\n]*timeout", re.IGNORECASE)),
)


def _check_finite(name: str, val: Any, *, min_val: float | None = None) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{name} must be a finite number (got {val!r})")
    f = float(val)
    if not math.isfinite(f):
        raise ValueError(f"{name} must be finite (got {val!r})")
    if min_val is not None and f < min_val:
        raise ValueError(f"{name} must be >= {min_val} (got {f})")
    return f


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


def load_schema_fail_closed(schema_path: Path | None = None) -> dict[str, Any]:
    path = schema_path or DEFAULT_SCHEMA_PATH
    if not path.is_file():
        raise FileNotFoundError(f"Required schema missing (fail-closed): {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or "required" not in data:
        raise ValueError(f"Invalid JSON schema at {path}")
    return data


def _probe_klog_lines(max_lines: int = 500) -> tuple[list[str] | None, bool]:
    """Best-effort read-only kernel log probe (never uses sudo)."""
    commands = (
        ["dmesg", "-T", "--level=warn,err,crit,alert,emerg"],
        ["journalctl", "-k", "-b", "-p", "warning..emerg", "--no-pager", "-n", str(max_lines)],
    )
    for cmd in commands:
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=2.5,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            continue
        if proc.returncode == 0:
            lines = [ln for ln in proc.stdout.splitlines() if ln.strip() and not ln.startswith("-- ")]
            return lines[-max_lines:], True
    return None, False


_KLOG_BENIGN_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"^\s*(?:\[[^\]]+\]\s*)?(?:kernel:\s*)?(?:\[[^\]]+\]\s*)?(?:mce:\s*)?In-kernel MCE decoding enabled\.?\s*$",
        re.IGNORECASE,
    ),
)


def scan_klog_lines(lines: list[str]) -> list[str]:
    """Return kernel log lines matching GPU/hardware fault signatures."""
    faults: list[str] = []
    for raw in lines:
        if any(bp.search(raw) for bp in _KLOG_BENIGN_PATTERNS):
            continue
        for label, pat in KLOG_FAULT_PATTERNS:
            if pat.search(raw):
                faults.append(f"[{label}] {raw.strip()[:220]}")
                break
    return faults


def probe_live_linux_env(*, sample_window_s: float = 0.15) -> dict[str, Any]:
    """Read-only probe of Linux `/proc`, `/sys`, and kernel log telemetry for unified-memory preflight."""
    mem_total_kib = 0.0
    mem_avail_kib = 0.0
    meminfo_path = Path("/proc/meminfo")
    if meminfo_path.is_file():
        for line in meminfo_path.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("MemTotal:"):
                mem_total_kib = float(line.split()[1])
            elif line.startswith("MemAvailable:"):
                mem_avail_kib = float(line.split()[1])

    # DRM GTT usage (AMD amdgpu sysfs)
    gtt_used_gib: float | None = None
    gtt_total_gib: float | None = None
    for used_p in sorted(glob.glob("/sys/class/drm/card*/device/mem_info_gtt_used")):
        try:
            gtt_used_gib = float(Path(used_p).read_text(encoding="utf-8").strip()) / GIB
            tot_p = Path(used_p).with_name("mem_info_gtt_total")
            if tot_p.is_file():
                gtt_total_gib = float(Path(tot_p).read_text(encoding="utf-8").strip()) / GIB
            break
        except OSError:
            continue

    # Optional DRM fdinfo deduplicated unique memory across readable user processes
    drm_by_client: dict[str, float] = {}
    for fdinfo_p in glob.glob("/proc/[0-9]*/fdinfo/*"):
        try:
            txt = Path(fdinfo_p).read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        if "drm-client-id:" not in txt:
            continue
        cid_m = re.search(r"drm-client-id:\s*(\S+)", txt)
        if not cid_m:
            continue
        cid = cid_m.group(1)
        if cid in drm_by_client:
            continue
        total_bytes = 0.0
        for m in re.finditer(r"drm-memory-(?:gtt|system|vram|local):\s*(\d+)\s*(KiB|MiB|GiB|B)?", txt):
            val = float(m.group(1))
            unit = (m.group(2) or "B").lower()
            mult = {"b": 1.0, "kib": 1024.0, "mib": 1024.0**2, "gib": 1024.0**3}.get(unit, 1.0)
            total_bytes += val * mult
        if total_bytes > 0.0:
            drm_by_client[cid] = total_bytes / GIB
    drm_unique_gib = sum(drm_by_client.values()) if drm_by_client else None

    # Platform power profile
    power_profile: str | None = None
    pp_path = Path("/sys/firmware/acpi/platform_profile")
    if pp_path.is_file():
        try:
            power_profile = pp_path.read_text(encoding="utf-8").strip()
        except OSError:
            power_profile = None

    # hwmon temperatures
    temps_c: dict[str, float] = {}
    for hw_dir in sorted(glob.glob("/sys/class/hwmon/hwmon*")):
        hw_p = Path(hw_dir)
        try:
            hw_name = (hw_p / "name").read_text(encoding="utf-8").strip()
        except OSError:
            hw_name = hw_p.name
        for t_in in sorted(hw_p.glob("temp*_input")):
            try:
                raw_mc = float(t_in.read_text(encoding="utf-8").strip())
                lbl_p = t_in.with_name(t_in.name.replace("_input", "_label"))
                lbl = lbl_p.read_text(encoding="utf-8").strip() if lbl_p.is_file() else t_in.stem
                key = f"{hw_name}:{lbl}"
                temps_c[key] = round(raw_mc / 1000.0, 2)
            except (OSError, ValueError):
                continue

    # Read-only kernel log probe
    klog_lines, klog_readable = _probe_klog_lines()

    # Sample active host threads for CPU% (read-only /proc/<pid>/task/<tid>/stat)
    clk_tck = float(os.sysconf(os.sysconf_names["SC_CLK_TCK"]))
    t0_ticks: dict[tuple[int, int], tuple[str, str, int]] = {}

    def _read_tid_stat(pid: int, tid: int) -> tuple[str, str, int] | None:
        try:
            raw = Path(f"/proc/{pid}/task/{tid}/stat").read_text(encoding="utf-8", errors="replace")
            lparen = raw.find("(")
            rparen = raw.rfind(")")
            if lparen < 0 or rparen < 0:
                return None
            comm = raw[lparen + 1 : rparen]
            rest = raw[rparen + 2 :].split()
            state = rest[0]
            utime = int(rest[11])
            stime = int(rest[12])
            return comm, state, utime + stime
        except (OSError, ValueError, IndexError):
            return None

    for pid_dir in glob.glob("/proc/[0-9]*"):
        try:
            pid = int(Path(pid_dir).name)
        except ValueError:
            continue
        for tid_dir in glob.glob(f"{pid_dir}/task/[0-9]*"):
            try:
                tid = int(Path(tid_dir).name)
            except ValueError:
                continue
            st = _read_tid_stat(pid, tid)
            if st is not None:
                t0_ticks[(pid, tid)] = st

    t_start = time.monotonic()
    time.sleep(max(0.05, sample_window_s))
    elapsed = max(1e-3, time.monotonic() - t_start)

    threads: list[dict[str, Any]] = []
    for (pid, tid), (comm, _, ticks0) in t0_ticks.items():
        st1 = _read_tid_stat(pid, tid)
        if st1 is None:
            continue
        comm1, state1, ticks1 = st1
        cpu_pct = ((ticks1 - ticks0) / clk_tck) / elapsed * 100.0
        if cpu_pct >= 20.0:
            wchan = None
            try:
                wchan = Path(f"/proc/{pid}/task/{tid}/wchan").read_text(encoding="utf-8").strip()
            except OSError:
                wchan = None
            threads.append({
                "pid": pid,
                "tid": tid,
                "name": comm1 or comm,
                "cpu_pct": round(cpu_pct, 1),
                "state": state1,
                "wchan": wchan,
            })
    threads.sort(key=lambda x: x["cpu_pct"], reverse=True)

    return {
        "mem_total_gib": round(mem_total_kib / (1024.0 * 1024.0), 3),
        "mem_available_gib": round(mem_avail_kib / (1024.0 * 1024.0), 3),
        "gtt_used_gib": round(gtt_used_gib, 3) if gtt_used_gib is not None else None,
        "gtt_total_gib": round(gtt_total_gib, 3) if gtt_total_gib is not None else None,
        "drm_fdinfo_unique_gib": round(drm_unique_gib, 3) if drm_unique_gib is not None else None,
        "power_profile": power_profile,
        "klog_lines": klog_lines,
        "klog_readable": klog_readable,
        "temps_c": temps_c,
        "threads": threads,
    }


@dataclass
class UMAEnvReport:
    passed: bool
    status: str  # "PASS" | "WARN" | "FAIL"
    mem_total_gib: float
    mem_available_gib: float
    estimated_need_gib: float | None
    peak_temp_c: float | None
    peak_temp_sensor: str | None
    power_profile: str | None
    klog_status: str  # "clean" | "fault" | "unreadable"
    klog_faults: list[str] = field(default_factory=list)
    spinning_threads: list[dict[str, Any]] = field(default_factory=list)
    failures: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def evaluate_uma_env(
    snapshot: dict[str, Any],
    *,
    schema_path: Path | None = None,
    gates_path: Path | None = None,
    temp_caution_c: float | None = None,
    temp_abort_c: float | None = None,
    min_available_mem_gib: float | None = None,
    max_gpu_pool_fraction: float | None = None,
    spinner_cpu_pct: float | None = None,
    require_clean_klog: bool | None = None,
    require_thermal: bool = False,
    require_klog: bool = False,
    model_filesize_gib: float | None = None,
    kv_gib: float = 0.0,
    has_drafter: bool = False,
) -> UMAEnvReport:
    """Validate a UMA environment snapshot and run fail-closed thermal, memory, klog, and spinner checks."""
    if not isinstance(snapshot, dict):
        raise ValueError("Input JSON root must be an object")
    if not isinstance(require_thermal, bool):
        raise ValueError(f"require_thermal must be a boolean (got {require_thermal!r})")
    if not isinstance(require_klog, bool):
        raise ValueError(f"require_klog must be a boolean (got {require_klog!r})")
    schema = load_schema_fail_closed(schema_path)
    gate_cfg = load_gates_section_fail_closed("uma_thermal_memory_gate", gates_path)

    eff_temp_caution = _check_finite(
        "temp_caution_c",
        gate_cfg["temp_caution_c"] if temp_caution_c is None else temp_caution_c,
        min_val=0.0,
    )
    eff_temp_abort = _check_finite(
        "temp_abort_c",
        gate_cfg["temp_abort_c"] if temp_abort_c is None else temp_abort_c,
        min_val=0.0,
    )
    if eff_temp_abort <= eff_temp_caution:
        raise ValueError(f"temp_abort_c ({eff_temp_abort}) must exceed temp_caution_c ({eff_temp_caution})")

    eff_min_avail = _check_finite(
        "min_available_mem_gib",
        gate_cfg["min_available_mem_gib"] if min_available_mem_gib is None else min_available_mem_gib,
        min_val=0.0,
    )
    eff_max_gpu_frac = _check_finite(
        "max_gpu_pool_fraction",
        gate_cfg["max_gpu_pool_fraction"] if max_gpu_pool_fraction is None else max_gpu_pool_fraction,
        min_val=0.0,
    )
    if eff_max_gpu_frac <= 0.0 or eff_max_gpu_frac > 1.0:
        raise ValueError(f"max_gpu_pool_fraction must be in (0.0, 1.0] (got {eff_max_gpu_frac})")

    eff_spinner_pct = _check_finite(
        "spinner_cpu_pct",
        gate_cfg["spinner_cpu_pct_threshold"] if spinner_cpu_pct is None else spinner_cpu_pct,
        min_val=0.0,
    )
    eff_req_klog = (
        gate_cfg["require_clean_klog"] if require_clean_klog is None else require_clean_klog
    )
    if not isinstance(eff_req_klog, bool):
        raise ValueError(f"require_clean_klog must be a boolean (got {eff_req_klog!r})")

    if not isinstance(snapshot, dict):
        raise ValueError("UMA environment snapshot must be a JSON object")

    for req_key in schema["required"]:
        if req_key not in snapshot:
            raise ValueError(f"Missing required field {req_key!r} per {schema.get('title', 'schema')}")

    mem_total = _check_finite("mem_total_gib", snapshot["mem_total_gib"], min_val=0.0)
    mem_avail = _check_finite("mem_available_gib", snapshot["mem_available_gib"], min_val=0.0)
    if mem_total <= 0.0:
        raise ValueError("mem_total_gib must be > 0 (fail-closed on empty/zero memory telemetry)")
    if mem_avail > mem_total:
        raise ValueError(f"mem_available_gib ({mem_avail}) cannot exceed mem_total_gib ({mem_total})")

    gtt_used: float | None = None
    gtt_tot: float | None = None
    if snapshot.get("gtt_used_gib") is not None:
        gtt_used = _check_finite("gtt_used_gib", snapshot["gtt_used_gib"], min_val=0.0)
    if snapshot.get("gtt_total_gib") is not None:
        gtt_tot = _check_finite("gtt_total_gib", snapshot["gtt_total_gib"], min_val=0.0)
    if snapshot.get("drm_fdinfo_unique_gib") is not None:
        _check_finite("drm_fdinfo_unique_gib", snapshot["drm_fdinfo_unique_gib"], min_val=0.0)
    if gtt_used is not None and gtt_tot is not None and gtt_used > gtt_tot:
        raise ValueError(f"gtt_used_gib ({gtt_used}) cannot exceed gtt_total_gib ({gtt_tot})")

    temps_raw = snapshot["temps_c"]
    if not isinstance(temps_raw, dict):
        raise ValueError("temps_c must be an object mapping sensor -> Celsius")
    temps_clean: dict[str, float] = {}
    for sensor, val in temps_raw.items():
        temps_clean[str(sensor)] = _check_finite(f"temps_c[{sensor!r}]", val)

    threads_raw = snapshot["threads"]
    if not isinstance(threads_raw, list):
        raise ValueError("threads must be a list")

    raw_klog_lines = snapshot.get("klog_lines")
    if raw_klog_lines is not None:
        if not isinstance(raw_klog_lines, list) or any(not isinstance(x, str) for x in raw_klog_lines):
            raise ValueError("klog_lines must be a list of strings (or null)")

    failures: list[str] = []
    warnings: list[str] = []

    # 1. Memory headroom, empirical RAM-formula gate & GTT pool check (including existing gtt_used_gib)
    if mem_avail < eff_min_avail:
        failures.append(
            f"Available memory {mem_avail:.2f} GiB < hard abort floor {eff_min_avail:.2f} GiB"
        )

    est_need: float | None = None
    if model_filesize_gib is not None:
        m_gib = _check_finite("model_filesize_gib", model_filesize_gib, min_val=0.0)
        k_gib = _check_finite("kv_gib", kv_gib, min_val=0.0)
        est_need = m_gib * 1.05 + 0.67 + (0.50 if has_drafter else 0.0) + k_gib
        if mem_avail - est_need < eff_min_avail:
            failures.append(
                f"Projected UMA footprint {est_need:.2f} GiB leaves {mem_avail - est_need:.2f} GiB < {eff_min_avail:.2f} GiB floor"
            )
        if gtt_tot is not None:
            used_now = gtt_used or 0.0
            total_gtt_demand = used_now + est_need
            pool_cap = gtt_tot * eff_max_gpu_frac
            if total_gtt_demand > pool_cap:
                failures.append(
                    f"Projected GTT demand {total_gtt_demand:.2f} GiB (used {used_now:.2f} + need {est_need:.2f}) "
                    f"exceeds {eff_max_gpu_frac * 100.0:.0f}% of GTT pool ({gtt_tot:.2f} GiB, cap {pool_cap:.2f} GiB)"
                )
    elif gtt_tot is not None and gtt_used is not None and gtt_used > gtt_tot * eff_max_gpu_frac:
        failures.append(
            f"Current GTT usage {gtt_used:.2f} GiB exceeds {eff_max_gpu_frac * 100.0:.0f}% of GTT pool ({gtt_tot:.2f} GiB)"
        )

    # 2. Thermal gate (90 C caution, 95 C non-ECC bit-flip abort; never silently PASS empty temps_c)
    peak_temp: float | None = None
    peak_sensor: str | None = None
    if temps_clean:
        peak_sensor, peak_temp = max(temps_clean.items(), key=lambda kv: kv[1])
        if peak_temp >= eff_temp_abort:
            failures.append(
                f"THERMAL ABORT: {peak_sensor} at {peak_temp:.1f} C >= {eff_temp_abort:.1f} C (non-ECC bit-flip cliff)"
            )
        elif peak_temp >= eff_temp_caution:
            warnings.append(
                f"Thermal caution: {peak_sensor} at {peak_temp:.1f} C >= {eff_temp_caution:.1f} C"
            )
    else:
        msg = f"no_thermal_sensors_reported: temps_c is empty; thermal safety (< {eff_temp_abort:.1f} C) could not be verified"
        if require_thermal:
            failures.append(msg)
        else:
            warnings.append(msg)

    # 3. Kernel log (klog) inspection
    klog_faults: list[str] = []
    if raw_klog_lines is None:
        klog_status = "unreadable"
        msg = (
            "klog_unreadable: kernel log unavailable without privileges or omitted from fixture; "
            "cannot confirm zero GPU page faults / ring timeouts / hardware errors"
        )
        if require_klog:
            failures.append(msg)
        elif eff_req_klog:
            warnings.append(msg)
    else:
        klog_faults = scan_klog_lines(raw_klog_lines)
        if klog_faults:
            klog_status = "fault"
            if eff_req_klog:
                failures.append(
                    f"Kernel log (klog) fault detected ({len(klog_faults)} match(es)): {klog_faults[0]}"
                )
        else:
            klog_status = "clean"

    # 4. Power profile check
    power_profile = snapshot.get("power_profile")
    if power_profile is not None and not isinstance(power_profile, str):
        raise ValueError(f"power_profile must be a string or null (got {type(power_profile).__name__})")
    if isinstance(power_profile, str) and power_profile.strip().lower() == "performance":
        warnings.append(
            "Power profile is 'performance': on shared-TDP UMA decode, 'quiet' or 'balanced' typically cuts J/tok and avoids the 96 C thermal cliff."
        )

    # 5. Spinning host CPU thread detection (> 85% CPU)
    spinners: list[dict[str, Any]] = []
    for idx, th in enumerate(threads_raw):
        if not isinstance(th, dict) or "name" not in th or "cpu_pct" not in th:
            raise ValueError(f"threads[{idx}] must have 'name' and 'cpu_pct'")
        cpu = _check_finite(f"threads[{idx}].cpu_pct", th["cpu_pct"], min_val=0.0)
        if cpu > eff_spinner_pct:
            spinners.append(th)
            tname = str(th["name"])
            wchan = str(th.get("wchan") or "")
            if "asyncevents" in tname.lower() or "hsa" in tname.lower() or wchan == "0":
                warnings.append(
                    f"Spinning host thread detected ({tname} at {cpu:.1f}% CPU, wchan={wchan!r}): "
                    "ensure BlockingSync is enabled; if ROCm AsyncEventsLoop, DO NOT set AMD_DIRECT_DISPATCH=0 (-15.6% tok/s & breaks T=0 parity)."
                )
            else:
                warnings.append(
                    f"High-CPU background thread ({tname} at {cpu:.1f}% CPU) may steal shared-TDP power or UMA bandwidth during A/B runs."
                )

    if failures:
        status = "FAIL"
        passed = False
    elif warnings:
        status = "WARN"
        passed = True
    else:
        status = "PASS"
        passed = True

    return UMAEnvReport(
        passed=passed,
        status=status,
        mem_total_gib=mem_total,
        mem_available_gib=mem_avail,
        estimated_need_gib=round(est_need, 3) if est_need is not None else None,
        peak_temp_c=peak_temp,
        peak_temp_sensor=peak_sensor,
        power_profile=power_profile,
        klog_status=klog_status,
        klog_faults=klog_faults,
        spinning_threads=spinners,
        failures=failures,
        warnings=warnings,
    )


def run_self_test() -> int:
    # 1. Clean UMA box with clean klog passes with status PASS
    clean = {
        "mem_total_gib": 31.2,
        "mem_available_gib": 24.5,
        "gtt_used_gib": 1.2,
        "gtt_total_gib": 24.0,
        "power_profile": "quiet",
        "klog_lines": [],
        "temps_c": {"amdgpu:edge": 58.0, "k10temp:Tctl": 61.0},
        "threads": [{"pid": 100, "tid": 101, "name": "decode_worker", "cpu_pct": 7.8, "state": "S", "wchan": "futex"}],
    }
    r_ok = evaluate_uma_env(clean, model_filesize_gib=14.1, kv_gib=2.0, has_drafter=True)
    assert r_ok.passed and r_ok.status == "PASS" and r_ok.klog_status == "clean"

    # 2. 96 C thermal cliff & empty temps_c checks
    hot = dict(clean, temps_c={"amdgpu:edge": 96.0})
    r_hot = evaluate_uma_env(hot)
    assert not r_hot.passed and r_hot.status == "FAIL" and any("THERMAL ABORT" in f for f in r_hot.failures)

    no_temp = dict(clean, temps_c={})
    r_notemp_warn = evaluate_uma_env(no_temp)
    assert r_notemp_warn.status == "WARN" and any("no_thermal_sensors_reported" in w for w in r_notemp_warn.warnings)
    r_notemp_fail = evaluate_uma_env(no_temp, require_thermal=True)
    assert not r_notemp_fail.passed and r_notemp_fail.status == "FAIL"

    # 3. 94.8% AsyncEventsLoop spinner triggers WARN with AMD_DIRECT_DISPATCH=0 prohibition
    spin = dict(
        clean,
        threads=[{"pid": 200, "tid": 201, "name": "AsyncEventsLoop", "cpu_pct": 94.8, "state": "R", "wchan": "0"}],
    )
    r_spin = evaluate_uma_env(spin)
    assert r_spin.passed and r_spin.status == "WARN" and len(r_spin.spinning_threads) == 1
    assert any("AMD_DIRECT_DISPATCH=0" in w for w in r_spin.warnings)

    # 4. klog fault (including ECC fault with 'enabled' on same line), --require-klog & GTT overcommit fail closed
    klog_bad = dict(clean, klog_lines=["amdgpu 0000:65:00.0: Memory access fault by GPU node-1"])
    r_klog = evaluate_uma_env(klog_bad)
    assert not r_klog.passed and r_klog.status == "FAIL" and r_klog.klog_status == "fault"

    klog_ecc_enabled = dict(clean, klog_lines=["RAS ECC uncorrectable error (ECC enabled)"])
    r_ecc = evaluate_uma_env(klog_ecc_enabled)
    assert not r_ecc.passed and r_ecc.status == "FAIL" and r_ecc.klog_status == "fault"

    no_klog = dict(clean)
    del no_klog["klog_lines"]
    r_noklog_fail = evaluate_uma_env(no_klog, require_klog=True)
    assert not r_noklog_fail.passed and r_noklog_fail.status == "FAIL" and r_noklog_fail.klog_status == "unreadable"

    gtt_busy = dict(clean, mem_total_gib=64.0, mem_available_gib=40.0, gtt_used_gib=12.0, gtt_total_gib=24.0)
    r_gtt = evaluate_uma_env(gtt_busy, model_filesize_gib=16.0, kv_gib=1.0)
    assert not r_gtt.passed and r_gtt.status == "FAIL" and any("GTT" in f for f in r_gtt.failures)

    # 5. Low memory (< 0.5 GiB), non-dict root, NaN, missing schema/gates fail-closed
    oom = dict(clean, mem_available_gib=0.3)
    r_oom = evaluate_uma_env(oom)
    assert not r_oom.passed and r_oom.status == "FAIL"

    for bad_fn in (
        lambda: evaluate_uma_env(None),  # type: ignore[arg-type]
        lambda: evaluate_uma_env([]),  # type: ignore[arg-type]
        lambda: evaluate_uma_env(dict(clean, mem_available_gib=float("nan"))),
    ):
        try:
            bad_fn()
        except ValueError:
            pass
        else:
            raise AssertionError("Expected ValueError on planted fail-closed fault")

    for missing_fn in (
        lambda: evaluate_uma_env(clean, schema_path=Path("/nonexistent/uma_env.schema.json")),
        lambda: evaluate_uma_env(clean, gates_path=Path("/nonexistent/gates.yaml")),
    ):
        try:
            missing_fn()
        except FileNotFoundError:
            pass
        else:
            raise AssertionError("Expected FileNotFoundError on missing schema or gates.yaml")

    print("check_uma_env.py --self-test: PASS (5/5 checks)")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Optifer v2 read-only Linux/UMA preflight probe")
    p.add_argument("--self-test", action="store_true", help="Run deterministic fail-closed self-tests")
    p.add_argument("--fixture", type=Path, default=None, help="Evaluate a deterministic JSON fixture instead of live /proc")
    p.add_argument("--json", action="store_true", help="Output structured JSON report")
    p.add_argument("--schema", type=Path, default=None, help="Override schema path")
    p.add_argument("--gates", type=Path, default=None, help="Override reference/gates.yaml path")
    p.add_argument("--require-thermal", action="store_true", help="Fail closed when temps_c reports zero sensors")
    p.add_argument("--require-klog", action="store_true", help="Fail closed when kernel log (klog) is unreadable or omitted")
    p.add_argument("--model-gib", type=float, default=None, help="Model weight filesize in GiB for RAM-formula check")
    p.add_argument("--kv-gib", type=float, default=0.0, help="Target KV cache footprint in GiB")
    p.add_argument("--drafter", action="store_true", help="Include 0.50 GiB drafter overhead in RAM-formula check")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.self_test:
        return run_self_test()
    try:
        if args.fixture is not None:
            snapshot = json.loads(args.fixture.read_text(encoding="utf-8"))
        else:
            snapshot = probe_live_linux_env()
        if not isinstance(snapshot, dict):
            raise ValueError("Input JSON root must be an object")
        rep = evaluate_uma_env(
            snapshot,
            schema_path=args.schema,
            gates_path=args.gates,
            require_thermal=args.require_thermal,
            require_klog=args.require_klog,
            model_filesize_gib=args.model_gib,
            kv_gib=args.kv_gib,
            has_drafter=args.drafter,
        )
    except (FileNotFoundError, ValueError, json.JSONDecodeError) as exc:
        print(f"ERROR (fail-closed): {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(rep.to_dict(), indent=2))
    else:
        print(
            f"[{rep.status}] mem_avail={rep.mem_available_gib:.2f}/{rep.mem_total_gib:.2f} GiB "
            f"peak_temp={rep.peak_temp_c} C ({rep.peak_temp_sensor}) profile={rep.power_profile} "
            f"klog={rep.klog_status} spinners={len(rep.spinning_threads)}"
        )
        for w in rep.warnings:
            print(f"  WARN: {w}")
        for f in rep.failures:
            print(f"  FAIL: {f}")
    return 0 if rep.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
