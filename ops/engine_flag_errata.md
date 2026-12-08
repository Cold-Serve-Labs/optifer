---
doc_id: ops-engine-flag-errata
tier: T3:ENGINE
scope: [any, uma, amd_rdna35_uma, kv_codec, spec_decode]
last_verified: 2026-12-08
versions:
  - "llama.cpp (HIP/Metal, 2026-11 snapshots)"
  - "gufo / tubo (v0.31 – v0.35 + Cold-Serve HIP extensions)"
  - "maya-ik2 (HIP MoE engine, deploy-w5/w6 2026-11-28)"
reverify_by: 2027-06-08
---

# Ops Errata — Engine Flag, Cache & Shutdown Pitfalls (`T3:ENGINE`)

> **Tier-3 Version-Pinned Advisory (`L0`):** Engine-specific flag traps for `llama.cpp`, `gufo` (upstream open-source HIP/ROCm engine), `tubo` (Cold-Serve Labs' HIP fork, `https://coldservelabs.com`), and `maya-ik2` (custom HIP sparse-MoE backend with `IK2_*` runtime flags; see [glossary.md](../reference/glossary.md)).
>
> **Scope Boundary (Do Not Duplicate):** For generic `vLLM`, `SGLang`, `ExLlama`, or broad `llama.cpp` serving-flag hill-climbing sweeps, use [`sybil-solutions/inference-optimisation-skill`](https://github.com/sybil-solutions/inference-optimisation-skill). Optifer maintains only the engine flag errata that directly impact UMA memory safety, bit-exactness gates, rotated KV fast paths, and clean host-loop execution.

---

## F01 — Unified-Memory RAM Cache Duplication (`--parallel 1 --cache-ram 0` & `gufo v0.31` `0` vs `off`)
- **Evidence:** `SERVE-cacheram`, `W-port031-ram` (`OPT-41`)
- **Symptom:** Leaving host prompt RAM caching enabled on a unified-memory box duplicates buffers already backed by shared UMA DRAM and exhausts the 24 GiB headroom. In `gufo v0.31`, `--cache-ram-bytes 0` silently changed meaning from "degrade to remaining headroom" to "auto = half of free RAM", throwing `std::bad_alloc` at 64K loads on a 32 GB box.
- **Affected stack / version:** `llama.cpp` (single-user UMA serving) and `gufo` / `tubo` `v0.31+`.
- **Mitigation:** On single-seat UMA `llama.cpp`, pass `--parallel 1 --cache-ram 0`. On `gufo` / `tubo` `v0.31+`, pass `--cache-ram-bytes off` (never `0`) and diff `--help` defaults after every upstream merge.
- **Re-verify command:**
  ```bash
  <engine_bin> --help | grep -E "cache-ram|parallel"
  python3 scripts/check_uma_env.py --model-gib 14.1 --kv-gib 3.2 --json
  ```
- **Expiry / sunset condition:** Engine automatically disables duplicate host RAM caches when unified memory is detected and keeps CLI `0` semantics invariant across releases.

---

## F02 — `--speed-mode exact` Default vs Opt-In `fast` Preset & Launcher Flag Pinning
- **Evidence:** `SD-exact-scope`, `SD-fastmode`, `SD-policy`, `W-s2fix-ab-1127`, `W-fuse0-ab-1125` (`OPT-12`, `OPT-34`, `OPT-35`)
- **Symptom:** (a) Bundling lossy levers (`S2-MoE M=24`, draft width 6, prompt lookup, chunked GDN) into a default fast mode broke exactness and even lost net speed (`44.49 vs 45.43 tok/s`, `DEAD-30`; code `-10.1%` / JSON `-17.2%`, `DEAD-23`). (b) Enabling a timing-driven adaptive draft policy breaks `T=0` run-to-run identity (`SD-policy`). (c) Wrapper scripts that pin legacy bitmasks (e.g., `IK2_FUSE_MASK=0xf14f`) silently override newly deployed engine defaults (`W-fuse0-ab-1125`).
- **Affected stack / version:** `tubo` / `gufo` and `maya-ik2` (`2026-10` to `2026-11`).
- **Mitigation:** Keep `--speed-mode exact` as default; require any lossy lever to print its measured KLD and top-1 delta at startup. Use `--draft-policy fixed` during any exactness/identity check, and audit wrapper env files against engine defaults on every deploy (`OPT-07`).
- **Re-verify command:**
  ```bash
  python3 scripts/verify_kld.py kld_report.json --max-kld 0.0005 --min-top1 0.99 --min-positions 224 --json
  # Verify active launcher env contains no stale pinned masks overriding new defaults.
  ```
- **Expiry / sunset condition:** Engine prints an active-lever summary banner + exactness classification at startup and refuses conflicting legacy env masks.

---

## F03 — Rotated KV (`turbo6`) Silent Fast-Path Fallback & `turbo4`-Only On-Demand KV
- **Evidence:** `W-t6-gaps-1124`, `W-t6pf-gpu-1124`, `W-kv9-turbo4only`, `KV-mixed-planes` (`OPT-26`, `OPT-27`, `OPT-29`)
- **Symptom:** (a) Enabling `turbo6` KV on `maya-ik2` initially switched off fast prefill attention and `DSpark` (`!g_kv_t6` guard), dropping 65K prefill to `135 tok/s` until bit-exact single-visit decoding (`W-t6pf-gpu-1124`) landed. (b) In `gufo` / `tubo`, on-demand 2 MiB registered KV cells (`GUFO_DEV_MEMTRIM_9`) apply only to `turbo4` KV, silently leaving `fp16` / `fp32` KV fully allocated at load (`W-kv9-turbo4only`). (c) Mixing `K6/V4` inside aligned slot pools saves `0` bytes (`DEAD-20`).
- **Affected stack / version:** `gufo` / `tubo` (`v0.31–v0.35`) and `maya-ik2` (`2026-11`).
- **Mitigation:** Whenever toggling a KV cache format flag, audit every fast path (prefill attention, decode reader, speculative window reader, on-demand cell allocator) via trace or startup log to confirm zero silent fallbacks.
- **Re-verify command:**
  ```bash
  # Compare 4K/16K prefill tok/s and GTT footprint at load between FP16 KV and turbo6 KV via verify_ab.py.
  python3 scripts/verify_ab.py kv_prefill_ab.json --drop-warmup 1 --min-pairs 9 --min-d-over-se 2.0 --json
  ```
- **Expiry / sunset condition:** Unified KV dispatch supports `fp16` and `turbo4/5/6` across all prefill, decode, speculative, and demand-allocation paths with explicit startup warnings on any fallback.

---

## F04 — Upstream `gufo` Hardcoded `4 GiB` Host-Reserve HTTP 503 Rejection
- **Evidence:** `W-upmain-hostreserve`, `SERVE-dfceiling` (`OPT-41`)
- **Symptom:** Upstream `gufo` rejects chat requests with `HTTP 503 insufficient_memory` whenever `MemAvailable - 4 GiB` (`kHostSnapshotHeadroomBytes`, compile-time `constexpr`, no CLI/env flag) falls below prompt state (`64 KiB/prompt token`), capping 27B serving on 32 GB UMA boxes to 1–2 short sessions.
- **Affected stack / version:** Upstream `gufo` main since `2026-11-10` (`src/ext/host_budget.hpp:28`).
- **Mitigation:** Log `host_available_mib` at `load_completed`, count HTTP `503` responses explicitly in benchmark harnesses (never silently drop failed requests), and reject arms starting below `4,608 MiB` available when benchmarking against upstream main.
- **Re-verify command:**
  ```bash
  # Inspect server load log for host_available_mib and assert 0 HTTP 503 responses across benchmark sweep.
  ```
- **Expiry / sunset condition:** Upstream exposes a configurable CLI flag for snapshot headroom or accounts UMA GTT headroom dynamically.

---

## F05 — Clean-Exit `stdin` Reader Thread Deadlock (`exit()` / `fflush(NULL)`)
- **Evidence:** `W-prexit-1125`, `DEAD-38` (`OPT-46`)
- **Symptom:** CLI/server `--serve` mode hangs indefinitely on shutdown (commonly misdiagnosed as a HIP/ROCm teardown hang). `/proc/<pid>/task/*/wchan` reveals a detached `stdin` reader thread holding glibc's `stdin` `FILE` lock inside `getline(std::cin)` while `exit()` / `fflush(NULL)` waits forever.
- **Affected stack / version:** C++ servers on Linux `glibc 2.44` (observed in `maya-ik2` `--serve`).
- **Mitigation:** Flush `stdout` and `stderr` explicitly (`fflush(stdout); fflush(stderr);`) and terminate via `_Exit(code)`, or move `stdin` to non-blocking `poll()` with a shutdown pipe before calling `exit()`.
- **Re-verify command:**
  ```bash
  timeout 10 <server_bin> --serve < /dev/null
  # If hung, inspect: grep -H . /proc/<pid>/task/*/wchan
  ```
- **Expiry / sunset condition:** Server replaces detached blocking `getline(std::cin)` with a cancellable `poll()`/`eventfd` input loop and passes `100/100` clean shutdowns under `timeout 5`.

---

## F06 — NVMe APST Low-Power Wake Stalls on Out-of-Core Embedding Reads
- **Evidence:** `W-embbuf-wake`, `W-apst-cap-step` (`OPT-46`)
- **Symptom:** When a decode embedding row misses the engine's host LRU (`16 MiB`) and issues an `O_DIRECT` `pread` to NVMe after `>= 110 ms` idle, NVMe APST exit latency injects `~8.4 ms` stalls on `~20%` of multi-user decode steps (`1.83 ms/step` average penalty). Device numbering (`nvme0` vs `nvme1`) can also swap across reboots.
- **Affected stack / version:** Linux NVMe APST default latency tolerance (`100,000 us`) with `gufo` / `tubo` disk-backed embedding reads (tested on WD_BLACK SN850X).
- **Mitigation:** Keep embeddings resident in RAM/VRAM when memory allows, or verify device model via `/sys/class/nvme/nvmeN/model` before bounding `pm_qos_latency_tolerance_us` (e.g., `5000 us` dropped slow reads `229 -> 0` and read wait `1.83 -> 0.14 ms/step`, runtime-only, resets on reboot).
- **Re-verify command:**
  ```bash
  cat /sys/class/nvme/nvme*/model
  cat /sys/class/nvme/nvme*/power/pm_qos_latency_tolerance_us
  ```
- **Expiry / sunset condition:** Embeddings remain 100% RAM/GPU-resident or NVMe APST idle timeout exceeds maximum inter-step gap (`>= 2,000 ms`).
