---
doc_id: triage-t5-oom-or-uma-thrash
tier: T1:UNIV
scope: [any, uma, amd_rdna35_uma, apple_metal_uma, intel_xpu, kv_codec]
last_verified: 2026-12-08
---

# T5: OOM, GTT Pool Exhaustion, or UMA Thrash Triage

**Symptom Scope:** Model load fails with `bad_alloc` or intermittent GPU page faults (`klog` errors), `MemAvailable` collapses `< 0.5 GiB` causing swap thrash, H2D load crawls at `2-58 MB/s`, server hangs on exit, or UMA memory overcommits despite Linux cgroups. Do **not** rely on `cgroup memory.max` (`DEAD-36`) or leave ROCm 7.2.4 VMM bit `0x04` enabled (`DEAD-34`).

## 1. Visual Debugging Loop

```mermaid
flowchart TD
    S0["OOM, GTT Exhaustion, Page Fault, or Thrash"] --> L0{"L0: klog GPU Page Fault or Hanging Load/Exit?"}
    L0 -->|"VMM Page Fault"| F0["Disable ROCm VMM Offset Bit 0x04 (Verify 100/100)"]
    L0 -->|"Slow Load / Exit Hang"| F1["Use Buffered H2D Staging & _Exit() Shutdown"]
    L0 -->|"klog Clean"| L1{"L1: Empirical Residency Formula Fits <= 95% Pool?"}
    L1 -->|"No (Over Budget)"| F2["Shrink Context, Switch Validated turbo6 KV, or Tighter Quant"]
    L1 -->|"Yes"| L2{"L2: Hidden Allocator, Mixed KV Pool, or Cgroup Leak?"}
    L2 -->|"Yes"| F3["Deduplicate DRM fdinfo, Fix Aligned KV Stride, Unload Idle"]
    L2 -->|"No"| L3{"L3: MALL Thrash or NVMe APST Wake Stalls?"}
    L3 -->|"Yes"| F4["Add Nontemporal GDN Streaming & Bound NVMe APST"]
    L3 -->|"Clean"| DONE["Pass check_uma_env (MemAvail >= 0.5 GiB, klog=0) -> DONE"]
    F0 --> V0{"Re-Run check_uma_env + Full-Fill Load Test"}
    F1 --> V0
    F2 --> V0
    F3 --> V0
    F4 --> V0
    V0 -->|"Resolved"| DONE
    V0 -->|"Unresolved (< 3 Strikes)"| L0
    V0 -->|"3 Strikes"| STOP3["CIRCUIT BREAKER: Reduce Context / Model Footprint"]
```

## 2. Deterministic State-Transition Table

| State | Trigger | Minimal Probe | Threshold | Next State | Stop/Escalate |
|---|---|---|---|---|---|
| **S0** | Load failure, OOM, fault, or swap thrash | Run `python3 scripts/optifer.py triage --symptom T5` + `scripts/check_uma_env.py --model-gib <M> --kv-gib <K> --json` | Identify fault class: `klog` page fault, slow H2D/exit hang, or pool overflow | L0 | Abort load before host OOM killer triggers (`MemAvailable < 0.5 GiB`) |
| **L0** | Entry from `S0` or retry | Inspect `klog` (`dmesg`) for GPU page faults (`OPT-49`), load transfer MB/s (`OPT-46`), and clean exit timing (`DEAD-38`) | `klog` clean (`0` faults), load speed nominal, clean process exit | L1, F0, or F1 | `13/70` load faults on `gfx1151` ROCm 7.2.4 point straight to VMM bit `0x04` (`DEAD-34`) |
| **F0** | Load-time GPU page fault | Disable VMM second-offset work-set mapping (`IK2_MEMTRIM` bit `0x04`, `OPT-49`, `DEAD-34`) | `0` page faults across repeated loads (`klog=0`) | V0 | Revisit only when newer ROCm/KFD passes `100/100` interleaved loads |
| **F1** | `2-58 MB/s` load crawl or exit hang | Replace direct `hipMemcpyAsync` from file-backed `mmap` with buffered/pre-faulted reads (`OPT-46`, `DEAD-35`); replace `exit()`/`fflush(NULL)` with explicit flush + `_Exit()` (`DEAD-38`) | Load bandwidth restored; clean instant shutdown | V0 | Blocking stdin threads lock glibc stdio during `fflush(NULL)` |
| **L1** | Driver & I/O clean | Compute empirical residency: `need = filesize * 1.05 + compute_buffers + drafter + ctx * kv_bytes_per_tok` (`OPT-41`) | `need <= 0.95 * gpu_pool` AND `MemAvailable >= 0.5 GiB` at full context fill | L2 or F2 | Never use Linux `cgroup memory.max` to cap GTT/TTM UMA pools (`DEAD-36`) |
| **F2** | Exceeds UMA/GTT pool cap | Enable depth-validated `turbo6` KV (`25,088` vs `65,536 B/tok` FP16, `OPT-26`), pick smaller `>= 82%`-BW weight quant (`OPT-21`), or cap `max_context` | Empirical formula fits `<= 95%` pool with `>= 0.5 GiB` host headroom | V0 | Validate `turbo6` depth KLD `>= 512` positions via `T4` before deploying |
| **L2** | Formula fits yet RAM still high | Check DRM `fdinfo` unique-buffer residency (`OPT-55`), stale loaded servers (`DEAD-37`), and aligned KV slot pools (`OPT-29`) | Zero duplicate/stale KFD queues; no wasted aligned mixed-plane KV slots (`DEAD-20`) | L3 or F3 | Mixed `K6/V4` inside shared aligned pools saves `0` bytes (`DEAD-20`) |
| **F3** | Hidden pool bloat or stale server | Tear down idle GPU servers (`OPT-45`), deduplicate DRM `fdinfo` accounting (`OPT-55`), drop unvalidated mixed-plane slots (`OPT-29`), check `N=1` split-K tile (`DEAD-19`) | True residency matches formula at full context fill | V0 | State both context fill and GPU+CPU totals in every memory report (`OPT-41`) |
| **L3** | Residency fits cleanly | Check `32 MB` MALL cache thrash from `GDN` state writes (`OPT-28`) and mid-step NVMe APST wake stalls (`OPT-46`) | Zero swap/NVMe wake spikes; clean cache streaming | F4 or DONE | Embedding reads waking a sleeping NVMe add multi-millisecond step spikes |
| **F4** | Cache or NVMe wake thrash | Enable nontemporal (`slc`/`dlc`) streaming on `GDN` recurrent state (`OPT-28`) and bound NVMe APST latency tolerance (`OPT-46`) | Step latency variance stabilizes | V0 | Verify step-period ABBA via `scripts/verify_ab.py` |
| **V0** | Post-fix verification | Run `python3 scripts/check_uma_env.py --model-gib <M> --kv-gib <K> [--drafter] --json` at full target context | Exit code `0`, `MemAvailable >= 0.5 GiB`, pool `<= 95%`, `klog=0` | DONE, L0, or STOP3 | `3` strikes -> `STOP3` circuit breaker |
| **DONE** | Memory & load hygiene green | Record full-fill residency receipt in `playbooks/deploy_gate_checklist.md` | `check_uma_env.py` exits `0` | DONE | Cleared to benchmark or deploy |
| **STOP3** | `3` consecutive misses | Hard-cap context length or drop drafter/vision concurrency until physical pool fits | Report exact byte deficit vs physical UMA cap | STOP3 | Never run with `MemAvailable < 0.5 GiB` |

## 3. One-Variable Protocol & Dead-End Guards
- **Log `PREDICT` & `wrong_if` before every edit** (e.g., `PREDICT: switching FP16 KV to depth-validated turbo6 frees ~40 KB/tok and holds 262K fill inside 95% GTT pool with MemAvailable >= 0.5 GiB; wrong_if: check_uma_env.py fails or depth KLD >= 5e-4`).
- **Known dead ends to skip (`python3 scripts/optifer.py dead-ends --category serving_memory`):** `DEAD-19` (oversized `N=1` split-K KV tile), `DEAD-20` (mixed K6/V4 in aligned slot pools), `DEAD-34` (ROCm 7.2.4 VMM bit `0x04`), `DEAD-35` (file-`mmap` direct H2D DMA), `DEAD-36` (`cgroup memory.max` for GTT), `DEAD-38` (`exit()`/`fflush(NULL)` with blocking stdin).
