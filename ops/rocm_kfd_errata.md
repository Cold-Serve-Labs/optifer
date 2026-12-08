---
doc_id: ops-rocm-kfd-errata
tier: T3:ENGINE
scope: [uma, amd_rdna35_uma, energy_thermal]
last_verified: 2026-12-08
versions:
  - "ROCm / HIP 7.2.4 (gfx1151)"
  - "Linux kernel 7.2 / amdgpu KFD & TTM"
  - "xrt 2.21.75 / xrt-plugin-amdxdna 2.21.75"
reverify_by: 2027-06-08
---

# Ops Errata — ROCm, HIP, KFD & AMD APU Runtime Traps (`T3:ENGINE`)

> **Tier-3 Version-Pinned Advisory (`L0`):** Driver and runtime errata verified against the pinned stack above. Never promote version-specific workarounds into universal laws (`core/`). Re-run each entry's verification command after any ROCm, kernel, or BIOS upgrade; retire entries once their expiry condition passes.

---

## E01 — Unserialized `rocprofv3` Start-Timestamp Overlap & Serialized Gap Inflation
- **Evidence:** `METHOD-rocprof-overlap`, `HOST-trace-unusable`, `DEAD-09` (`OPT-47`)
- **Symptom:** Unserialized `rocprofv3 --kernel-trace` reports overlapping kernel start timestamps (`8.9x` summed duration vs wall span, `76.4%` same-queue overlap), while fully serialized traces inflate inter-kernel idle gaps (`30%` phantom gap claim, `HOST-idle-retract`).
- **Affected stack / version:** ROCm `7.2.4` `rocprofv3` on `gfx1151` (Linux `amdgpu` / KFD).
- **Mitigation:** Use `AMD_SERIALIZE_KERNEL=3` for per-kernel duration attribution, verify `sum(durations) <= wall_span`, and price small kernels via removal screening in unstamped ABBA (`scripts/verify_ab.py`). Never compute idle gaps by subtracting raw `rocprofv3` start/end timestamps.
- **Re-verify command:**
  ```bash
  AMD_SERIALIZE_KERNEL=3 rocprofv3 --kernel-trace -- <short_inference_cmd>
  # Compare max(end)-min(start) against sum(end-start) on both serialized and unserialized traces.
  ```
- **Expiry / sunset condition:** Unserialized `rocprofv3` emits verified non-overlapping wave-issue timestamps whose `sum(end - start)` matches isolated `hipEvent` / removal probes within `2%`.

---

## E02 — Missing `hipDeviceScheduleBlockingSync` Steals Shared Package TDP
- **Evidence:** `PWR-blocksync-1130` (`OPT-45`)
- **Symptom:** Inference server process burns `~192%` host CPU while decoding (`100%` busy-wait synchronization thread), throttling shared-TDP APU GPU clocks and losing `3.9%–12.0%` decode throughput.
- **Affected stack / version:** ROCm / HIP `7.2.4` default device sync schedule on shared-TDP AMD APUs (`gfx1151`).
- **Mitigation:** Call `hipSetDeviceFlags(hipDeviceScheduleBlockingSync)` at device init (e.g., `IK2_BLOCKING_SYNC=1`, now default in `tubo` / `maya-ik2`).
- **Re-verify command:**
  ```bash
  python3 scripts/check_uma_env.py --json
  # Confirm decode worker thread shows sleeping wchan and < 15% CPU during active decode.
  ```
- **Expiry / sunset condition:** HIP runtime defaults to blocking host synchronization on integrated APUs without regressing multi-queue latency.

---

## E03 — `libhsa-runtime64` `AsyncEventsLoop` 95% Host CPU Spinner & `AMD_DIRECT_DISPATCH=0` Trap
- **Evidence:** `PWR-hsa-spinner-1202`, `PWR-direct-dispatch-neg-1202`, `DEAD-04` (`OPT-48`, `OPT-50`)
- **Symptom:** Even with `BlockingSync` active, `Runtime::AsyncEventsLoop` spins continuously at `94.8–97.6%` CPU (`wchan=0`, `State=R`) and resets affinity to all CPUs (`0-23`) inside `os::CreateThread`. Attempting to silence it via `AMD_DIRECT_DISPATCH=0` spawns `50+` indirect-dispatch threads, regresses decode **`-15.6%`** (`49.49 -> 41.78 tok/s`), worsens energy **`+16.8%` `J/tok`**, and breaks `T=0` SHA-256 repeatability (`0/3`).
- **Affected stack / version:** ROCm `7.2.4` (`libhsa-runtime64.so.1` + ROCclr `HwQueueTracker::ActiveSignal` leaving `DefaultSignal` with `EopEvent()==NULL` when `activeWait_==0`).
- **Mitigation:** **Keep `AMD_DIRECT_DISPATCH=1`.** Detect the spinner in preflight (`scripts/check_uma_env.py`), set `HSA_OVERRIDE_CPU_AFFINITY_DEBUG=0` only when pinning host threads to CCD0 (`0-5,12-17` on dual-CCD Ryzen AI Max+ 392), and wait for an upstream ROCclr fix.
- **Re-verify command:**
  ```bash
  python3 scripts/check_uma_env.py --json
  ps -L -o tid,pcpu,stat,wchan:24,comm -p <server_pid>
  # Check whether AsyncEventsLoop sleeps (wchan != 0, pcpu < 10%) under AMD_DIRECT_DISPATCH=1.
  ```
- **Expiry / sunset condition:** Upstream ROCclr patches `HwQueueTracker::ActiveSignal` under `activeWait_==0`, verified by balanced ABBA (`scripts/verify_ab.py`) achieving `< 10%` spinner CPU with `>= 0%` tok/s delta and `100%` `T=0` SHA-256 parity.

---

## E04 — VMM Second-Offset Work-Set Mapping (`MEMTRIM` Bit `0x04`) Load-Time GPU Page Faults
- **Evidence:** `W-loadfault-bit-1124`, `W-loadfault4-1124`, `DEAD-34` (`OPT-49`)
- **Symptom:** Intermittent `amdgpu` GPU page faults at model load (`13/70` loads faulted with bit `0x04` enabled vs `0/31` with bit `0x04` disabled).
- **Affected stack / version:** ROCm `7.2.4` HIP VMM on `gfx1151` / Linux kernel `7.2` `amdgpu` KFD.
- **Mitigation:** Disable VMM second-offset work-set mappings (`MEMTRIM` bit `0x04` off; e.g., mask `0x11` or `0x1f3` with `0x04` cleared) and enforce `klog == 0` in preflight and deploy gates.
- **Re-verify command:**
  ```bash
  dmesg -T | grep -iE "amdgpu.*(fault|hang|reset|ring)"
  # Run 100 consecutive interleaved model loads with bit 0x04 enabled and assert 0 kernel faults.
  ```
- **Expiry / sunset condition:** Newer ROCm + Linux kernel passes `100/100` interleaved model loads with second-offset VMM active and `klog == 0`.

---

## E05 — Loaded-Idle KFD Queue Power Leak (`+4.23 W`) & TTM Page-Pool Accounting
- **Evidence:** `PWR-idle-leak-1202`, `W-ttm-poollimit`, `RAM-cgroup`, `DEAD-36`, `DEAD-37` (`OPT-41`, `OPT-45`)
- **Symptom:** (a) An idle server holding open KFD queues (`19.26 GiB` GTT) prevents GFXOFF sleep and leaks `+4.23 W` continuously (`101.4 Wh/day`). (b) Linux cgroup `memory.max` ignores GTT allocations (`RAM-cgroup`), and freed GPU pages can linger in the kernel TTM page pool (capped at half of RAM unless `ttm.page_pool_size` is set at boot, `W-ttm-poollimit`).
- **Affected stack / version:** Linux kernel `7.2` `amdgpu` KFD / TTM + ROCm `7.2.4` on unified-memory APUs.
- **Mitigation:** Tear down or unload idle local inference servers between sessions. Budget memory via `RAM-formula` and `scripts/check_uma_env.py` (`MemAvailable >= 0.5 GiB` + GTT sysfs), never Linux cgroup caps.
- **Re-verify command:**
  ```bash
  python3 scripts/check_uma_env.py --model-gib 14.1 --kv-gib 3.2 --json
  # Measure idle wall/package watts with server loaded vs stopped over 120 s.
  ```
- **Expiry / sunset condition:** Driver unloads idle KFD queues cleanly (`< 0.2 W` delta vs no-server idle) and Linux DRM cgroup controller accounts GTT allocations end-to-end.

---

## E06 — Non-ECC `96 °C` Thermal Single-Bit VA Flip Cliff
- **Evidence:** `PWR-noundervolt-1201`, `PWR-profile-quiet-1202`, `DEAD-02`, `DEAD-03` (`OPT-42`, `OPT-43`)
- **Symptom:** Running sustained `Performance` profile or global Curve Optimizer / SMU undervolting pushes `gfx1151` to `96.0 °C`, triggering proven single-bit virtual-address hardware flips (`1 << 38`, `1 << 35`) and silent memory faults on non-ECC LPDDR5X.
- **Affected stack / version:** Non-ECC Strix Halo (`gfx1151`) laptops under sustained inference load.
- **Mitigation:** Enforce hard thermal monitoring (`90 °C` caution, `95 °C` abort via `scripts/check_uma_env.py`), default sustained decode to `Quiet` / `Balanced`, flatten fan curves to a `55%` plateau (`55–82 °C` + `100%` wall at `88 °C`), and ban global undervolting.
- **Re-verify command:**
  ```bash
  python3 scripts/check_uma_env.py --json
  # Assert temp_c < 90.0 (caution) and < 95.0 (abort), and klog == 0 after sustained 10-min decode.
  ```
- **Expiry / sunset condition:** Hardware provides full end-to-end ECC protection on SRAM and main DRAM with verified `> 15 °C` margin below Tjmax.

---

## E07 — Direct `hipMemcpyAsync` H2D from File-Backed GGUF `mmap` Crawl
- **Evidence:** `HOST-mmap-h2d-1122`, `DEAD-35` (`OPT-46`)
- **Symptom:** Copying weights via `hipMemcpyAsync` directly from a file-backed `mmap` of a large GGUF file crawls at `2–58 MB/s` under memory pressure.
- **Affected stack / version:** ROCm `7.2.4` HIP copy engine on Linux `7.2` under unified-memory pressure.
- **Mitigation:** Stage file reads through explicit buffered/pinned anonymous host chunks before calling `hipMemcpyAsync` H2D.
- **Re-verify command:**
  ```bash
  # Time 14 GiB GGUF load under tight MemAvailable (< 6 GiB free) and assert H2D throughput > 1,000 MB/s.
  ```
- **Expiry / sunset condition:** ROCm/Linux DMA engine handles file-backed `mmap` H2D at full storage/RAM bandwidth without stalling under pressure.

---

## E08 — HIP Graph Capture Any-Order Flag Drop & `hipBLAS` Pedantic Rejection
- **Evidence:** `N15`, `N17`, `TOOL-hipblas-pedantic-1122`
- **Symptom:** (a) HIP `7.2.4` graph capture silently drops the any-order launch flag, falling back from `241.1` to `228.4 GB/s` (`N15`). (b) `hipblasGemmEx` with `HIPBLAS_COMPUTE_32F_PEDANTIC` returns `status 7` (unsupported) on `gfx1151` (`TOOL-hipblas-pedantic-1122`).
- **Affected stack / version:** ROCm / HIP `7.2.4` on `gfx1151` (upstream graph fix merged `2026-07-29`, unverified on this stack, `N17`).
- **Mitigation:** Use `HIPBLAS_COMPUTE_32F` (never `PEDANTIC`) on `gfx1151`, and verify graph replay via ABBA (`scripts/verify_ab.py`) before enabling — graph replay regressed `+0.539 ms/tok` on `maya-ik2` (`W-ik2-graphoff-1123`).
- **Re-verify command:**
  ```bash
  # Run microbench comparing captured graph vs direct any-order launch, plus hipblasGemmEx compute-type probe.
  ```
- **Expiry / sunset condition:** Upgraded ROCm runtime preserves any-order flags inside graph capture and wins in paired ABBA (`>= 9` pairs, `>= 2 SE`).

---

## E09 — AMD XDNA2 NPU `xrt` / Plugin Version Skew & `ulimit -l` Memlock Wall
- **Evidence:** `W-npu-xrtpair`, `W-user-unit-memlock-1123`, `PF-npu-what` (`OPT-39`)
- **Symptom:** System package updates upgrade `xrt` (e.g., `2.25.0`) ahead of `xrt-plugin-amdxdna` (`2.21.75`), causing silent fallback to GPU-only prefill (`undefined symbol ... get_partition_size`). Separately, plain interactive shells default to `ulimit -l = 8192 KB`, causing `xrt-smi` and NPU/io_uring buffer pinning to fail with `mmap` errors.
- **Affected stack / version:** Arch Linux `xrt` / `xrt-plugin-amdxdna` packages on Ryzen AI Max+ (`XDNA2`).
- **Mitigation:** Pin matching `xrt` and `xrt-plugin-amdxdna` versions, launch NPU-enabled services via `systemd --user` with `LimitMEMLOCK=infinity`, and verify the engine startup log prints NPU split active on the first `>= 2048`-row chunk.
- **Re-verify command:**
  ```bash
  systemd-run --user --wait --pipe --quiet --collect -p LimitMEMLOCK=infinity /usr/bin/xrt-smi examine
  # Must list the NPU device cleanly with zero plugin symbol warnings.
  ```
- **Expiry / sunset condition:** Distro ships version-locked `xrt` + `xrt-plugin-amdxdna` packages and kernel/driver no longer requires elevated `MEMLOCK` for XDNA2 shared buffers.
