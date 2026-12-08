---
doc_id: hw-amd-rdna35-uma
tier: T2:HW_DIFF
scope: [uma, amd_rdna35_uma, energy_thermal]
last_verified: 2026-12-08
---

# Hardware Diff — AMD RDNA 3.5 Unified-Memory APU (`gfx1151` / ROCm)

## 1. Crux & Routing

**Engineering question:** What hardware microarchitecture realities, ROCm/HIP compiler constraints, and KFD runtime behaviors alter the universal laws of `core/01..08` when running local LLM inference on AMD RDNA 3.5 unified-memory APUs (e.g., Strix Halo `gfx1151`, 256-bit LPDDR5X, 32 MB MALL, 40 CU / 20 WGP)?

- **Read when:** Tuning quantized decode/prefill kernels, speculative verify rounds, rotated KV codecs (`turbo4/5/6` — Hadamard-rotated scalar-quantized KV compression at 4.125/5.125/6.125 bits per value), or shared-TDP energy/thermals on AMD `gfx1151` or similar RDNA 3.5 APUs under Linux/ROCm.
- **Skip when:** You only need BIOS UMA carve-out sizing, `rocm-doctor` installation checks, or `rocprof-compute` tool setup — use [`amd/skills`](https://github.com/amd/skills) (`rocm-doctor`, `apu-memory-tuner`, `rocprof-compute-roofline`) for vendor setup wrappers, then return here for below-the-flag kernel and counter physics.
- **Normative rule scope:** `OPT-47`, `OPT-48`, `OPT-49`, `OPT-50` (1:1 with [rules.yaml](../reference/rules.yaml)).
- **Companion L0 records:** [rocm_kfd_errata.md](../ops/rocm_kfd_errata.md), [strix_halo_dense_hybrid_27b.md](../case_studies/strix_halo_dense_hybrid_27b.md), [strix_halo_moe_inkling_2_mini.md](../case_studies/strix_halo_moe_inkling_2_mini.md), [strix_halo_energy_acoustics.md](../case_studies/strix_halo_energy_acoustics.md).

---

## 2. Mental Model & Invariants

All universal roofline arithmetic (`core/01_hardware_ceilings.md`), paired ABBA discipline (`core/02_measurement_and_ab.md`), and fail-closed exactness/KLD gates (`core/03_exactness_and_kld_gates.md`) carry unchanged. The RDNA 3.5 UMA hardware diff centers on six measured silicon invariants:

1. **Bus and cache ladder (`PEAK-paper`, `PEAK-99line`, `PK-naive`, `PK-cache`):**
   - 256-bit LPDDR5X-8000 yields a paper peak of `256.0 GB/s`; a tuned wide-vector pure-read probe reaches `250.8 GB/s` (`98.0%`) in steady state (while a naive loop stalls at `204.4 GB/s`, `79.9%`). Never quote `253.4 GB/s` (`0.99 × 256`) as a measured ceiling (`DEAD-05`, `DEAD-06`).
   - Cache-size read sweep (`PK-cache`): `16 KB` `6,097 GB/s` → `128 KB` `5,390 GB/s` → `1 MB` `5,090 GB/s` → `8 MB` `1,182 GB/s` → `24 MB` `909.7 GB/s` → `64 MB` `343.6 GB/s`. The `32 MB` MALL (Memory-Attached Last-Level Cache / Infinity Cache) sits between L2 and LPDDR5X; dirty streaming writes from recurrent layers (e.g., Gated DeltaNet `GDN` state tensors) pollute MALL unless marked nontemporal (`W-gdnnt-ab`).
2. **Compute geometry and WMMA non-co-issue (`PK-wmma-f16`, `PK-wmma-iu8`, `PK-dot4`, `PK-lds`, `ATT-wmma-noco`):**
   - `gfx1151` exposes 40 CUs organized as 20 WGPs (Workgroup Processors), wave32 native execution, `64 KiB` LDS per WGP (two 32-bank sets, measured `ds_load_b128` at `4.439 TB/s`, `51.0%` of nominal), and `~16 KB` scalar cache per WGP (`W-scalar-cache`).
   - `v_wmma_f32_16x16x16_f16` achieves `32.62 TFLOPS` (`93.7%` of `34.82` paper at `1700 MHz`) and **cannot co-issue with VALU** (`ATT-wmma-noco`). `WMMA iu8` runs at the exact same rate (`32.63 TOPS`, `PK-wmma-iu8`), while `iu4` doubles to `64.91 TOPS`. Scalar 4-way dot (`v_dot4_i32_iu8`) costs `1.63` FMAC slots (`17.27 TOPS`, `PK-dot4`).
   - At `1700 MHz`, the chip ridge sits at `68.8 MAC/B`, placing 8-row verify attention (`62.7 MAC/B`) directly on the roofline ridge (`ATT-ridge`).
3. **True occupancy = `min(VGPR limit, LDS limit)` (`W-w5gate-1128`, `W-mixspeed-s123-1125`):**
   - Static VGPR analyzers that ignore LDS over-report wave residency. Shrinking `sm_o` LDS from `6,496 B` to `2,400 B` unlocked true 16-wave/SIMD residency on WGP and cut 65K `turbo6` decode attention `-14.5%` bit-exact (`W-w5gate-1128`). Conversely, crossing the `240`-VGPR boundary drops WGP residency from 6 waves (2 WGs/WGP) to 5 waves (1 WG/WGP) (`W-w6d-deploy-1128`).
4. **ISA & compiler edge cases (`W-w5draft-sudot4-1128`, `W-f16mix-block-1124`, `W-fp8negzero-1125`):**
   - `__builtin_amdgcn_sdot4` fails to compile on `gfx1151` (requires `dot1-insts`); use `__builtin_amdgcn_sudot4(true, a, true, b, acc, false)` for `v_dot4_i32_iu8` at 16 waves/SIMD with 0 spills.
   - Clang folds `fptrunc(a * b)` into single-rounding `v_fma_mix{lo,hi}_f16` only inside one basic block (ignoring `-ffp-contract`) and drops `-0.0` sign bits (`-0 * s + 0 = +0`).
5. **Profiler & dispatch runtime traps (`METHOD-rocprof-overlap`, `HOST-trace-unusable`, `PWR-blocksync-1130`, `PWR-idle-leak-1202`, `PWR-hsa-spinner-1202`, `PWR-direct-dispatch-neg-1202`):**
   - Unserialized `rocprofv3` start timestamps overlap predecessor kernels (`8.9x` duration inflation vs span on one verify segment); per-kernel attribution requires `AMD_SERIALIZE_KERNEL=3` paired with removal screening.
   - Enabling `hipDeviceScheduleBlockingSync` cuts host process CPU `192% -> 102%` and lifts decode `+3.9%` to `+12.0%` on Strix Halo (`PWR-blocksync-1130`), while tearing down idle servers holding open KFD user queues eliminates a `+4.23 W` continuous leak that blocks `GFXOFF` (`PWR-idle-leak-1202`, `DEAD-37`).
   - Even with `hipDeviceScheduleBlockingSync`, ROCm's `Runtime::AsyncEventsLoop` spins at `~95%` CPU (`wchan=0`) under `AMD_DIRECT_DISPATCH=1`, yet disabling direct dispatch (`AMD_DIRECT_DISPATCH=0`) regresses throughput `-15.6%` and breaks `T=0` determinism (`DEAD-04`).
6. **Multi-CCD host topology & UMA pool (`PWR-hsa-spinner-1202`, `W-loadfault-bit-1124`, `RAM-cgroup`):**
   - Dual-CCD Ryzen AI Max+ 392 maps physical CCDs to `[[0-5, 12-17], [6-11, 18-23]]` with the `amdgpu` IRQ on CCD0; naive `taskset -c 8-23` splits host workers across L3 domains.
   - GTT device allocations bypass Linux cgroup `memory.max` (`DEAD-36`), and ROCm 7.2.4 VMM second-offset work-set mappings (`MEMTRIM` bit `0x04`) trigger intermittent load-time GPU page faults (`DEAD-34`).

---

## 3. Decision Flowchart / Table

| Measured Signal on `gfx1151` | Diagnostic Root Cause | Action on RDNA 3.5 UMA | Do NOT Do |
|---|---|---|---|
| `rocprofv3` shows overlapping starts or "30% idle gaps" | Async queue overlap (`METHOD-rocprof-overlap`) or serialized gap inflation (`HOST-trace-unusable`) | Re-profile with `AMD_SERIALIZE_KERNEL=3` for per-kernel ms + price small kernels by removal in served ABBA (`OPT-47`) | Trust raw unserialized `start` stamps or gap subtraction (`DEAD-09`) |
| `AsyncEventsLoop` at `~95%` CPU (`wchan=0`) despite `BlockingSync` | ROCclr `HwQueueTracker::ActiveSignal` leaves `EopEvent()==NULL` when `activeWait_==0` (`PWR-hsa-spinner-1202`) | Keep `AMD_DIRECT_DISPATCH=1`, log spinner in preflight (`OPT-48`), pin host workers inside CCD0 if needed (`OPT-50`) | Set `AMD_DIRECT_DISPATCH=0` (`-15.6%` tok/s, `+16.8%` J/tok, `DEAD-04`) |
| Need 4-way INT8 dot product in HIP kernel | `gfx1151` lacks `dot1-insts` for `sdot4` (`W-w5draft-sudot4-1128`) | Emit `__builtin_amdgcn_sudot4` (`v_dot4_i32_iu8`, 16 waves/SIMD, 0 spills, `OPT-49`) | Fall back to scalar unpack or hipBLAS BF16 at small batch |
| Intermittent GPU page fault at model load (`klog != 0`) | ROCm 7.2.4 VMM second-offset work-set map (`MEMTRIM` bit `0x04`, `13/70` faulted, `W-loadfault-bit-1124`) | Disable VMM work-set offset bit `0x04` and verify `klog == 0` over interleaved loads (`OPT-49`) | Ship VMM offset mapping without 100/100 clean load proof (`DEAD-34`) |
| Decode attention or GEMV stalls well below pure-read twin | LDS occupancy cap (`W-w5gate-1128`), `>240` VGPR cliff (`W-w6d-deploy-1128`), or `16 KB` scalar-cache miss (`W-scalar-cache`) | Compute true `min(VGPR, LDS)` WGP residency, shrink LDS/VGPRs, stream dirty recurrent states nontemporally (`OPT-50`) | Unroll K-loops blindly (`DEAD-12`) or drop to 6-wave paired kernels (`DEAD-15`) |
| Need BIOS carve-out / GTT sizing or `rocm-doctor` install check | Vendor OS/driver setup layer | Delegate to [`amd/skills`](https://github.com/amd/skills) (`apu-memory-tuner`, `rocm-doctor`), then verify with `scripts/check_uma_env.py` | Assume BIOS defaults or cgroup `memory.max` cap GTT (`DEAD-36`) |

---

## 4. What to Do (Atomic Rule Cards)

### `OPT-47` — Use `AMD_SERIALIZE_KERNEL=3` for per-kernel profiling and account for RDNA 3.5 WMMA non-co-issue
- **Tier / Scope:** `T2:HW_DIFF` · `[uma, amd_rdna35_uma]`
- **Rule:** On AMD RDNA 3.5 (`gfx1151` / ROCm), never read raw unserialized `rocprofv3` kernel timestamps as standalone durations or gap budgets; profile with `AMD_SERIALIZE_KERNEL=3` plus in-round removal screening, and design kernels knowing WMMA does not co-issue with VALU.
- **Wrong if:** Future ROCm/hardware profiler emits verified non-overlapping wave-issue timestamps and co-issuing matrix pipelines.
- **Evidence:** `METHOD-rocprof-overlap`, `ATT-wmma-noco`, `HOST-trace-unusable`, `DEAD-09`
- **Gate:** [scripts/verify_ab.py](../scripts/verify_ab.py)

### `OPT-48` — Keep `AMD_DIRECT_DISPATCH=1` on `gfx1151` despite the ROCm `AsyncEventsLoop` host spinner
- **Tier / Scope:** `T2:HW_DIFF` · `[uma, amd_rdna35_uma, energy_thermal]`
- **Rule:** Detect ROCm's `Runtime::AsyncEventsLoop` (`~95%` CPU spinner, `wchan=0`) via preflight checks, but NEVER work around it with `AMD_DIRECT_DISPATCH=0` (which loses `-15.6%` tok/s, worsens `J/tok` `+16.8%`, and breaks `T=0` repeatability); keep `AMD_DIRECT_DISPATCH=1` until ROCclr fixes `ActiveSignal`.
- **Wrong if:** Upstream ROCclr releases a patched `ActiveSignal` path verified in balanced ABBA to eliminate CPU spin with `>= 0%` tok/s and `100%` `T=0` parity.
- **Evidence:** `PWR-hsa-spinner-1202`, `PWR-direct-dispatch-neg-1202`, `DEAD-04`
- **Gate:** [scripts/check_uma_env.py](../scripts/check_uma_env.py)

### `OPT-49` — Use native `__builtin_amdgcn_sudot4` on `gfx1151` and disable unstable VMM work-set offset mappings
- **Tier / Scope:** `T2:HW_DIFF` · `[uma, amd_rdna35_uma]`
- **Rule:** Compile INT8/mixed-sign 4-way dot products on `gfx1151` with `__builtin_amdgcn_sudot4` (16 waves/SIMD, 0 spills) rather than unsupported `sdot4`, and avoid ROCm 7.2.4 VMM second-offset work-set mappings (`MEMTRIM` bit `0x04`) that trigger intermittent load-time GPU page faults.
- **Wrong if:** Newer `gfx1151` compiler/ROCm driver adds native `sdot4` support and passes `100/100` clean VMM offset load tests with `klog=0`.
- **Evidence:** `W-w5draft-sudot4-1128`, `W-loadfault-bit-1124`, `DEAD-34`
- **Gate:** [scripts/verify_kld.py](../scripts/verify_kld.py)

### `OPT-50` — Size `gfx1151` LDS footprints for true WGP wave residency and respect 32 MB MALL and CCD topology
- **Tier / Scope:** `T2:HW_DIFF` · `[uma, amd_rdna35_uma]`
- **Rule:** Account for LDS-limited WGP wave occupancy (not VGPR count alone), treat the `32 MB` MALL as a shared working-set cache requiring nontemporal streaming on dirty recurrent buffers, and map host threads onto the same physical CCD as the `amdgpu` IRQ rather than splitting L3 domains.
- **Wrong if:** Target AMD APU uses a single-CCD monolithic layout or increases per-WGP LDS capacity so occupancy is no longer LDS-bound.
- **Evidence:** `W-w5gate-1128`, `PK-cache`, `PWR-hsa-spinner-1202`
- **Gate:** [scripts/ceiling_calc.py](../scripts/ceiling_calc.py)

---

## 5. What NOT to Do (Anti-Patterns & Dead Ends)

| Dead End | Lever Attempted | Measured Delta on `gfx1151` | Why It Failed | Revisit When |
|---|---|---|---|---|
| `DEAD-04` | `AMD_DIRECT_DISPATCH=0` to kill `AsyncEventsLoop` spinner | `-15.6%` tok/s, `+16.8%` J/tok, `T=0` parity `0/3` | Spawned 50+ indirect-dispatch threads and collapsed draft proposals (`216 -> 66`) | Upstream ROCclr patches `ActiveSignal` under `activeWait_==0` |
| `DEAD-09` | Reading unserialized `rocprofv3` start stamps as durations/gaps | Overstated durations; false `30%` serialized idle budget | Async queue overlap shifts start stamps; serialization inflates inter-kernel gaps | Profiler emits verified non-overlapping wave-issue stamps |
| `DEAD-12` | Compile-time K-template unrolling on quantized GEMV | Spilled to `256` VGPRs (`5` waves/SIMD), slower everywhere | Exceeded RDNA 3.5 VGPR occupancy cliff and starved memory-latency hiding | ISA confirms `>= 12-16` waves/SIMD and `0` scratch spills |
| `DEAD-15` | Paired NVFP4 MoE expert kernel (`w5moepair`) at 6-wave occupancy | `39.8 -> 53.3 ms` (`+34%` slower) | 6 waves/SIMD starved latency hiding on irregular MoE loads vs 16-wave kernels | Paired expert kernel maintains `>= 12-16` waves/SIMD, 0 spills |
| `DEAD-17` | Issue-count-predicted attention rewrite (`k95attn`) | Predicted `1.2-1.6x`; measured `0.94-1.03x` | Static counts missed LDS latency (`106 -> 152` cycles) and `67%` wait-any stalls | Design cuts LDS footprint to unlock 16-wave WGP residency |
| `DEAD-31` | Pinning fabric clock (`FCLK`) to max during prefill | Reversed `+10%` sweep to `-8.7%` + GPU ring timeouts | Shared-TDP power redistribution stole GFX SCLK from matrix units | Separate power rails decouple fabric and compute clocks |
| `DEAD-34` | Enabling VMM second-offset work-set map (`MEMTRIM` bit `0x04`) | `13/70` intermittent GPU page faults at load | ROCm 7.2.4 VMM on `gfx1151` faults on second virtual map at offset | Newer ROCm/KFD passes `100/100` interleaved loads (`klog=0`) |
| `DEAD-35` | Direct `hipMemcpyAsync` H2D from file-backed GGUF `mmap` | Crawled at `2-58 MB/s` under memory pressure | Page-faulting `mmap` inside DMA copy loops serialized I/O | Weights stage via buffered reads or pre-faulted anonymous buffers |

---

## 6. What to Check (Executable Gates & Exit Criteria)

Every RDNA 3.5 UMA optimization or serving change must pass these executable commands before deployment:

```bash
# 1. UMA preflight: GTT residency, MemAvailable >= 0.5 GiB, temp < 90 C caution / 95 C abort, spinner audit, klog=0
python3 scripts/check_uma_env.py --model-gib 14.1 --kv-gib 3.2 --json

# 2. Roofline & launch-geometry last-round fill check (256.0 GB/s paper vs 250.8 GB/s tuned read; 40 CUs / 80 resident slots)
python3 scripts/ceiling_calc.py --dram-bw-gbs 256.0 --model-type dense --active-weight-gib 13.39 \
  --n-workgroups 136 --resident-slots 40 --json

# 3. Fail-closed paired ABBA check (warmup drop >= 1, n >= 9 pairs, 95% CI excludes 0, abs(d)/SE >= 2.0, shingle check)
python3 scripts/verify_ab.py run_ab.json --drop-warmup 1 --min-pairs 9 --min-d-over-se 2.0 --json

# 4. Exactness, KLD (< 5e-4, top-1 >= 99%, >= 224 positions), and signed-zero / batch-invariance gate
python3 scripts/verify_kld.py kld_report.json --max-kld 0.0005 --min-top1 0.99 --min-positions 224 --json
```

**Binary exit criteria (from [gates.yaml](../reference/gates.yaml)):**
- `uma_thermal_memory_gate`: `temp < 90.0 C` caution (`< 95.0 C` hard abort), `MemAvailable >= 0.5 GiB`, `klog == 0`, spinner flagged without setting `AMD_DIRECT_DISPATCH=0`.
- `ab_gate`: `scored_pairs >= 9`, `abs(d)/SE >= 2.0`, 95% t-CI excludes `0`, temperature drift `<= 5.0 C`, clock drift `<= 5.0%`, shingle repeat ratio `<= 0.25`.
- `kld_gate`: bit-identical (`memcmp == 0` / `max_abs_diff == 0.0` across widths) for default mode, or `mean_kld < 0.0005` and `top1 >= 0.99` for opt-in fast mode.

---

## 7. Common Traps & Symptom Hooks

| Observed Symptom on `gfx1151` | Likely Hardware-Diff Trap | First Triage Playbook | Primary Rules |
|---|---|---|---|
| Decode stuck below `80%` of `250.8 GB/s` pure-read twin | LDS-capped WGP residency, `>240` VGPR spill, `16 KB` scalar-cache miss, or `3.4`-round tail fill | `playbooks/triage/T1_decode_below_ceiling.md` | `OPT-17`, `OPT-20`, `OPT-50` |
| `rocprofv3` claims huge idle gaps or `>2x` speedup that vanishes in ABBA | Overlapping start timestamps (`METHOD-rocprof-overlap`) or serialized cache-cold artefact | `playbooks/triage/T1_decode_below_ceiling.md` | `OPT-19`, `OPT-47` |
| Prefill stalls or triggers GPU ring timeouts after clock tweaking | Shared-TDP `FCLK` pin starving GFX SCLK (`DEAD-31`) or `WMMA` non-co-issue (`ATT-wmma-noco`) | `playbooks/triage/T2_prefill_or_ttft_slow.md` | `OPT-37`, `OPT-40`, `OPT-47` |
| `T=0` outputs drift by `1 ULP` or `-0.0` flips to `+0.0` in fused kernels | Basic-block `v_fma_mix` contraction change (`W-f16mix-block-1124`) or `FP8` `0x80` sign drop (`W-fp8negzero-1125`) | `playbooks/triage/T4_exactness_or_kld_fail.md` | `OPT-16`, `OPT-49` |
| Intermittent GPU page fault during model load or silent host OOM | ROCm 7.2.4 VMM offset bit `0x04` (`DEAD-34`) or GTT bypassing cgroup `memory.max` (`DEAD-36`) | `playbooks/triage/T5_oom_or_uma_thrash.md` | `OPT-41`, `OPT-49` |
| One CPU core pinned at `~95%` (`wchan=0`) or decode drops `-15%` | `AsyncEventsLoop` spinner (`PWR-hsa-spinner-1202`) or misguided `AMD_DIRECT_DISPATCH=0` workaround (`DEAD-04`) | `playbooks/triage/T6_thermal_noise_or_spin.md` | `OPT-45`, `OPT-48`, `OPT-50` |
