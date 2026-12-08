---
doc_id: reference-glossary
tier: T1:UNIV
scope: [any, uma, amd_rdna35_uma, apple_metal_uma, kv_codec, spec_decode, energy_thermal]
last_verified: 2026-12-08
---

# Standard-First Terminology Glossary

Every hardware-specific, kernel-level, and Cold-Serve shorthand used across Optifer v2 (`core/`, `hardware/`, `playbooks/`, `reference/`) is defined below in standard engineering terms with exact formulas and units.

## 1. Memory, Roofline & Measurement Terms

| Term | Standard Definition, Formula & Units |
|---|---|
| `ABBA` / `ctl-cand-ctl` | Sequential interleaved A/B execution order (fresh process per run, warm-up pair 1 dropped) that cancels linear thermal and clock drift inside every paired difference `d_i = cand_i - ctl_i`. |
| `APST` | NVMe Autonomous Power State Transition: hardware low-power SSD sleep policy that can inject multi-millisecond wake stalls (`~8.4 ms`) into on-demand embedding `pread` loops unless latency tolerance is bounded (e.g., `5000 us`). |
| `BW_paper` / `BW_pure_read` | Theoretical memory bandwidth from bus arithmetic (`(bus_width_bits / 8) * transfer_rate_GTs`) vs. empirical ceiling measured by a tuned wide-vector, cache-defeating XOR-sink read kernel (`>= 95%` of `BW_paper`). Always name which denominator backs a `% of peak`. |
| `d / SE` | Paired effect-to-standard-error ratio (`abs(mean(d_i)) / (sd(d_i) / sqrt(n))`). Optifer's deploy gate requires `n >= 9` scored pairs, 95% paired t-CI excluding `0`, and `abs(d) / SE >= 2.0`. |
| `DRM fdinfo` | Linux Direct Rendering Manager per-file-descriptor telemetry (`/proc/<pid>/fdinfo/*`) reporting unique graphics buffer residency (`GTT`/`VRAM`) invisible to standard process `RSS` and `cgroup` `memory.max`. |
| `GTT` | Graphics Translation Table: unified-memory address pool mapped from system RAM for GPU DMA access on Linux `amdgpu` / integrated GPUs; excluded from standard Linux process cgroup memory accounting. |
| `J/tok` | Joules per generated token (`power_W / tok_per_s`). Must always name its **power domain** (`GPU-only` driver telemetry vs. `whole-package` SoC vs. `wall` socket). |
| `last_round_fill` | Workgroup tail-wave efficiency: `rounds / ceil(rounds)` where `rounds = N_workgroups / N_resident_slots`. Caps memory-bound kernel efficiency before inner-loop tuning (`min_last_round_fill >= 0.85`). |
| `Ridge Point` | Hardware compute-to-bandwidth ratio `Peak_OP_s / BW_DRAM` (in ops or MACs per byte). Kernels with arithmetic intensity `I < Ridge` are memory-bound; `I >= Ridge` are compute-bound. |
| `Shingle Repeat Ratio` | Automated repetition-loop sanity metric (`verify_ab.py`): fraction of overlapping 5-gram word/token shingles that repeat in decoded output (`max_shingle_repeat_ratio <= 0.25`) to catch degenerate loops inflating `tok/s`. |
| `UMA` | Unified Memory Architecture: CPU and GPU share one physical DRAM pool, one memory bus, and (on laptops/APUs) one shared package TDP envelope. |

## 2. Quantization, Kernel & Attention Terms

| Term | Standard Definition, Formula & Units |
|---|---|
| `Batch Invariance` | Property that a row's output logits and greedy token IDs are bitwise identical across verify batch widths (`B1..B8`, `max_abs_logit_diff == 0.0`), enforced by keeping kernel geometry and attention split plans width-independent. |
| `GDN` | Gated DeltaNet: recurrent linear-attention layer used in hybrid transformer architectures alongside periodic full softmax attention layers. |
| `KLD` | Kullback-Leibler divergence `sum_v p_ref(v) * log(p_ref(v) / p_cand(v))` (in nats). Optifer's strict non-exact bar is mean `KLD < 5e-4` and `top-1 >= 99%` across `>= 224` positions (`>= 512` at deep context for KV codecs). |
| `LDS` / `Threadgroup Memory` | Local Data Share (AMD) / Threadgroup Memory (Apple Metal) / Shared Memory (CUDA): fast on-chip scratchpad shared within a workgroup. Exceeding per-CTA budgets caps active wave residency. |
| `MALL` | AMD Memory-Attached Last-Level Cache (Infinity Cache; `32 MB` on Strix Halo `gfx1151`), shared across GPU compute units and vulnerable to dirty-line pollution from streaming recurrent states. |
| `NVFP4` / `MXFP8` | Microscaled 4-bit and 8-bit floating-point tensor formats with per-block scales; preserve native shipped quantized MoE weights rather than re-quantizing them. |
| `SN` | Hardware-native repacked weight layout: a load-time pure byte permutation (e.g., 32-row interleaving) with **zero extra weight bytes** that aligns quantized GEMV fetches into contiguous coalesced memory transactions bit-exact. |
| `turbo4` / `turbo5` / `turbo6` | Hadamard-rotated scalar-quantized KV cache codecs operating on `128`-value blocks at `4.125` (`66 B`), `5.125` (`82 B`), and `6.125` (`98 B`) bits per value using width-128 `WHT` + `FP16` block norm + Lloyd-Max Gaussian codebooks. |
| `VGPR` / `SGPR` | Vector General-Purpose Register (per-lane) / Scalar General-Purpose Register (wave-uniform) on AMD GCN/RDNA architectures. Register spills to scratch memory or granule cliffs cut waves per SIMD sharply. |
| `WGP` | Workgroup Processor on AMD RDNA architectures (pairs two Compute Units sharing `LDS` and scalar/instruction caches). |
| `WHT` | Walsh-Hadamard Transform: fast orthogonal `O(d log d)` rotation (`scale = 1 / sqrt(d)`) applied before scalar quantization in `turbo4/5/6` to spread channel outliers into near-Gaussian coordinates. |
| `WMMA` | Wave Matrix Multiply-Accumulate: hardware matrix-unit instructions on AMD RDNA 3 / 3.5 (`FP16`, `BF16`, `INT8`, `INT4`). Note: on RDNA 3.5, `WMMA` does not co-issue with vector ALU (`VALU`), and `INT8` runs at `1x` `FP16` rate. |

## 3. Speculative Decoding, Runtime & Thermal Terms

| Term | Standard Definition, Formula & Units |
|---|---|
| `Active-Expert Union` | Set of distinct MoE experts activated across all `B` rows of a speculative verify window; on a single DRAM bus, verify pays the byte size of this union rather than `1x` single-token expert weights. |
| `AsyncEventsLoop` | Background thread inside ROCm's `libhsa-runtime64.so` that can spin at `~95%` of one host CPU core (`wchan=0`) under `AMD_DIRECT_DISPATCH=1` when `ActiveSignal` uses a `DefaultSignal` without an EOP event. Do not disable `AMD_DIRECT_DISPATCH` to suppress it (`OPT-48`). |
| `BlockingSync` | Host-GPU synchronization mode (`hipDeviceScheduleBlockingSync`) that sleeps the waiting CPU thread instead of busy-spinning, returning shared package TDP to the GPU on UMA APUs (`+3.9%..+12.0%` decode). |
| `DFlash2` / `DSpark` | Trained block-diffusion speculative decoding drafters combining a lightweight draft head, top-k selector, and Markov bias head to propose up to `N = block_size - 1` tokens verified in one `B = N + 1` batched target round. |
| `EC` | Embedded Controller: laptop/chassis firmware chip driving cooling fans from thermal sensors (`Tctl`, `Tgfx`, skin). Verify EC coupling to GPU load before replacing steep stock fan curves with a flat mid-PWM plateau. |
| `GFXOFF` | AMD GPU deep power-gating idle state; blocked by lingering open KFD user queues (`+4.23 W` loaded-idle leak). |
| `KFD` | Linux Kernel Fusion Driver: ROCm kernel interface managing GPU compute queues and user-mode memory mappings. |
| `Prompt-Lookup Speculation` | Training-free speculative route copying draft blocks from matching earlier prompt/history spans to skip drafter forward; Optifer restricts default usage strictly to exact-match bit-identical verification (`OPT-34`). |
| `Tjmax` | Maximum silicon junction temperature (`100 C` on reference mobile APUs). Optifer enforces a hard `95 C` abort (`90 C` caution) on non-ECC UMA silicon after proven `96 C` single-bit hardware flips (`OPT-42`). |
| `VMM` | Virtual Memory Management API (HIP/CUDA virtual address reservation and physical chunk mapping); version-pinned errata live in `ops/rocm_kfd_errata.md` (`OPT-49`). |

## 4. Cold-Serve Evaluation Engines, Env Prefixes & Case-Study Models

| Term | Standard Definition, Provenance & Scope |
|---|---|
| `gufo` | Upstream open-source HIP/ROCm local LLM inference engine (v0.31–v0.35 snapshots) used as the baseline engine in dense-hybrid case studies (`case_studies/strix_halo_dense_hybrid_27b.md`, `ops/engine_flag_errata.md`). |
| `tubo` | Cold-Serve Labs' HIP/ROCm inference engine fork (`https://coldservelabs.com`) adding coalesced `SN` repacking, `turbo4`/`turbo5`/`turbo6` Hadamard-rotated KV kernels, and exactness/telemetry instrumentation. |
| `maya-ik2` | Custom HIP/ROCm quantized decode and grouped-WMMA prefill kernel backend used to evaluate sparse MoE models and `turbo6` long-context readers (`case_studies/strix_halo_moe_inkling_2_mini.md`). |
| `IK2_*` | Runtime diagnostic, ablation, and memory-trim environment-variable prefix in `maya-ik2` (e.g., `IK2_BLOCKING_SYNC=1`, `IK2_MEMTRIM`, `IK2_FUSE_MASK`; see `ops/engine_flag_errata.md`). |
| `Inkling-2-Mini` | 26B-class looped sparse MoE model (`128` experts, `8` active, `24` physical blocks with recurrent passes across blocks `6–17`, native `NVFP4`/`MXFP8` experts) evaluated in `case_studies/strix_halo_moe_inkling_2_mini.md`. |
| `Mix-16G` | 16 GiB-class abliterated sparse-MoE GGUF quant variant of `Inkling-2-Mini` evaluated in UMA memory-headroom and quantization comparisons (`case_studies/strix_halo_moe_inkling_2_mini.md`). |
| `EF-apex MiniPlus V3` | 27B-class dense hybrid model combining Gated DeltaNet (`GDN`) linear-attention layers with periodic full softmax attention layers (`GQA 6:1`, `head_dim=256`), evaluated in `case_studies/strix_halo_dense_hybrid_27b.md`. |
