---
name: optifer-kernel
description: "Profile served GPU inference binaries without overlap distortion, classify decode/attention/prefill bottlenecks, check launch-geometry last-round fill, apply coalesced repacking (SN) and VGPR/LDS/MALL optimizations, and verify gains via ABBA and exactness/KLD gates."
license: Apache-2.0
doc_id: skill-optifer-kernel
tier: T1:UNIV
scope: [any, uma, amd_rdna35_uma, moe, dense_hybrid, kv_codec, spec_decode]
last_verified: 2026-12-08
---

# Sub-Skill: `optifer-kernel` (Served Profiling, Launch Fill, Repacking & Occupancy Loop)

Move real served round latency without chasing microbench mirages, occupancy cliffs, or non-exact logit drift.

## Use When
- Served decode sits below `82%` of paper DRAM peak (`T1`), prefill/TTFT stalls below matrix-unit efficiency (`T2`), or speculative verify/drafter kernels regress (`T3`).
- Designing or modifying quantized GEMV/GEMM kernels, weight repacking (`SN` hardware-native coalesced layouts), Hadamard-rotated KV (`turbo4`/`turbo5`/`turbo6`) attention readers, or recurrent (`GDN`) state passes.
- Auditing compiled ISA for VGPR spills, LDS-capped wave residency, scalar-cache contention, or FP16/FP8 signed-zero contraction bugs.

## Do NOT Use When
- You have not yet locked the hardware ceiling, UMA memory headroom, or baseline parity manifest -> run `skills/optifer-preflight/SKILL.md` first.
- The kernel patch is already finalized and only needs release sign-off -> run `skills/optifer-serve-gate/SKILL.md`.
- A generic engine CLI flag fixes the issue without touching kernels -> check `sybil-solutions/inference-optimisation-skill`.

## Step 1 — Mandatory Dead-End & Scoped Rule Lookup

Before writing any kernel code, check negative results for your bottleneck category:

```bash
python3 scripts/optifer.py dead-ends --category <decode_kernel|attention_kv|spec_decode|prefill> --scope <SCOPE>
python3 scripts/optifer.py search "<kernel or shape>" --scope <SCOPE> --level L1,L2 --max-bytes 4000
```

Never retry a listed `DEAD-*` approach (e.g., naive launch-count fusion `DEAD-10`, DRAM-zero-sum side-stream overlap `DEAD-11`, K-template over-unrolling `DEAD-12`, VALU trimming on DRAM-bound GEMV `DEAD-13`, 6-wave paired MoE `DEAD-15`, oversized `N=1` split-K KV tiles `DEAD-19`) unless its `revisit_when` clause is satisfied.

## Step 2 — Profile the Served Binary Honestly (`OPT-19`, `OPT-36`, `OPT-47`)

1. **Always profile the actual served binary**, never a standalone microbench twin alone (`OPT-19`).
2. **AMD RDNA 3.5 (`gfx1151` / ROCm) profiling rule (`OPT-47`, `DEAD-09`):** Unserialized `rocprofv3` timestamps overlap predecessor kernels and distort durations; full serialization inflates inter-kernel gaps. Profile per-kernel costs with `AMD_SERIALIZE_KERNEL=3` AND verify real critical-path savings via **additive or removal screening** inside the served round (`OPT-19`).
3. **Re-profile after every win (`OPT-36`):** Every matmul or attention speedup expands the remaining stages' share of the round; never rank the next lever from an old profile table.

## Step 3 — Diagnose the Bottleneck in Strict Order

Run the physics checks in order; stop at the first constraint that caps the kernel:

| Priority | Check | Governing Rule | Concrete Action |
|---|---|---|---|
| **1. Launch-Geometry Fill** | Compute `rounds = ceil(n_workgroups / resident_slots)` and `last_round_fill` via `scripts/ceiling_calc.py` | `OPT-17` | A `3.4`-round launch caps a memory-bound kernel near `85%` regardless of inner-loop tuning. Fix grid/split-K geometry before touching prefetch or unroll. |
| **2. Coalescing & Repacking (`SN`)** | Measure GB/s on target `(format, shape, B1..B8)` vs tuned pure-read | `OPT-18`, `OPT-21` | Repack weights at load time into hardware-native coalesced layouts (`SN`, pure permutation, zero extra bytes). Keep native shipped formats (e.g., `NVFP4`/`MXFP8`); never re-quantize blindly. |
| **3. Occupancy (VGPR / LDS / Scalar)** | Inspect compiler ISA metadata: VGPRs, scratch spills, LDS bytes/CTA, scalar loads | `OPT-20`, `OPT-50`, `OPT-25` | Maintain `>= 12-16` waves/SIMD with `0` scratch spills (`DEAD-12`, `DEAD-15`). On `turbo6` attention, shrink LDS per CTA to unlock true `16`-wave WGP occupancy before chasing byte alignment (`W-w5gate-1128`: `6496 -> 2400 B` LDS cut `65K` decode attn `-14.5%`). |
| **4. Cache Hygiene (`MALL`) & Single-Bus Contention** | Check dirty streaming writes (e.g., `GDN` recurrent state) and concurrent stream bus ownership | `OPT-22`, `OPT-28` | Mark streaming recurrent states nontemporal (`slc`/`dlc`/`glc`) so dirty lines do not stall downstream readers in `32 MB` MALL. Never offload DRAM-bound reads to a side stream (`DEAD-11`). |
| **5. Precision Bloat & Native ISA** | Audit small per-token controllers (`F32` exact-in-`BF16`?) and target dot/WMMA instructions | `OPT-23`, `OPT-33`, `OPT-49`, `OPT-51` | Halve `BF16`-exact controller tensors (`OPT-23`) instead of cross-CTA fusion (`DEAD-14`). On `gfx1151`, use `__builtin_amdgcn_sudot4` (not unsupported `sdot4`, `OPT-49`). On Apple Metal, respect `32 KiB` threadgroup memory (`OPT-51`). |
| **6. Prefill Compute & KV Unpack** | Check grouped WMMA utilization and compressed-KV prefill path | `OPT-27`, `OPT-37`, `OPT-39`, `OPT-40` | Use expert-sorted grouped WMMA + register-resident dense kernels (`OPT-37`); decode `turbo6` KV once per layer visit with `FP32` softmax across `> 32K` windows (`OPT-27`); never force max FCLK (`DEAD-31`). |

## Step 4 — One-Lever Implementation & Exactness Invariants

Before editing any file, write down:
- **`PREDICT`:** Exact target kernel ms / GB/s and expected served round ms delta.
- **`wrong_if`:** Concrete measurement threshold that falsifies the hypothesis and reverts the patch.

Enforce these code-level exactness invariants before compiling:
1. **Width-independent kernel selection (`OPT-15`, `DEAD-23`):** Never key dispatch tables or split-K plans on verify batch width `B1..B8` in a way that changes row arithmetic across widths.
2. **Signed-zero (`-0.0`) & FMA contraction parity (`OPT-16`, `OPT-54`):** Keep `fmul + fptrunc` in the same basic block via `if constexpr` (not runtime `if (out16)` branches), and explicitly test FP8 `0x80` (`-0.0`) unpacking across HIP and CUDA.
3. **Default exactness (`OPT-12`):** Any kernel altering accumulation order or logits MUST sit behind an opt-in fast flag and never replace the default path (`DEAD-16`).
4. **No cross-stream race or `mmap` DMA trap (`OPT-39`, `OPT-46`):** Zero shared output buffers on heterogeneous splits and stage file-backed weights cleanly (`DEAD-35`).

## Step 5 — Micro-Check, Served ABBA & Exactness Gate

1. **ISA & Unit Exactness Check:** Confirm `0` scratch spills, expected wave occupancy, signed-zero `-0.0` test pass, and `memcmp == 0` (or `B1..B8` `max_abs_diff == 0.0`) against the reference kernel.
2. **Served Balanced ABBA (`scripts/verify_ab.py`):** Run fresh-process interleaved ABBA (or balanced `F-T-T-F` for long-prompt prefill, `OPT-38`), dropping warm-up pair 1 (`OPT-06`), with full binary/flag/env parity (`OPT-07`). Never extrapolate microbench GB/s into served tok/s (`OPT-08`).
3. **Exactness / KLD Gate (`scripts/verify_kld.py`):**
   - Bit-exact default path (`mode == "exact"`): require `passed == true`, `max_abs_diff == 0.0` / `token_id_exact_match == true`, and `batch_invariance_max_abs_diff == 0.0`.
   - Major prefill compute replacement: gate against a `float64` CPU reference (`KL(fp64_ref || new_gpu) <= KL(fp64_ref || old_gpu) + 2 SE`, `OPT-14`).
   - Opt-in fast path: require `KL < 5e-4`, `top-1 >= 99%` across `>= 224` positions (`>= 512` at depth for KV codecs, `OPT-13`, `OPT-26`).

## Failure Routing & Required Output Receipt
- On any unexpected regression, stall, or exactness failure, STOP kernel editing and invoke `python3 scripts/optifer.py triage --symptom <T1|T2|T3|T4>` (obey the 3-strike circuit breaker in `playbooks/triage/00_master_triage_loop.md`).
- Hand off passing candidates to `skills/optifer-serve-gate/SKILL.md` with: (1) `PREDICT` & `wrong_if`, (2) ISA VGPR/LDS/occupancy diff, (3) `verify_ab.py` JSON receipt, and (4) `verify_kld.py` JSON receipt.
