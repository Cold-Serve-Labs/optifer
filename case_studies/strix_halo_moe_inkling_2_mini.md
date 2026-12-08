---
doc_id: case-strix-halo-moe-inkling-2-mini
tier: T4:CASE_STUDY
scope: [uma, amd_rdna35_uma, moe, kv_codec, spec_decode]
last_verified: 2026-12-08
status: non-normative
---

# Case Study — Sparse MoE (`Inkling-2-Mini`) `UD-IQ4_XS` + `turbo6` at 262K Context on Strix Halo

> **Quarantine Notice (`T4:CASE_STUDY` / L0):** Non-normative dated empirical dossier (`2026-11-22` to `2026-11-29`). Evaluates `Inkling-2-Mini` (26B-class looped sparse MoE) on `gfx1151` using `maya-ik2` (custom HIP MoE kernel backend, `IK2_*` runtime flags) and `tubo` (Cold-Serve Labs' HIP engine fork; definitions in [glossary.md](../reference/glossary.md)). Do not extrapolate model-specific numbers directly to other architectures without re-running `scripts/ceiling_calc.py` and `scripts/verify_ab.py`.

---

## 1. Model Geometry, Native Quantization & 262K UMA Budget

- **Architecture (`W-loom-roofline-1122`, `W-inkling-ctxbudget-1122`):** Looped sparse MoE (`Inkling-2-Mini`, 26B-class): `128` total experts, `8` active per token; `24` physical blocks where blocks `6–17` execute `3` recurrent passes (`48` layer visits per token).
- **KV efficiency (`W-inkling-ctxbudget-1122`):** KV cache grows in only `8` of the `48` layer visits (`16,384` values/token = `32 KiB/token` in `FP16`, shrinking to `12.25 KiB/token` under `turbo6` Hadamard-rotated scalar KV compression).
- **Native shipped expert formats (`W-rocmfpx-inkling-1122`):** Experts ship natively quantized (`NVFP4` layers `0–19`, `MXFP8` layers `20–23`). Keeping shipped quantized experts intact (`UD-Q4_K_XL` / `Mix-16G` / `UD-IQ4_XS`) avoids re-quantization loss (`OPT-21`).
- **24 GiB GTT cap & measured 262K full fill (`W-inkling-maxctx-1123`, `W-mem3-c55-1123`, `W-fullfill-262k-1127`):**
  - On a 32 GB Strix Halo laptop, the hard ceiling is the `24 GiB` GTT pool, not `32 GB` system RAM (`W-inkling-maxctx-1123`).
  - Demand-allocated KV lets `ctx 262,144` load at the same GTT footprint as `65,536` (`18.69 GiB` at load, `W-mem3-c55-1123`).
  - **Measured full 262,000-token fill (`W-fullfill-262k-1127`, `Mix-16G` + `turbo6`):** prefill `262,000` tokens in `479.14 s` (`546.8 tok/s`), peak GTT **`21.02 GiB`** (`~21.35 GiB` all-in GPU + CPU), steady decode **`61.0 ms/tok` (`16.4 tok/s`)** cleanly inside the 24 GiB budget.

---

## 2. Quality Validation of `UD-IQ4_XS` + `turbo6` (`W-qual-he-1124`, `W-qual-kld3-1124`, `W-fastqual-314-1127`)

- **Task parity (`W-qual-he-1124`, `W-qual-rust-1124`):** `UD-IQ4_XS` + `turbo6` matched `UD-Q4_K_XL` + `FP16` identically on HumanEval pass@1 (`142/164 = 86.6%` on both) and a multi-turn Rust engineering suite (`3/3` passing all `4/4` tests on both).
- **Depth KLD audit (`W-qual-kld3-1124`):** At `4K` context depth, `turbo6` contributed the majority of KL shift (`0.0073–0.0110` for `IQ4_XS + turbo6` vs `0.0038–0.0064` for `IQ4_XS + FP16`). Crucially, an earlier `64`-position short-prompt check (`0.0019`) understated deep-context KLD by `~4x` — establishing the `>= 512`-position depth KLD rule (`OPT-26`).
- **314-task 3-way gate (`W-fastqual-314-1127`):** `BF16` `291/314` (`92.7%`) | `Mix-16G exact` `286/314` (`91.1%`, HumanEval `158/164 = 96.3%`) | `Mix-16G fast` (`S2-MoE M=24`) `283/314` (`90.1%`, McNemar `p = 0.58`).

---

## 3. Decode Optimization Trajectory (Bit-Exact Wins)

| Milestone | Mechanism | Measured Result (Served ABBA) | Exactness | Fact IDs |
|---|---|---|---|---|
| **Routed-expert GEMV** | Per-lane `x` sub-block register retention | `71–81%` → **`93–96%`** of plain-read ceiling at launch shape | Bit-exact | `W-inkling-experts-1122`, `W-exp-ceiling-1122` |
| **Engine diff check** | Re-measured dense-engine habits on `maya-ik2` | Small-kernel fusion **won** here (lost on `gufo`); graph replay **lost** (`+0.539 ms/tok`) | Bit-exact | `W-inkling-fuse-1122`, `W-ik2-graphoff-1123` |
| **Exact BF16 loop-gate copies (`Class 0`)** | All `144/144` F32 loop-gate tensors were BF16-exact; halved `226.5 MB/tok` reads | **`-0.978 ms/tok`** (`-3.97%`, `24.66 -> 23.68 ms`, `-3.63 SE`) on `IQ4_XS + turbo6` | Bit-exact (`ids` identical) | `W-fuse0-bf16-1125`, `W-fuse0-ab-1125` |
| **Fused raw-part launch + expert kernels** | Merged 3 small `11.4 MB` raw launches (`~104 GB/s` → `221–232 GB/s` class) + fast `IQ4_NL/Q5_1/IQ4_XS` experts | **`-2.891 +- 0.304 ms/tok`** (`9.5 SE`, `12` pairs); `Mix-16G` `37.93 -> 43.22 tok/s` (`+14%`) | Bit-exact (`25/25` identical) | `W-mixspeed-s123-1125`, `W-mixspeed-ab-1125` |
| **65K `turbo6` decode reader (`t6reader` → `w5t6`)** | Wave-5 shrunk `sm_o` LDS `6,496 -> 2,400 B` (unlocking true 16-wave WGP residency) + single-`expf` exact-FMA softmax | Initial `+28–33%` at 65K (`33.93 vs 25.46 tok/s`); `w5t6` cut `g_attn` further **`-14.5%`** (`10.92 -> 9.34 ms`, `-7.5 SE`, wall `28.44 -> 31.16 tok/s`) | Bit-exact (`16/16` `memcmp == 0`) | `W-t6reader-gpu2-1124`, `W-t6reader-asm-1124`, `W-w5gate-1128` |
| **Wave-5 native `sudot4` drafter + `rms_f16_multi`** | `__builtin_amdgcn_sudot4` (16 waves/SIMD, 0 spills) cut `DFlash2 B=8` propose `10.60 -> 7.76 ms` (`-27%`) | Spec-Bench `44.58 -> 46.20 tok/s` (`+3.6%`, `rag +11.5%`) | Bit-exact target output | `W-w5draft-sudot4-1128`, `W-w5gate-1128` |

---

## 4. Prefill Bottlenecks & Wave-6 Trajectory (`~240 → ~2,485 tok/s`)

- **Roofline ceiling (`W-inkling-pf-ceiling-1123`):** `43.8 TFLOP/s` (`85 W` WMMA) / `8.72 GFLOP/tok` ≈ **`~5,000 tok/s`** paper compute ceiling.
- **Fixing `turbo6` silent prefill fallback (`W-t6-gaps-1124`, `W-t6pf-gpu-1124`, `W-t6pf2-ab-1125`):** Enabling `turbo6` initially disabled fast prefill attention, collapsing `65K` prefill to `135 tok/s`. Decoding `turbo6` blocks once per visit into the FP16 prefill kernel with FP32 softmax state restored **`1.45–3.4x`** speedup, bringing `turbo6` prefill within **`2.0–3.5%`** of `FP16` (`4K`: `1,576.7` vs `1,606.8 tok/s`; `16K`: `1,461.2` vs `1,514.1 tok/s`, balanced `F-T-T-F` ABBA).
- **Stage-by-stage prefill climb:**
  1. **Grouped FP16 WMMA experts (`W-hbport-day-1123`, `W-int-repeat-1124`):** Replacing per-token decode expert calls lifted 2K/4K prefill from `~246.6 tok/s` → `1,636 tok/s`.
  2. **Stage census at 4K (`W-pfprof-4k-1125`):** Re-profiling exposed the new distribution: experts `35%` (`~898 ms`, `~28 TFLOP/s`), dense GEMM `22%` (`562 ms`), loop controllers `19%` (`481.6 ms`), attention/elementwise remainder.
  3. **Wave-6 (`W-w6pf-deploy-1128`):** Custom register-resident dense Q8P / `k_dense_f16` + fused attention/residual passes passed float64-reference KLD (`d = -2.88e-6 +- 4.21e-4` vs F64 ref) and lifted 4K prefill in 10-pair ABBA: `Mix-16G` Perf `1,918.3 -> 2,209.2 tok/s` (`+15.2%`, `10/10`), `UD-IQ4_XS` Bal `1,333.9 -> 1,670.4 tok/s` (`+25.2%`, `-27.25 SE`, `10/10`).
  4. **Wave-6b/6c/6d (`W-w6d-deploy-1128`):** Tightened every changed kernel family (`k_ctl2a -29.4%`, `k_ctl2b -11.3%`, `attn_prefill -7.5%`, MoE down/gu `-4.5%..-6.6%`) while improving KL closer to the float64 reference (`3.826e-3 -> 3.424e-3`, `-1.10 SE`), reaching **`2,112.6 tok/s`** peak on Balanced (`9/9` ABBA wins) and **`~2,485 tok/s`** projected (`~2,528 tok/s` clean median) at quiet `85 W` Perf.

---

## 5. Speculative Decoding on MoE (`DSpark` / `DFlash2`) & Key Dead Ends

Why MoE speculative decoding behaves differently from dense models (`W-inkling-route-overlap-1123`, `W-mrv-plan-1125`):
- **Active-expert union tax:** A 4-token verify window reads the union of all 4 tokens' active experts (`2.56x` single-token expert bytes under real routing). Without fused multi-row verify kernels, a 4-row window cost `82.7 ms` (`3.3x` plain `25.4 ms/tok`).
- **Key measured dead ends on `Inkling-2-Mini`:**
  - **`DEAD-12` (`W-mixspeed-s123-1125`):** K-template loop unrolling spilled to `256` VGPRs (`5` waves/SIMD) and lost everywhere.
  - **`DEAD-14` (`W-fuse0-bf16-1125`):** Cross-CTA fusion of `loop_gate` + `apply_rms` regressed `+0.205 ms/tok`; exact BF16 gate copies won `-0.98 ms/tok` instead.
  - **`DEAD-15` (`W-w5gate-1128`):** Paired NVFP4 expert kernel (`w5moepair`) dropped to 6 waves/SIMD and regressed `39.8 -> 53.3 ms` (`+34%`).
  - **`DEAD-27` (`W-specbench-t6-1125`):** `DSpark` without multi-row verify regressed **`-15.8%`** across all 6 Spec-Bench categories (`31.30 vs 37.15 tok/s`, `-9%` to `-25%`).
  - **`DEAD-28` (`W-dfl2-long-mix-1126`):** After expert-sorted window reads (`mixwin`) flipped short-prompt Spec-Bench positive (`+3.6%` to `+5.8%`, `W-specbench-mixwin-1126`), a **16K-context prompt still regressed `-15%`** (`30.32 vs 35.50 tok/s`, `11.9 SE`, `9/9` pairs) because each verify row re-paid full-context attention — keeping `DFlash2` opt-in on MoE until depth-aware gating lands.
  - **`DEAD-29` (`W-sweep-dspark-prose-1124`):** Porting RTX 3090 draft-or-not constants onto `gfx1151` drafted on losing prose prompts.
  - **`DEAD-30` (`W-s2fix-ab-1127`):** Lossy `S2-MoE` expert-cap fast mode (`M=24`) **lost** to exact mode (`44.49 vs 45.43 tok/s`, `-2.1%`) while lowering 314-task accuracy (`90.1%` vs `91.1%`), because natural window overlap already bounded unique experts to `~25–26`.
  - **`DEAD-34` (`W-loadfault-bit-1124`, `W-loadfault4-1124`):** ROCm 7.2.4 VMM work-set mapping (`MEMTRIM` bit `0x04`) caused `13/70` intermittent load-time GPU page faults vs `0/31` with bit `0x04` disabled.
  - **`DEAD-40` (`W-loopcd-audit-1129`):** `LoopCD-Logits` contrastive decoding cost `-11%..-14%` plain decode (`-7%..-12%` with `DFlash2`), `+0.21 GiB` KV, and collapsed past `w ~ 0.6`; zero-FLOP `LoopCD-Hidden` (`pass_3 - pass_2`, `w=0.15`) avoided the speed/KV tax.
