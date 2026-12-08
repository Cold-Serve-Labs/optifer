---
doc_id: playbook-lever-selector
tier: T1:UNIV
scope: [any]
last_verified: 2026-12-08
---

# Lever Selector — Physics-First Bottleneck-to-Lever Decision Playbook

Select the highest-leverage, non-dead-end optimization for your measured bottleneck. Always run `python3 scripts/optifer.py dead-ends --scope <SCOPE>` **before** selecting a lever, and never pick a byte-cut lever when your goal is improving `%` of DRAM ceiling at identical weight bytes.

## 1. Phase-Zero Positioning Gate (Before Selecting an Optifer Lever)

| Question | If Yes -> Route Outside Optifer | If No -> Continue Below |
|---|---|---|
| Stock engine CLI flags (`vLLM`, `SGLang`, `llama.cpp`) un-tuned? | Route to `sybil-solutions/inference-optimisation-skill`, then gate with `verify_ab.py` + `verify_kld.py`. | Proceed to Step 2. |
| Multi-GPU discrete PCIe CPU-RAM expert offload? | Route to `alesha-pro/inference-optimization-playbook`. | Proceed to Step 2. |
| Driver/ROCm/profiler packages missing or broken? | Route to `amd/skills` (`rocm-doctor`), then return to Optifer. | Proceed to Step 2. |

## 2. Bottleneck Classification Matrix (Measure First, Never Guess)

Measure your **served** binary (on `gfx1151`, use `AMD_SERIALIZE_KERNEL=3` + removal screening, `OPT-47`, `OPT-19`) and match the dominant time share:

| Measured Bottleneck | Primary Physics Check | Ranked Exact Levers (Default-Safe) | Opt-In Lossy Levers (Fast Mode Only) | Known Dead Ends (DO NOT RETRY) |
|---|---|---|---|---|
| **Decode GEMV `< 82%` DRAM peak (`T1`)** | `ceiling_calc.py`: `last_round_fill >= 0.85` (`OPT-17`), VGPR/LDS occupancy (`OPT-20`) | 1. Fix launch grid/split-K fill (`OPT-17`)<br>2. Load-time coalesced repacking `SN` (`OPT-18`)<br>3. Shrink `F32` exact-in-`BF16` controllers (`OPT-23`)<br>4. Native dot ISA (`sudot4` on `gfx1151`, `OPT-49`) | Tighter weight quant only if served kernel hits `>= 82%` BW (`OPT-21`) | `DEAD-10` launch-count fusion, `DEAD-11` side-stream DRAM overlap, `DEAD-12` K-unroll VGPR spill, `DEAD-13` VALU trimming, `DEAD-15` 6-wave MoE, `DEAD-16` non-exact SN default |
| **Attention / Rotated KV Reader Slow (`T1`, `T5`)** | Measure GB/s at `B1` & `B8` across `8K` & `32K/65K` (`OPT-24`); check LDS/CTA residency (`OPT-25`) | 1. Shrink per-CTA LDS to hit `16`-wave WGP residency (`OPT-25`, `OPT-50`)<br>2. Nontemporal (`slc`/`dlc`) streaming on `GDN` state (`OPT-28`)<br>3. Decode `turbo6` KV once/visit + `FP32` softmax in prefill (`OPT-27`) | Hadamard-rotated `turbo6` KV (`98 B / 128` values via `WHT`) after `>= 512`-pos depth KLD `< 5e-4` (`OPT-26`) | `DEAD-17` static issue-count rewrite, `DEAD-18` peak-cycle reader v2, `DEAD-19` oversized `N=1` split-K tile, `DEAD-20` aligned mixed K6/V4 slots, `DEAD-21` unguarded `turbo6` on small dense |
| **Speculative Decode Regresses (`T3`)** | Single-bus round bytes (drafter + LM head x2 + MoE expert union) / `(E[accept] + 1)` (`OPT-30`) | 1. Native `sudot4`/planar N-row drafter GEMMs (`OPT-33`)<br>2. Fused N-row MoE verify kernels before MoE drafting (`OPT-30`)<br>3. Width-independent dispatch across `B1..B8` (`OPT-15`)<br>4. Target-chip refit depth/cost draft-or-not gate (`OPT-31`, `OPT-32`) | Exact-match-only prompt lookup (`OPT-34`); never lossy S2-MoE cap when natural overlap suffices (`OPT-35`) | `DEAD-22` 8K-only WMMA verify, `DEAD-23` draft width 6, `DEAD-24` non-exact lookup default, `DEAD-25` static cap 4, `DEAD-26` 4-bit drafter acts, `DEAD-27` MoE draft sans N-row verify, `DEAD-28` short-bench-only 16K deploy, `DEAD-29` RTX 3090 constants on UMA, `DEAD-30` S2-MoE cap `M=24`, `DEAD-40` LoopCD-Logits |
| **Prefill / TTFT Below Matrix Peak (`T2`)** | Compare achieved TFLOPS to measured chip matrix peak (`OPT-04`, `OPT-36`); check KV fallback | 1. Expert-sorted grouped WMMA + register-resident dense GEMMs gated on `float64` CPU ref (`OPT-37`, `OPT-14`)<br>2. Single-pass `turbo6 -> FP16` prefill unpack (`OPT-27`)<br>3. `BF16` NPU/accelerator row-split at `M >= 2048` with `memlock=unlimited` (`OPT-39`) | Chunked non-exact `GDN` recurrence split behind opt-in flag (`OPT-40`) | `DEAD-31` max FCLK forcing, `DEAD-32` INT8 RTN NPU split, `DEAD-33` slow bit-exact GDN split |
| **UMA RAM OOM / Page Fault / Stall (`T5`)** | `check_uma_env.py`: empirical residency formula (`OPT-41`), `klog` faults (`OPT-49`) | 1. Disable ROCm 7.2.4 VMM bit `0x04` (`OPT-49`, `DEAD-34`)<br>2. Buffered weight staging instead of file-`mmap` H2D DMA (`OPT-46`, `DEAD-35`)<br>3. Bound NVMe APST wake latency (`OPT-46`)<br>4. Clean `_Exit()` teardown (`OPT-46`, `DEAD-38`) | Validated `turbo6` KV (`25,088` vs `65,536 B/tok` FP16) or tighter `>= 82%`-BW quant (`OPT-21`, `OPT-26`) | `DEAD-34` VMM bit `0x04`, `DEAD-35` file-`mmap` direct H2D, `DEAD-36` cgroup `memory.max` for GTT, `DEAD-38` `exit()`/`fflush(NULL)` with blocking stdin |
| **Thermal Cliff, Noise, or CPU Spin (`T6`)** | `check_uma_env.py`: `Tgfx`, power profile, fan RPM sigma, CPU `%` (`OPT-42..OPT-45`, `OPT-48`) | 1. `Quiet` or `Balanced` profile + auto SCLK (`OPT-43`)<br>2. Flat `55%` PWM fan plateau (`55-82 C`, `100%` at `88 C`, `OPT-44`)<br>3. `hipDeviceScheduleBlockingSync` (`OPT-45`)<br>4. Tear down idle GPU servers (`OPT-45`) | None — thermal/voltage safety is non-negotiable (`OPT-42`) | `DEAD-01` manual decode SCLK pin, `DEAD-02` non-ECC undervolt, `DEAD-03` Performance decode profile, `DEAD-04` `AMD_DIRECT_DISPATCH=0`, `DEAD-37` idle loaded server |

## 3. Lever Ranking Formula (Before Writing Code)

Rank candidate levers using three numbers from the **served** profile:
1. **Served critical-path cap (ms):** Measured by removal/additive screening in the served round (`OPT-19`), NOT by standalone microbench speedup or launch count.
2. **Exactness risk:** Bit-exact / permutation-only (`SN`, `sudot4`, `BlockingSync`, `slc/dlc`, LDS shrink) ALWAYS outranks lossy levers (`OPT-12`).
3. **Realized-vs-paper discount:** Paper sums routinely realize only `40-68%` in served rounds due to hidden stalls and shared-bus contention (`W-stack85-1114`); build and measure the single largest verified lever rather than summing paper caps.

## 4. Mandatory Pre-Edit Check
Before implementing your chosen lever:
- Log `PREDICT` (target ms / GB/s / J/tok delta) and `wrong_if`.
- Confirm zero overlap with `python3 scripts/optifer.py dead-ends --category <CAT> --scope <SCOPE>`.
- Hand off to `skills/optifer-kernel/SKILL.md` (if kernel/runtime edit) or `skills/optifer-serve-gate/SKILL.md` (if config/codec verification).
