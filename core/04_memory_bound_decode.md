---
doc_id: core-04-memory-bound-decode
tier: T1:UNIV
scope: [any, uma, moe, dense_hybrid]
last_verified: 2026-12-08
---

# Core 04 — Memory-Bound Decode, Launch-Geometry Fill & Quantized Weight Kernels

## 1. Crux & Routing
- **Crux:** Push single-user and small-batch (`B1..B8`) quantized decode GEMV kernels to `>= 82%` of measured DRAM bandwidth by fixing launch-geometry last-round fill, load-stream coalescing (`SN` repacking), register/scalar-cache limits, and controller precision bloat before touching inner-loop arithmetic.
- **Read when:** Decode `tok/s` sits below `82%` of the measured DRAM roofline, you are designing or selecting a quantized weight format, profiling small kernels for fusion, or evaluating side-stream overlap.
- **Skip when:** Decode weights already achieve `>= 82%` of peak across served shapes and the remaining step bottleneck is long-context attention (`core/05`) or prompt prefill (`core/07`).
- **Rule IDs:** `OPT-17` .. `OPT-23`

---

## 2. Mental Model & Invariants

Single-user and speculative-verify decode (`B1..B8`) streams gigabytes of quantized weights once per step with low arithmetic intensity. Most real decode slowdowns come from **five structural bottlenecks** — rarely from inner-loop arithmetic instructions:

1. **Launch-geometry tail quantization (last-round fill):** Before tuning prefetching or unrolling, compute how evenly your workgroups fill the GPU's resident slots:

$$\text{rounds} = \frac{N_{\text{workgroups}}}{N_{\text{resident\_slots}}}, \qquad \text{last\_round\_fill} = \frac{\text{rounds}}{\lceil \text{rounds} \rceil}$$

A `136`-workgroup grid on `40` resident slots executes `3.4` rounds (`ceil = 4`), imposing a hard memory-bandwidth efficiency ceiling of `3.4 / 4 = 85.0%` regardless of inner-loop quality (`OPT-17`, `ATT-cap10`, `N10`).

2. **Load-stream coalescing & zero-overhead weight repacking (`SN`):** On native row-major quantized GGUF layouts, a one-lane-per-row wave touches `32` rows separated by kilobytes of stride, causing severe memory-controller fragmentation. Load-time **`SN` repacking** (hardware-native repacked weight layout — a pure 32-row byte permutation with **zero extra bytes**) turns scattered row fetches into contiguous `512 B` coalesced wave transactions. This single bit-exact lever lifted `Q4_K` GEMV from `156.7 -> 232.0 GB/s` at `B1` (`+48%`) and `150.7 -> 211.9 GB/s` at `B8` (`W-interleave`), enabling `72/72` served `(shape, width)` cells to clear `>= 210 GB/s` (`N27`).

3. **Register, LDS, and scalar-cache cliffs:** A single GPU kernel carries **one** register allocation and **one** LDS reservation. Unrolling loops via compile-time `K` template constants (`DEAD-12`), pairing irregular MoE experts at 6-wave occupancy (`DEAD-15`), or fusing stages with mismatched register budgets causes VGPR spills (`256 VGPR -> 5 waves/SIMD`) and stalls latency hiding (`W-mixspeed-s123-1125`, `W-w5gate-1128`). Even with zero spills, one-lane-per-row kernels load activations and scales through the narrow scalar cache (`~16 KB/WGP`); first-touch misses on per-16 blocks generated `2,414` SMEM / `4,182` SALU ops per wave vs. `161 / 380` on block-256 layouts (`W-scalar-cache`), invisible to DRAM+VALU roofline models.

4. **Format selection & native quant preservation:** Fewer bits per weight save time *only* when the served kernel still saturates DRAM (`>= 82%` of peak, `N27`). Low-bit integer-dot kernels hit an ALU ceiling at wide batch `B8` (`GB/s ~ 160 * GHz * bpw` on reference silicon). Always check actual GGUF tensor compositions (`W-apex`, `W-shares`) and preserve native shipped quantized expert formats (such as `NVFP4` and `MXFP8`) instead of re-quantizing them.

5. **Single-bus zero-sum overlap & controller bloat:** On a single unified DRAM bus, overlapping a bandwidth-bound kernel on a side stream beside another DRAM reader is zero-sum (`W-g1-noserved`, `DEAD-11`), while cross-stream fences add multi-hundred-microsecond overhead (`W-forkevt`) and plain streams can share one hardware queue unless created with explicit priority (`W-hwqueue`). Meanwhile, small per-token controllers often hide exact precision bloat: when all `144` loop-gate tensors stored as `F32` (`226.5 MB/tok`) have zero low-16 mantissa bits, reading them as exact `BF16` halves memory traffic bit-exact (`-0.98 ms/tok`) without risky grid-wide fusion (`W-fuse0-bf16-1125`, `DEAD-14`).

---

## 3. Decision Flowchart / Table

```mermaid
flowchart TD
    D0["Served decode kernel below 82% BW ceiling"] --> D1{"Check last_round_fill = rounds / ceil(rounds)"}
    D1 -->|"< 0.85"| G1["Fix grid/tile geometry or workgroup count first (OPT-17)"]
    D1 -->|">= 0.85"| D2{"Loads coalesced? (SN 32-row repack applied?)"}
    D2 -->|"No"| G2["Apply bit-exact load-time SN permutation (OPT-18)"]
    D2 -->|"Yes"| D3{"VGPR spills > 0, low waves/SIMD, or SMEM misses?"}
    D3 -->|"Yes"| G3["Cut unroll/LDS/SMEM pressure; never fuse mismatched VGPR stages (OPT-20)"]
    D3 -->|"No"| D4{"Small kernel or controller candidate?"}
    D4 -->|"Yes"| G4["Price by removal screen; check exact BF16 bloat before fusion (OPT-19, OPT-23)"]
    D4 -->|"No"| G5["Verify format hits >= 82% BW at served width (OPT-21); avoid DRAM side-stream (OPT-22)"]
```

| Bottleneck Label | Signature in Profile / ISA | Winning Lever | Anti-Pattern to Avoid |
|---|---|---|---|
| **Grid fill / tail** | `rounds / ceil(rounds) < 0.85` or few rows (`48..1024`) | Adjust rows-per-WG or fuse sibling projections (`N85`) | Inner-loop prefetch / unroll tuning (`OPT-17`) |
| **Uncoalesced loads** | Native row-major strided fetches (`~150 GB/s`) | Zero-byte load-time `SN` 32-row repack (`W-interleave`) | Claiming a format has a fixed bandwidth wall (`W-q4k-reversal`) |
| **Register / LDS / SMEM cliff** | VGPR spills, `<= 6` waves/SIMD, high SMEM ops | Runtime `K` loop, lower LDS per CTA, coarse activation blocks (`OPT-20`) | Compile-time `K` unroll (`DEAD-12`), paired 6-wave MoE (`DEAD-15`) |
| **Small-kernel / host launch** | Many tiny launches hidden behind GEMV | Removal screen in served slot (`W-n8-skipscreen`); exact BF16 shrink (`OPT-23`) | Blindly fusing residual-add + norm (`DEAD-10`) or grid-dependent dots (`DEAD-14`) |
| **Bus contention** | Side-stream kernel reads DRAM during active GEMV | Keep on main queue; reclaim idle compute only if zero-DRAM (`OPT-22`) | DRAM-zero-sum side-stream overlap (`DEAD-11`) |

---

## 4. What to Do (Atomic Rule Cards)

- **ID & Scope:** `OPT-17` · `[T1:UNIV | any]`
  - **Title:** Compute launch-geometry last-round fill before tuning any inner kernel loop
  - **Action:** Divide total workgroups by resident workgroup slots and compute last-round fill before touching inner-loop prefetch or unrolling; a `3.4`-round launch caps a memory-bound kernel near `85%` regardless of inner-loop tuning.
  - **Falsifier / Override (`wrong_if`):** Total workgroups exceed `20x` resident GPU slots so tail-wave quantization is under `3%`.
  - **Gate:** `scripts/ceiling_calc.py`
  - **Evidence:** `ATT-cap10`, `N10`, `W-mixspeed-s123-1125`

- **ID & Scope:** `OPT-18` · `[T1:UNIV | any]`
  - **Title:** Optimize load-stream coalescing and load-time weight repacking (`SN`) first
  - **Action:** Repack quantized weights at load time into a hardware-native coalesced layout (`SN`, pure permutation with zero extra bytes) before rewriting arithmetic; coalesced 32-row interleaving lifts quantized GEMV bandwidth from `~150 GB/s` into the `210–232 GB/s` band bit-exact.
  - **Falsifier / Override (`wrong_if`):** Target memory controller achieves `>= 90%` peak bandwidth on the stock file layout across all served shapes and widths.
  - **Gate:** `scripts/ceiling_calc.py`
  - **Evidence:** `W-interleave`, `N27`, `W-q4k-reversal`

- **ID & Scope:** `OPT-19` · `[T1:UNIV | any]`
  - **Title:** Profile the served kernel and screen small-kernel savings by removal before fusing
  - **Action:** Profile the actual served binary rather than a standalone microbench twin, and price candidate small-kernel optimizations by additive or removal screening in the served slot; never assume launch-count reduction cuts end-to-end latency.
  - **Falsifier / Override (`wrong_if`):** Small kernel is proven by event timing to occupy `> 5%` of end-to-end step period with zero DRAM overlap.
  - **Gate:** `scripts/verify_ab.py`
  - **Evidence:** `HOST-fuse-null`, `W-n8-skipscreen`, `METHOD-probe-double`, `DEAD-10`

- **ID & Scope:** `OPT-20` · `[T1:UNIV | any]`
  - **Title:** Check VGPR, LDS, and scalar-cache limits before timing unrolled or fused decode kernels
  - **Action:** Inspect compiled VGPR counts, scratch spills, LDS-capped wave residency, and scalar-cache request load before benchmarking kernel variants; never fuse stages with mismatched register budgets into one launch or unroll past the occupancy cliff.
  - **Falsifier / Override (`wrong_if`):** Kernel runs strictly compute-bound at full wave occupancy with zero scratch spills and negligible scalar-cache traffic.
  - **Gate:** `scripts/ceiling_calc.py`
  - **Evidence:** `W-mixspeed-s123-1125`, `W-scalar-cache`, `W-w5gate-1128`, `DEAD-12`, `DEAD-15`

- **ID & Scope:** `OPT-21` · `[T1:UNIV | any, moe, dense_hybrid]`
  - **Title:** Choose the smallest weight quantization whose kernel reaches `>= 82%` of peak bandwidth
  - **Action:** Measure realized `GB/s` per `(format, shape, width)` on the target chip first, then pick the smallest weight format whose served kernel hits `>= 82%` of peak DRAM bandwidth; preserve native shipped quantized expert formats (e.g., `NVFP4`/`MXFP8`) instead of re-quantizing them.
  - **Falsifier / Override (`wrong_if`):** Model exceeds available unified memory or VRAM at the `>= 82%` format, forcing a tighter format to avoid host-swap thrash.
  - **Gate:** `scripts/ceiling_calc.py`
  - **Evidence:** `N27`, `W-apex`, `W-shares`

- **ID & Scope:** `OPT-22` · `[T1:UNIV | any, uma]`
  - **Title:** Avoid DRAM-zero-sum side-stream overlap and account for cross-stream system fences
  - **Action:** Before moving a kernel onto a side stream to fill an idle gap, identify who currently owns the memory bus; on a single DRAM bus, overlapping two bandwidth-bound kernels is zero-sum, and cross-stream system fences add multi-hundred-microsecond overhead.
  - **Falsifier / Override (`wrong_if`):** Side-stream kernel is purely compute/LDS-bound with negligible DRAM traffic executing inside a measured memory-idle window.
  - **Gate:** `scripts/verify_ab.py`
  - **Evidence:** `W-g1-noserved`, `W-hwqueue`, `W-forkevt`, `DEAD-11`

- **ID & Scope:** `OPT-23` · `[T1:UNIV | any, moe]`
  - **Title:** Eliminate unnecessary weight-precision bloat in small per-token controllers before complex fusion
  - **Action:** Audit small per-token controller and gate tensors for exact lower-precision representations (e.g., `F32` tensors whose values are `100%` `BF16`-exact) and halve their memory traffic bit-exact rather than forcing cross-workgroup fusion across global dependencies.
  - **Falsifier / Override (`wrong_if`):** Controller weights require full `FP32` mantissa bits (verified bit-exact check fails) or total controller bytes are `< 1%` of per-token DRAM reads.
  - **Gate:** `scripts/verify_kld.py`
  - **Evidence:** `W-fuse0-bf16-1125`, `DEAD-14`

---

## 5. What NOT to Do (Anti-Patterns & Dead Ends)

| Dead End ID | Attempted Lever | Measured Delta | Root Failure Mechanism | Revisit When |
|---|---|---|---|---|
| `DEAD-10` | Fusing residual-add and norm solely to cut launch count (`HOST-fuse-null`) | Removed `128` launches/round; `~0 ms` end-to-end gain | Launches were already hidden behind DRAM-bound GEMV execution | Small kernels sit on an exposed critical path verified by removal screen |
| `DEAD-11` | Side-stream overlap of `attn_gate` GEMV beside DRAM-bound GDN (`W-g1-noserved`) | `-20 us/layer` microbench; `0 ms` served (`-0.44 +/- 0.96%`) | Single-bus DRAM windows are zero-sum; moved reads shift memory contention | Concurrent kernel is pure ALU/LDS with near-zero DRAM traffic |
| `DEAD-12` | Unrolling quantized GEMV via compile-time `K` template (`W-mixspeed-s123-1125`) | Spilled to `256` VGPR (`5 waves/SIMD`); regressed at all widths | Excessive unrolling blew past register residency cliff | ISA metadata verifies `>= 12–16` waves/SIMD and `0` scratch spills |
| `DEAD-13` | Trimming VALU ops assuming batch-8 GEMV is ALU-bound (`RETRACT-aluclaim`) | Removing `68` vector ops made kernel `11 us` slower | Disrupted memory-load spacing on a DRAM-latency-bound kernel | Hardware counters prove VALU saturation `> 90%` below DRAM ceiling |
| `DEAD-14` | Fusing `loop_gate` dot products with `apply_rms` across CTAs (`W-fuse0-bf16-1125`) | Regressed `+0.205 ms/tok` (vs. `-0.98 ms/tok` from exact BF16) | Global dependency across all 64 dots eliminated zero memory bytes | Gate dimensionality fits inside one workgroup without global sync |
| `DEAD-15` | Paired MoE NVFP4 expert kernel at 6-wave occupancy (`W-w5gate-1128`) | Regressed `39.8 -> 53.3 ms` (`+34%` slower) | Dropping to `6 waves/SIMD` starved latency hiding on irregular MoE loads | Paired kernel reaches `>= 12–16` waves/SIMD with `0` spills |

---

## 6. What to Check (Executable Gates & Exit Criteria)

Check launch-geometry fill, served ABBA delta, and bit-exactness before merging any decode kernel:

```bash
# 1. Compute last-round fill and decode ceiling for target launch geometry
python3 scripts/ceiling_calc.py \
  --dram-bw-gbs 256.0 --model-type dense --active-weight-gib 14.16 \
  --n-workgroups 136 --resident-slots 40 --json

# 2. Validate end-to-end served decode ABBA speedup
python3 scripts/verify_ab.py path/to/decode_abba.json --drop-warmup 1 --min-pairs 9 --json

# 3. Verify bit-exactness (memcmp == 0) or KLD compliance for controller/quant changes
python3 scripts/verify_kld.py path/to/decode_exactness.json --json
```

**Binary Pass/Fail Exit Criteria:**
- Launch `last_round_fill >= 0.85` (`roofline_gate.min_last_round_fill`) or explicitly justified by `N_workgroups > 20 * resident_slots`.
- Served `(format, shape, width)` reaches `>= 82%` of named peak (`roofline_gate.decode_target_bw_efficiency`) with `0` register spills and no occupancy drop.
- Served ABBA clears `scripts/verify_ab.py` (`95%` CI excludes `0`, `|d|/SE >= 2.0`) and `scripts/verify_kld.py` (`mode == "exact"`, `passed == true`, `max_abs_diff == 0.0` / `token_id_exact_match == true` for defaults).

---

## 7. Common Traps & Symptom Hooks

| Trap / Symptom | Root Mechanism | Cheapest Discriminating Probe | Triage Playbook |
|---|---|---|---|
| Decode GEMV capped at `~85%` despite clean inner loop | Tail-wave quantization (e.g., `3.4` rounds across `40` slots) | Run `scripts/ceiling_calc.py --n-workgroups N --resident-slots S` | [T1_decode_below_ceiling.md](../playbooks/triage/T1_decode_below_ceiling.md) |
| Unrolled or fused kernel slows down `20%–34%` | VGPR spill or occupancy cliff (`<= 6` waves/SIMD) | Dump compiled ISA metadata (VGPR, scratch, LDS waves/SIMD) | [T1_decode_below_ceiling.md](../playbooks/triage/T1_decode_below_ceiling.md) |
| Fusion removes `100+` launches with `0 ms` wall gain | Small launches were hidden behind DRAM-bound GEMV | Run in-round removal screen before engineering fusion (`OPT-19`) | [T1_decode_below_ceiling.md](../playbooks/triage/T1_decode_below_ceiling.md) |
| Controller tensor dominates step time despite small FLOPs | Exact-`BF16` weights stored and streamed as `F32` (`2x` bytes) | Check low-16 mantissa bits of controller weights for `BF16` exactness (`OPT-23`) | [T1_decode_below_ceiling.md](../playbooks/triage/T1_decode_below_ceiling.md) |
