---
doc_id: core-07-compute-bound-prefill
tier: T1:UNIV
scope: [any, uma, moe, dense_hybrid]
last_verified: 2026-12-08
---

# Core 07 — Compute-Bound Prefill, Matrix Efficiency & Heterogeneous Accelerator Splits

## 1. Crux & Routing
- **Crux:** Treat prompt prefill (`M >= 16`) as a matrix-unit compute problem — re-measuring stage shares after every matmul win, deploying grouped MoE and register-resident dense WMMA kernels gated against float64 CPU references, balancing A/B order against thermal soak, and offloading to on-die NPUs only above the dispatch-amortization threshold.
- **Read when:** Prompt processing (`pp2k` / `pp4k` / `pp16k`) or Time-To-First-Token (`TTFT`) is below matrix-unit ceilings, tuning MoE prefill GEMMs, evaluating NPU/CPU prefill splits, or diagnosing prefill thermal/clock regressions.
- **Skip when:** Workloads are short-prompt (`< 16` tokens) or exclusively decode-bound (jump to [core/04_memory_bound_decode.md](04_memory_bound_decode.md)).
- **Rule IDs:** `OPT-36` .. `OPT-40`

---

## 2. Mental Model & Invariants

Prefill inverts decode physics. Reading model weights once per chunk of `M` tokens (`512..4096`) drives arithmetic intensity far above the memory ridge point: **matrix-unit throughput (`TFLOPS`), register residency, and non-matmul stage shares govern TTFT**.

### 2.1 Named FLOP Denominators & Dynamic Stage-Share Drift
Anchor every prefill efficiency claim to an explicitly named matrix-unit ceiling (`OPT-36`):
- On RDNA 3.5 (`40 CU * 512 flop/clk` at `1700 MHz`), `FP16`/`BF16` WMMA paper peak is `34.82 TFLOPS` and measured microbench peak is `32.5–32.6 TFLOPS` (`93.5%`, `PF-peak`). In-model dense GEMMs reach `24.0–25.4 TFLOPS` (`69%–73%` of paper, `74%–78%` of measured, `PF-gemm-eff`).
- **Amdahl's Law in live profiles:** Every matmul win inflates the share of downstream non-matmul stages. On a dense hybrid model, `GDN` recurrent layers jumped from `6%` to **`23%`** of prefill time (`20.5 s` of `90.9 s`) after GEMMs sped up (`GDN-share`). On a `4K` MoE prefill profile (`2,590.8 ms` total kernels), routed experts took `35%` (`898 ms`), dense GEMMs `22%` (`562 ms`), a scalar `F32` loop controller `19%` (`481.6 ms`, `10x` its derived ceiling), elementwise `12%`, and attention `7%` (`192 ms`) (`W-pfprof-4k-1125`). Always re-profile stage shares after every matmul win.

### 2.2 Grouped MoE WMMA & Register-Resident Dense Prefill
Per-token decode-style expert calls waste matrix-unit pipelines during prefill. Replacing them with **expert-sorted grouped FP16/WMMA GEMMs** plus **register-resident quantized dense kernels** (`Q8P`/`Q4` with zero spills and `VGPR <= 232 -> 2 WGs/WGP`) delivered `+15.2%` to `+25.2%` `4K` prefill (`1,918 -> 2,209 tok/s`, and `+5.27%` further with pipelined loop controllers and `BN=224` MoE tiles, `W-w6pf-deploy-1128`, `W-w6d-deploy-1128`). Pushing tile width to `BN=256` crossed the `VGPR > 240` occupancy cliff (`1 WG/WGP`) and regressed `+3.6%..+7.5%`. Gate every prefill compute replacement against the **float64 CPU reference** (`OPT-14`): deployed Wave-6 kernels improved `KL(fp64 || gpu)` by `-0.01` to `-1.10 SE` (`W-w6d-deploy-1128`).

### 2.3 Balanced-Order Prefill A/B & End-to-End Ranking
Compute-bound prefill saturates package TDP rapidly, so consecutive runs thermally soak `5%–11%` slower over two minutes (`W-t6pf2-ab-1125`). Evaluating `arm A` then `arm B` produced a false `-10%..-22%` penalty on `turbo6` prefill that balanced fresh-load `F-T-T-F` ABBA proved was only `-2.0%..-3.5%` (`1,576.7` vs. `1,606.8 tok/s` at `4K`, `W-t6pf2-ab-1125`). Rank prefill levers strictly on end-to-end wall `tok/s`, never serialized per-kernel sums (`OPT-38`).

### 2.4 Heterogeneous NPU / Accelerator Row Splits
On unified-memory SoCs with an on-die NPU, row-splitting large prefill GEMMs (`GPU` computes rows `[0, m_gpu)`, `NPU` computes `[m_gpu, M)` from shared activations) yields `1.12x–1.16x` `8K` prefill (`PF-npu-what`) **only** when four strict gates hold (`OPT-39`):
1. **Amortization threshold (`M >= 2048`):** Fixed `~2.4 ms` dispatch overhead per job makes small shapes and decode (`M < 2048`) slower than GPU-only.
2. **BF16 precision only:** Per-token `INT8` round-to-nearest activation quantization collapsed quality (`KLD 0.064–0.076` vs. `0.006` gate, `PF-npu-int8`, `DEAD-32`), whereas `BF16` passed.
3. **Unlimited `memlock` & init-log audit:** A default `8 MiB` shell `ulimit -l` silently falls back to GPU-only without error; run inside a service unit with `DefaultLimitMEMLOCK=infinity` and grep the NPU init line (`W-user-unit-memlock-1123`).
4. **Zeroed output buffers & signed-zero tests:** Memset shared output buffers on the GPU before launching to prevent uninitialized cache-line races, and test `-0.0` edge cases in weight packers (`OPT-16`).

### 2.5 Shared-TDP Fabric Clock Trap & Recurrence Splits
- **Never force top fabric clock (`FCLK`) during shared-TDP prefill:** Socket power stays flat (`53–54 W`); forcing `FCLK` or over-pinning `GFXCLK` triggers power-manager redistribution (`FCLK` dropped `1,668 -> 912 MHz` at `2000 MHz` core pin, `PF-clock`), turning an early single-sweep `+10%` claim into `-8.7%` regression plus GPU ring timeouts (`DEAD-31`).
- **Recurrence splits:** Bit-exact `GDN` recurrence splitting regressed decode `-1.3%..-1.8%` (`GDN-split`, `DEAD-33`), while non-exact chunked `GDN` prefill (`+2.42%` prefill) failed KLD (`0.0006–0.0012`) and regressed JSON decode `-5.4%` (`GDN-chunk`). Keep non-exact chunked scans strictly opt-in and drop slower exact splits.

---

## 3. Decision Flowchart / Table

```mermaid
flowchart TD
    P0["Prefill / TTFT below target (M >= 16)"] --> P1["Stage-time prefill: experts, dense GEMM, recurrent, ctl, attn (OPT-36)"]
    P1 --> P2{"Largest share is MoE or dense GEMM?"}
    P2 -->|"Yes"| G1["Deploy grouped WMMA / register-resident dense <= 232 VGPR (OPT-37)"]
    P2 -->|"No: ctl/elem/KV"| G2["Fix F32 scalar controller or KV unpack once/visit (OPT-27, OPT-36)"]
    G1 --> V1["Gate vs FP64 CPU ref (OPT-14) + fresh-load F-T-T-F ABBA (OPT-38)"]
    G2 --> V1
    V1 --> P3{"On-die NPU available AND M >= 2048?"}
    P3 -->|"Yes"| N1["Use BF16 split + memlock=infinity + GPU memset + init grep (OPT-39)"]
    P3 -->|"No"| N2["Keep auto FCLK; skip non-exact recurrence splits as default (OPT-40)"]
```

| Prefill Stage / Lever | Typical Share / Gain | Exactness / Gate Contract | Pitfall to Avoid |
|---|---|---|---|
| Grouped MoE WMMA + register-resident dense | `~57%` of `4K` MoE prefill; `+15%..+25%` (`W-w6pf-deploy-1128`) | `KL(fp64, new) <= KL(fp64, old) + 2 SE`; `0` spills | Tile `BN=256` crossing `VGPR > 240` cliff (`1 WG/WGP`) |
| Loop controller & elementwise fusion | `19%` (`k_ctl`) + `12%` (`W-pfprof-4k-1125`) | Bit-exact (`memcmp == 0`) + balanced ABBA | Ignoring growing non-matmul shares after GEMM wins |
| Compressed KV prefill decode | Recovers `-22%` fallback to within `2%–3.5%` of FP16 (`W-t6pf2-ab-1125`) | Bit-exact per pass; `FP32` softmax across `> 32K` | Un-interleaved arm order misattributing thermal soak |
| Heterogeneous NPU row split | `1.12x–1.16x` at `8K` (`M >= 2048`, `PF-npu-what`) | `BF16` only; `memlock=infinity`; GPU `memset` | Per-token `INT8` RTN (`DEAD-32`) or silent fallback |
| Manual max `FCLK` or exact `GDN` split | `-8.7%` + ring timeout (`DEAD-31`); `-1.8%` (`DEAD-33`) | Rejected / closed | Forcing fabric clocks under shared package TDP |

---

## 4. What to Do (Atomic Rule Cards)

- **ID & Scope:** `OPT-36` · `[T1:UNIV | any]`
  - **Title:** Re-measure stage shares after every prefill matmul win and anchor efficiency to named FLOP peaks
  - **Action:** Treat prefill as matrix-unit compute-bound, quote `TFLOPS` efficiency against an explicitly named paper or measured peak, and re-profile stage shares (experts, dense GEMM, recurrent layers, loop controllers, attention) after every matmul optimization as downstream stages expand.
  - **Falsifier / Override (`wrong_if`):** Prompt length is tiny (`< 16` tokens) where prefill behaves as a memory-bound decode batch.
  - **Gate:** `scripts/ceiling_calc.py`
  - **Evidence:** `PF-peak`, `PF-gemm-eff`, `GDN-share`, `W-pfprof-4k-1125`

- **ID & Scope:** `OPT-37` · `[T1:UNIV | any, moe]`
  - **Title:** Use expert-sorted grouped FP16/WMMA GEMMs and custom register-resident dense kernels for MoE prefill
  - **Action:** Replace per-token decode-style expert calls during MoE prefill with expert-sorted grouped WMMA GEMMs and register-resident quantized dense kernels, gating each replacement against the float64 CPU reference and end-to-end balanced-order A/B runs.
  - **Falsifier / Override (`wrong_if`):** Prefill batch size `M < 16` where sorting and padding overhead exceeds grouped matrix-unit gains.
  - **Gate:** `scripts/verify_kld.py`
  - **Evidence:** `W-pfprof-4k-1125`, `W-w6pf-deploy-1128`, `W-w6d-deploy-1128`

- **ID & Scope:** `OPT-38` · `[T1:UNIV | any]`
  - **Title:** Balance prefill A/B arm order and rank levers on end-to-end wall time, not serialized kernel sums
  - **Action:** Evaluate long-prompt prefill changes using balanced fresh-load ABBA order (e.g., `F-T-T-F`) because later arms drift `5%–11%` slower thermally, and rank prefill levers by end-to-end `tok/s` rather than serialized single-kernel speedups.
  - **Falsifier / Override (`wrong_if`):** Active liquid cooling holds die temperature within `1 C` across `20` consecutive prefill runs verified by telemetry.
  - **Gate:** `scripts/verify_ab.py`
  - **Evidence:** `W-t6pf2-ab-1125`, `METHOD-abba`

- **ID & Scope:** `OPT-39` · `[T1:UNIV | uma]`
  - **Title:** Gate heterogeneous NPU/accelerator prefill splits on BF16 quality, memlock init, and job-overhead threshold
  - **Action:** Offload prefill GEMM rows to an on-die NPU/accelerator only at `M >= 2048` where fixed `~2.4 ms` dispatch overhead amortizes, use `BF16` (never per-token `INT8` RTN), verify the init log and unlimited `memlock` limit so runs never silently fall back to GPU-only, and zero output buffers against races.
  - **Falsifier / Override (`wrong_if`):** On-die accelerator supports calibrated `FP8`/`BF16` with `< 0.2 ms` dispatch latency and passes `KLD < 5e-4` at smaller `M`.
  - **Gate:** `scripts/verify_kld.py`
  - **Evidence:** `PF-npu-what`, `PF-npu-int8`, `W-user-unit-memlock-1123`, `DEAD-32`

- **ID & Scope:** `OPT-40` · `[T1:UNIV | uma, dense_hybrid]`
  - **Title:** Do not force top fabric clocks or non-exact recurrence splits during shared-TDP prefill
  - **Action:** Never force maximum fabric clock during shared-TDP prefill (power redistribution steals GPU core clock and triggers ring timeouts), and keep chunked non-exact `GDN` recurrence splits opt-in while dropping slower bit-exact splits.
  - **Falsifier / Override (`wrong_if`):** Discrete workstation hardware decouples memory-fabric and compute-core power rails completely.
  - **Gate:** `scripts/verify_ab.py`
  - **Evidence:** `PF-clock`, `GDN-split`, `GDN-chunk`, `DEAD-31`, `DEAD-33`

---

## 5. What NOT to Do (Anti-Patterns & Dead Ends)

| Dead End ID | Attempted Lever | Measured Delta | Root Failure Mechanism | Revisit When |
|---|---|---|---|---|
| `DEAD-31` | Forcing fabric clock (`FCLK`) to max during prefill (`PF-fclk-fix`) | Reversed `+10%` to `-8.7%` prefill + GPU ring timeouts | Shared-TDP power redistribution starved GPU CU clocks | Independent power rails separate fabric and compute cores |
| `DEAD-32` | `INT8` quantization for heterogeneous NPU prefill split (`PF-npu-int8`) | `KLD 0.064–0.076` (severe fail vs. `0.006` bar); `BF16` passed | Per-token `INT8` RTN on outlier prefill activations distorted logits | Accelerator runs `BF16`/`FP16` or calibrated group `FP8` clearing `KLD < 5e-4` |
| `DEAD-33` | Bit-exact `GDN` recurrence split across prefill chunks (`GDN-split`) | Bit-exact (`9/9`) but regressed decode `-1.3%` to `-1.8%` | State materialization and sync overhead exceeded prefill overlap | Fused state-handoff scan proves positive in end-to-end ABBA |

---

## 6. What to Check (Executable Gates & Exit Criteria)

Validate prefill compute replacements with float64 KLD gating and balanced fresh-load ABBA:

```bash
# 1. Verify balanced-order fresh-load prefill ABBA (checks temp/clock drift <= 5C / 5%)
python3 scripts/verify_ab.py path/to/prefill_fttf_abba.json --drop-warmup 1 --min-pairs 9 --json

# 2. Gate new prefill GEMM / NPU BF16 path against float64 CPU reference
python3 scripts/verify_kld.py path/to/prefill_fp64_kld.json --min-positions 224 --json

# 3. Check UMA preflight (memlock, thermals, klog=0) before NPU or long-prefill runs
python3 scripts/check_uma_env.py --json
```

**Binary Pass/Fail Exit Criteria:**
- Stage-share breakdown is refreshed after every matmul deploy (`OPT-36`).
- `scripts/verify_kld.py` passes paired float64 CPU reference check (`KL(fp64, new) <= KL(fp64, old) + 2 SE`) with `0` VGPR spills (`OPT-37`, `OPT-39`).
- `scripts/verify_ab.py` passes balanced-order (`F-T-T-F`) end-to-end wall `tok/s` with `max_temp_drift_c <= 5.0` and clean kernel log (`klog=0`).

---

## 7. Common Traps & Symptom Hooks

| Trap / Symptom | Root Mechanism | Cheapest Discriminating Probe | Triage Playbook |
|---|---|---|---|
| Prefill regresses `5%–11%` on second half of benchmark | Unbalanced arm order soaking package thermals | Re-run fresh-load balanced `F-T-T-F` ABBA via `scripts/verify_ab.py` | [T2_prefill_or_ttft_slow.md](../playbooks/triage/T2_prefill_or_ttft_slow.md) |
| NPU split shows `0%` speedup with no errors | Shell `ulimit -l` (`8 MiB`) triggered silent GPU-only fallback | Grep NPU init banner and verify `DefaultLimitMEMLOCK=infinity` (`OPT-39`) | [T2_prefill_or_ttft_slow.md](../playbooks/triage/T2_prefill_or_ttft_slow.md) |
| Larger prefill WMMA tile (`BN=256`) slows down `3%–7%` | Crossed `VGPR > 240` occupancy cliff (`2 -> 1 WG/WGP`) | Inspect compiled VGPRs and stay `<= 232` (`OPT-37`) | [T2_prefill_or_ttft_slow.md](../playbooks/triage/T2_prefill_or_ttft_slow.md) |
| Prefill slows down and resets GPU at high clock pin | Forced `FCLK`/high `GFXCLK` starved shared-TDP rails | Reset fabric clock to `auto` and check `dmesg` / `klog` (`OPT-40`) | [T6_thermal_noise_or_spin.md](../playbooks/triage/T6_thermal_noise_or_spin.md) |
