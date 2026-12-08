---
doc_id: triage-t2-prefill-or-ttft-slow
tier: T1:UNIV
scope: [any, uma, amd_rdna35_uma, moe, dense_hybrid, kv_codec]
last_verified: 2026-12-08
---

# T2: Prefill or TTFT Slow Triage

**Symptom Scope:** Prompt-processing throughput (`pp2k` / `pp4k` / `pp16k`) sits well below measured matrix-unit TFLOPS (`OPT-04`, `OPT-36`), or TTFT regresses sharply after enabling a compressed KV codec (`turbo6`) or heterogeneous accelerator split. Do **not** force maximum fabric clock (`DEAD-31`) or trust single-order prefill benchmarks (`OPT-38`).

## 1. Visual Debugging Loop

```mermaid
flowchart TD
    S0["Prefill or TTFT Below Matrix-Unit Ceiling"] --> L0{"L0: Balanced F-T-T-F Order and No Thermal Drift?"}
    L0 -->|"No"| F0["Re-Run Balanced Fresh-Load ABBA and Check Temps"]
    L0 -->|"Yes"| L1{"L1: Compressed KV Disabling Fast Prefill Attn?"}
    L1 -->|"Yes"| F1["Decode turbo6 Once/Visit into FP16 + FP32 Softmax"]
    L1 -->|"No"| L2{"L2: MoE Experts Running Decode-Style GEMV?"}
    L2 -->|"Yes"| F2["Switch to Expert-Sorted Grouped WMMA + Dense GEMM"]
    L2 -->|"No"| L3{"L3: Stage Shares Re-Profiled After Matmul Win?"}
    L3 -->|"Stale Profile"| F3["Re-Profile Served Prefill; Target Dominant Stage"]
    L3 -->|"Current"| L4{"L4: M >= 2048 Eligible for BF16 NPU Split?"}
    L4 -->|"Yes (memlock OK)"| F4["Gate BF16 NPU Row-Split + Zero Output Buffers"]
    L4 -->|"No / At Peak"| DONE["Pass Float64 Ref KLD + Balanced ABBA -> DONE"]
    F0 --> V0{"Re-Run verify_ab + Float64 verify_kld"}
    F1 --> V0
    F2 --> V0
    F3 --> V0
    F4 --> V0
    V0 -->|"Resolved"| DONE
    V0 -->|"Unresolved (< 3 Strikes)"| L0
    V0 -->|"3 Strikes"| STOP3["CIRCUIT BREAKER: Dump Prefill Stage Profile"]
```

## 2. Deterministic State-Transition Table

| State | Trigger | Minimal Probe | Threshold | Next State | Stop/Escalate |
|---|---|---|---|---|---|
| **S0** | Low `pp` tok/s or slow TTFT | Run `python3 scripts/optifer.py triage --symptom T2` + `scripts/ceiling_calc.py` | Anchor achieved TFLOPS to measured chip matrix peak (`OPT-04`, `OPT-36`) | L0 | Stop if die temp `>= 95 C` (`T6`) |
| **L0** | Entry from `S0` or retry | Check arm order and die temperature across prefill reps (`OPT-38`) | Balanced fresh-load order (`F-T-T-F`); temp drift `<= 5 C` (`OPT-09`) | L1 or F0 | Unbalanced `A-then-B` runs drift `5-11%` slower thermally (`W-t6pf2-ab-1125`) |
| **F0** | Thermal order bias or FCLK pin | Remove max-FCLK pins (`OPT-40`, `DEAD-31`), run balanced fresh-load `F-T-T-F` ABBA | Thermal bias eliminated; clean `klog` | V0 | Never force max FCLK under shared TDP (causes `-8.7%` loss + ring timeouts) |
| **L1** | Clean balanced measurement | Compare `turbo6` prefill vs `FP16` prefill at `4K` and `16K` (`OPT-27`) | `turbo6` prefill within `2-3.5%` of `FP16` (`W-t6pf2-ab-1125`) | L2 or F1 | `> 10%` gap indicates silent fallback off fast prefill attention (`OPT-26`) |
| **F1** | Compressed KV prefill fallback | Decode rotated KV blocks once per layer visit into `FP16` prefill kernel with `FP32` softmax state (`> 32K` keys, `OPT-27`) | Matches `FP16` prefill within `2-3.5%` bit-exact | V0 | Audit every prefill/spec fast path for silent fallbacks (`OPT-26`) |
| **L2** | KV prefill path healthy | Profile served `4K` prefill stages: experts, dense GEMM, recurrent layers, loop controllers, attention (`OPT-36`) | MoE uses expert-sorted grouped WMMA (`M >= 16`); dense GEMMs register-resident (`OPT-37`) | L3 or F2 | On `gfx1151`, `WMMA iu8 == f16` (`32.63 TOPS`, `OPT-04`); do not chase INT8 WMMA |
| **F2** | Slow decode-style MoE or dense prefill | Replace per-token MoE calls with expert-sorted grouped WMMA + register-resident dense GEMM (`OPT-37`) | Passes `float64` CPU reference gate (`OPT-14`) + end-to-end balanced ABBA | V0 | Gate new prefill GPU path vs `float64` CPU ref (`<= old + 2 SE`), not old GPU alone |
| **L3** | Primary matmuls optimized | Re-measure stage shares on served end-to-end wall time (`OPT-36`, `OPT-38`) | Remaining dominant stage identified (e.g., `GDN` recurrence, controllers, attention) | L4 or F3 | Never rank prefill levers by serialized single-kernel sums (`OPT-38`) |
| **F3** | Stale stage ranking or GDN split bug | Re-profile served prefill; drop slow bit-exact `GDN` splits (`DEAD-33`) and keep non-exact chunked splits opt-in (`OPT-40`) | Served end-to-end `pp` improves `>= 2 SE` | V0 | Never regress decode to buy tiny prefill overlap (`DEAD-33`) |
| **L4** | GPU prefill near matrix ceiling | Check prompt size `M >= 2048`, `ulimit -l` (`memlock=unlimited`), init log, and `BF16` capability (`OPT-39`) | `M >= 2048` amortizes `~2.4 ms` dispatch; `BF16` active; zero silent GPU fallback | F4 or DONE | Never use per-token INT8 RTN on NPU (`DEAD-32`) |
| **F4** | Eligible for heterogeneous split | Enable `BF16` NPU row-split with verified init log, `memlock=unlimited`, and zeroed output buffers (`OPT-39`) | `1.12-1.16x` prefill gain with KLD `< 5e-4` and decode unchanged | V0 | Verify init log explicitly so runs never silently fall back to GPU-only |
| **V0** | Post-fix verification | Run `python3 scripts/verify_ab.py <ab.json> --json` and `python3 scripts/verify_kld.py <kld.json> --json` | Balanced ABBA `PASS` + `float64` CPU ref / bit-exact `PASS` | DONE, L0, or STOP3 | `3` strikes -> `STOP3` circuit breaker |
| **DONE** | Prefill goal achieved | Complete `playbooks/deploy_gate_checklist.md` and tear down idle server | All gates exit `0` | DONE | Ready to deploy |
| **STOP3** | `3` consecutive misses | Halt prefill tuning; dump stage profile and `float64` ref KLD breakdown | Escalate for architectural review | STOP3 | Record negative levers in `reference/dead_ends.jsonl` |

## 3. One-Variable Protocol & Dead-End Guards
- **Log `PREDICT` & `wrong_if` before every edit** (e.g., `PREDICT: single-pass turbo6 unpack closes 16K prefill within 3.5% of FP16 bit-exact; wrong_if: balanced F-T-T-F gap > 5% or memcmp != 0`).
- **Known dead ends to skip (`python3 scripts/optifer.py dead-ends --category prefill`):** `DEAD-31` (max FCLK forcing under shared TDP), `DEAD-32` (INT8 RTN NPU row-split), `DEAD-33` (slow bit-exact GDN recurrence split).
