---
doc_id: triage-t4-exactness-or-kld-fail
tier: T1:UNIV
scope: [any, uma, amd_rdna35_uma, apple_metal_uma, nvidia_cuda, intel_xpu, kv_codec, spec_decode]
last_verified: 2026-12-08
---

# T4: Exactness, KLD, or Batch-Invariance Failure Triage

**Symptom Scope:** `scripts/verify_kld.py` fails, greedy `T=0` output hash diverges across runs or across verify batch widths `B1..B8`, KLD crosses the `5e-4` ceiling (`>= 0.0005`), top-1 agreement drops `< 99%` across `>= 224` positions (`OPT-13`), or `NaN`/`Inf` / silent bit-flips appear. Do **not** ship non-exact levers as defaults (`OPT-12`) or weaken gate thresholds (`OPT-13`).

## 1. Visual Debugging Loop

```mermaid
flowchart TD
    S0["Exactness, KLD >= 5e-4, or B1..B8 Drift"] --> L0{"L0: Thermal Flip (>= 95 C) or Harness Self-Control != 0?"}
    L0 -->|"Temp >= 95 C / Fault"| F0["ABORT Heat/Undervolt; Verify klog=0 & Ref==Ref"]
    L0 -->|"Clean"| L1{"L1: Width-Dependent Drift Across B1..B8?"}
    L1 -->|"Yes"| F1["Audit Dispatch Tables & Split-K Plans for Width Invariance"]
    L1 -->|"No"| L2{"L2: Signed-Zero (-0.0) or FMA Block Folding?"}
    L2 -->|"Yes"| F2["Use if constexpr + Preserve FP8 0x80 Sign Bit"]
    L2 -->|"No"| L3{"L3: Major Prefill Compute Path Replacement?"}
    L3 -->|"Yes"| F3["Gate Against Float64 CPU Ref (<= Old GPU + 2 SE)"]
    L3 -->|"No"| L4{"L4: Rotated KV (turbo6) or Lossy Quant Drift?"}
    L4 -->|"KV Depth / Dense Fail"| F4["Test >= 512 Pos Depth; Keep Sensitive Layers FP16/Q8"]
    L4 -->|"Non-Exact Kernel"| F5["Fix Accum Order or Isolate Behind Opt-In Fast Flag"]
    F0 --> V0{"Re-Run verify_kld + Planted Fault Test"}
    F1 --> V0
    F2 --> V0
    F3 --> V0
    F4 --> V0
    F5 --> V0
    V0 -->|"Resolved"| DONE["Pass verify_kld (exit 0) -> DONE"]
    V0 -->|"Unresolved (< 3 Strikes)"| L0
    V0 -->|"3 Strikes"| STOP3["CIRCUIT BREAKER: Reject Candidate & Log DEAD-*"]
```

## 2. Deterministic State-Transition Table

| State | Trigger | Minimal Probe | Threshold | Next State | Stop/Escalate |
|---|---|---|---|---|---|
| **S0** | `verify_kld.py` FAIL or `T=0` mismatch | Run `python3 scripts/optifer.py triage --symptom T4` + `scripts/verify_kld.py <kld.json> --json` | Identify failure type: hardware flip, `B1..B8`, 1-ULP, or KLD `>= 5e-4` | L0 | Block deployment immediately (`OPT-12`) |
| **L0** | Entry from `S0` or retry | Run `scripts/check_uma_env.py --json` (`Tgfx`, `klog`) + KLD self-control `ref vs ref` (`N41`) + arm parity diff (`OPT-07`) | Temp `< 90 C`, `klog=0`, `KL(ref \|\| ref) == 0.0`, zero env diff | L1 or F0 | `96 C` non-ECC silicon causes real single-bit VA hardware flips (`OPT-42`, `DEAD-02`) |
| **F0** | Thermal cliff, undervolt, or harness bug | Remove any undervolt (`DEAD-02`), cool below `90 C`, fix harness determinism or arm contamination (`DEAD-08`) | `KL(ref \|\| ref) == 0.0` and `klog=0` | V0 | Never debug arithmetic while hardware or harness is non-deterministic |
| **L1** | Hardware & harness clean | Run width sweep across `B1`, `B4`, `B6`, `B7`, `B8` and inspect `batch_invariance_max_abs_diff` (`OPT-15`) | `max_abs_diff == 0.0` across all verify widths | L2 or F1 | Draft width 6 vs 7 fails KLD `5.3e-4..1.33e-3` from width-keyed dispatch (`DEAD-23`) |
| **F1** | Width-dependent kernel choice | Audit dispatch tables and split-K attention plans so kernel selection resolves identically across `B1..B8` (`OPT-15`, `SD-fix-status`) | `batch_invariance_max_abs_diff == 0.0` | V0 | Catch width mutants with a CPU/device width-sweep unit test |
| **L2** | Batch invariance clean | Run signed-zero (`-0.0` / FP8 `0x80`) unit test and inspect compiled ISA around `fmul + fptrunc` tails (`OPT-16`, `OPT-54`) | `0x80` unpacks to `0x8000` (`-0.0`); identical FMA contraction across blocks | L3 or F2 | Runtime `if (out16)` splits `fmul`/`fptrunc` across blocks and causes 1-ULP drift (`W-f16mix-block-1124`) |
| **F2** | Signed-zero or FMA-fold mismatch | Replace runtime `if` with `if constexpr` (`OPT-16`) and OR product sign bit back on HIP FP8 unpack (`W-fp8negzero-1125`) | `9/9` bit-exact kernel parity; `-0.0` test passes | V0 | Re-test on both HIP and CUDA if porting kernels (`OPT-54`) |
| **L3** | Micro-arithmetic clean | Check if candidate replaces a major GPU compute path (e.g., prefill GEMM `OPT-14`) | Determine whether comparing two GPU paths (~`3e-3` shared error) hides a rounding win | L4 or F3 | Comparing new GPU vs old GPU at `5e-4` falsely rejects better rounding (`W-kldsrc-1123`) |
| **F3** | Major GPU compute replacement | Compute `KL(fp64_ref \|\| new_gpu)` vs `KL(fp64_ref \|\| old_gpu)` across `>= 2` prompt regions (`OPT-14`) | `KL_new <= KL_old + 2 SE` in all regions | V0 | Do not waive float64 reference gating for new prefill GEMM paths |
| **L4** | Standard decode / KV / spec path | Check KLD/top-1 threshold (`OPT-13`), KV codec depth KLD (`>= 512` pos, `OPT-26`), model GQA/dense sensitivity (`DEAD-21`), and accumulation order (`DEAD-16`) | `mean_kld < 5e-4`, `top-1 >= 99%` over `>= 224` pos (`>= 512` KV), zero `NaN` (`OPT-13`) | F4 or F5 | Never trust speculative acceptance rate alone as a KV quality gate (`OPT-52`) |
| **F4** | Rotated KV (`turbo6`) collapse | Keep first/last sensitive layers in `FP16`/`Q8_0`, prioritize K precision over V (`OPT-26`, `KV-kbits`), or stay on `FP16` KV | Depth KLD `< 5e-4` and `top-1 >= 99%` (`OPT-13`) | V0 | Small dense / high-GQA models can collapse (`KLD 0.572`, `DEAD-21`) |
| **F5** | Non-exact kernel / lookup drift | Match reference accumulation order (e.g., finer activation block scale `N40`), or gate strictly behind opt-in `--speed-mode fast` (`OPT-12`, `OPT-13`, `OPT-34`) | Default path stays `mode == "exact"` (`max_abs_diff == 0.0` / `token_id_exact_match == true`); fast mode prints KLD | V0 | Reject opt-in fast modes that cross the `1e-3` KLD wall (`SD-kld-cluster`, `DEAD-16`, `DEAD-24`) |
| **V0** | Post-fix verification | Run `python3 scripts/verify_kld.py <kld.json> --json` + planted-fault check (`--self-test`) | Exit code `0`; zero `NaN`/`Inf`; `n >= 224` (`OPT-13`) | DONE, L0, or STOP3 | `3` strikes -> `STOP3` circuit breaker |
| **DONE** | Exactness / KLD gate green | Proceed to `playbooks/deploy_gate_checklist.md` | `verify_kld.py` exits `0` | DONE | Cleared for ABBA & deploy check |
| **STOP3** | `3` consecutive misses | Reject candidate from default serving; log failure in `reference/dead_ends.jsonl` | Revert to last bit-exact baseline | STOP3 | Never weaken `5e-4` / `99%` / `exact` (`max_abs_diff == 0.0`) thresholds (`OPT-12`, `OPT-13`) |

## 3. One-Variable Protocol & Dead-End Guards
- **Log `PREDICT` & `wrong_if` before every edit** (e.g., `PREDICT: resolving all width-keyed dispatch choices at width 8 cuts B1..B8 max_abs_diff to 0.0; wrong_if: any width differs by >= 1 ULP`).
- **Known dead ends to skip:** `DEAD-02` (non-ECC undervolt bit flips), `DEAD-16` (non-exact SN IQ3 as default), `DEAD-21` (unguarded `turbo6` on small dense/high-GQA), `DEAD-23` (draft width 6), `DEAD-24` (non-exact prompt lookup default).
