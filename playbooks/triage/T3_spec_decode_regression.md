---
doc_id: triage-t3-spec-decode-regression
tier: T1:UNIV
scope: [any, uma, moe, dense_hybrid, spec_decode]
last_verified: 2026-12-08
---

# T3: Speculative Decode Regression Triage

**Symptom Scope:** Speculative decoding (`DFlash2` trained drafter or prompt lookup) loses to plain autoregressive decode, wins only on short prompts while losing at `16K-32K` context, or regresses structured code/JSON despite winning prose. Do **not** evaluate drafters on raw WikiText (`DEAD-39`) or port discrete-GPU cost constants to UMA (`DEAD-29`).

## 1. Visual Debugging Loop

```mermaid
flowchart TD
    S0["Speculative Decode Loses to Plain Decode"] --> L0{"L0: Multi-Class Chat Suite + 16K-32K Depth Used?"}
    L0 -->|"No (WikiText / Short Only)"| F0["Re-Bench on Spec-Bench + 16K-32K Depth"]
    L0 -->|"Yes"| L1{"L1: Single-Bus Round Cost < Plain * (E_acc + 1)?"}
    L1 -->|"No (MoE Sans N-Row Verify)"| F1["Build Fused N-Row Verify Before MoE Drafting"]
    L1 -->|"Yes"| L2{"L2: Drafter Propose Far Above Byte Floor?"}
    L2 -->|"Yes"| F2["Use Native sudot4/Planar N-Row Drafter GEMMs"]
    L2 -->|"No"| L3{"L3: Depth Attn or Wrong Cost-Gate Constants?"}
    L3 -->|"Yes"| F3["Refit Target-Chip Depth/Cost Gate (Keep B8 Exact)"]
    L3 -->|"No"| L4{"L4: Non-Exact Width/Lookup/S2-MoE Hurting Chain?"}
    L4 -->|"Yes"| F4["Restore Exact Width-7/B8, Exact Lookup, Exact MoE"]
    L4 -->|"Clean"| DONE["Pass verify_ab + verify_kld Across Classes -> DONE"]
    F0 --> V0{"Re-Run Multi-Class + Depth ABBA & KLD"}
    F1 --> V0
    F2 --> V0
    F3 --> V0
    F4 --> V0
    V0 -->|"Resolved"| DONE
    V0 -->|"Unresolved (< 3 Strikes)"| L0
    V0 -->|"3 Strikes"| STOP3["CIRCUIT BREAKER: Disable Spec Past Crossover"]
```

## 2. Deterministic State-Transition Table

| State | Trigger | Minimal Probe | Threshold | Next State | Stop/Escalate |
|---|---|---|---|---|---|
| **S0** | Spec tok/s `<=` plain decode | Run `python3 scripts/optifer.py triage --symptom T3` + `scripts/ceiling_calc.py --draft-tokens <K> --expected-accept <E>` | Confirm actual vs single-bus theoretical speedup (`OPT-30`) | L0 | Stop if `T=0` exactness is broken (`T4`) |
| **L0** | Entry from `S0` or retry | Audit benchmark suite (`OPT-11`, `OPT-31`) | Multi-category chat (prose, code, JSON; Spec-Bench `>= 5` prompts x `3` reps) AND `16K-32K` depth | L1 or F0 | Never judge chat drafters on raw WikiText or repeated text (`DEAD-39`) |
| **F0** | Wrong suite or short-prompt bias | Re-benchmark across prose/code/JSON + `16K-32K` long context (`OPT-11`, `OPT-31`, `DEAD-28`) | True per-class and depth acceptance measured | V0 | Short prompts hide depth-scaled verify attention (`DEAD-28`) |
| **L1** | Benchmark suite valid | Compute single-bus round bytes: drafter + target + double LM head + MoE active-expert union (`OPT-30`) | `verify_ms / plain_ms < E[accept] + 1` (e.g., 4-row MoE verify `< 1.8x` plain decode) | L2 or F1 | Without fused N-row MoE verify, 4-row verify costs `3.3x` plain (`DEAD-27`) |
| **F1** | Missing N-row verify kernels | Implement fused N-row replay GEMVs before enabling MoE drafting (`OPT-30`, `DEAD-27`) | `4`-row verify drops below breakeven ratio | V0 | Never deploy `WMMA` verify from `8K` without `32K` served check (`DEAD-22`) |
| **L2** | Verify breakeven feasible | Measure drafter propose ms against its weight-byte floor (`OPT-33`) | Drafter GEMM/head close to byte floor; `0` lossy activation quant | L3 or F2 | Never quantize drafter activations to 4-bit (`DEAD-26`: `-1.9%` accept) |
| **F2** | Slow drafter propose latency | Replace slow library calls with native `sudot4` / planar N-row drafter kernels (`OPT-33`, `OPT-49`) | Propose wall drops (`-21%` to `-27%`) with identical draft acceptance & bit-exact target output | V0 | Confirm acceptance rate is unchanged to the token |
| **L3** | Drafter & verify kernels healthy | Check adaptive draft-or-not cost constants and context crossover (`OPT-31`, `OPT-32`) | Constants fit on **target chip**; drafting auto-disables past depth crossover | L4 or F3 | Never port discrete RTX 3090 cost constants to UMA (`DEAD-29`) |
| **F3** | Wrong cost gate or static cap | Refit cost gate from measured target-chip `1`-row vs `N`-row timings (`OPT-32`); remove static width-4 cap (`DEAD-25`) | Positive net tok/s across prose, code, JSON, and depth | V0 | Keep width-7 (`B8`) exact defaults unless adaptive width preserves `B1..B8` invariance |
| **L4** | Cost gate refit | Check for draft width 6 (`DEAD-23`), non-exact prompt lookup (`OPT-34`, `DEAD-24`), lossy S2-MoE cap (`OPT-35`, `DEAD-30`), or LoopCD-Logits (`DEAD-40`) | Exact verify mode active; zero logit perturbation breaking draft chains | F4 or DONE | Real MoE windows naturally share experts (`~25-26` unique); exact beats lossy cap (`DEAD-30`) |
| **F4** | Lossy spec lever breaking chains | Restore exact width-7 / width-independent dispatch (`OPT-15`), exact-match lookup (`OPT-34`), and exact MoE verify (`OPT-35`) | Bit-exact `B1..B8` invariance restored; draft chains stop breaking | V0 | Log any negative lossy preset in `reference/dead_ends.jsonl` |
| **V0** | Post-fix verification | Run `python3 scripts/verify_ab.py <ab.json> --json` (all classes + depth) and `python3 scripts/verify_kld.py <kld.json> --json` | Net speedup `>= 2 SE` across classes; `B1..B8` `max_abs_diff == 0.0` | DONE, L0, or STOP3 | `3` strikes -> `STOP3` circuit breaker |
| **DONE** | Spec decode wins cleanly | Complete `playbooks/deploy_gate_checklist.md` and tear down idle server | All gates exit `0` | DONE | Ready to deploy |
| **STOP3** | `3` consecutive misses | Disable speculative drafting for failing context depth / model family; keep exact plain decode | Document crossover depth in Situation Card | STOP3 | Never ship a net-negative drafter |

## 3. One-Variable Protocol & Dead-End Guards
- **Log `PREDICT` & `wrong_if` before every edit** (e.g., `PREDICT: native sudot4 drafter cuts B=8 propose from 10.6 to <= 8.0 ms with identical acceptance; wrong_if: Spec-Bench ABBA < 2 SE or target MD5 differs`).
- **Known dead ends to skip (`python3 scripts/optifer.py dead-ends --category spec_decode`):** `DEAD-22` (8K-only WMMA verify), `DEAD-23` (draft width 6), `DEAD-24` (non-exact lookup default), `DEAD-25` (static width-4 cap), `DEAD-26` (4-bit drafter acts), `DEAD-27` (MoE draft without N-row verify), `DEAD-28` (short-bench-only 16K deploy), `DEAD-29` (RTX 3090 constants on UMA), `DEAD-30` (S2-MoE `M=24` cap), `DEAD-40` (LoopCD-Logits).
