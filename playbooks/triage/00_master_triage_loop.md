---
doc_id: triage-00-master-loop
tier: T1:UNIV
scope: [any]
last_verified: 2026-12-08
---

# Master Triage Loop — 6-Layer Recursive Inference Debugging & Circuit Breaker

Debug every local inference anomaly upstream-to-downstream (`L0 -> L5`). Rule out measurement artifacts, arm contamination, thermal/memory faults, and known dead ends **before** touching GPU kernel math, verify every fix with a fail-closed script check, and obey the 3-strike circuit breaker.

## 1. Visual Master Recursive Loop

```mermaid
flowchart TD
    S0["Anomaly, Slowdown, KLD Fail, OOM, or Thermal Alert"] --> L0{"L0: Measurement, Parity, or Thermal/klog Fault?"}
    L0 -->|"Yes"| FIX["Apply 1 Scoped Fix: PREDICT + wrong_if"]
    L0 -->|"No"| L1{"L1: Matches DEAD-01..DEAD-40?"}
    L1 -->|"Yes (revisit_when unmet)"| PRUNE["PRUNE Branch: Log & Pick Next Lever"]
    L1 -->|"No"| L2{"L2: UMA RAM, GTT Pool, or Spinner Clean?"}
    L2 -->|"Fail"| T56["Route to T5 (OOM) or T6 (Thermal/Spin)"]
    L2 -->|"Clean"| L3{"L3: Exactness, KLD, and B1..B8 Invariance Green?"}
    L3 -->|"Fail"| T4["Route to T4 (Exactness / KLD)"]
    L3 -->|"Green"| L4{"L4: Served Profile vs Roofline Ceiling?"}
    L4 -->|"Decode / Prefill / Spec Gap"| T123["Route to T1, T2, or T3"]
    L4 -->|"At Ceiling"| DONE["Run Deploy Gate -> DONE"]
    T123 --> FIX
    T4 --> FIX
    T56 --> FIX
    FIX --> V0{"Re-Run Failing Gate + ABBA/KLD Check"}
    V0 -->|"Pass"| CB{"Symptom Resolved? (3-Strike CB)"}
    V0 -->|"Fail (Strike)"| CB
    CB -->|"Resolved"| DONE
    CB -->|"Unresolved (< 3 Strikes)"| L0
    CB -->|"3 Strikes"| STOP3["CIRCUIT BREAKER: Stop & Escalate"]
```

## 2. Deterministic L0-L5 State-Transition Table

| State | Trigger | Minimal Probe | Threshold | Next State | Stop/Escalate |
|---|---|---|---|---|---|
| **S0** | Any speed, quality, OOM, or thermal anomaly | Run `python3 scripts/check_uma_env.py --json` + `python3 scripts/optifer.py triage --symptom <T1..T6>` | Identify primary symptom class (`T1..T6`) | L0 | Abort immediately if die temp `>= 95.0 C` (`OPT-42`) |
| **L0** | Entry from `S0` or `CB` retry | Audit arm parity (`OPT-07`), warm-up drop (`OPT-06`), denominator (`OPT-01`), quiet-box drift (`OPT-09`), `klog` (`OPT-49`), and shingle loops (`OPT-10`) | Zero confounds, `klog=0`, temp drift `<= 5 C`, self-control `KL == 0.0` | L1 or FIX | Never tune a kernel to fix a measurement confound or `klog` fault |
| **L1** | L0 clean | Run `python3 scripts/optifer.py dead-ends --scope <SCOPE>` | Candidate lever is not an unmet `DEAD-*` entry | L2 or PRUNE | Prune immediately if `revisit_when` is not met |
| **L2** | L1 clean | Run `python3 scripts/check_uma_env.py --model-gib <M> --kv-gib <K> --json` | `MemAvailable >= 0.5 GiB`, pool `<= 95%`, temp `< 90 C`, `BlockingSync` on | L3 or T56 | Route RAM/page faults to `T5`; thermal/fan/spin to `T6` |
| **L3** | L2 clean | Run `python3 scripts/verify_kld.py <kld_report.json> --json` | Bit-exact + `B1..B8` `0.0` (default) or `KL < 5e-4`, `top-1 >= 99%` (opt-in fast) | L4 or T4 | Never optimize speed on top of broken exactness; route to `T4` |
| **L4** | L3 clean | Profile **served** binary (`AMD_SERIALIZE_KERNEL=3` + removal screen, `OPT-47`, `OPT-19`) vs `scripts/ceiling_calc.py` | Decode `>= 82%` DRAM peak, `last_round_fill >= 0.85`, positive spec gain at depth | T123 or DONE | Route decode to `T1`, prefill to `T2`, spec verify to `T3` |
| **FIX** | Root cause isolated | Apply **1** scoped change with logged `PREDICT` & `wrong_if` | Single lever changed; binary/env diff clean | V0 | Multi-lever edits are confounded (`OPT-07`, `OPT-08`) |
| **V0** | Post-fix verification | Re-run failing gate (`verify_ab.py`, `verify_kld.py`, or `check_uma_env.py`) + unit/planted fault check | Planted error fails; live failing gate passes (`exit 0`) | CB | Failed `V0` counts as 1 strike toward `CB` |
| **CB** | 3-strike circuit breaker | Compare observed delta against `PREDICT` and track miss/hop count | Resolved -> `DONE`; `< 3` strikes -> `L0` | DONE, L0, or STOP3 | `3` strikes or `> 1` cross-playbook hop -> `STOP3` |
| **PRUNE** | Known dead end matched | Record skipped `DEAD-*` ID and re-rank remaining levers via `playbooks/lever_selector.md` | Next valid lever selected | L4 | Do not spend GPU time re-proving closed dead ends |
| **DONE** | All gates green | Complete `playbooks/deploy_gate_checklist.md`, record verified fact, tear down idle server | `verify_ab.py` + `verify_kld.py` + `check_uma_env.py` all `exit 0` | DONE | Cleared to deploy or mark opt-in fast mode |
| **STOP3** | 3 consecutive strikes tripped | Halt tuning; dump full served profile, ISA stats, and raw ABBA/KLD JSON for fresh audit | Human / independent review decides next direction | STOP3 | Escalate before burning more engineering or GPU hours |

## 3. Symptom Triage Playbook Router (`T1..T6`)

| Symptom ID | Playbook | CLI Shortcut | Primary Executable Gates |
|---|---|---|---|
| **`T1`** | [T1_decode_below_ceiling.md](T1_decode_below_ceiling.md) | `python3 scripts/optifer.py triage --symptom T1` | `scripts/ceiling_calc.py`, `scripts/verify_ab.py` |
| **`T2`** | [T2_prefill_or_ttft_slow.md](T2_prefill_or_ttft_slow.md) | `python3 scripts/optifer.py triage --symptom T2` | `scripts/ceiling_calc.py`, `scripts/verify_ab.py`, `scripts/verify_kld.py` |
| **`T3`** | [T3_spec_decode_regression.md](T3_spec_decode_regression.md) | `python3 scripts/optifer.py triage --symptom T3` | `scripts/ceiling_calc.py`, `scripts/verify_ab.py`, `scripts/verify_kld.py` |
| **`T4`** | [T4_exactness_or_kld_fail.md](T4_exactness_or_kld_fail.md) | `python3 scripts/optifer.py triage --symptom T4` | `scripts/verify_kld.py`, `scripts/check_uma_env.py` |
| **`T5`** | [T5_oom_or_uma_thrash.md](T5_oom_or_uma_thrash.md) | `python3 scripts/optifer.py triage --symptom T5` | `scripts/check_uma_env.py` |
| **`T6`** | [T6_thermal_noise_or_spin.md](T6_thermal_noise_or_spin.md) | `python3 scripts/optifer.py triage --symptom T6` | `scripts/check_uma_env.py`, `scripts/verify_ab.py` |

## 4. Recursive Discipline & Ratchet Rules
- **One variable per probe (`OPT-07`):** State `PREDICT` and `wrong_if` before every edit. Never bundle kernel edits, flag edits, and power-profile changes in one A/B.
- **Planted-error discipline:** Confirm gate scripts reject planted faults (`--self-test` exits `0` because its internal planted faults are caught) and verify every exactness fix catches a synthetic bit/sign fault.
- **3-strike circuit breaker:** After 3 consecutive probes fail to move the target metric beyond `2 SE` (or mispredict direction/magnitude by `> 2x`), halt tuning and re-profile the served binary from scratch.
- **Dead-end ratchet:** Every reproducibly null or negative lever gets logged in `reference/dead_ends.jsonl` with `measured_delta`, `why_failed`, and `revisit_when` so future sessions never repeat it.
