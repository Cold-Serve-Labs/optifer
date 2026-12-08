---
doc_id: core-02-measurement-and-ab
tier: T1:UNIV
scope: [any, uma, spec_decode]
last_verified: 2026-12-08
---

# Core 02 — Measurement Rigor, Paired ABBA & Anti-Confounding Discipline

## 1. Crux & Routing
- **Crux:** Isolate causal speedups on noisy consumer and unified-memory silicon using interleaved fresh-process ABBA trials, strict arm parity, quiet-box enforcement, and question-matched benchmarks so phantom wins never ship.
- **Read when:** Designing any kernel, KV-codec, drafter, or runtime A/B test; interpreting small (`0.5%–5%`) latency deltas; auditing why a microbenchmark win vanished in serving; or choosing a benchmark suite.
- **Skip when:** You are verifying pure bitwise equality or KLD drift on fixed deterministic outputs without timing claims (jump to [core/03_exactness_and_kld_gates.md](03_exactness_and_kld_gates.md)).
- **Rule IDs:** `OPT-06` .. `OPT-11`

---

## 2. Mental Model & Invariants

Empirical optimization fails most often not from bad kernels, but from **measurement artifacts that masquerade as speedups**: cold first runs (`+15–20 ms/round`), stray environment flags (`+14%–27%` phantom gains), thermal drift across un-interleaved blocks (`5%–11%`), background CPU hooks (`~10x` higher variance), and degenerate repetition loops inflating `tok/s`.

### 2.1 Paired ABBA Order, Warm-Up Drop & Statistical Power
Never run all `N` trials of arm A followed by all `N` trials of arm B. Thermal soak, clock residency, and host page-cache state drift monotonically over minutes. Instead, run **fresh-process sequential interleaved pairs** (`ABBA` or `ctl-cand-ctl`) so linear drift cancels inside every pair (`METHOD-abba`):
1. **Drop warm-up pair 1 unconditionally:** Position 1 of a fresh session suffers cold page faults, kernel JIT/code-object warming, and clock ramp (`15–20 ms/round` slower). Failing to drop warm-up created a retracted `-18 ms/round` (`+12%`) launch-fusion claim (`DEAD-07`).
2. **Require `>= 9` scored pairs for deployable claims:** Observed within-arm noise floors drop sharply with pair count: `14.7%` at `n = 3`, `2.56%` at `n = 6`, `1.65%` at `n = 5` order-balanced, and `0.53%` at `n = 9` (`METHOD-noise`).
3. **Paired t-CI & effect-to-error ratio:** For paired differences `d_i = cand_i - ctl_i` over `n >= 9` scored pairs (after dropping warm-up), compute:

$$\bar{d} = \frac{1}{n}\sum_{i=1}^{n} d_i, \qquad \mathrm{SE} = \frac{s_d}{\sqrt{n}}, \qquad \mathrm{CI}_{95\%} = \bar{d} \pm t_{0.975,\,n-1}\,\mathrm{SE}$$

A deployable speedup requires the 95% CI to exclude zero AND `|d_bar| / SE >= 2.0` (`gates.yaml` -> `ab_gate`), with temperature drift `<= 5.0 C` and clock drift `<= 5.0%` inside each arm.

### 2.2 Strict Arm Parity & Direct First-vs-Last Accounting
- **Arm parity audit:** Arm contamination (an unintended flag, env var, or binary difference between control and candidate) is the #1 root cause of retracted claims, producing phantom `+14%` to `+27%` speedups (`DEAD-08`). Before scoring any A/B, record and diff the exact binary SHA-256, CLI arguments, and full environment dictionary; reject any run differing outside the single declared lever.
- **No multiplicative chaining:** Never multiply sequential step gains (`1.014 * 1.012 * ...`) or project isolated microbenchmark deltas into served `tok/s`. Side-stream and kernel gains frequently collide on a shared memory bus (e.g., `-20 us/layer` in microbench yielded `-0.44 +/- 0.96%` in served rounds, `W-g1-noserved`, `DEAD-11`). Quote cumulative speedups exclusively from a direct baseline-vs-final end-to-end A/B on identical prompts.

### 2.3 Quiet-Box Isolation, Host-Sync Period & Fail-Closed Validity
- **Quiet box by refusal:** Background tool hooks, compilers, or concurrent agent processes consuming `~100%` of one CPU core inflate decode pair standard deviation nearly `10x` (`~0.6 s` vs. `0.064 s` quiet, `METHOD-hook-noise`). Pause background workloads before timed runs and monitor temperature and clocks inside every arm.
- **Score host-sync levers on step period:** Non-kernel host time (`7.5 ms` of `123.2 ms`, `6.1%`, `HOST-gaps`) sits outside inner GPU kernel timers. Score host-loop or synchronization changes on full wall-clock step period, never on inner forward duration alone (`W-w5gate-1128`).
- **Fail-closed telemetry & shingle loop checks:** Treat `n = 0` metric slices, `NaN`/`Inf` telemetry, or non-monotonic timestamps as hard `FAIL` tool errors — never silent passes. Run automated 5-gram shingle repetition checks (`max_shingle_repeat_ratio <= 0.25`) on decoded text so broken kernels that loop on short phrases cannot report artificially inflated `tok/s`.

### 2.4 Question-Matched Benchmark Selection
Every benchmark answers only one question class; cross-applying suites invalidates the conclusion:
- **PPL / KLD quality:** Standard prose/code corpora (e.g., WikiText-2 + code slices at `8K` and `32K` depth).
- **Kernel / flag decode speed:** Identical-prompt fresh-process ABBA (`>= 9` scored pairs) with temp-0 output hash parity.
- **Speculative drafter speed:** Multi-category chat suites formatted through the real chat template (e.g., Spec-Bench `>= 5` prompts x `3` runs across `mt_bench`, `translation`, `summarization`, `qa`, `math`, `rag`) **plus** long-context prompts (`16K–32K`). Never evaluate a chat drafter on raw WikiText continuation (which measures verbatim copy rather than the model's own chat distribution) or repeated text (which tests KV reader speed rather than drafter acceptance) (`W-dsc-window-repeat-1124`, `W-specbench-t6-1125`, `DEAD-39`).

---

## 3. Decision Flowchart / Table

```mermaid
flowchart TD
    Q["What question are you answering?"] --> T1{"Exactness / Quality?"}
    T1 -->|"Yes"| E1["WikiText + Code KLD/top-1 + bit hashes -> Core 03"]
    T1 -->|"No"| T2{"Kernel / Flag Decode Speed?"}
    T2 -->|"Yes"| E2["Identical prompts, fresh-proc ABBA, drop pair 1, n>=9"]
    T2 -->|"No"| T3{"Speculative Drafter Speed?"}
    T3 -->|"Yes"| E3["Multi-category chat Spec-Bench + 16K-32K depth ABBA"]
    T3 -->|"No"| E4["Prefill: balanced F-T-T-F fresh-load ABBA -> Core 07"]
    E2 --> V["Run scripts/verify_ab.py: arm diff + CI + temp/clk + shingle"]
    E3 --> V
    E4 --> V
```

| Verification Check | Automated Predicate (`reference/gates.yaml`) | Failure Mode Caught |
|---|---|---|
| Warm-up drop | `drop_warmup_pairs == 1` | Cold page-fault / JIT / clock-ramp inflation (`DEAD-07`) |
| Sample size & significance | `n >= 9`, 95% paired t-CI excludes `0`, `abs(d)/SE >= 2.0` | Within-arm noise masquerading as a `+1%–5%` gain (`METHOD-noise`) |
| Arm parity | Exact match on binary SHA, flags, and env outside declared lever | Arm contamination (`DEAD-08`) |
| Thermal & clock stability | `max_temp_drift_c <= 5.0`, `max_clock_drift_pct <= 5.0` | Thermal soak or power-profile drift skewing one arm (`OPT-09`) |
| Telemetry & output sanity | Finite metrics, `n > 0`, 5-gram shingle repeat `<= 0.25` | Silent `n = 0` pass or repetition-loop `tok/s` inflation (`OPT-10`) |

---

## 4. What to Do (Atomic Rule Cards)

- **ID & Scope:** `OPT-06` · `[T1:UNIV | any]`
  - **Title:** Run fresh-process ABBA or ctl-cand-ctl pairs with warm-up pair 1 dropped
  - **Action:** Evaluate deployable changes using sequential interleaved ABBA (or ctl-cand-ctl) fresh-process runs, drop warm-up position 1 unconditionally, and require at least 9 scored pairs with a 95% paired t-CI excluding zero and `|d|/SE >= 2.0` before claiming a speedup.
  - **Falsifier / Override (`wrong_if`):** The probe is an internal quick screen explicitly labeled directional (never used for deployment or public claims).
  - **Gate:** `scripts/verify_ab.py`
  - **Evidence:** `METHOD-abba`, `METHOD-noise`, `DEAD-07`

- **ID & Scope:** `OPT-07` · `[T1:UNIV | any]`
  - **Title:** Audit full binary, flag, and environment parity between arms before scoring
  - **Action:** Record and diff the exact binary hash, CLI flags, and environment variables of control and candidate arms; reject any A/B whose arms differ by anything outside the single declared lever.
  - **Falsifier / Override (`wrong_if`):** Never waive arm parity; undeclared arm differences invalidate causal attribution unconditionally.
  - **Gate:** `scripts/verify_ab.py`
  - **Evidence:** `METHOD-abba`, `DEAD-08`

- **ID & Scope:** `OPT-08` · `[T1:UNIV | any]`
  - **Title:** Measure direct first-vs-last end-to-end A/B and never multiply chained micro-gains
  - **Action:** Quote cumulative speedups only from a direct end-to-end A/B between the original baseline and final candidate on identical prompts; never multiply sequential step percentages or extrapolate microbench gains directly into served throughput.
  - **Falsifier / Override (`wrong_if`):** All components are strictly non-overlapping serialized stages proven zero-coupling by removal screening.
  - **Gate:** `scripts/verify_ab.py`
  - **Evidence:** `METHOD-abba`, `W-g1-noserved`, `DEAD-11`

- **ID & Scope:** `OPT-09` · `[T1:UNIV | any, uma]`
  - **Title:** Enforce quiet-box isolation and score host-sync levers on step period
  - **Action:** Pause background CPU/disk/agent workloads during timed GPU A/B runs, monitor temperature and clock drift inside each arm, and score host-loop or synchronization levers on full step period rather than inner forward duration.
  - **Falsifier / Override (`wrong_if`):** Hardware provides strict hardware-enforced QoS partitioning with zero shared DRAM bus, cache, or package-TDP coupling.
  - **Gate:** `scripts/verify_ab.py`
  - **Evidence:** `METHOD-hook-noise`, `W-w5gate-1128`, `HOST-gaps`

- **ID & Scope:** `OPT-10` · `[T1:UNIV | any]`
  - **Title:** Reject zero-sample metrics as tool failures and check shingle repetition loops
  - **Action:** Treat `n = 0` metric slices, `NaN`/`Inf` telemetry, or non-finite timestamps as hard `FAIL` tool errors rather than passes, and run automated n-gram shingle loop checks on decoded arm outputs to prevent degenerate repetition loops from inflating `tok/s`.
  - **Falsifier / Override (`wrong_if`):** Never treat missing or non-finite telemetry as a passing benchmark.
  - **Gate:** `scripts/verify_ab.py`
  - **Evidence:** `METHOD-noise`, `METHOD-abba`

- **ID & Scope:** `OPT-11` · `[T1:UNIV | any, spec_decode]`
  - **Title:** Match benchmark suite to question type and never judge drafters on raw WikiText
  - **Action:** Name the question class before choosing a suite: use WikiText for PPL/KLD quality, identical-prompt ABBA for kernel decode speed, and multi-category chat suites (e.g., Spec-Bench `>= 5` prompts x `3` runs) plus long-context prompts for speculative drafter speed; never evaluate a chat drafter on raw continuation prose or repeated text.
  - **Falsifier / Override (`wrong_if`):** The target production workload itself consists exclusively of verbatim document continuation without chat formatting.
  - **Gate:** `scripts/verify_ab.py`
  - **Evidence:** `W-dsc-window-repeat-1124`, `W-specbench-t6-1125`, `DEAD-39`

---

## 5. What NOT to Do (Anti-Patterns & Dead Ends)

| Dead End ID | Attempted Practice | Measured Delta | Root Failure Mechanism | Revisit When |
|---|---|---|---|---|
| `DEAD-07` | Scoring A/B without dropping warm-up pair 1 (`RETRACT-warmup`) | Fake `-18 ms/round` (`+12% tok/s`) win vanished on rerun | Position 1 pays cold page faults, JIT, and clock ramp (`15–20 ms/round`) | Never; always drop warm-up pair 1 |
| `DEAD-08` | Skipping env/flag parity audit across arms (`RETRACT-armletter`) | Phantom `+14%` to `+27%` speedups from unintended flag letter | Arm letter silently toggled compressed KV cache on candidate arm only | Never; diff binary hash, CLI flags, and full env every run |
| `DEAD-09` | Reading unserialized `rocprofv3` kernel timestamps as durations (`METHOD-rocprof-overlap`) | Falsely attributed `30%` of round time to idle gaps | Async queue overlap distorts start stamps; full serialization inflates inter-kernel gaps | Profiler emits verified non-overlapping wave-issue timestamps |
| `DEAD-39` | Judging speculative drafters on WikiText or repeated text (`W-dsc-window-repeat-1124`) | Masked `-15.8%` real chat slowdown across all 6 Spec-Bench categories | Trained drafters learn chat distributions; repeated text measures KV reader speed only | Never; use multi-category chat suites + long-context ABBA |

---

## 6. What to Check (Executable Gates & Exit Criteria)

Validate every A/B run with the fail-closed ABBA verifier before citing any speedup:

```bash
# 1. Verify fail-closed self-tests (planted warmup, drift, shingle loop, n=0)
python3 scripts/verify_ab.py --self-test

# 2. Score a recorded ABBA JSON run against gates.yaml thresholds
python3 scripts/verify_ab.py path/to/ab_run.json \
  --drop-warmup 1 --min-pairs 9 --min-d-over-se 2.0 --json

# 3. Verify quiet-box host health before launching timed pairs
python3 scripts/check_uma_env.py --json
```

**Binary Pass/Fail Exit Criteria (from `reference/gates.yaml` -> `ab_gate`):**
- `scripts/verify_ab.py` exits `0` (`verdict == "PASS"`): warm-up pair 1 dropped, `>= 9` scored pairs, 95% paired t-CI strictly excludes `0`, `|d|/SE >= 2.0`.
- Full arm parity verified (only the single declared lever differs between `control` and `candidate`).
- Temperature drift `<= 5.0 C`, clock drift `<= 5.0%`, zero non-finite or `n = 0` slices, and 5-gram shingle repeat ratio `<= 0.25`.

---

## 7. Common Traps & Symptom Hooks

| Trap / Symptom | Root Mechanism | Cheapest Discriminating Probe | Triage Playbook |
|---|---|---|---|
| Microbench `+15%` vanishes in served ABBA | Shared-bus contention, warm-up artifact, or unreached kernel path | Check kernel trace hit count + run `scripts/verify_ab.py` on served pairs | [T1_decode_below_ceiling.md](../playbooks/triage/T1_decode_below_ceiling.md) |
| Prefill A/B shows `5%–11%` drift favoring first arm | Thermal soak across sequential non-interleaved blocks | Switch to balanced fresh-load `F-T-T-F` ABBA and check `max_temp_drift_c` | [T2_prefill_or_ttft_slow.md](../playbooks/triage/T2_prefill_or_ttft_slow.md) |
| Speculative drafter wins micro-test but loses in chat | Tested on repeated text or raw WikiText instead of chat + depth | Re-run Spec-Bench (`>= 5 x 3`) + `16K` depth ABBA | [T3_spec_decode_regression.md](../playbooks/triage/T3_spec_decode_regression.md) |
| Within-arm decode variance jumps `10x` | Background CPU hook/compiler stealing shared TDP or bus | Check active CPU hogs via `scripts/check_uma_env.py --json` | [T6_thermal_noise_or_spin.md](../playbooks/triage/T6_thermal_noise_or_spin.md) |
