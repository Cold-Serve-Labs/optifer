---
name: optifer-serve-gate
description: "Run Optifer's fail-closed release and deployment gate: bit-exactness, B1..B8 batch invariance, KLD (< 5e-4) and top-1 (>= 99%) checks, paired ABBA 95% t-CI verification, shingle loop detection, UMA memory/thermal (< 95 C) and klog audits, plus idle-server teardown."
license: Apache-2.0
doc_id: skill-optifer-serve-gate
tier: T1:UNIV
scope: [any, uma, kv_codec, spec_decode, energy_thermal]
last_verified: 2026-12-08
---

# Sub-Skill: `optifer-serve-gate` (Exactness, KLD, ABBA CI & Thermal Deploy Gate)

Fail-closed final verification before promoting any kernel, KV codec, speculative drafter, or runtime configuration to default serving.

## Use When
- Deciding whether a candidate optimization clears default deployment (`DEPLOY`), opt-in fast mode (`OPT-IN FAST ONLY`), or must be rejected (`REJECT` and logged in `reference/dead_ends.jsonl`).
- Verifying a new weight quantization, Hadamard-rotated KV codec (`turbo4`/`turbo5`/`turbo6`), speculative verify width (`B1..B8`), or prefill compute-path replacement.
- Checking post-change UMA memory fit, thermal ceiling, fan curve, `klog` cleanliness, and exit hygiene before publishing benchmarks or updating a default service.

## Do NOT Use When
- You have not yet established a baseline ceiling or run preflight environment checks -> use `skills/optifer-preflight/SKILL.md`.
- You are still profiling or iterating on inner kernel code -> use `skills/optifer-kernel/SKILL.md`.
- A gate already failed and you need root-cause isolation -> run `python3 scripts/optifer.py triage --symptom <T1..T6>` and walk `playbooks/triage/00_master_triage_loop.md`.

## Gate 1 — Exactness, Batch Invariance & KLD (`scripts/verify_kld.py`)

Run the fail-closed quality/exactness gate on your candidate report JSON:

```bash
python3 scripts/verify_kld.py --self-test
python3 scripts/verify_kld.py <kld_report.json> --json
```

All thresholds come from `reference/gates.yaml` (`kld_gate`) and `OPT-12..OPT-16`, `OPT-26`, `OPT-34`, `OPT-52`, `OPT-56`:

| Deployment Track | Mandatory Binary Pass Criteria | Fail-Closed Reject Triggers |
|---|---|---|
| **Default Serving (`exact`)** | `mode == "exact"`, `passed == true`, `max_abs_diff == 0.0` / `token_id_exact_match == true`, deterministic `T=0` output hash match across runs, `batch_invariance_max_abs_diff == 0.0` across `B1`, `B4`, `B8`, signed-zero `-0.0` unit test pass (`OPT-16`) | Any non-zero ULP diff, width-dependent dispatch flip (`DEAD-23`), `NaN`/`Inf`, or `n == 0` positions |
| **Prefill Compute Replacement (`OPT-14`)** | `KL(fp64_ref \|\| new_gpu) <= KL(fp64_ref \|\| old_gpu) + 2 SE` across >= 2 regions (e.g., early + deep context) | Comparing new GPU vs old GPU alone at fixed `5e-4` when both share ~`3e-3` FP16 error |
| **Opt-In Fast Mode (`--speed-mode fast`)** | `mean_kld < 0.0005` (`5e-4`), `top1_agreement >= 0.99`, `eval_positions >= 224` (`>= 512` at served depth for `turbo6` KV codecs, `OPT-26`), KLD self-control `ref vs ref == 0.0` (`N41`) | `mean_kld >= 5e-4` (the `1e-3` lossy wall, `DEAD-16`), `top-1 < 99%`, unguarded `turbo6` on small dense/high-GQA models (`DEAD-21`), or enabling lossy mode as default (`allow_lossy_as_default: false`) |

**Special Speculative & Metal Rules:**
- **Never use acceptance rate alone as a quality gate** when quantizing KV caches (`OPT-52`).
- **Prompt-lookup drafting (`OPT-34`, `DEAD-24`):** Default allowed ONLY with exact-match bit-identical greedy verification.
- **MoE speculative capping (`OPT-35`, `DEAD-30`):** Do not enable lossy expert caps when exact verify beats or matches fast mode on live prompts.

## Gate 2 — Paired ABBA Statistical & Anti-Confound Gate (`scripts/verify_ab.py`)

Run the fail-closed ABBA verifier on your fresh-process interleaved benchmark JSON:

```bash
python3 scripts/verify_ab.py --self-test
python3 scripts/verify_ab.py <ab_run.json> --json
```

All thresholds come from `reference/gates.yaml` (`ab_gate`) and `OPT-06..OPT-11`, `OPT-31`, `OPT-38`:
1. **Fresh-process interleaved order (`OPT-06`, `OPT-38`):** Sequential `ABBA` (or `ctl-cand-ctl`; balanced `F-T-T-F` for long-prompt prefill to cancel `5-11%` thermal drift).
2. **Warm-up drop & sample floor:** Drop warm-up pair 1 unconditionally (`DEAD-07`); require `>= 9` scored pairs (`min_scored_pairs: 9`).
3. **Significance bar:** `95%` paired t-CI strictly excludes `0` AND `abs(d) / SE >= 2.0` (`OPT-06`).
4. **Full arm parity (`OPT-07`, `DEAD-08`):** Binary hash (when flag-switched), CLI flags, and environment variables differ ONLY by the single declared lever.
5. **Drift & degeneracy checks (`OPT-09`, `OPT-10`):** Temperature drift `<= 5.0 C`, clock drift `<= 5.0%`, zero `NaN`/`Inf` or `n=0` slices, and 5-gram shingle repeat ratio `<= 0.25` on decoded outputs (blocks fake tok/s gains from repetition loops).
6. **Direct cumulative check (`OPT-08`):** Multi-lever bundles MUST pass one direct original-baseline vs final-candidate ABBA; never multiply per-step percentages.
7. **Multi-class & depth coverage for speculative decode (`OPT-11`, `OPT-31`, `DEAD-28`):** Evaluate prose, code, and JSON AND served long context (`16K-32K`), never short Spec-Bench or raw WikiText alone.

## Gate 3 — UMA Memory, Thermal, Acoustics & Clean-Exit Gate (`scripts/check_uma_env.py`)

Run the post-benchmark environment verification:

```bash
python3 scripts/check_uma_env.py --model-gib <MODEL_GIB> --kv-gib <KV_GIB> [--drafter] --json
```

Confirm every operational safety invariant (`OPT-41..OPT-46`, `OPT-48`, `OPT-49`):
- **Thermal safety:** Peak die temp stayed `< 90 C` nominal (`< 95 C` hard abort; zero `96 C` non-ECC bit-flip exposure).
- **Kernel log (`klog`):** Zero GPU page faults (`DEAD-34`), ring timeouts (`DEAD-31`), or driver resets.
- **Memory residency:** `MemAvailable >= 0.5 GiB` and GPU pool `<= 95%` at full target context (`OPT-41`).
- **Power & host hygiene:** `hipDeviceScheduleBlockingSync` active (`OPT-45`), `AMD_DIRECT_DISPATCH=1` kept intact on `gfx1151` (`OPT-48`), clean `_Exit()` shutdown without `fflush(NULL)` deadlock (`OPT-46`, `DEAD-38`).
- **Mandatory idle teardown (`OPT-45`, `DEAD-37`):** Stop/unload the local inference server after completing verification unless a live user explicitly requested it to stay up (prevents `+4.23 W` continuous idle KFD queue leak).

## Binary Release Decision Matrix

| Gate 1 (`verify_kld.py`) | Gate 2 (`verify_ab.py`) | Gate 3 (`check_uma_env.py`) | Final Verdict |
|---|---|---|---|
| `PASS` (bit-exact + `B1..B8` `0.0`) | `PASS` (`>= 9` pairs, `CI != 0`, `>= 2 SE`) | `PASS` (`klog=0`, `< 95 C`) | **`DEPLOY`** (safe default) |
| `PASS` (opt-in fast: `KLD < 5e-4`, `top-1 >= 99%`) | `PASS` (all content classes & depth) | `PASS` (`klog=0`, `< 95 C`) | **`OPT-IN FAST ONLY`** (behind `--speed-mode fast` with printed KLD) |
| Any `FAIL` | Any | Any | **`REJECT`** — route to `T4` (`playbooks/triage/T4_exactness_or_kld_fail.md`) |
| `PASS` | `FAIL` | Any | **`REJECT`** — do not deploy noise or confounds; log `DEAD-*` if proven null/negative |
| `PASS` | `PASS` | `FAIL` | **`HOLD / ROLLBACK`** — route to `T5` (OOM/fault) or `T6` (thermal/spin) |

## Required Deploy Gate Receipt
Complete [`playbooks/deploy_gate_checklist.md`](../../playbooks/deploy_gate_checklist.md) and output: (1) verbatim `verify_kld.py`, `verify_ab.py`, and `check_uma_env.py` JSON verdicts + exit codes, (2) labeled percentage claim naming both mode and denominator (`OPT-01`), (3) binary release verdict (`DEPLOY` / `OPT-IN FAST ONLY` / `REJECT`), and (4) confirmation of idle server teardown.
