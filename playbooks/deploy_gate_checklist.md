---
doc_id: playbook-deploy-gate-checklist
tier: T1:UNIV
scope: [any, uma, kv_codec, spec_decode, energy_thermal]
last_verified: 2026-12-08
---

# Deploy Gate Checklist — Fail-Closed Verification & Rollback Protocol

No kernel, KV codec, speculative drafter, or runtime configuration enters default serving until **every** applicable box passes with an executable JSON receipt. Thresholds are locked in `reference/gates.yaml`.

## 1. Pre-Flight & Parity Receipts
- [ ] **Situation Card & Scope Tags:** Hardware scope, exact paper DRAM peak (`OPT-01`), mode (`single_user_decode` / `dflash2_spec_round` / `multi_user_batch` / `prefill_ttft`), and exactness contract logged.
- [ ] **Dead-End Clearance:** Confirmed candidate does not repeat any active `DEAD-01..DEAD-40` entry without meeting its `revisit_when` clause (`python3 scripts/optifer.py dead-ends --scope <SCOPE>`).
- [ ] **Arm Parity Audit (`OPT-07`, `DEAD-08`):** Control and candidate binary SHA-256, CLI flags, and sorted env vars diff cleanly to the **single** declared lever.
- [ ] **Zero-Sample / Self-Test Check (`OPT-10`):** `verify_ab.py --self-test`, `verify_kld.py --self-test`, and `check_uma_env.py --self-test` all exit `0`.

## 2. Exactness, Batch Invariance & KLD Gate (`scripts/verify_kld.py`)
Run: `python3 scripts/verify_kld.py <kld_report.json> --json` (must exit `0`).
- [ ] **KLD Harness Self-Control (`N41`):** Reference vs reference reads exactly `0.0` KLD.
- [ ] **Default Track (`OPT-12`, `OPT-15`, `OPT-16`):**
  - `mode == "exact"`, `passed == true`, `max_abs_diff == 0.0` / `token_id_exact_match == true`, and identical `T=0` output hashes across repeated runs.
  - Width-independent batch invariance: `batch_invariance_max_abs_diff == 0.0` across `B1`, `B4`, `B8`.
  - Signed-zero (`-0.0` / FP8 `0x80`) and FMA contraction ISA parity verified (`if constexpr`, zero 1-ULP tie drift).
- [ ] **Prefill Compute Replacement Track (`OPT-14`, if applicable):**
  - `KL(fp64_ref || new_gpu) <= KL(fp64_ref || old_gpu) + 2 SE` across `>= 2` prompt regions.
- [ ] **Opt-In Fast Mode Track (`OPT-12`, `OPT-13`, `OPT-26`, if non-bit-exact):**
  - `allow_lossy_as_default == false` (strictly behind explicit opt-in flag that prints KLD/top-1 delta at startup).
  - `mean_kld < 0.0005` (`5e-4`), `top1_agreement >= 0.99`, `eval_positions >= 224` (`>= 512` at served depth for `turbo6` KV codecs), zero `NaN`/`Inf`.
  - Task spot-check confirmed if evaluating a new quant/KV codec combination (`W-qual-he-1124`).

## 3. Paired ABBA Statistical & Anti-Confound Gate (`scripts/verify_ab.py`)
Run: `python3 scripts/verify_ab.py <ab_run.json> --json` (must exit `0`).
- [ ] **Protocol Order (`OPT-06`, `OPT-38`):** Sequential fresh-process interleaved `ABBA` (or `ctl-cand-ctl`; balanced `F-T-T-F` for long-prompt prefill).
- [ ] **Warm-Up Drop & Sample Floor (`DEAD-07`):** Warm-up pair `1` dropped; `n_scored_pairs >= 9`.
- [ ] **Statistical Significance:** `95%` paired t-CI strictly excludes `0` AND `abs(d) / SE >= 2.0`.
- [ ] **Anti-Confound Hygiene (`OPT-09`, `OPT-10`):** Quiet-box isolation verified; `temp_drift <= 5.0 C`; `clock_drift <= 5.0%`; 5-gram shingle repeat ratio `<= 0.25`; zero `n=0` or non-finite values.
- [ ] **Direct Cumulative A/B (`OPT-08`):** If deploying a multi-lever bundle, one direct original-baseline vs final-candidate ABBA passed (no multiplied micro-gains).
- [ ] **Workload Coverage (`OPT-11`, `OPT-31`, if speculative):** Tested across prose, code, and JSON **and** served long context (`16K-32K`), never short Spec-Bench or WikiText alone.

## 4. UMA Memory, Thermal, Acoustics & Clean-Exit Gate (`scripts/check_uma_env.py`)
Run: `python3 scripts/check_uma_env.py --model-gib <MODEL_GIB> --kv-gib <KV_GIB> [--drafter] --json` (must exit `0`).
- [ ] **Memory Residency (`OPT-41`):** `need = filesize * 1.05 + compute + drafter + ctx * kv_B <= 0.95 * gpu_pool` and `MemAvailable >= 0.5 GiB` at full target context.
- [ ] **Thermal & Voltage Safety (`OPT-42`):** Peak die temp stayed `< 90.0 C` nominal (`< 95.0 C` hard abort); zero non-ECC undervolting (`DEAD-02`).
- [ ] **Power, Fan & Host Sync (`OPT-43..OPT-45`, `OPT-48`):** `Quiet`/`Balanced` + auto SCLK for UMA decode; `hipDeviceScheduleBlockingSync` active; `AMD_DIRECT_DISPATCH=1` preserved on `gfx1151`.
- [ ] **Kernel Log & Clean Exit (`OPT-46`, `OPT-49`):** `klog` clean (`0` GPU page faults, `0` ring timeouts); ROCm 7.2.4 VMM bit `0x04` off (`DEAD-34`); server exits cleanly via `_Exit()` without stdin deadlock (`DEAD-38`).
- [ ] **Idle Server Teardown (`OPT-45`, `DEAD-37`):** Stopped/unloaded the local inference server after gate verification unless explicitly kept up for an active user session.

## 5. Final Binary Verdict & Rollback Procedure
- **`DEPLOY`:** Gates 1-4 green on the **Default Track** -> promote binary/config, label every quoted percentage with both **mode** and **denominator** (`OPT-01`), and commit with exact gate receipt hashes.
- **`OPT-IN FAST ONLY`:** Gates 1-4 green on the **Opt-In Fast Mode Track** -> expose strictly behind `--speed-mode fast` with startup KLD banner; never touch default serving.
- **`REJECT / ROLLBACK`:** Any red gate -> immediately revert to last verified binary SHA-256, route to `playbooks/triage/00_master_triage_loop.md` (`T1..T6`), and record reproducible negative results in `reference/dead_ends.jsonl` (never re-try without meeting `revisit_when`).
- **Human Stop Gate:** Obtain explicit human approval before relaxing any threshold in `reference/gates.yaml`, changing default exactness semantics, or modifying persistent system-wide power/fan configs.
