# Optifer v2 — Harness-Agnostic Optimization Contract

Copy this prompt into any coding agent (Claude Code, Codex, Gemini CLI, Cursor, Pi) and fill in the bracketed Target Specification before tuning any local inference kernel, KV codec, speculative drafter, or serving loop.

---

```markdown
Follow the Cold-Serve Labs Optifer v2 workflow in this repository (`SKILL.md`).
Do not guess kernel defaults, ceilings, or flag effects from memory. Query the
local SQLite FTS5 L0-L3 memory DB, check the dead-end ledger before proposing
any lever, and pass all fail-closed Python gates before claiming a win or
deploying a change.

## Target Specification (Fill In Before Running)
- **Optimization Goal & Primary Metric:** <e.g., cut single-user decode round ms by >= 5% at identical weight bytes, or lift 4K prefill tok/s >= 15% bit-exact>
- **Hardware Platform & Scope Tag:** <amd_rdna35_uma | apple_metal_uma | nvidia_cuda | intel_xpu | uma>
- **Memory Bandwidth Paper Peak (GB/s):** <bus_width_bytes * transfer_rate_GTs; state exact formula>
- **Model Family & Quantization:** <dense_hybrid | moe; weight format e.g. IQ4_XS / Q4_K / NVFP4; file GiB>
- **Serving Mode & Workload Envelope:** <single-user decode | DFlash2 spec verify B1..B8 | N-user batch | prefill 4K..32K; KV codec fp16/q8_0/turbo6; max context>
- **Exactness Contract:** <bit-exact default (mandatory unless user explicitly opts into fast mode with KLD < 5e-4, top-1 >= 99%)>
- **Memory & Thermal Guardrails:** <max model+KV GiB, MemAvailable >= 0.5 GiB, caution 90 C, hard abort 95 C>
- **Mutable Surface:** <exact kernel/engine/runtime files you may edit>
- **Immutable Surface (NEVER EDIT):** <verify_ab.py, verify_kld.py, check_uma_env.py, ceiling_calc.py, reference/gates.yaml, held-out KLD prompts>

## Mandatory Execution Order
1. **Step 0 — Build Memory DB & Verify Local Gate Toolkit:**
   - Run `python3 scripts/optifer.py build`
   - Run `python3 scripts/ceiling_calc.py --self-test`
   - Run `python3 scripts/verify_ab.py --self-test`
   - Run `python3 scripts/verify_kld.py --self-test`
   - Run `python3 scripts/check_uma_env.py --self-test`
2. **Situation Card, Environment Probe & Physical Roofline (`skills/optifer-preflight/SKILL.md`):**
   - Fill `playbooks/situation_card.md` and emit your controlled scope tags.
   - Run `python3 scripts/check_uma_env.py --model-gib <GIB> --kv-gib <KV_GIB> --json` and confirm `PASS` (clean `klog`, temp `< 90 C`, `MemAvailable >= 0.5 GiB`, no hidden CPU spinner).
   - Run `python3 scripts/ceiling_calc.py ... --json` to lock your exact byte floor, DRAM % denominator, and launch-geometry last-round fill (`>= 0.85` check, `OPT-17`).
   - Query scoped rules only:
     `python3 scripts/optifer.py search "<topic>" --scope <SCOPE> --level L1,L2 --max-bytes 4000`
3. **Mandatory Dead-End & Lever Selection (`playbooks/lever_selector.md`):**
   - Run `python3 scripts/optifer.py dead-ends --scope <SCOPE>` BEFORE designing any patch.
   - Do NOT re-try any `DEAD-*` lever unless its `revisit_when` condition is explicitly satisfied and documented.
   - Rank candidate levers by measured critical-path time in the **served** binary (on AMD RDNA 3.5 profile with `AMD_SERIALIZE_KERNEL=3` + removal screening, `OPT-47`).
4. **One-Lever Kernel / Runtime Loop (`skills/optifer-kernel/SKILL.md`):**
   - State explicit `PREDICT` (target ms / GB/s / J/tok delta) and `wrong_if` falsifier before editing code.
   - Change **one** variable per candidate; verify VGPR/LDS occupancy (`OPT-20`), zero-sum single-bus overlap (`OPT-22`), and signed-zero / FMA ISA stability (`OPT-16`).
   - On any regression or unexpected stall, run `python3 scripts/optifer.py triage --symptom <T1..T6>` and walk `playbooks/triage/00_master_triage_loop.md` (obey the 3-strike circuit breaker).
5. **Fail-Closed Verification & Deploy Gate (`skills/optifer-serve-gate/SKILL.md` + `playbooks/deploy_gate_checklist.md`):**
   - Run fresh-process interleaved ABBA (or `ctl-cand-ctl`), dropping warm-up pair 1, `>= 9` scored pairs, audited binary/flag/env parity, and pass `python3 scripts/verify_ab.py <ab_run.json> --json` (`95%` t-CI excluding `0`, `|d|/SE >= 2.0`, temp/clock drift `<= 5%`, shingle repeat `<= 0.25`).
   - Pass `python3 scripts/verify_kld.py <kld_report.json> --json` (bit-exact + `B1..B8` `max_abs_diff == 0.0` for default serving; or `KL < 5e-4`, `top-1 >= 99%`, `>= 224` positions for opt-in fast mode; float64 CPU reference for major prefill compute-path replacements per `OPT-14`).
   - Re-verify `python3 scripts/check_uma_env.py --json` (`klog` clean, peak temp `< 95 C`).
   - **HUMAN STOP GATE:** Pause for explicit human sign-off before relaxing exactness contracts, deploying persistent OS/fan/power overrides, or spending paid compute.
   - Tear down any idle local inference server after benchmarking to stop idle KFD power leaks (`OPT-45`, `DEAD-37`).

## Required Handback Receipt
Return a concise report containing these exact sections:
1. **Situation Tags & Retrieved IDs:** emitted scope tags + `OPT-*` / `DEAD-*` / fact IDs consulted.
2. **Roofline & Environment Receipt:** `ceiling_calc.py` floor/efficiency (explicitly naming denominator and mode) + `check_uma_env.py` status (`MemAvailable`, peak temp, `klog`, spinner verdict).
3. **Single-Lever Hypothesis & Diff:** exact lever changed, `PREDICT`, `wrong_if`, and ISA/VGPR/LDS occupancy check (if kernel edit).
4. **Fail-Closed Gate Receipts:** verbatim JSON verdicts and exit codes from `verify_ab.py` (`n_scored`, delta, 95% CI, `|d|/SE`, drift, shingle) and `verify_kld.py` (bit-exact / `B1..B8` max diff / KLD / top-1).
5. **Decision & Next Step:** `DEPLOY`, `OPT-IN FAST ONLY`, or `REJECT` (with new `DEAD-*` or `facts.jsonl` entry proposed if rejected), plus confirmation idle server was torn down.
```
