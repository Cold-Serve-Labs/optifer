---
name: optifer
description: "Optimize, profile, recursively triage, and gate local LLM inference engines (quantized decode/prefill kernels, launch-geometry fill, Hadamard-rotated KV codecs, single-bus speculative verify, and shared-TDP UMA thermals) using a local SQLite FTS5 L0-L3 memory DB and fail-closed verification scripts."
license: Apache-2.0
doc_id: root-skill
tier: T1:UNIV
scope: [any]
last_verified: 2026-12-08
---

# Optifer — Root Agent Skill (First-Principles Local Inference Physics)

You are operating the Cold-Serve Labs Optifer v2 executable skill kit. Never tune kernels, KV codecs, speculative drafters, or power settings from memory: compute the physical roofline first, check measured dead ends, profile the served binary, and gate every candidate with fail-closed ABBA and exactness/KLD scripts.

## Use When
- Measuring hardware DRAM/compute ceilings (`scripts/ceiling_calc.py`) and diagnosing why local decode or prefill sits below target efficiency (`< 82%` of paper DRAM peak).
- Writing, repacking (`SN` hardware-native coalesced layouts), or debugging quantized decode/prefill GPU kernels (launch-geometry last-round fill, VGPR/LDS occupancy cliffs, MALL cache hygiene).
- Evaluating Hadamard-rotated KV compression (`turbo4`/`turbo5`/`turbo6`: `4.125`/`5.125`/`6.125` bits/value via Walsh-Hadamard Transform `WHT`) or single-bus speculative decoding (`DFlash2` block-diffusion drafters, MoE expert union, `B1..B8` verify width).
- Enforcing fail-closed deployment gates: paired ABBA (`scripts/verify_ab.py`), bit-exactness / KLD `< 5e-4` / batch invariance (`scripts/verify_kld.py`), and shared-TDP UMA memory, thermal (`95 C` abort), fan plateau, and host-spinner hygiene (`scripts/check_uma_env.py`).

## Do NOT Use When
- **Generic server flag hill-climbing suffices** (`vLLM`, `SGLang`, `llama.cpp`, `ExLlama` CLI flag sweeps with stock kernels): delegate to `sybil-solutions/inference-optimisation-skill`, then return to Optifer's `scripts/verify_ab.py` and `scripts/verify_kld.py` if you need strict statistical or exactness gating.
- **Discrete multi-GPU PCIe RAM-offload MoE serving** (e.g., multi-3090 PCIe expert-offload tuning): delegate to `alesha-pro/inference-optimization-playbook`; Optifer covers resident and unified-memory (UMA) single-box physics.
- **Vendor driver or profiler installation** (`rocm-doctor`, `apu-memory-tuner`, `rocprof-compute` setup): use `amd/skills`, then use Optifer to interpret counters without overlap distortion (`OPT-47`).
- **Training or fine-tuning weights (SFT, DPO, RLVR, LoRA merging):** use a post-training cookbook rather than an inference-physics skill.

## Step 0 — Build Memory DB, Fill Situation Card & Run Environment + Roofline Probes

Run Step 0 before editing any kernel, runtime flag, or power profile:

```bash
# 1. Compile the deterministic local SQLite FTS5 L0-L3 DB (build/optifer.db)
python3 scripts/optifer.py build

# 2. Verify fail-closed gate scripts work cleanly
python3 scripts/ceiling_calc.py --self-test
python3 scripts/verify_ab.py --self-test
python3 scripts/verify_kld.py --self-test
python3 scripts/check_uma_env.py --self-test

# 3. Probe live UMA memory, thermals (<90 C caution, <95 C abort), klog, and CPU spinners
python3 scripts/check_uma_env.py --model-gib <MODEL_GIB> --kv-gib <KV_GIB> --json

# 4. Compute exact physical DRAM ceiling & last-round fill before touching code
python3 scripts/ceiling_calc.py --dram-bw-gbs <PAPER_PEAK_GBS> --model-type <dense|moe> \
  --active-weight-gib <ACT_GIB> --context <CTX> --kv-codec <fp16|q8_0|turbo6> --json
```

Next, complete [`playbooks/situation_card.md`](playbooks/situation_card.md) to emit your exact controlled scope tags (`any`, `uma`, `amd_rdna35_uma`, `apple_metal_uma`, `nvidia_cuda`, `intel_xpu`, `moe`, `dense_hybrid`, `spec_decode`, `kv_codec`, `energy_thermal`). Any unknown field becomes your first measurement.

Retrieve only scoped active rules within a strict byte cap (retracted facts are excluded by default):

```bash
python3 scripts/optifer.py search "<topic>" --scope <SCOPE> --level L1,L2 --max-bytes 4000
python3 scripts/optifer.py get <OPT-XX|DEAD-XX|FACT_ID>
python3 scripts/optifer.py trace <OPT-XX>
```

## Mandatory Dead-End Check (Before Proposing Any Lever)

Before designing or testing any optimization lever, query the 40-entry negative-result ledger (`reference/dead_ends.jsonl`):

```bash
python3 scripts/optifer.py dead-ends --category <decode_kernel|attention_kv|spec_decode|prefill|serving_memory|energy_thermal|measurement_retraction> --scope <SCOPE>
```

If a proposed lever matches an existing `DEAD-*` entry, **STOP** unless its `revisit_when` condition is explicitly satisfied and logged with evidence.

## The Closed Execution Loop

```text
  [1. Situation Card] ---> [2. Roofline + UMA] ---> [3. Dead-End Check]
   (emit scope tags)        (ceiling + env probe)    (optifer.py dead-ends)
                                                           |
                                                           v
  [6. Deploy & Park]  <--- [5. Fail-Closed Gates] <--- [4. Profile + 1 Lever]
   (klog=0, thermal OK)     (verify_ab + verify_kld)    (served profile, PREDICT)
```

1. **Situation Card (`playbooks/situation_card.md`):** Lock hardware scope, model family (`dense_hybrid` vs `moe`), context depth, verify width (`B1..B8`), KV codec, exactness contract, and power/RAM budget.
2. **Preflight (`skills/optifer-preflight/SKILL.md`):** Run `scripts/check_uma_env.py` and `scripts/ceiling_calc.py`. Confirm quiet-box isolation (`OPT-09`), `MemAvailable >= 0.5 GiB` (`OPT-41`), die temperature `< 90 C` (`OPT-42`), and exact denominator (`OPT-01`, `OPT-02`).
3. **Dead-End & Lever Selection (`playbooks/lever_selector.md`):** Run `optifer.py dead-ends`, check launch-geometry last-round fill (`OPT-17`), and rank candidate levers by served critical-path ms, never by raw launch count (`OPT-19`).
4. **Profile & Execute 1 Lever (`skills/optifer-kernel/SKILL.md`):** Profile the **served** binary (on AMD RDNA 3.5 use `AMD_SERIALIZE_KERNEL=3` + removal screening, `OPT-47`). State explicit `PREDICT` and `wrong_if`, change **one** lever, check VGPR/LDS residency (`OPT-20`), and verify zero-sum bus contention (`OPT-22`).
5. **Fail-Closed Verification (`skills/optifer-serve-gate/SKILL.md`):**
   - **Speed (`scripts/verify_ab.py`):** Fresh-process interleaved ABBA (or `ctl-cand-ctl`), drop warm-up pair 1, `>= 9` scored pairs, `95%` t-CI excluding `0`, `|d|/SE >= 2.0`, env/binary parity, temp/clock drift `<= 5%`, shingle repeat ratio `<= 0.25` (`OPT-06..OPT-10`).
   - **Exactness / KLD (`scripts/verify_kld.py`):** Default serving MUST be bit-identical with width-independent `B1..B8` batch invariance (`max_abs_diff == 0.0`, `OPT-12`, `OPT-15`). Opt-in fast modes require `KL(ref || cand) < 5e-4`, `top-1 >= 99%` across `>= 224` positions (`>= 512` at depth for KV codecs), and zero `NaN`/`Inf` (`OPT-13`, `OPT-14`).
6. **Deploy or Recursively Triage (`playbooks/deploy_gate_checklist.md` / `playbooks/triage/00_master_triage_loop.md`):** Deploy only when all gates pass with clean `klog`. On any regression, run `python3 scripts/optifer.py triage --symptom <T1..T6>` and obey the 3-strike circuit breaker. Tear down idle local servers after benchmarking (`OPT-45`, `DEAD-37`).

## Non-Negotiable Ground Rules
- **Name the denominator and mode in every percentage (`OPT-01`):** State paper peak vs tuned pure-read, and served ABBA vs card estimate. Never quote a `99%` line (`253.4 GB/s`) or naive read loop (`DEAD-05`, `DEAD-06`).
- **Exact by default (`OPT-12`):** Any logit-changing optimization stays behind an explicit opt-in fast flag printing its KLD/top-1 delta. Never weaken `verify_kld.py` or `verify_ab.py` thresholds.
- **Hard thermal & safety floor (`OPT-42`):** Caution at `90 C`, hard abort at `95 C`. Never undervolt non-ECC unified-memory silicon (`DEAD-02`) and never set `AMD_DIRECT_DISPATCH=0` on `gfx1151` (`OPT-48`, `DEAD-04`).
- **One lever per A/B (`OPT-07`, `OPT-08`):** Audit full binary/flag/env parity; report cumulative speedup only from direct baseline-vs-final end-to-end ABBA.
- **Human stop gate:** Modifying exactness contracts, disabling safety aborts, changing system-wide power/fan configs persistently, or buying hardware requires explicit human sign-off.

## Progressive Disclosure Router (Sub-Skills, Playbooks & Reference)

| Need | Exact Target to Open | Layer |
|---|---|---|
| Preflight: Situation Card, ceiling, UMA/TDP/spinner, baseline ABBA | `skills/optifer-preflight/SKILL.md` | L2 Skill |
| Kernel loop: served profile, launch fill, VGPR/MALL/SN, ABBA + KLD | `skills/optifer-kernel/SKILL.md` | L2 Skill |
| Serve & deploy gate: exactness, KLD, `B1..B8`, ABBA CI, thermal gate | `skills/optifer-serve-gate/SKILL.md` | L2 Skill |
| Harness-agnostic fill-in task contract | `PROMPT.md` | L3 Entry |
| 6 unifying physical laws & scope legend | `00_mental_model.md` | L3 Core |
| Situation card & controlled scope tags | `playbooks/situation_card.md` | L2 Playbook |
| Bottleneck-to-lever selector (decode, KV, spec, prefill, power) | `playbooks/lever_selector.md` | L2 Playbook |
| Final deployment gate & rollback checklist | `playbooks/deploy_gate_checklist.md` | L2 Playbook |
| Master recursive triage loop & `T1..T6` playbooks | `playbooks/triage/00_master_triage_loop.md` | L2 Triage |
| Universal inference physics chapters (`T1:UNIV`) | `core/01_hardware_ceilings.md` .. `core/08_serving_energy_and_thermals.md` | L2 Tier 1 |
| Hardware diffs (`T2:HW_DIFF`) | `hardware/{amd_rdna35_uma,apple_silicon_uma,discrete_nvidia_cuda,intel_arc_xpu}.md` | L2 Tier 2 |
| Atomic SSOT (`OPT-01..OPT-56`, facts, `DEAD-01..DEAD-40`, gates) | `reference/{rules,gates}.yaml`, `reference/{facts,dead_ends}.jsonl` | L1 Ref |
| Version-pinned driver/engine errata & dated dossiers | `ops/*.md`, `case_studies/*.md` | L0 Evidence |
| Auto-generated hardware, bottleneck & symptom indices | `queries/{by-hardware,by-bottleneck,by-symptom}.md` | L1 Index |
| Stdlib CLI & fail-closed gate scripts | `scripts/{optifer,ceiling_calc,verify_ab,verify_kld,check_uma_env}.py` | Tools |
