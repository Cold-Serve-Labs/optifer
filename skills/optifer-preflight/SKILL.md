---
name: optifer-preflight
description: "Establish physical hardware rooflines (paper peak vs tuned pure-read, last-round fill, MoE union, KV bytes), audit Linux/UMA memory headroom, thermal/TDP/fan state, and host CPU spinners, and lock a clean quiet-box ABBA baseline before optimizing any inference lever."
license: Apache-2.0
doc_id: skill-optifer-preflight
tier: T1:UNIV
scope: [any, uma, energy_thermal]
last_verified: 2026-12-08
---

# Sub-Skill: `optifer-preflight` (Situation Card, Roofline, UMA/TDP Hygiene & Baseline ABBA)

Lock physical ceilings, environment stability, and exact denominators before writing a single line of kernel code or comparing any two arms.

## Use When
- Starting an inference optimization campaign on a new machine, model family (`dense_hybrid` or `moe`), quantization format, KV codec, or speculative drafter.
- Checking why reported efficiency percentages look inconsistent across runs or machines.
- Auditing unified-memory (UMA) headroom, thermal headroom (`90 C` caution / `95 C` abort), `klog` health, or host CPU spin-waits before running timed benchmarks.

## Do NOT Use When
- The baseline ceiling and UMA environment are already verified and you are actively editing GPU kernels -> use `skills/optifer-kernel/SKILL.md`.
- A candidate change is already built and ready for final statistical + exactness sign-off -> use `skills/optifer-serve-gate/SKILL.md`.
- You only need generic stock-engine CLI flag sweeps (`vLLM`/`SGLang`/`llama.cpp`) -> use `sybil-solutions/inference-optimisation-skill`.
- You are tuning discrete multi-GPU PCIe RAM-offload MoE serving -> use `alesha-pro/inference-optimization-playbook`.

## Phase 1 — Fill Situation Card & Build Scoped Knowledge Index

1. Build the local FTS5 index and self-test the preflight scripts:
   ```bash
   python3 scripts/optifer.py build
   python3 scripts/ceiling_calc.py --self-test
   python3 scripts/check_uma_env.py --self-test
   ```
2. Complete [`playbooks/situation_card.md`](../../playbooks/situation_card.md) and emit controlled scope tags (`amd_rdna35_uma`, `apple_metal_uma`, `nvidia_cuda`, `intel_xpu`, `uma`, `moe`, `dense_hybrid`, `spec_decode`, `kv_codec`, `energy_thermal`).
3. Pull only relevant rules and dead ends within a bounded context budget:
   ```bash
   python3 scripts/optifer.py search "ceiling denominator uma memory" --scope <SCOPE> --level L1,L2 --max-bytes 4000
   python3 scripts/optifer.py dead-ends --category measurement_retraction
   python3 scripts/optifer.py dead-ends --category energy_thermal --scope <SCOPE>
   ```

## Phase 2 — Calibrate Hardware Ceilings & Exact Denominators (`OPT-01..OPT-05`)

1. **Paper DRAM peak (`OPT-01`):** Compute `bus_width_bytes * transfer_rate_GTs` (e.g., `256-bit LPDDR5X-8000 = 32 B * 8.0 GT/s = 256.0 GB/s`). Never use a rounded `99%` line (`253.4 GB/s`, `DEAD-06`) or an inter-die interconnect figure (`OPT-51`) as DRAM bandwidth.
2. **Tuned pure-read probe (`OPT-02`):** Verify sustained read bandwidth with a wide-vector, cache-defeating pure-read kernel (XORing every loaded word) at target tensor size; never use a naive loop (`204.4 GB/s` vs `250.8-252.8 GB/s` tuned, `DEAD-05`).
3. **Cache & launch-size sweep (`OPT-03`):** Map L1 -> L2 -> LLC (`32 MB` MALL on `gfx1151`) -> DRAM and measure single-launch transfer-size ceilings (`17.7 MB -> 227.3 GB/s`, `21.6 MB -> 231.9 GB/s`) plus empty-launch overhead (`~11 us/launch`).
4. **Matrix & dot-product rates (`OPT-04`):** Price `FP16`/`BF16`/`INT8`/`INT4` matrix and vector dot instructions on target silicon (on `gfx1151`, `WMMA iu8 == f16` at `32.63 TOPS`, while `v_dot8_i32_iu4` is `~1.92x` `v_dot4_i32_iu8`).
5. **Run `scripts/ceiling_calc.py` (`OPT-05`, `OPT-17`, `OPT-30`):**
   ```bash
   python3 scripts/ceiling_calc.py \
     --dram-bw-gbs <PAPER_PEAK_GBS> \
     --model-type <dense|moe> \
     --active-weight-gib <ACT_GIB> \
     --n-kv-layers <L> --n-kv-heads <H> --head-dim <D> \
     --kv-codec <fp16|q8_0|turbo6> --context <CTX> \
     --draft-tokens <K> --expected-accept <E_ACC> \
     --n-workgroups <WG> --resident-slots <SLOTS> --json
   ```
   Check `decode_target_bw_efficiency` (`>= 0.82` target, `0.95` stretch) and `min_last_round_fill >= 0.85` (`reference/gates.yaml`).

## Phase 3 — Audit Linux/UMA Residency, Thermals, Power & Spinners (`OPT-41..OPT-48`, `OPT-55`)

Run the read-only environment probe with your exact model and KV sizes:

```bash
python3 scripts/check_uma_env.py --model-gib <MODEL_GIB> --kv-gib <KV_GIB> [--drafter] --json
```

Verify every fail-closed check in the output:
| Check | Gate Threshold (`reference/gates.yaml`) | Action on Failure |
|---|---|---|
| **RAM Residency (`OPT-41`)** | `need = filesize * 1.05 + compute + drafter + ctx * kv_B <= 0.95 * gpu_pool` and `MemAvailable >= 0.5 GiB` | Never rely on Linux `cgroup memory.max` (`DEAD-36`); shrink context, switch to validated `turbo6` KV (`OPT-26`), or pick tighter `>= 82%`-BW quant (`OPT-21`). |
| **Die Temperature (`OPT-42`)** | `< 90.0 C` nominal, `>= 90.0 C` caution, `>= 95.0 C` **HARD ABORT** | Stop immediately at `>= 95 C` (proven `96 C` non-ECC single-bit VA hardware flips). Never undervolt (`DEAD-02`). |
| **Power Profile (`OPT-43`)** | Prefer `Quiet` or `Balanced` + auto GPU SCLK for UMA decode | Switch off `Performance` (`DEAD-03`) and remove manual SCLK pins (`DEAD-01`). |
| **Fan Acoustics (`OPT-44`)** | Flat mid-PWM plateau (`55%` across `55-82 C`, `100%` wall at `88 C`) | Replace steep stock curves that pump RPM (`-93%` fan sigma, `-4.9%` J/turn). |
| **Host Spinners (`OPT-45`, `OPT-48`)** | Enable `hipDeviceScheduleBlockingSync`; detect `CPU >= 85%` spinners | Never set `AMD_DIRECT_DISPATCH=0` on `gfx1151` to silence `Runtime::AsyncEventsLoop` (`DEAD-04`: `-15.6%` tok/s, breaks `T=0` parity). |
| **Kernel Log (`klog`)** | Zero GPU page faults, ring timeouts, or ECC/VA errors | Check `OPT-49` / `DEAD-34` (disable unstable ROCm VMM offset bit `0x04`) and `DEAD-31` (never pin max FCLK during prefill). |

## Phase 4 — Lock the Quiet-Box Baseline Protocol (`OPT-06..OPT-11`)

Before testing any lever, lock the baseline benchmark contract:
1. **Quiet-box isolation (`OPT-09`):** Pause background CPU/disk/browser/agent tasks; record ambient/start die temperature and clock profile.
2. **Match suite to question (`OPT-11`):**
   - **Quality / KLD:** WikiText / code / long-context teacher-forced logits (`>= 224` positions; `>= 512` at depth for KV codecs).
   - **Kernel decode speed:** Identical-prompt sequential ABBA (or `ctl-cand-ctl`) dropping warm-up pair 1 (`OPT-06`).
   - **Speculative drafter speed:** Multi-category chat suite (e.g., Spec-Bench `>= 5` prompts x `3` reps) **plus** long-context prompts (`16K-32K`); never judge a chat drafter on raw WikiText (`DEAD-39`).
3. **Record full baseline parity manifest (`OPT-07`):** Binary SHA-256, exact CLI flags, sorted env vars, and deterministic `T=0` output hash (`OPT-12`).
4. **Confirm clean KLD self-control (`N41`):** Baseline vs baseline MUST read `KL == 0.0` before measuring any candidate.

## Required Preflight Receipt
Before handing off to `skills/optifer-kernel/SKILL.md`, report:
1. Emitted Situation Card scope tags + `OPT-*` / `DEAD-*` IDs consulted.
2. `ceiling_calc.py` JSON summary (explicitly naming paper peak GB/s, mode, byte floor ms, and last-round fill).
3. `check_uma_env.py` JSON verdict (`MemAvailable`, GPU pool fraction, temp C, `klog`, spinner check).
4. Locked baseline binary SHA-256, CLI flags, env manifest, and `T=0` reference output hash.
