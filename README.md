![Cold-Serve Labs Optifer](assets/optifer_hf_banner.png)

# Cold-Serve Labs Optifer (v2)

First-principles local LLM inference optimization textbook and drop-in coding-agent skill kit backed by a zero-dependency SQLite FTS5 L0-L3 memory database (`56` normative rules `OPT-01..OPT-56`, `40` measured dead ends `DEAD-01..DEAD-40`, and fail-closed Python `3.10+` verification gates).

## 30-Second Quickstart

### For AI Coding Agents (Drop-In Skill & Verification Kit)
1. Load [`SKILL.md`](SKILL.md) (or paste [`PROMPT.md`](PROMPT.md) into Claude Code, Codex, Gemini CLI, Cursor, or Pi).
2. Build the local FTS5 database and run self-tests + preflight + roofline check before touching a kernel or server flag (matching [`PROMPT.md`](PROMPT.md) Step 0–2):
   ```bash
   python3 scripts/optifer.py build
   python3 scripts/ceiling_calc.py --self-test && python3 scripts/verify_ab.py --self-test && python3 scripts/verify_kld.py --self-test && python3 scripts/check_uma_env.py --self-test
   python3 scripts/check_uma_env.py --json
   python3 scripts/ceiling_calc.py --dram-bw-gbs 256.0 --model-type dense --active-weight-gib 14.16 --json
   ```
3. Fill [`playbooks/situation_card.md`](playbooks/situation_card.md), check dead ends, and query scoped rules:
   ```bash
   python3 scripts/optifer.py dead-ends --scope amd_rdna35_uma
   python3 scripts/optifer.py search "launch fill" --scope amd_rdna35_uma --level L1,L2 --max-bytes 4000
   ```

## 1-2 Hop Router (Humans & Agents)

### Route by Task Phase
| You Are About To... | Open First (How-To / Skill) | Deep Law (Textbook) | Executable Gate |
|---|---|---|---|
| Establish ceiling & UMA baseline | [optifer-preflight](skills/optifer-preflight/SKILL.md) | [01_hardware_ceilings.md](core/01_hardware_ceilings.md) | `scripts/ceiling_calc.py` + `scripts/check_uma_env.py` |
| Design a statistically valid A/B | [situation_card.md](playbooks/situation_card.md) | [02_measurement_and_ab.md](core/02_measurement_and_ab.md) | `scripts/verify_ab.py` |
| Gate exactness, KLD & batch invariance | [optifer-serve-gate](skills/optifer-serve-gate/SKILL.md) | [03_exactness_and_kld_gates.md](core/03_exactness_and_kld_gates.md) | `scripts/verify_kld.py` |
| Optimize decode kernels & repacking | [optifer-kernel](skills/optifer-kernel/SKILL.md) | [04_memory_bound_decode.md](core/04_memory_bound_decode.md) | `scripts/ceiling_calc.py` + `scripts/verify_ab.py` |
| Tune attention & rotated KV (`turbo6`) | [lever_selector.md](playbooks/lever_selector.md) | [05_attention_and_kv_codecs.md](core/05_attention_and_kv_codecs.md) | `scripts/verify_kld.py` + `scripts/verify_ab.py` |
| Tune single-bus speculative verify | [lever_selector.md](playbooks/lever_selector.md) | [06_speculative_decoding.md](core/06_speculative_decoding.md) | `scripts/ceiling_calc.py` + `scripts/verify_ab.py` |
| Accelerate compute-bound prefill | [lever_selector.md](playbooks/lever_selector.md) | [07_compute_bound_prefill.md](core/07_compute_bound_prefill.md) | `scripts/verify_kld.py` + `scripts/verify_ab.py` |
| Stabilize UMA RAM, power, fan & deploy | [deploy_gate_checklist.md](playbooks/deploy_gate_checklist.md) | [08_serving_energy_and_thermals.md](core/08_serving_energy_and_thermals.md) | `scripts/check_uma_env.py` |

### Route by Failure Symptom (`scripts/optifer.py triage --symptom <T1..T6>`)
| Observed Symptom | Jump Directly To | First Automated Command |
|---|---|---|
| Any speed, quality, or thermal regression | [00_master_triage_loop.md](playbooks/triage/00_master_triage_loop.md) | `python3 scripts/check_uma_env.py --json` |
| Decode sits below DRAM ceiling (`< 82%`) | [T1_decode_below_ceiling.md](playbooks/triage/T1_decode_below_ceiling.md) | `python3 scripts/optifer.py triage --symptom T1` |
| Prefill / TTFT slow or regresses under KV codec | [T2_prefill_or_ttft_slow.md](playbooks/triage/T2_prefill_or_ttft_slow.md) | `python3 scripts/optifer.py triage --symptom T2` |
| Speculative decode loses to plain decode | [T3_spec_decode_regression.md](playbooks/triage/T3_spec_decode_regression.md) | `python3 scripts/optifer.py triage --symptom T3` |
| Exactness, KLD `>= 5e-4`, or `B1..B8` drift | [T4_exactness_or_kld_fail.md](playbooks/triage/T4_exactness_or_kld_fail.md) | `python3 scripts/optifer.py triage --symptom T4` |
| OOM, GTT pool exhaustion, or load page fault | [T5_oom_or_uma_thrash.md](playbooks/triage/T5_oom_or_uma_thrash.md) | `python3 scripts/optifer.py triage --symptom T5` |
| `95 C` cliff, fan pumping, or `95%` host spin | [T6_thermal_noise_or_spin.md](playbooks/triage/T6_thermal_noise_or_spin.md) | `python3 scripts/optifer.py triage --symptom T6` |

### Route by Target Hardware (`T2:HW_DIFF` Against `core/`)
| Platform | Scope Tag | Open Hardware Diff | What Changes |
|---|---|---|---|
| AMD RDNA 3.5 UMA (`gfx1151`, ROCm) | `amd_rdna35_uma` | [amd_rdna35_uma.md](hardware/amd_rdna35_uma.md) | `AMD_SERIALIZE_KERNEL=3`, `sudot4`, `32 MB` MALL, `AsyncEventsLoop` |
| Apple Silicon UMA (Metal / MLX) | `apple_metal_uma` | [apple_silicon_uma.md](hardware/apple_silicon_uma.md) | `32 KiB` threadgroup limit, no `int8 dot4`, wired pool ceiling |
| Discrete NVIDIA CUDA | `nvidia_cuda` | [discrete_nvidia_cuda.md](hardware/discrete_nvidia_cuda.md) | Separate VRAM vs host RAM, refit spec gates, signed-zero parity |
| Intel Arc XPU / iGPU | `intel_xpu` | [intel_arc_xpu.md](hardware/intel_arc_xpu.md) | DRM `fdinfo` deduplicated residency, `ctl-cand-ctl` + KLD gate |

## Honest Positioning Boundary (Complement, Never Clone)
| Repository / Skill | What It Owns | Where Optifer Starts Instead |
|---|---|---|
| `sybil-solutions/inference-optimisation-skill` | Flag-level server sweeps (`vLLM`, `SGLang`, `llama.cpp`, `ExLlama`) | Below the flags: kernel launch fill, repacking (`SN`), rotated KV codecs, ABBA + KLD gates |
| `alesha-pro/inference-optimization-playbook` | Multi-GPU discrete PCIe RAM-offload MoE serving | Resident single-box and unified-memory (UMA) physics, single-bus spec verify, shared-TDP thermals |
| `amd/skills` (`rocm-doctor`, `rocprof-compute`) | Vendor ROCm tool installation and driver diagnostics | What profiler counters distort (`AMD_SERIALIZE_KERNEL=3`), what actually moves served round ms |
| `infCraft/kopt` & `mit-han-lab/KernelWiki` | Discrete datacenter Hopper/CUDA single-kernel patterns | End-to-end served LLM rounds across consumer UMA GPUs and Apple Silicon portability |

## Key Empirical Figures
| Figure | Grounded Empirical Summary (`reference/facts.jsonl`) |
|---|---|
| ![UMA Roofline and Speculative Round Budget](assets/fig01_uma_round_roofline.png) | **Figure 1 ([`core/01`](core/01_hardware_ceilings.md), [`core/04`](core/04_memory_bound_decode.md)):** `256.0 GB/s` paper peak (`252.8 GB/s` tuned pure-read) vs `78.37 ms` served DFlash2 round (`+16.68 ms` gap over `61.69 ms` byte floor). |
| ![Exactness and KLD Noise-Floor Gate](assets/fig02_exactness_kld_gate.png) | **Figure 2 ([`core/03`](core/03_exactness_and_kld_gates.md), [`core/05`](core/05_attention_and_kv_codecs.md)):** Fail-closed `< 5e-4` KLD / `>= 99%` top-1 gate separating bit-exact + `turbo6` passes from the `1e-3` lossy wall and `B1..B8` width drift. |
| ![Shared-TDP Power, Thermal, and Fan Curve](assets/fig03_shared_tdp_energy_curve.png) | **Figure 3 ([`core/08`](core/08_serving_energy_and_thermals.md)):** `Quiet` vs `Balanced` vs `Performance` (`96.0 C` non-ECC bit-flip cliff), `BlockingSync` (+3.9-12.0%), and `55%` fan plateau (`-93%` RPM sigma, `-4.9%` J/turn). |

## Repository Map & Validation
- **4-Tier Quarantine:** [`00_mental_model.md`](00_mental_model.md) (L3 laws) · `core/` (`T1:UNIV`) · `hardware/` (`T2:HW_DIFF`) · `ops/` (`T3:ENGINE`, version-pinned) · `case_studies/` (`T4:CASE_STUDY`) · `reference/` (L1 SSOT) · `queries/` (auto-generated indices).
- **Verify Locally (Python `>= 3.10`, stdlib-only):** `python3 scripts/optifer.py build && python3 scripts/optifer.py lint --strict && python3 -m pytest -q tests/`
- **Governance & Dual License:** Rules enforced per [`WRITING_RULES.md`](WRITING_RULES.md). Code, skills, and scripts: Apache-2.0 ([`LICENSE-APACHE`](LICENSE-APACHE)); textbook prose and figures: CC-BY-4.0 ([`LICENSE`](LICENSE)).
