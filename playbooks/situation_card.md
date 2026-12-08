---
doc_id: playbook-situation-card
tier: T1:UNIV
scope: [any]
last_verified: 2026-12-08
---

# Situation Card — Scope Tagging, Roofline Locking & Scoped Retrieval

Complete this card **before** editing any kernel, runtime flag, KV codec, or power profile. Every unknown field on the card is your **first measurement to take**, never an assumption (`OPT-01..OPT-05`).

## 1. Fill-In Situation Card

```yaml
situation_card:
  # 1. Hardware Platform & Physical Ceilings (never guess or use 99% lines)
  hardware_platform: "<e.g., Strix Halo gfx1151 | Apple M4 Max | RTX 4090 | Arc B580>"
  hw_scope: "amd_rdna35_uma | apple_metal_uma | nvidia_cuda | intel_xpu"
  memory_architecture: "uma | discrete_vram"
  paper_dram_peak_gbs: "<bus_width_bytes * transfer_rate_GTs; e.g., 256.0>"
  measured_pure_read_gbs: "<unknown -> run tuned wide-vector XOR read probe (OPT-02)>"
  resident_wg_slots: "<unknown -> compute CUs/WGPs * max resident workgroups>"
  power_domain_label: "gpu_only | soc_package_ppt | wall_ac"

  # 2. Model Family, Weights & KV Cache
  model_name: "<model-id>"
  model_scope: "dense_hybrid | moe"
  weight_format: "<IQ4_XS | Q4_K | Q5_K | IQ3_S | NVFP4 | MXFP8 | FP16>"
  weight_file_gib: "<float GiB>"
  kv_codec: "fp16 | bf16 | q8_0 | turbo4 | turbo5 | turbo6"
  kv_bytes_per_tok: "<exact bytes/tok across active full-attn layers (OPT-05)>"
  max_context_tokens: "<integer; e.g., 32768 or 262144>"

  # 3. Serving Mode & Speculative Configuration
  serving_mode: "single_user_decode | dflash2_spec_round | multi_user_batch | prefill_ttft"
  verify_widths: "B1 | B1..B8"
  drafter_enabled: "false | true (specify drafter model & weight GiB)"
  exactness_contract: "bit_exact_default | opt_in_fast_mode"

  # 4. Operational Guardrails (from reference/gates.yaml)
  gpu_pool_cap_gib: "<hard GPU/GTT pool cap; keep utilization <= 95%>"
  min_mem_available_gib: 0.5
  temp_caution_c: 90.0
  temp_abort_c: 95.0
  power_profile: "Quiet | Balanced | Custom (avoid Performance for UMA decode)"
  mutable_paths: "<exact kernel/engine paths allowed to change>"
  immutable_paths: "<scripts/verify_*.py, reference/gates.yaml, held-out KLD prompts>"
```

**Emitted Controlled Scope Line (paste into every work log & handback):**
`SCOPES: <hw_scope>, [uma], <model_scope>, [kv_codec], [spec_decode], [energy_thermal]`

## 2. Controlled Scope Tag -> Hardware Diff & Core Routing

| Scope Tag | Primary Doc (Open Only What Matches) | Mandatory Structural Watch-Out |
|---|---|---|
| `any` | `00_mental_model.md` + `core/01..04` | Name exact denominator (`OPT-01`), drop warm-up pair 1 (`OPT-06`), exact by default (`OPT-12`) |
| `uma` | `core/08_serving_energy_and_thermals.md` | Shared DRAM bus (`OPT-22`), shared TDP (`OPT-43`, `OPT-45`), residency formula (`OPT-41`) |
| `amd_rdna35_uma` | `hardware/amd_rdna35_uma.md` | `AMD_SERIALIZE_KERNEL=3` (`OPT-47`), keep `AMD_DIRECT_DISPATCH=1` (`OPT-48`), `sudot4` (`OPT-49`), `32 MB` MALL (`OPT-50`) |
| `apple_metal_uma` | `hardware/apple_silicon_uma.md` | Probe real DRAM BW (not interconnect), `32 KiB` threadgroup limit (`OPT-51`), no `int8 dot4` (`OPT-52`) |
| `nvidia_cuda` | `hardware/discrete_nvidia_cuda.md` | Dedicated VRAM accounting, never reuse UMA spec cost constants (`OPT-53`), signed-zero parity (`OPT-54`) |
| `intel_xpu` | `hardware/intel_arc_xpu.md` | DRM `fdinfo` deduplicated residency (`OPT-55`), enforce Optifer ABBA + KLD + shingle gates (`OPT-56`) |
| `moe` | `core/06_speculative_decoding.md` + `core/07` | Active-expert union scales verify bytes (`OPT-05`, `OPT-30`); grouped WMMA for prefill (`OPT-37`) |
| `dense_hybrid` | `core/05_attention_and_kv_codecs.md` | Nontemporal streaming on `GDN` recurrent state (`OPT-28`); watch unguarded `turbo6` on small dense (`DEAD-21`) |
| `kv_codec` | `core/05_attention_and_kv_codecs.md` | Validate `turbo6` depth KLD `>= 512` positions (`OPT-26`); decode once per prefill visit (`OPT-27`) |
| `spec_decode` | `core/06_speculative_decoding.md` | Test prose/code/JSON AND `16K-32K` depth (`OPT-31`); preserve `B1..B8` batch invariance (`OPT-15`) |
| `energy_thermal` | `core/08_serving_energy_and_thermals.md` | `95 C` hard abort, never undervolt non-ECC (`OPT-42`); `Quiet`/`Balanced` + `55%` fan plateau (`OPT-43`, `OPT-44`) |

## 3. Immediate Preflight Commands From Your Card

Run these four commands immediately after filling the card:

```bash
# 1. Build local SQLite FTS5 DB and confirm gate scripts pass self-tests
python3 scripts/optifer.py build
python3 scripts/ceiling_calc.py --self-test && python3 scripts/check_uma_env.py --self-test

# 2. Check live UMA memory headroom, die temp, klog, and CPU spinners
python3 scripts/check_uma_env.py --model-gib <WEIGHT_GIB> --kv-gib <KV_GIB> [--drafter] --json

# 3. Compute exact byte floor, DRAM % target, and launch-geometry last-round fill
python3 scripts/ceiling_calc.py --dram-bw-gbs <PAPER_PEAK_GBS> --model-type <dense|moe> \
  --active-weight-gib <ACT_GIB> --kv-codec <KV_CODEC> --context <MAX_CTX> --json

# 4. Pull scoped normative rules and dead ends within a 4 KB budget
python3 scripts/optifer.py search "<bottleneck>" --scope <SCOPES> --level L1,L2 --max-bytes 4000
python3 scripts/optifer.py dead-ends --scope <SCOPES>
```

## 4. Unknown-Field Resolution Protocol
- **Measured pure-read unknown (`OPT-02`):** Run a wide-vector, cache-defeating XOR read kernel at target tensor size; never treat a naive copy loop (`DEAD-05`) or `0.99 * peak` (`DEAD-06`) as your ceiling.
- **Last-round fill unknown (`OPT-17`):** Divide total workgroups by resident GPU slots before touching inner loops; `last_round_fill < 0.85` caps bandwidth geometrically.
- **Exactness baseline unknown (`OPT-12`, `N41`):** Capture deterministic `T=0` output hash and verify baseline-vs-baseline KLD reads `0.0` before measuring any candidate.
- **Server boundary check:** If stock engine CLI flags solve the bottleneck without kernel, KV-codec, or shared-TDP work, route to `sybil-solutions/inference-optimisation-skill`; if multi-GPU PCIe RAM offload is required, route to `alesha-pro/inference-optimization-playbook`.
