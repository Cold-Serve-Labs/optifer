---
doc_id: hw-discrete-nvidia-cuda
tier: T2:HW_DIFF
scope: [nvidia_cuda, amd_rdna35_uma, moe, spec_decode]
last_verified: 2026-12-08
---

# Hardware Diff — Discrete NVIDIA CUDA GPUs (Boundary Diff vs UMA)

## 1. Crux & Routing

**Engineering question:** Which Optifer universal laws (`core/01..08`) apply unchanged on discrete NVIDIA CUDA GPUs, where do discrete VRAM, PCIe offload, and CUDA numeric semantics diverge from unified-memory (UMA) physics, and which peer playbooks own multi-GPU PCIe offload and Hopper CUDA micro-kernels?

- **Read when:** Applying Optifer's roofline accounting, ABBA statistics, exactness/KLD/batch-invariance gates, or speculative cost modeling to discrete NVIDIA GPUs, or porting kernels between HIP (`gfx1151`) and CUDA.
- **Skip / Delegate when:**
  - **Multi-GPU consumer PCIe MoE host-RAM offload** (e.g., 1–4× RTX 3090 over PCIe 3.0 + EPYC DDR4 hot-expert caches): use [`alesha-pro/inference-optimization-playbook`](https://github.com/alesha-pro/inference-optimization-playbook), while keeping Optifer's ABBA and KLD gates.
  - **Hopper/Blackwell single-kernel CUDA/Triton micro-optimization and NCU pattern indices**: use [`infCraft/kopt`](https://github.com/infCraft/kopt) and [`mit-han-lab/KernelWiki`](https://github.com/mit-han-lab/KernelWiki).
  - **Serving-flag hill-climbing on `vLLM`/`SGLang`/`ExLlama`**: use [`sybil-solutions/inference-optimisation-skill`](https://github.com/sybil-solutions/inference-optimisation-skill).
- **Normative rule scope:** `OPT-53`, `OPT-54` (1:1 with [rules.yaml](../reference/rules.yaml)).

---

## 2. Mental Model & Invariants

Optifer's measurement discipline (`core/02_measurement_and_ab.md`), fail-closed exactness/KLD/batch-invariance gates (`core/03_exactness_and_kld_gates.md`), and rotated KV codec math (`core/05_attention_and_kv_codecs.md`) are architecture-neutral and carry directly to CUDA. Four physical boundaries separate discrete NVIDIA CUDA from single-bus UMA:

1. **Two physically separate memory pools and a narrow PCIe bridge (`OPT-53`, `OPT-54`):**
   - Discrete CUDA GPUs separate high-bandwidth local VRAM (`~760–3,350 GB/s` GDDR6X/HBM3e) from host DRAM (`~50–300 GB/s`) across a PCIe Gen3/4/5 interconnect (`~12–64 GB/s` per x16 link).
   - Consequently, UMA GTT/TTM residency heuristics (`RAM-formula` against shared 24 GiB GTT, `RAM-cgroup` blind spots) do **not** govern discrete VRAM ceilings. Discrete CUDA drivers report exact device free/total VRAM directly via `cudaMemGetInfo` / NVML and fail hard on VRAM exhaustion rather than silently swapping through shared GTT.
   - When a model spills experts to host RAM, the bottleneck flips from local VRAM bandwidth to PCIe transfer latency + CPU-side expert execution — a completely different optimization regime owned by [`alesha-pro/inference-optimization-playbook`](https://github.com/alesha-pro/inference-optimization-playbook).
2. **Speculative cost-gate constants are NOT portable across discrete CUDA vs UMA (`W-sweep-dspark-prose-1124`, `DEAD-29`):**
   - On discrete GPUs (e.g., RTX 3090), higher local VRAM bandwidth, different tensor-core ridges (e.g., H100 ridge `~295 MAC/B` vs `gfx1151` `68.8 MAC/B`, `ATT-ridge`), and independent host/GPU power rails yield very different `verify_time(B) / plain_decode_time(1)` ratios than a shared-bus, shared-TDP APU.
   - Porting RTX 3090 draft-or-not thresholds onto a UMA APU triggered drafting on prose where verify cost exceeded plain decode (`DEAD-29`). The converse is equally true: always refit `SpecCtl` cost-gate parameters from measured single-row vs N-row timings on the exact deployment GPU (`OPT-32`, `OPT-53`).
3. **Separate CPU/GPU power domains change thermal/spinner economics:**
   - Discrete GPUs have dedicated board power budgets (TGP) separate from host CPU package TDP. While host CPU spin-waits still waste wall watts and cause scheduling jitter, they do not directly steal GPU board TDP the way `BlockingSync` did on a shared-TDP APU (`PWR-blocksync-1130`), and `Quiet` vs `Performance` laptop APU curves do not apply to discrete datacenter/workstation GPUs with dedicated power limits (`nvidia-smi -pl`).
4. **CUDA vs HIP numeric parity — signed zero (`-0.0`) and FMA contraction (`W-fp8negzero-1125`, `TOOL-hipblas-pedantic-1122`):**
   - Cross-backend ports between CUDA and HIP can break bit-exactness on edge cases even with identical C++ source. For example, FP8 E4M3FN byte `0x80` (`-0.0`) preserves `-0.0` (`0x8000`) in CUDA FP16 conversion, whereas HIP's software fallback + clang `v_fma_mix` folding (`-0 * s + 0`) turns `-0.0` into `+0.0` (`0x0000`, `W-fp8negzero-1125`).
   - Similarly, CUDA-oriented `COMPUTE_32F_PEDANTIC` GEMM flags fail outright on `gfx1151` hipBLAS (`status 7`, `TOOL-hipblas-pedantic-1122`). Always run signed-zero and batch-invariance unit tests on **both** backends when maintaining dual CUDA/HIP kernels.

---

## 3. Decision Flowchart / Table

| Scenario on Discrete NVIDIA CUDA | Bottleneck Regime | Recommended Path & Tooling | Optifer Gate to Keep |
|---|---|---|---|
| Model + KV fits 100% inside local VRAM (single GPU) | Local GDDR6X/HBM bandwidth (decode) or Tensor Core FLOPs (prefill) | Measure pure-read VRAM ceiling (`ceiling_calc.py`), tune serving flags via [`sybil`](https://github.com/sybil-solutions/inference-optimisation-skill), tune custom kernels via [`kopt`](https://github.com/infCraft/kopt) / [`KernelWiki`](https://github.com/mit-han-lab/KernelWiki) | `verify_ab.py` (ABBA) + `verify_kld.py` (KLD & B1–B8 invariance) |
| Large MoE exceeds VRAM and offloads cold experts to host RAM over PCIe | PCIe Gen3/4/5 bus + CPU/GPU hybrid expert routing | Follow [`alesha-pro/inference-optimization-playbook`](https://github.com/alesha-pro/inference-optimization-playbook) for hot-expert caches and CPU/GPU split | `verify_ab.py` + `verify_kld.py` |
| Enabling speculative decoding (`DFlash2` / `DSpark` / `EAGLE` / `MTP`) | Target verify-width ratio vs drafter forward on local VRAM | Measure exact `t(B)/t(1)` on the target NVIDIA GPU and refit cost-gate thresholds (`OPT-53`); never import UMA constants | `ceiling_calc.py` + multi-class Spec-Bench + long-context ABBA |
| Porting quantized or rotated-KV kernels between CUDA and HIP | Cross-backend numeric & compiler contraction divergence | Run signed-zero (`0x80` / `-0.0`) unit tests, check `cudaMemGetInfo` directly, audit `B1..B8` dispatch invariance (`OPT-54`) | `verify_kld.py` (`max_abs_diff == 0.0` or `KLD < 5e-4`) |

---

## 4. What to Do (Atomic Rule Cards)

### `OPT-53` — Re-calibrate verify-width and PCIe-offload boundaries when moving between UMA and discrete NVIDIA CUDA
- **Tier / Scope:** `T2:HW_DIFF` · `[nvidia_cuda, moe, spec_decode]`
- **Rule:** Keep Optifer's roofline, ABBA, and KLD/batch-invariance gates on discrete NVIDIA CUDA, but never share UMA vs discrete-GPU speculative cost-gate constants; for multi-GPU PCIe MoE RAM offload or Hopper single-kernel CUDA tuning, delegate to dedicated CUDA playbooks while retaining Optifer's exactness gates.
- **Wrong if:** Discrete GPU uses coherent high-bandwidth NVLink-C2C unified memory with symmetric CPU/GPU bandwidth.
- **Evidence:** `W-sweep-dspark-prose-1124`, `DEAD-29`
- **Gate:** [scripts/ceiling_calc.py](../scripts/ceiling_calc.py)

### `OPT-54` — Separate dedicated VRAM accounting from host RAM and keep signed-zero parity tests across CUDA and HIP
- **Tier / Scope:** `T2:HW_DIFF` · `[nvidia_cuda, amd_rdna35_uma]`
- **Rule:** On discrete CUDA GPUs, enforce VRAM budgets directly via device memory queries rather than UMA GTT formulas, and test FP8/FP16 signed-zero (`-0.0`) edge cases explicitly when porting kernels between CUDA and HIP because FMA-mix folding differs across backends.
- **Wrong if:** Kernels run exclusively on one backend with bit-exact unit test coverage over signed-zero inputs.
- **Evidence:** `W-fp8negzero-1125`, `RAM-cgroup`
- **Gate:** [scripts/verify_kld.py](../scripts/verify_kld.py)

---

## 5. What NOT to Do (Anti-Patterns & Dead Ends)

| Dead End | Anti-Pattern on Discrete CUDA / Cross-Port | Consequence | Why It Fails | Revisit When |
|---|---|---|---|---|
| `DEAD-29` | Sharing speculative cost-gate constants between RTX 3090 and UMA APUs | Drafted on losing prose prompts (`W-sweep-dspark-prose-1124`) | Discrete VRAM vs single-bus UMA have completely different verify-to-plain latency ratios | Cost-gate parameters are refit from target-GPU `t(B)/t(1)` measurements |
| `DEAD-16` / `DEAD-23` | Assuming CUDA cuBLAS/CUTLASS dispatch is width-invariant across `B1..B8` | Silent logit drift and failed batch-invariance checks (`SD-b7`) | Matrix libraries switch tile shapes and split-K plans with batch size `M` | Dispatch tables are pinned or verified `max_abs_diff == 0.0` across `B1..B8` |
| `DEAD-21` | Enabling rotated KV (`turbo6`) without per-model depth KLD checks | Severe KLD collapse on small dense / high-GQA models (`KV-dense-warning`) | Quantization sensitivity is a model property, identical on CUDA and ROCm | `verify_kld.py` passes `KLD < 5e-4`, `top-1 >= 99%` at served context depth |
| `DEAD-36` | Applying UMA GTT formulas to discrete VRAM (or host cgroup limits to VRAM) | Mis-sized headroom or unexpected CUDA OOM (`RAM-cgroup`) | Discrete VRAM is strictly isolated from host RAM; `cudaMemGetInfo` is exact | Always query `cudaMemGetInfo` / NVML for VRAM and host `MemAvailable` separately |

---

## 6. What to Check (Executable Gates & Exit Criteria)

```bash
# 1. Compute local-VRAM decode / speculative verify roofline (example: 936 GB/s RTX 3090 GDDR6X)
python3 scripts/ceiling_calc.py --dram-bw-gbs 936.0 --model-type moe --shared-weight-gib 2.1 \
  --expert-set-1tok-gib 2.8 --union-multiplier 2.56 --lm-head-gib 0.55 \
  --draft-tokens 3 --expected-accept 2.2 --drafter-weight-gib 1.33 --json

# 2. Verify paired ABBA speedup with warm-up drop and shingle repetition-loop guard
python3 scripts/verify_ab.py cuda_ab_run.json --drop-warmup 1 --min-pairs 9 --min-d-over-se 2.0 --json

# 3. Verify cross-backend signed-zero parity, batch invariance (B1 vs B8), and KLD gate
python3 scripts/verify_kld.py cuda_kld_report.json --max-kld 0.0005 --min-top1 0.99 --min-positions 224 --json
```

**Binary exit criteria (from [gates.yaml](../reference/gates.yaml)):**
- **VRAM Accounting:** `cudaMemGetInfo` reports positive free headroom after loading weights + KV + drafter + CUDA graph workspaces (zero silent PCIe UVM thrashing).
- **ABBA Gate:** `>= 9` scored pairs after dropping warm-up pair 1, `abs(d)/SE >= 2.0`, 95% t-CI excludes `0`, clock/thermal drift `<= 5%` / `<= 5.0 C`, shingle repeat ratio `<= 0.25`.
- **Exactness / Cross-Port Gate:** `max_abs_diff == 0.0` on signed-zero (`0x80`) and `B1..B8` invariance vectors for exact paths; `mean_kld < 5e-4` and `top-1 >= 99%` over `>= 224` positions for opt-in lossy paths.

---

## 7. Common Traps & Symptom Hooks

| Observed Symptom on Discrete CUDA | Likely Hardware-Diff Trap | First Triage Playbook | Primary Rules |
|---|---|---|---|
| MoE decode collapses to single-digit tok/s after exceeding VRAM | Silent CUDA Unified Memory / PCIe offload thrash — switch to [`alesha-pro`](https://github.com/alesha-pro/inference-optimization-playbook) offload strategy | `playbooks/triage/T5_oom_or_uma_thrash.md` | `OPT-41`, `OPT-53`, `OPT-54` |
| Speculative decode loses on prose after copying UMA or rival-GPU thresholds | Uncalibrated `SpecCtl` verify-to-plain ratio (`DEAD-29`) | `playbooks/triage/T3_spec_decode_regression.md` | `OPT-32`, `OPT-53` |
| CUDA and HIP builds disagree by `1 ULP` or sign of zero on FP8/FP16 | `v_fma_mix` signed-zero folding difference (`W-fp8negzero-1125`) or library compute-type mismatch (`TOOL-hipblas-pedantic-1122`) | `playbooks/triage/T4_exactness_or_kld_fail.md` | `OPT-16`, `OPT-54` |
| Greedy decode diverges between batch `B=1` and verify `B=8` | Width-keyed cuBLAS/CUTLASS tile or split-K switch (`SD-b7`) | `playbooks/triage/T4_exactness_or_kld_fail.md` | `OPT-15`, `OPT-53` |
| Single-kernel CUDA micro-optimization needed on Hopper/Blackwell | Below-flag CUDA PTX/Triton work — delegate micro-kernel loop to [`kopt`](https://github.com/infCraft/kopt) / [`KernelWiki`](https://github.com/mit-han-lab/KernelWiki) | `playbooks/triage/T1_decode_below_ceiling.md` | `OPT-17`, `OPT-53` |
