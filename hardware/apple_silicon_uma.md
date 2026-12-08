---
doc_id: hw-apple-silicon-uma
tier: T2:HW_DIFF
scope: [uma, apple_metal_uma, kv_codec, spec_decode]
last_verified: 2026-12-08
---

# Hardware Diff — Apple Silicon Unified Memory (Metal / MLX)

## 1. Crux & Routing

**Engineering question:** Which unified-memory inference physics and kernel structures port unchanged from AMD RDNA 3.5 UMA to Apple Silicon (M-series Max/Ultra under Metal and MLX), and which assumptions break due to Metal's threadgroup budget, absent INT8 dot instructions, higher DRAM bandwidth tiers, and unpinnable GPU clocks?

- **Read when:** Porting quantized decode kernels, rotated KV codecs (`turbo4/5/6` — Hadamard-rotated scalar-quantized KV compression), speculative decoding, or A/B measurement harnesses to Apple Silicon (`M3/M4/M5` Max or Ultra) on macOS using Metal or MLX.
- **Skip when:** Tuning Linux ROCm/HIP kernels on AMD APUs (see [amd_rdna35_uma.md](amd_rdna35_uma.md)) or discrete PCIe NVIDIA servers (see [discrete_nvidia_cuda.md](discrete_nvidia_cuda.md)).
- **Normative rule scope:** `OPT-51`, `OPT-52` (1:1 with [rules.yaml](../reference/rules.yaml)).

---

## 2. Mental Model & Invariants

Apple Silicon shares the **unified-memory single-bus** topology of AMD APUs (true zero-copy CPU/GPU residency, zero engine RAM-cache duplication via `SERVE-cacheram`), so universal roofline accounting, ABBA methodology, KLD gates, and SIMD-width-32 kernel structures port cleanly. Six concrete architectural diffs separate Metal/MLX from RDNA 3.5:

1. **Higher DRAM bandwidth tiers vs inter-die headline confusion (`MAC-specs`, `MAC-gap`):**
   - M-series Ultra systems jump roughly `4.7x` in memory bandwidth over a 256-bit LPDDR5X APU (e.g., M5 Ultra `1.2 TB/s` nominal DRAM bandwidth, up to `512 GB` unified memory, up to `80` GPU cores with per-core Neural Accelerators).
   - **Never quote inter-die interconnect bandwidth (e.g., `4.4 TB/s` UltraFusion) as DRAM bandwidth** (`OPT-01`, `OPT-51`). Always measure a wide-vector pure-read Metal probe and report both `% of nominal DRAM spec` and `% of measured pure-read`.
   - Large unified-memory pools (`192–512 GB`) also **invert the headline claim** (`SD-ram-inverts`): fitting a 27B model + drafter + 32K context is no longer a memory-survival win, so benchmark headline metrics must shift to `% of measured memory ceiling`, long-context sustained speed, and multi-user aggregate `tok/s/W`.
2. **SIMD width 32 carries 1:1, but threadgroup memory halves to `~32 KiB` (`MAC-simd`, `MAC-tgmem`):**
   - Metal SIMD-group width is `32` threads, matching RDNA 3.5 `wave32` lane layouts and 32-row load-time weight interleaving (`W-interleave`) directly.
   - Metal's `simdgroup_matrix<T, 8, 8>` (`float`/`half`/`bfloat`) fits 8-wide speculative verify naturally without the half-tile waste of `16x16` WMMA (though per-lane fragment layout is undocumented and requires a microbench probe, and matrix ops still require tile-uniform control flow).
   - However, Metal threadgroup memory is `~32 KiB` versus `64 KiB` LDS on RDNA 3.5 (`MAC-tgmem`). Always query `maxThreadgroupMemoryLength` at runtime; `64 KiB` codebook lookup tables do not port without folding (e.g., magnitude + sign XOR on symmetric codebooks, `ATT-metal-shape`).
3. **No INT8 `dot4` or dual-issue pair forms — ALU-vs-DRAM balance shifts (`MAC-noint8`, `MAC-alubound`):**
   - Apple GPUs lack direct equivalents to AMD `v_dot4_i32_iu8`, dual-issue pair forms, general byte-permute table keys, scalar/uniform operand paths, and scheduling-priority hints (`MAC-noint8`).
   - Because DRAM bandwidth scales `4.7x` higher while scalar FP16 dequantize + FP32 accumulate carries the inner loop, **8-wide speculative verify can flip from DRAM-bound to FP16 ALU-bound** on low-bit formats (predicted `1.25x` over DRAM time at 4-bit up to `3.4x` at 1-bit, `MAC-alubound`). Measure 1/2/4/8-row GEMV against a load-only Metal twin on Day 1 before choosing low-bit verify kernels.
4. **No GPU clock pin — replace clock pins with power mode + frequency-residency filtering (`MAC-noclock`):**
   - macOS exposes no manual GPU SCLK pin; power mode (`Low Power` / `High Power`) is the only lever. Port the ABBA protocol unchanged, but log `powermetrics` GPU frequency residency and package watts on every arm and void arms that exceed frequency-drift tolerances.
5. **Wired memory cap and first-class MLX KV/spec flags (`MAC-mlx-flags`, `MAC-turboclaims`):**
   - macOS enforces a wired GPU memory limit (`iogpu.wired_limit_mb` / default fraction of unified memory) analogous to Linux GTT pool caps; account for weights + KV + drafter against the wired limit, not total physical RAM.
   - MLX already exposes `--kv-bits`, `--kv-group-size 64`, `--quantized-kv-start 5000`, and `--draft-model` / `--num-draft-tokens`. Treat third-party Metal speedup claims skeptically until reproduced on target silicon (e.g., `TheTom/llama-cpp-turboquant` magnitude+sign table is gated to pre-M5 hardware and sparse-V skip measured within noise, `MAC-turboclaims`).
6. **Speculative acceptance rate is NOT a quality gate (`MAC-accept-not-gate`, `ATT-metal-shape`):**
   - Quantizing only the target's KV cache to 4-bit or 3-bit on Metal collapsed refusal/safety behavior while speculative acceptance rate and throughput appeared normal (`MAC-accept-not-gate`). Compressed-KV decode also shows the same lookup/dequant slowdown shape on Metal (`95%` bytes-only → `82%` + lookup → `75%` full decode, `ATT-metal-shape`).

---

## 3. Decision Flowchart / Table

| Decision Point on Apple Silicon | First Measurement / Check | Branch A (Measured Result) | Branch B (Measured Result) |
|---|---|---|---|
| **Baseline roofline & memory ceiling** | Run Metal wide-vector pure-read probe + `maxThreadgroupMemoryLength` query | Pure read `>= 95%` of nominal DRAM spec → anchor `% of peak` to both spec and measured (`OPT-51`) | Pure read `< 95%` → inspect memory alignment, coalescing, and wired limit before touching model kernels |
| **Codebook / lookup-table KV or quant kernel** | Check `maxThreadgroupMemoryLength` (`~32 KiB`) | Table fits `<= 32 KiB` (e.g., folded magnitude + sign XOR) → proceed with SIMD-32 port (`OPT-51`) | Table requires `> 32 KiB` → redesign table folding or switch format; never port `64 KiB` LDS kernels verbatim |
| **8-wide speculative verify format choice** | Microbench 1/2/4/8-row quantized GEMV vs zero-math pure-read twin (`MAC-alubound`) | 8-row stays DRAM-bound (or Metal 4 Neural Accelerators / `simdgroup_matrix<half,8,8>` absorb dequant) → keep width-7 verify | 8-row becomes FP16 ALU-bound (`>1.25x` DRAM floor) → narrow verify width or use higher-bit format (`OPT-52`) |
| **A/B stability without GPU clock pin** | Log `powermetrics` frequency residency + package watts per ABBA arm (`MAC-noclock`) | Frequency residency within tolerance across all arms → score 9+ paired ABBA | Frequency/thermal throttle drift exceeds tolerance → void arm, lock power mode, increase cool-down |
| **Compressed KV + speculative decoding gate** | Run full-depth KLD (`verify_kld.py`) + behavioral/task checks (`MAC-accept-not-gate`) | `KLD < 5e-4`, `top-1 >= 99%`, refusal/task parity holds → eligible for opt-in/deploy (`OPT-52`) | Acceptance looks normal but KLD `>= 5e-4` or refusals degrade → **FAIL**, keep FP16 KV or higher K-plane precision |
| **Heterogeneous prefill split** | Evaluate CPU+GPU column split (`MAC-edgeagent`) vs Neural Engine (`MAC-ane-hard`) | Sequence length `> 1024` → avoid Neural Engine (compilation fails at 1024–2048); evaluate CPU+GPU disjoint-column split | Small fixed-shape edge model (`<= 2B`, short ctx) → ANE TTFT may help; GPU still wins decode |

---

## 4. What to Do (Atomic Rule Cards)

### `OPT-51` — Port roofline math and wave32 kernel structure to Apple Silicon, but re-verify bandwidth and 32 KiB threadgroup limits
- **Tier / Scope:** `T2:HW_DIFF` · `[uma, apple_metal_uma]`
- **Rule:** Carry universal roofline accounting, ABBA/KLD gates, and SIMD-group width-32 kernel structures to Apple Metal/MLX unchanged, but probe actual memory bandwidth (never quote inter-die interconnect specs as DRAM BW) and halve codebook tables for Metal's `~32 KiB` threadgroup memory.
- **Wrong if:** Future Apple GPU architecture raises threadgroup memory to `>= 64 KiB` and exposes explicit GPU clock pinning.
- **Evidence:** `MAC-specs`, `MAC-simd`, `MAC-tgmem`, `MAC-noclock`
- **Gate:** [scripts/ceiling_calc.py](../scripts/ceiling_calc.py)

### `OPT-52` — Re-check ALU-vs-DRAM balance and refusal/quality gates under Metal quantized KV and speculative decoding
- **Tier / Scope:** `T2:HW_DIFF` · `[uma, apple_metal_uma, kv_codec, spec_decode]`
- **Rule:** Do not assume AMD INT8 `dot4`/dual-issue decode kernels transfer to Apple Silicon (re-check whether 8-row verify becomes FP16 ALU-bound at higher DRAM bandwidth), and never rely on speculative acceptance rate alone as a quality gate when quantizing KV cache on Metal.
- **Wrong if:** Apple GPU instruction set adds native high-rate INT8 dot instructions and full-depth KLD validation confirms `< 5e-4` drift.
- **Evidence:** `MAC-noint8`, `MAC-alubound`, `MAC-accept-not-gate`, `ATT-metal-shape`
- **Gate:** [scripts/verify_kld.py](../scripts/verify_kld.py)

---

## 5. What NOT to Do (Anti-Patterns & Dead Ends)

| Dead End / Trap | What Fails on Apple Silicon | Measured / Observed Consequence | Why It Fails | Revisit When |
|---|---|---|---|---|
| `DEAD-05` / `DEAD-06` | Quoting inter-die link (`4.4 TB/s`) or unverified spec without a pure-read probe | Inflates or breaks `% of peak` denominators (`MAC-specs`) | Inter-die fabric is not memory controller bandwidth; naive reads measure kernel bugs | Always anchor to a tuned Metal pure-read probe and nominal DRAM spec |
| `DEAD-20` / `DEAD-21` | Applying quantized KV unguarded to small dense models or using acceptance rate as quality proof | Refusal collapse on Metal despite normal acceptance (`MAC-accept-not-gate`); `KLD 0.572` on small dense models (`KV-dense-warning`) | Acceptance rate tracks top-1 agreement on easy tokens, masking safety/distribution tails | Full-depth KLD (`>= 512` positions) confirms `< 5e-4` and behavioral evals pass |
| `DEAD-23` | Assuming Metal dispatch tables are width-invariant across `B1..B8` | Width-keyed kernel selection silently breaks exactness (`SD-b7`) | Every GPU backend maintains width-keyed geometry tables unless explicitly audited | Width-invariance test confirms `max_abs_diff == 0.0` across `B1`, `B4`, `B8` |
| `DEAD-26` / `MAC-eagle` | Over-quantizing draft heads or running heavy drafters on fast 4-bit targets without pricing overhead | Net speedup collapsed to `~1.05x` on Apple Silicon (`MAC-eagle`) | Draft forward and head overhead eat gains when target decode is already fast at high DRAM BW | Drafter propose latency is verified `< 15%` of verify round time in ABBA |
| `MAC-ane-hard` | Targeting Apple Neural Engine for 27B-class long-context prefill | Compilation fails at sequence length `1024–2048`; embedding/LM head unsupported | High-level ANE framework imposes fixed shapes, state-buffer caps, and attention memory walls | Framework removes sequence-length and dynamic-shape compilation walls |

---

## 6. What to Check (Executable Gates & Exit Criteria)

```bash
# 1. Re-compute single-bus roofline for Apple Silicon DRAM bandwidth (e.g., 1200 GB/s M5 Ultra)
python3 scripts/ceiling_calc.py --dram-bw-gbs 1200.0 --model-type dense --active-weight-gib 13.39 \
  --kv-codec turbo6 --n-kv-layers 16 --n-kv-heads 4 --head-dim 256 --context 32768 \
  --draft-tokens 7 --expected-accept 2.5 --drafter-weight-gib 1.18 --json

# 2. Validate paired ABBA results (using fixed macOS power mode + powermetrics residency filter)
python3 scripts/verify_ab.py mac_ab_run.json --drop-warmup 1 --min-pairs 9 --min-d-over-se 2.0 --json

# 3. Enforce fail-closed KLD (< 5e-4), top-1 (>= 99%), and B1-vs-B8 batch invariance (never trust acceptance alone)
python3 scripts/verify_kld.py mac_kld_report.json --max-kld 0.0005 --min-top1 0.99 --min-positions 224 --json
```

**Binary exit criteria (from [gates.yaml](../reference/gates.yaml)):**
- **Day-1 Bandwidth Gate:** Tuned Metal pure-read probe `>= 95%` of nominal DRAM bandwidth (or written hardware explanation), with `maxThreadgroupMemoryLength` logged from device query.
- **ABBA Validity Gate:** Fixed power mode + `powermetrics` frequency residency within `<= 5.0%` drift across `>= 9` scored pairs (warm-up pair 1 dropped), `abs(d)/SE >= 2.0`, 95% CI excluding zero.
- **Quality & Exactness Gate:** `max_abs_diff == 0.0` across verify widths for exact mode; for quantized KV / opt-in fast modes, `KL(ref || cand) < 5e-4`, `top-1 >= 99%` over `>= 224` positions (`>= 512` at deep context), plus behavioral/refusal sanity verification.

---

## 7. Common Traps & Symptom Hooks

| Observed Symptom on Apple Silicon | Likely Hardware-Diff Trap | First Triage Playbook | Primary Rules |
|---|---|---|---|
| Model hits only `~46%` of DRAM ceiling on Metal | Runtime-type dispatch, uncoalesced layout, or scalar FP16 ALU ceiling at `B=8` (`MAC-gap`, `MAC-alubound`) | `playbooks/triage/T1_decode_below_ceiling.md` | `OPT-18`, `OPT-51`, `OPT-52` |
| Ported codebook kernel fails to compile or drops occupancy drastically | Exceeded Metal's `~32 KiB` threadgroup memory (`MAC-tgmem`) | `playbooks/triage/T1_decode_below_ceiling.md` | `OPT-20`, `OPT-51` |
| Speculative decode slows down or barely breaks even (`~1.05x`) | 8-row FP16 dequant ALU wall (`MAC-alubound`) or draft overhead eating fast target decode (`MAC-eagle`) | `playbooks/triage/T3_spec_decode_regression.md` | `OPT-30`, `OPT-52` |
| Refusal/safety behavior breaks while acceptance rate looks normal | Target-only quantized KV drift undetected by acceptance rate (`MAC-accept-not-gate`) | `playbooks/triage/T4_exactness_or_kld_fail.md` | `OPT-13`, `OPT-26`, `OPT-52` |
| Metal A/B numbers drift between runs despite quiet desktop | Missing `powermetrics` frequency-residency validity filter (`MAC-noclock`) | `playbooks/triage/T6_thermal_noise_or_spin.md` | `OPT-06`, `OPT-51` |
| OOM / slow paging despite abundant free macOS RAM | Exceeded macOS wired GPU memory cap or duplicated engine RAM cache (`SERVE-cacheram`) | `playbooks/triage/T5_oom_or_uma_thrash.md` | `OPT-41`, `OPT-51` |
