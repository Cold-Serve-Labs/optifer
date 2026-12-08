---
doc_id: core-01-hardware-ceilings
tier: T1:UNIV
scope: [any, moe, kv_codec, energy_thermal]
last_verified: 2026-12-08
---

# Core 01 — Hardware Ceilings, Roofline Accounting & Empirical Pricing

## 1. Crux & Routing
- **Crux:** Establish exact physical ceilings for DRAM bandwidth, cache tiers, per-launch transfer sizes, matrix/vector instruction rates, active MoE/KV traffic, and power domains before writing or diagnosing a single kernel.
- **Read when:** Bringing up a new GPU or unified-memory APU, computing a decode/prefill roofline, verifying whether an efficiency percentage is real, or pricing a new model quantization or speculative verify budget.
- **Skip when:** Your target box's pure-read ceiling, cache knees, and instruction price sheet are already measured and archived; jump directly to [core/02_measurement_and_ab.md](02_measurement_and_ab.md) or [core/04_memory_bound_decode.md](04_memory_bound_decode.md).
- **Rule IDs:** `OPT-01` .. `OPT-05`

---

## 2. Mental Model & Invariants

Every optimization targets a fraction of a physical limit. If the denominator is guessed from marketing specs, measured with an unoptimized loop, or missing launch overhead and active-expert union bytes, every downstream diagnosis points at the wrong bottleneck.

### 2.1 Paper Peak vs. Measured Pure-Read Ceiling
Compute theoretical DRAM bandwidth strictly from bus arithmetic:

$$\mathrm{BW}_{\text{paper}} = \frac{\text{bus\_width\_bits}}{8} \times \text{transfer\_rate\_GT/s}$$

For example, a 256-bit LPDDR5X-8000 bus yields `32 B * 8.0 GT/s = 256.0 GB/s` (`PEAK-paper`). Always separate two distinct denominators and name which one you quote in the same sentence as every percentage:
1. **Paper peak (`BW_paper`):** Fixed arithmetic limit (`256.0 GB/s` on 256-bit LPDDR5X-8000). Never substitute a rounded "99% line" (such as `253.4 GB/s`), which inflates every reported efficiency by `~1.0` percentage point (`PEAK-99line`, `DEAD-06`). Never confuse an inter-die interconnect figure with DRAM bandwidth (`MAC-specs`).
2. **Tuned pure-read peak (`BW_pure_read`):** Measured using a wide-vector, cache-defeating read kernel that XOR-reduces every loaded word (preventing dead-code elimination) across rotating buffers larger than the last-level cache (`> 4x` LLC). A naive read loop measures your kernel rather than the machine: `204.4 GB/s` (`79.9%`) vs. `250.8 GB/s` (`98.0%`) on identical silicon (`PK-naive`, `N01`, `DEAD-05`).

### 2.2 Cache-Tier Sweep & Launch-Size Ceiling
Sweeping pure-read working sets from L1 (`16 KB`) past the last-level cache into main DRAM (`>= 256 MB`) maps every memory tier empirically. On an RDNA 3.5 UMA reference box (`32 MB` MALL — Memory-Attached Last-Level Cache), pure-read bandwidth steps cleanly across tiers: `6,097 GB/s` (`16 KB`) -> `5,390` (`128 KB`) -> `5,090` (`1 MB`) -> `1,182` (`8 MB`) -> `909.7` (`24 MB`) -> `343.6 GB/s` (`64 MB`) (`PK-cache`).

Even with zero math, a single finite-size kernel launch cannot reach infinite-buffer DRAM peak because dispatch gap, workgroup ramp-up, and tail drain add fixed latency `t_launch` (`~11 us` per plain back-to-back launch on the reference stack, `N12`):

$$\mathrm{BW}_{\text{launch}}(S) = \frac{S}{S / \mathrm{BW}_{\text{pure\_read}} + t_{\text{launch}}}$$

Consequently, single-launch pure-read ceilings scale with tensor size `S`: `227.3 GB/s` at `17.7 MB`, `231.9 GB/s` at `21.6 MB`, `237.8 GB/s` at `25.8 MB`, `245.5 GB/s` at `64 MB`, and `248.7 GB/s` at `256 MB` (`N10`). If `BW_launch(S)` with zero math sits below your target, inner-loop instruction tuning cannot close the gap — you must fuse, overlap, or use persistent launches.

### 2.3 Empirical Instruction Pricing & Ridge Point
Never assume vendor datasheet ratios hold for quantized math or local memory without microbenchmarking on the exact driver stack:
- **Matrix-unit rates:** Measure FP16, BF16, INT8, and INT4 matrix ops directly. On RDNA 3.5 (`1700 MHz`), FP16 WMMA reaches `32.62 TFLOPS` (`93.7%` of `34.82` paper, `PK-wmma-f16`), while INT8 WMMA runs at the **same rate** (`32.63 TOPS`) and only INT4 doubles (`64.91 TOPS`) (`PK-wmma-iu8`). Quantizing activations to INT8 for matrix throughput buys zero speedup on that silicon.
- **Vector dot & local memory:** Always flag any microbenchmark below `80%` of its derived paper rate as `SUSPECT` and verify whether the bottleneck is the chip or the datasheet formula. Integer `v_dot4_i32_iu8` measured `17.27 TOPS` (`49.6%` of derived paper) because each op occupies `1.63` FMAC slots (`PK-dot4`); `ds_load_b128` local memory measured `4.439 TB/s` (`51.0%` of documented bank rate, `PK-lds`), explaining why multi-row attention becomes LDS-bound.
- **Roofline ridge point:** Compute `Ridge = Peak_OP_s / BW_DRAM` (in ops or MACs per byte). Compare each kernel's arithmetic intensity `I = Ops / Bytes` against `Ridge` before classifying it as memory-bound (`I < Ridge`) or compute-bound (`I >= Ridge`).

### 2.4 Full-Traffic Accounting (MoE Union, Hybrid KV, Power Domains)
A single-token dense weight sum under-models real serving traffic whenever a model uses hybrid attention, sparse MoE routing, or speculative verification:
- **Hybrid KV bytes per token:** Compute strictly from the **full-attention layer count**, never total model size. A hybrid 27B model with `16` full-attention layers out of `65` total costs `18,432 B/tok` at 4-bit KV (`~4x` less than a dense 27B model) (`RAM-hybrid`).
- **MoE active-expert union:** Across `B` tokens verified concurrently, the GPU loads the **union** of distinct experts routed across all `B` rows. Real token routing exhibits natural overlap: on a 128-expert MoE (`k = 8`), consecutive tokens touch `12.96` (`t = 2`), `20.48` (`t = 4`, `2.56x` single-token expert bytes vs. `3.64x` independent random), and `30.91` (`t = 8`) distinct experts per layer (`W-inkling-route-overlap-1123`).
- **Named power domains:** Every watt and `J/tok` figure must state its exact power domain (`GPU-only` driver telemetry vs. `whole-package` SoC vs. `wall` socket). GPU-only and whole-package power differ by `~10x` under light GPU load (`PEAK-watts-domain`).

---

## 3. Decision Flowchart / Table

```mermaid
flowchart TD
    S0["New target silicon or model"] --> S1["Compute BW_paper = bus_width * rate"]
    S1 --> S2{"Tuned pure-read >= 95% BW_paper?"}
    S2 -->|"No"| FIXR["Fix read probe: wide vector, XOR sink, >4x LLC"]
    S2 -->|"Yes"| S3["Sweep buffer sizes (16 KB -> 256 MB) & launch gap"]
    S3 --> S4["Microbench WMMA/dot4/LDS; flag <80% SUSPECT"]
    S4 --> S5{"Target kernel I < chip Ridge?"}
    S5 -->|"Yes (Memory-bound)"| MEM["Use BW_launch(S) ceiling + MoE/KV bytes -> Core 04/05"]
    S5 -->|"No (Compute-bound)"| CMP["Use measured matrix TFLOPS ceiling -> Core 07"]
```

| Measurement Step | Required Artifact | Pass Threshold / Action |
|---|---|---|
| Bus arithmetic | Written `BW_paper` equation | Never substitute `0.99 * BW_paper` or interconnect bandwidth (`OPT-01`) |
| Tuned pure-read twin | Quiet-box median GB/s + dip fraction | `>= 95%` of `BW_paper`; archive alongside exact target tensor size (`OPT-02`) |
| Cache & launch sweep | Size ladder (`16 KB..256 MB`) + `t_launch` (`us`) | If `BW_launch(S) < target`, prioritize fusion/persistence over inner-loop tuning (`OPT-03`) |
| Instruction price sheet | Measured vs. paper rates for FP16/BF16/INT8/INT4/LDS | Resolve every `< 80%` SUSPECT row before kernel design (`OPT-04`) |
| Full-round byte & power model | `scripts/ceiling_calc.py` JSON + named watt domain | Include hybrid KV layers, MoE union multiplier, and explicit power domain (`OPT-05`) |

---

## 4. What to Do (Atomic Rule Cards)

- **ID & Scope:** `OPT-01` · `[T1:UNIV | any]`
  - **Title:** Derive paper memory peak from bus arithmetic and name the denominator in every percentage
  - **Action:** Compute theoretical DRAM bandwidth from bus width times transfer rate, verify it with a tuned pure-read probe, and state the exact denominator (paper peak vs. measured pure-read) in the same sentence as every percentage of peak; never use a rounded 99% line or interconnect figure as memory bandwidth.
  - **Falsifier / Override (`wrong_if`):** Hardware memory bandwidth is dynamically throttled below nominal transfer rate under sustained load, in which case quote both paper peak and sustained measured pure-read explicitly.
  - **Gate:** `scripts/ceiling_calc.py`
  - **Evidence:** `PEAK-paper`, `PEAK-99line`, `DEAD-06`

- **ID & Scope:** `OPT-02` · `[T1:UNIV | any]`
  - **Title:** Calibrate a tuned zero-math pure-read twin before diagnosing any kernel
  - **Action:** Measure a wide-vector, cache-defeating pure-read kernel (XORing every loaded word so the compiler keeps all loads) at the exact target tensor size and rotation before tuning compute kernels; never use a naive read loop as your machine ceiling.
  - **Falsifier / Override (`wrong_if`):** The workload is strictly compute-bound (arithmetic intensity well above the measured chip ridge point).
  - **Gate:** `scripts/ceiling_calc.py`
  - **Evidence:** `PK-naive`, `N01`, `DEAD-05`

- **ID & Scope:** `OPT-03` · `[T1:UNIV | any]`
  - **Title:** Sweep working-set sizes to map every cache tier and measure launch-size ceilings
  - **Action:** Sweep pure-read buffer sizes from L1 through last-level cache into main DRAM and measure per-launch bandwidth vs. transfer size plus empty-launch overhead; if a single launch's byte size cannot hit target bandwidth with zero math, fix launch geometry or fusion rather than inner-loop instructions.
  - **Falsifier / Override (`wrong_if`):** Every served kernel transfers `> 64 MB` per launch and launch latency is `< 0.5%` of step duration.
  - **Gate:** `scripts/ceiling_calc.py`
  - **Evidence:** `PK-cache`, `N10`, `N12`

- **ID & Scope:** `OPT-04` · `[T1:UNIV | any]`
  - **Title:** Price matrix and vector instructions empirically on target silicon before choosing a quant path
  - **Action:** Microbenchmark FP16/BF16/INT8/INT4 matrix rates, vector dot instructions, and shared/local memory bandwidth on the actual hardware before designing quantized kernels; never assume INT8 matrix math runs at 2x FP16 or that matrix units co-issue with vector ALU.
  - **Falsifier / Override (`wrong_if`):** Published vendor microarchitecture tables have already been reproduced within `2%` by on-device microbenchmarks on the exact driver stack.
  - **Gate:** `scripts/ceiling_calc.py`
  - **Evidence:** `PK-wmma-f16`, `PK-wmma-iu8`, `PK-dot4`, `PK-lds`

- **ID & Scope:** `OPT-05` · `[T1:UNIV | any, moe, kv_codec, energy_thermal]`
  - **Title:** Account for active expert union, KV codec bytes, and power domains in every roofline model
  - **Action:** Include active-expert union scaling across verify rows for MoE models, exact hybrid-layer KV bytes per token, and explicit power-domain labels (GPU-only vs. whole-package vs. wall) in every roofline and efficiency calculation.
  - **Falsifier / Override (`wrong_if`):** Model is a uniform dense transformer with FP16 KV and no speculative verify batching, where single-token dense weight bytes suffice.
  - **Gate:** `scripts/ceiling_calc.py`
  - **Evidence:** `PEAK-watts-domain`, `RAM-hybrid`, `W-inkling-route-overlap-1123`

---

## 5. What NOT to Do (Anti-Patterns & Dead Ends)

| Dead End ID | Attempted Lever / Mistake | Measured Delta | Root Failure Mechanism | Revisit When |
|---|---|---|---|---|
| `DEAD-05` | Naive unoptimized DRAM read loop as machine peak (`PK-naive`) | `204.4 GB/s` (`79.9%`) vs. `250.8 GB/s` (`98.0%`) tuned | Uncoalesced loads and insufficient in-flight requests measure the kernel, not the memory controller | Never; always use bus arithmetic + verified wide-vector pure-read twin |
| `DEAD-06` | Quoting a rounded 99% line (`253.4 GB/s`) as measured peak (`PEAK-99line`) | Inflated every `% of peak` claim by `~1.0` pp | `0.99 * 256.0 GB/s` was treated as an empirical hardware ceiling | Never; state explicit arithmetic paper peak or named pure-read probe |

- **Never assume INT8 matrix math doubles FP16 throughput:** On RDNA 3.5, `WMMA iu8` ties `WMMA f16` (`32.63` vs. `32.62` T-ops/s); only `iu4` doubles (`PK-wmma-iu8`).
- **Never publish a watt figure without its power domain:** Mixing GPU-only driver power with whole-package socket power creates `~10x` errors at low GPU utilization (`PEAK-watts-domain`).

---

## 6. What to Check (Executable Gates & Exit Criteria)

Run the physics roofline calculator and verify self-tests before designing or prioritizing any optimization:

```bash
# 1. Verify ceiling calculator invariants (exit 0 required)
python3 scripts/ceiling_calc.py --self-test

# 2. Compute dense hybrid + rotated KV decode & launch-fill roofline
python3 scripts/ceiling_calc.py \
  --dram-bw-gbs 256.0 --model-type dense --active-weight-gib 14.16 \
  --n-kv-layers 16 --n-kv-heads 4 --head-dim 256 --kv-codec turbo6 \
  --context 32768 --n-workgroups 136 --resident-slots 40 --json

# 3. Compute sparse MoE + speculative verify roofline with active-expert union
python3 scripts/ceiling_calc.py \
  --dram-bw-gbs 256.0 --model-type moe --shared-weight-gib 1.80 \
  --lm-head-gib 0.55 --n-experts 128 --active-k 8 --expert-set-1tok-gib 1.65 \
  --union-multiplier 2.56 --kv-codec turbo6 --context 16384 \
  --draft-tokens 3 --expected-accept 1.5 --drafter-weight-gib 0.35 --json
```

**Binary Pass/Fail Exit Criteria (from `reference/gates.yaml` -> `roofline_gate`):**
- Tuned pure-read probe achieves `>= 95%` of arithmetic `BW_paper` on a quiet box.
- Every instruction planned for the kernel is microbenchmarked; any `< 80%` SUSPECT row has a verified root cause.
- Target kernel's `last_round_fill >= 0.85` (`roofline_gate.min_last_round_fill`) and realized decode bandwidth reaches `>= 0.82` of named peak (`roofline_gate.decode_target_bw_efficiency`; stretch `0.95`).

---

## 7. Common Traps & Symptom Hooks

| Trap / Symptom | Root Mechanism | Cheapest Discriminating Probe | Triage Playbook |
|---|---|---|---|
| Decode stuck below `82%` of paper DRAM peak | Naive denominator, low last-round fill, or small-launch overhead (`t_launch`) | Compare kernel GB/s against size-matched pure-read twin via `scripts/ceiling_calc.py` | [T1_decode_below_ceiling.md](../playbooks/triage/T1_decode_below_ceiling.md) |
| Prefill TFLOPS stalls far below datasheet peak | Unmeasured WMMA type parity (`iu8 == f16`) or non-matmul stage growth | Run matrix instruction probe and per-stage prefill breakdown | [T2_prefill_or_ttft_slow.md](../playbooks/triage/T2_prefill_or_ttft_slow.md) |
| Speculative verify slower than plain decode on MoE | Omitted active-expert union scaling or double LM-head read from roofline | Compute multi-row byte ratio with `scripts/ceiling_calc.py --model-type moe` | [T3_spec_decode_regression.md](../playbooks/triage/T3_spec_decode_regression.md) |
| Unexplained `~10x` mismatch in reported `J/tok` | Mixing GPU-only telemetry with whole-package socket watts | Label power domain explicitly and run `scripts/check_uma_env.py --json` | [T6_thermal_noise_or_spin.md](../playbooks/triage/T6_thermal_noise_or_spin.md) |
