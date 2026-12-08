---
doc_id: core-05-attention-and-kv-codecs
tier: T1:UNIV
scope: [any, uma, kv_codec, dense_hybrid]
last_verified: 2026-12-08
---

# Core 05 — Attention Readers, Hadamard-Rotated KV Codecs & LLC Hygiene

## 1. Crux & Routing
- **Crux:** Diagnose why compressed-KV decode attention stalls far below DRAM peak (instruction latency and LDS occupancy rather than uncoalesced bytes), deploy Hadamard-rotated KV compression (`turbo6`) safely across decode and prefill, and stop streaming recurrent states from polluting the last-level cache.
- **Read when:** Long-context decode slows down past `8K–65K` tokens, you are sizing or validating compressed KV (`turbo4/5/6`), prefill regresses after enabling compressed KV, or a hybrid recurrent+attention model underperforms its roofline.
- **Skip when:** Context stays `< 2K` tokens with ample FP16 KV memory and decode bottlenecks sit strictly in weight GEMVs (jump to [core/04_memory_bound_decode.md](04_memory_bound_decode.md)).
- **Rule IDs:** `OPT-24` .. `OPT-29`

---

## 2. Mental Model & Invariants

Plain `FP16` decode attention reaches `83%–95%` of DRAM peak on most GPUs (`92%` at `B1` on reference RDNA 3.5, `ATT-others`). The moment you compress the KV cache or widen speculative verify to `B8` rows, attention stops behaving like a simple memory stream.

### 2.1 Why Compressed-KV Attention Collapses With Row Count (`B1` vs. `B8`)
Measure attention efficiency across **both** row counts (`B1` and `B8`) and **at least two context depths** (`8K` and `32K/65K`):
- On counter-verified profiles, an 8-row compressed-KV verify reader achieved only `69.8 GB/s` (`27.3%` of `256.0 GB/s` paper peak) at `32K` vs. `104.9 GB/s` (`41.0%`) at `B1`, rising modestly to `83.7 GB/s` (`32.7%`) at `128K / B8` (`126.4 GB/s`, `49.4%` at `128K / B1`, `ATT-prof`).
- **Not scattered loads — instruction latency & LDS occupancy:** Hardware counters proved `100%` of memory requests were fully coalesced `128 B` lines (`ATT-bytes-ok`), while waves spent `67%` of cycles in wait-any stalls (`LDS` latency rose `106 -> 152` cycles from `B1` to `B8`). On a depth-scaled `turbo6` reader running at `44–65 GB/s`, each row executes `322` VALU + `38` LDS (`8` centroid lookups + `30` `ds_bpermute` crossbar shuffles) + `7` VMEM ops (`W-t6reader-asm-1124`).
- **Ridge-point awareness:** `8`-row verify attention requires `~62.7 MAC/byte`, sitting right on a consumer APU's `68.8 MAC/byte` ridge point (whereas an H100 sits at `~148 MAC/byte` and stays memory-bound, `ATT-ridge`). Recompute the ridge on every new chip before porting attention conclusions.
- **What actually moves it:** Cutting per-CTA LDS footprint (`6,496 -> 2,400 B`) to unlock true `16`-wave WGP occupancy plus warp-uniform single-`expf` exact-FMA softmax cut `65K` plain-decode attention `10.92 -> 9.34 ms` (`-14.5%`, `-7.5 SE`, 100% bit-exact, `W-w5gate-1128`), whereas static cycle-model rewrites missed badly (`DEAD-17`, `DEAD-18`).

### 2.2 Hadamard-Rotated Scalar KV Compression (`turbo4` / `turbo5` / `turbo6`)
**Standard definition:** `turbo4` / `turbo5` / `turbo6` are Hadamard-rotated scalar-quantized KV cache codecs operating on `128`-value chunks of one K or V row (`KV-codec`):
1. Apply a fixed pseudorandom sign-flip, a width-128 **Walsh-Hadamard Transform (`WHT`)** scaled by `1/sqrt(128)`, and a second sign-flip so outliers spread uniformly into near-Gaussian coordinates `N(0, 1/128)`.
2. Store one `FP16` block norm (`2 B`) plus `128` scalar **Lloyd-Max codebook** indices:
   - **`turbo4`:** `66 B / 128` values (`4.125 b/val`, `16` symmetric centroids).
   - **`turbo5`:** `82 B / 128` values (`5.125 b/val`, `32` antisymmetric sign-magnitude centroids).
   - **`turbo6`:** `98 B / 128` values (`6.125 b/val`, `64` symmetric centroids `c[63-i] = -c[i]`, halving lookup tables via sign XOR).
3. Rotate queries `Q` forward so `QK^T` runs directly in rotated space; inverse-rotate `V` after accumulation.

**Three non-negotiable codec invariants:**
- **Never apply unguarded to small dense or high-GQA models:** While a hybrid 27B model (`GQA 6:1`, `head_dim=256`) cleared `turbo6` at `KLD 2.0e-4..3.3e-4` (`N46`), small dense `Qwen2.5-0.5B` collapsed to `KLD 0.572` (`KV-dense-warning`, `DEAD-21`). Validate `>= 512` positions at served depth on every new model family (`W-qual-kld3-1124`).
- **K precision > V precision, but beware shared aligned slots:** Each `+1` bit on K halves perplexity loss (`KV-kbits`), yet mixed `K6/V4` inside shared aligned slot pools saves **zero bytes** because both planes pay the widest physical stride (`KV-mixed-planes`, `DEAD-20`).
- **Audit every fast path when enabling compressed KV:** Compressed KV flags commonly switch off fast prefill attention and speculative window readers silently (`W-t6-gaps-1124`). Decode rotated KV blocks once per prefill layer visit into the `FP16` prefill kernel using `FP32` softmax accumulation across multi-pass windows (`> 32K` keys) to match `FP16` prefill within `2%–3.5%` bit-exact (`W-t6pf-gpu-1124`, `W-t6pf2-ab-1125`), while winning `+28%–33%` decode at `65K` depth (`W-t6reader-gpu2-1124`).

### 2.3 Last-Level Cache Hygiene for Recurrent / SSM States & Split-K Sizing
In hybrid models combining linear/recurrent attention (such as **Gated DeltaNet (`GDN`)**) with full softmax attention, streaming large recurrent state tensors through normal cacheable writes fills the shared last-level cache (`32 MB` MALL) with dirty lines that stall downstream attention and GEMV readers on write-back:
- Marking `GDN` state loads and stores **nontemporal** (cache-bypassing) saved `-2.46 +/- 0.40 ms/tok` (`9/9` pairs faster, bit-exact, `W-gdnnt-ab`, `W-gdnnt-gate`, `W-gdnnt1-flip-1115`).
- **Re-screen previously null preload levers after cleaning LLC:** Once nontemporal writes stopped evicting active weights, a previously null `MALL` preload lever flipped to `-2.62 +/- 0.49 ms/tok` (`8/9` pairs, `W-mallns-ab`).
- **Do not oversize single-user split-K tiles:** Enlarging `N = 1` split-K attention staging from `4` to `16` KV positions regressed `+0.93 +/- 0.19 ms/tok` (`0/9` pairs faster) by reducing workgroup parallelism and raising partial-reduction pressure (`W-n1tile`, `DEAD-19`).

---

## 3. Decision Flowchart / Table

```mermaid
flowchart TD
    A0["Attention or KV memory bottleneck"] --> A1{"Does FP16 KV fit target ctx + concurrency?"}
    A1 -->|"Yes"| F16["Keep FP16 KV; check N=1 split-K tile size (OPT-29) & LLC hygiene (OPT-28)"]
    A1 -->|"No"| A2["Evaluate turbo6 KV at >= 512 deep positions via verify_kld.py (OPT-26)"]
    A2 -->|"KLD Fails"| A3["Keep sensitive layers (first/last or K plane) at Q8_0/FP16"]
    A2 -->|"KLD Passes"| A4["Audit prefill & spec fast paths; decode KV once/visit w/ FP32 softmax (OPT-27)"]
    A4 --> A5["Benchmark B1 & B8 at 8K and 32K/65K (OPT-24)"]
    A5 -->|"Reader < 80 GB/s"| A6["Shrink CTA LDS for 16-wave occupancy & cut VALU/ds_bpermute (OPT-25)"]
```

| KV Format | Bytes / 128 Vals | Bits / Val | Codebook Symmetry | When to Use |
|---|---|---|---|---|
| `FP16` / `BF16` | `256 B` | `16.0` | Raw | Default whenever memory budget fits max context (`83%–95%` BW) |
| `Q8_0` | `136 B` | `8.5` | Linear | Sensitive first/last layers on dense/high-GQA models (`KV-dense-warning`) |
| `turbo6` | `98 B` | `6.125` | `64` symmetric (`c[63-i] = -c[i]`) | Primary long-context UMA codec after depth KLD validation (`OPT-26`) |
| `turbo5` | `82 B` | `5.125` | `32` sign-magnitude | Tight memory when `turbo6` overflows pool and KLD clears gate |
| `turbo4` | `66 B` | `4.125` | `16` symmetric | Extreme context capacity only; higher KLD cost on K plane (`KV-kbits`) |

---

## 4. What to Do (Atomic Rule Cards)

- **ID & Scope:** `OPT-24` · `[T1:UNIV | any, kv_codec]`
  - **Title:** Benchmark attention readers across both row counts (`B1` and `B8`) and multiple context depths
  - **Action:** Report attention efficiency (`%` of DRAM peak and `ms/round`) at both `B1` and `B8` across at least two context depths (e.g., `8K` and `32K/65K`); compressed-KV attention efficiency collapses with verify row count and depth-scaled instruction latency.
  - **Falsifier / Override (`wrong_if`):** Deployment never serves speculative verify (`B > 1`) and caps maximum context below `2K` tokens.
  - **Gate:** `scripts/ceiling_calc.py`
  - **Evidence:** `ATT-prof`, `ATT-ridge`, `ATT-others`, `W-t6reader-asm-1124`

- **ID & Scope:** `OPT-25` · `[T1:UNIV | any, kv_codec]`
  - **Title:** Price compressed-KV reader optimizations by instruction latency and LDS occupancy, not bytes alone
  - **Action:** When a Hadamard-rotated KV decode reader (`turbo4/5/6`) runs well below DRAM peak (`44–65 GB/s`), optimize LDS footprint per CTA to unlock full wave occupancy and cut VALU/permute instruction count rather than chasing byte alignment already at `100%` coalescing.
  - **Falsifier / Override (`wrong_if`):** Hardware counters show DRAM bus utilization `> 85%` and wave wait-any stalls `< 20%`.
  - **Gate:** `scripts/verify_ab.py`
  - **Evidence:** `ATT-bytes-ok`, `W-t6reader-asm-1124`, `W-w5gate-1128`, `DEAD-17`, `DEAD-18`

- **ID & Scope:** `OPT-26` · `[T1:UNIV | any, kv_codec]`
  - **Title:** Apply Hadamard-rotated scalar KV compression (`turbo6`) only after depth KLD validation and list all fast paths
  - **Action:** Validate rotated KV compression (`turbo6`: `98 B` per `128` values via WHT) over `>= 512` positions at served depth before enabling it on a new model family, prioritize K precision over V if asymmetric pools exist, and audit every prefill and speculative fast path that reads the KV cache so none silently fall back.
  - **Falsifier / Override (`wrong_if`):** FP16 KV fits comfortably inside the memory pool at maximum target context and concurrency.
  - **Gate:** `scripts/verify_kld.py`
  - **Evidence:** `KV-codec`, `KV-kbits`, `KV-dense-warning`, `W-t6-gaps-1124`, `N46`, `DEAD-20`, `DEAD-21`

- **ID & Scope:** `OPT-27` · `[T1:UNIV | any, kv_codec]`
  - **Title:** Decode compressed KV rows once per prefill visit with FP32 softmax state to preserve FP16 prefill speed
  - **Action:** Do not let compressed KV disable fast prefill attention; decode rotated KV blocks once per layer visit into the FP16 prefill kernel with FP32 softmax accumulation across multi-pass windows (`> 32K` keys) to match FP16 prefill within `2%–3.5%` bit-exact.
  - **Falsifier / Override (`wrong_if`):** Prefill always runs on short prompts (`< 1K` tokens) where KV read/write is `< 2%` of TTFT.
  - **Gate:** `scripts/verify_kld.py`
  - **Evidence:** `W-t6pf-gpu-1124`, `W-t6pf2-ab-1125`, `W-t6reader-gpu2-1124`

- **ID & Scope:** `OPT-28` · `[T1:UNIV | uma, dense_hybrid]`
  - **Title:** Clean last-level cache pollution from recurrent/SSM states with nontemporal writes before tuning preloads
  - **Action:** Use nontemporal (cache-bypassing) loads and stores for large streaming recurrent states (such as `GDN` state tensors) so dirty cache lines do not stall downstream attention and GEMV readers, and re-screen previously null preload levers after cache hygiene improves.
  - **Falsifier / Override (`wrong_if`):** Recurrent state fits entirely inside L2/LLC with high reuse across consecutive layer kernels without evicting active weights.
  - **Gate:** `scripts/verify_ab.py`
  - **Evidence:** `W-gdnnt-ab`, `W-gdnnt-gate`, `W-gdnnt1-flip-1115`, `W-mallns-ab`

- **ID & Scope:** `OPT-29` · `[T1:UNIV | uma, kv_codec]`
  - **Title:** Reject oversized single-user split-K KV tiles and avoid unvalidated per-plane slot mixing
  - **Action:** Keep split-K KV tile sizes balanced to saturate active GPU slots at `N = 1` rather than enlarging tiles blindly, and avoid mixed K/V bit-widths inside shared aligned slot pools where both planes pay the widest stride.
  - **Falsifier / Override (`wrong_if`):** Separate physical K and V pools with independent strides and `> 128K` context prove positive in ABBA.
  - **Gate:** `scripts/verify_ab.py`
  - **Evidence:** `W-n1tile`, `KV-mixed-planes`, `DEAD-19`, `DEAD-20`

---

## 5. What NOT to Do (Anti-Patterns & Dead Ends)

| Dead End ID | Attempted Lever | Measured Delta | Root Failure Mechanism | Revisit When |
|---|---|---|---|---|
| `DEAD-17` | Static cycle-model attention rewrite (`k95attn`) (`ATT-k95-miss`) | Predicted `1.2–1.6x`; measured `0.94–1.03x` | Static op-count model missed LDS latency (`106 -> 152` cycles) and `67%` wait-any stalls | Rewrite cuts CTA LDS footprint to unlock true `16`-wave WGP occupancy |
| `DEAD-18` | Attention reader v2 from peak-cycle projections (`ATT-reader-v2`) | Predicted `146–219 GB/s`; measured `35.5 GB/s` at `32K / B8` | Uncoordinated LDS/VALU hazards and low wave residency collapsed throughput | Stages are verified against serialized wave-wait counters and real LDS limits |
| `DEAD-19` | Larger split-K KV tile (`16` vs. `4`) at `N = 1` (`W-n1tile`) | Regressed `+0.93 ms/tok` (`0/9` pairs faster) | Larger tiles lowered active CTA parallelism and raised partial-reduction pressure | Context exceeds `128K` where CTAs remain `>>` resident slots |
| `DEAD-20` | Mixed `K6/V4` per-plane widths in aligned slot pool (`KV-mixed-planes`) | Saved `0 B` of KV memory while complicating readers | Aligned slot pools charge both K and V planes the widest physical stride | K and V reside in separate physical pools with decoupled strides |
| `DEAD-21` | Applying `turbo6` KV unguarded to small dense model (`KV-dense-warning`) | `Qwen2.5-0.5B` hit `KLD 0.572` (severe quality collapse) | Low head redundancy amplifies key quantization noise under 6-bit rotation | Depth KLD (`>= 512` positions) confirms `< 5e-4` or sensitive layers stay `Q8_0`/`FP16` |

---

## 6. What to Check (Executable Gates & Exit Criteria)

Validate KV codec footprint, depth KLD, and served multi-depth attention speed:

```bash
# 1. Price KV traffic at 32K and 65K for B1 and B8 (kv-read-rows-factor 1 vs 8)
python3 scripts/ceiling_calc.py \
  --dram-bw-gbs 256.0 --model-type dense --active-weight-gib 14.16 \
  --n-kv-layers 16 --n-kv-heads 4 --head-dim 256 --kv-codec turbo6 \
  --context 65536 --kv-read-rows-factor 1 --json

# 2. Gate turbo6 KV quality at deep context (>= 512 positions)
python3 scripts/verify_kld.py path/to/turbo6_depth_kld.json \
  --max-kld 0.0005 --min-top1 0.99 --min-positions 512 --json

# 3. Verify served ABBA gain for attention reader or nontemporal LLC change
python3 scripts/verify_ab.py path/to/attn_abba.json --drop-warmup 1 --min-pairs 9 --json
```

**Binary Pass/Fail Exit Criteria:**
- Depth KLD gate passes `scripts/verify_kld.py` across `>= 512` positions (`KLD < 5e-4`, `top-1 >= 99%`, zero `NaN`/`Inf`).
- Every prefill and speculative fast path is audited so compressed KV triggers zero silent slow-path fallbacks (`OPT-26`, `OPT-27`).
- Attention reader and LLC hygiene changes clear `scripts/verify_ab.py` at both `B1` and `B8` across `>= 2` depths.

---

## 7. Common Traps & Symptom Hooks

| Trap / Symptom | Root Mechanism | Cheapest Discriminating Probe | Triage Playbook |
|---|---|---|---|
| Prefill drops `2x` immediately after enabling `turbo6` | Compressed-KV flag silently disabled fast prefill attention | Audit prefill dispatch guard (`!kv_t6`) and run `4K` prefill ABBA (`OPT-27`) | [T2_prefill_or_ttft_slow.md](../playbooks/triage/T2_prefill_or_ttft_slow.md) |
| Compressed-KV decode reader stalls at `44–65 GB/s` | High CTA LDS footprint capping waves/WGP + `ds_bpermute` latency | Check compiled LDS bytes/CTA and wave wait-any stalls (`OPT-25`) | [T1_decode_below_ceiling.md](../playbooks/triage/T1_decode_below_ceiling.md) |
| Quality collapses on small dense model with `turbo6` | Unguarded 6-bit K rotation on low-redundancy attention heads | Run `scripts/verify_kld.py` at depth (`>= 512` pos); keep edge layers `Q8_0`/`FP16` | [T4_exactness_or_kld_fail.md](../playbooks/triage/T4_exactness_or_kld_fail.md) |
| Mixed `K6/V4` saves zero RAM in UMA preflight | Aligned slot pool bills both planes at widest stride | Inspect `scripts/check_uma_env.py --json` GTT/KV footprint (`OPT-29`) | [T5_oom_or_uma_thrash.md](../playbooks/triage/T5_oom_or_uma_thrash.md) |
