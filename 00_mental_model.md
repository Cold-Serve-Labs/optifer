---
doc_id: optifer-mental-model
tier: T1:UNIV
scope: [any, uma]
last_verified: 2026-12-08
---

# Optifer v2 — Mental Model: Six Unifying Physical Laws & Scope Legend

Local LLM inference optimizations look like a bag of hardware-specific tricks until you strip away engine flags and trace the underlying physics. Every universal rule in `core/01..08` (`OPT-01`..`OPT-46`) and hardware diff in `hardware/` (`OPT-47`..`OPT-56`) descends from **six unifying physical laws (`Law 1`–`Law 6`)** governed by a strict **4-tier quarantine contract**.

**Namespace Legend (Zero Collisions):**
- **`Law 1`–`Law 6`:** The six unifying local-inference physical laws below (`00_mental_model.md`).
- **`Scope Tier T1`–`T4`:** Epistemic durability tiers (`T1:UNIV` universal physics in `core/`, `T2:HW_DIFF` silicon deltas in `hardware/`, `T3:ENGINE` expiring driver/engine errata in `ops/`, `T4:CASE_STUDY` dated dossiers in `case_studies/`).
- **`DB Layer L0`–`L3`:** SQLite FTS5 knowledge-base layers queried by `python3 scripts/optifer.py search --level`: `L3` mental model & root skills, `L2` core/hardware chapters & playbooks, `L1` machine-readable SSOT (`rules.yaml`, `facts.jsonl`, `dead_ends.jsonl`, `gates.yaml`), `L0` raw case studies & ops errata.
- **`Symptom Triage T1`–`T6`:** Recursive diagnostic loops in `playbooks/triage/` (`T1` decode slow, `T2` prefill/TTFT slow, `T3` spec decode regression, `T4` exactness/KLD fail, `T5` OOM/UMA thrash, `T6` thermal cliff/fan pumping/CPU spinner).

---

## 1. The Six Unifying Laws (`Law 1`–`Law 6`)

### Law 1 — Roofline & Bottleneck Separation
Every inference kernel is bounded by one of three physical ceilings — **memory bandwidth** (bytes moved per step), **compute throughput** (matrix or vector ops per cycle), or **launch/latency overhead** (microseconds of dispatch, fence, or memory-wait stall) — and optimizing the wrong ceiling yields zero or negative end-to-end gain.
- Memory-bound single-user decode (batch `1..8`) is governed by active weight bytes, KV-cache bytes, and realized DRAM bandwidth (`OPT-01`, `OPT-18`, `OPT-21`).
- Compute-bound prompt prefill (`M >= 16`) is governed by matrix-unit throughput (FP16/BF16/INT4), register pressure, and non-matmul stage shares that grow after each matmul win (`OPT-04`, `OPT-36`, `OPT-37`).
- Compressed-KV attention and small-tensor decode often sit on neither the DRAM ceiling nor the FLOP ceiling: they stall on local-memory latency, wave wait-any cycles, or scalar-cache misses (`OPT-20`, `OPT-24`, `OPT-25`).

### Law 2 — Named Denominator & Causal Attribution
A percentage of peak or speedup is meaningless without its **exact arithmetic denominator, hardware power domain, and uncontaminated paired baseline**.
- Always derive paper DRAM peak from `bus_width_bytes * transfer_rate_GTs`, verify with a tuned zero-math pure-read twin (`>= 95%` of paper), and name whether a percentage uses paper peak or measured pure-read — never a rounded 99% line or naive read loop (`OPT-01`, `OPT-02`, `DEAD-05`, `DEAD-06`).
- Score deployable changes only via fresh-process interleaved `ABBA` (or `ctl-cand-ctl`) runs with warm-up pair 1 dropped (`>= 9` scored pairs, 95% paired t-CI excluding zero, `|d|/SE >= 2.0`), full env/binary parity audits, and direct first-vs-last end-to-end measurement (`OPT-06`, `OPT-07`, `OPT-08`).
- Reject `n = 0` or non-finite telemetry as tool failures, run n-gram shingle loop checks on outputs, and match benchmark suite to question class — never evaluate chat speculative drafters on raw WikiText (`OPT-10`, `OPT-11`, `DEAD-39`).

### Law 3 — Launch-Geometry Fill & Occupancy Cliffs
A kernel's inner loop cannot outrun its **grid quantization (last-round fill)** or **register/shared-memory residency cliffs**.
- Before touching inner-loop prefetch or unrolling, compute `rounds = N_workgroups / resident_slots` and `last_round_fill = rounds / ceil(rounds)`: a `3.4`-round launch caps a memory-bound kernel near `85%` regardless of arithmetic tuning (`OPT-03`, `OPT-17`).
- Unrolling or fusing stages with mismatched register budgets collapses wave residency (VGPR spills or LDS-capped WGP slots) and regresses latency by `20%–34%` (`OPT-20`, `DEAD-12`, `DEAD-15`).
- Fixing load-stream coalescing first via bit-exact load-time weight repacking (`SN`, zero extra bytes) lifts quantized GEMV bandwidth from `~150 GB/s` into `210–232 GB/s` (`OPT-18`).

### Law 4 — Exactness-by-Default & Fail-Closed KLD Gates
Speedups that preserve bit-identical greedy trajectories ship enabled by default; **any lever that alters logits or token IDs stays opt-in behind an explicit fast-mode flag** gated by strict distribution checks.
- Every non-bit-exact optimization empirically clusters near `KLD ~ 1e-3`; gating at `KL(ref || cand) < 5e-4` and `top-1 >= 99%` over `>= 224` positions (and `>= 512` at deep context for KV codecs) enforces "bit-exact or explicit opt-in" (`OPT-12`, `OPT-13`).
- Replace major GPU compute paths against a **float64 CPU reference** (`KL(fp64_ref || new) <= KL(fp64_ref || old) + 2 SE`), never two GPU paths alone at a fixed threshold (`OPT-14`).
- Audit width-keyed dispatch tables (`B1..B8`) for batch invariance and test signed-zero (`-0.0`) / FP16 FMA contraction tails explicitly (`OPT-15`, `OPT-16`).

### Law 5 — Single-Bus Conservation (Unified Memory & Speculative Verify)
On a single-bus system (and especially unified-memory APUs/SoCs), **all DRAM readers share one finite wire**: side-stream bandwidth overlap is zero-sum, speculative verify pays the full union of active bytes, and host allocations bypass standard process cgroups.
- Overlapping two DRAM-bound kernels on side streams merely shifts memory contention while adding cross-stream fence overhead (`OPT-22`, `DEAD-11`).
- Speculative decoding pays `drafter_forward + target_weights + 2x LM_head + MoE_expert_union(B) + B_rows * KV_attention` on one wire; short-prompt wins frequently invert at `16K–32K` context or on MoE without fused N-row verify kernels (`OPT-30`, `OPT-31`, `OPT-32`, `DEAD-27`, `DEAD-28`).
- Unified-memory residency must be gated by the empirical formula (`filesize * 1.05 + buffers + drafter + ctx * kv_bytes_per_token`) against the real GPU/GTT pool (`abort < 0.5 GiB MemAvailable`), never Linux cgroups alone (`OPT-41`, `DEAD-36`).

### Law 6 — Shared-TDP Energy, Non-ECC Thermal Cliffs & Host Hygiene
On shared-TDP unified-memory laptops and compact boxes, **CPU spin-waits steal GPU watts, excess socket PPT cooks bandwidth-bound silicon without adding tok/s, and non-ECC memory flips bits near Tjmax**.
- Enforce a hard `95 C` thermal abort (caution `90 C`) and forbid global undervolting on non-ECC unified-memory silicon where `96 C` single-bit virtual-address hardware flips cause silent corruption (`OPT-42`, `DEAD-02`).
- Run sustained UMA decode on `Quiet`/`Balanced` with `auto` GPU SCLK rather than `Performance` or manual SCLK pins, and flatten stock fan curves into a mid-PWM plateau (`55%` across `55–82 C`, `100%` wall at `88 C`) to cut both acoustic pumping and silicon leakage (`OPT-43`, `OPT-44`, `DEAD-01`, `DEAD-03`).
- Enable blocking host synchronization (`hipDeviceScheduleBlockingSync`) so spinning CPU cores return shared TDP to the GPU, tear down idle servers holding open GPU queues, and prevent stdio exit deadlocks and NVMe APST wake stalls (`OPT-45`, `OPT-46`, `DEAD-37`, `DEAD-38`).

---

## 2. Controlled Scope & Quarantine Legend

| Tier | Directory | Normative? | Contract |
|---|---|---|---|
| **`T1:UNIV`** | `core/01..08` | Yes | Universal inference physics (`OPT-01`..`OPT-46`). Scoped empirical examples link to `reference/facts.jsonl`; zero version-pinned flags or lab diaries. |
| **`T2:HW_DIFF`** | `hardware/*.md` | Yes (scoped) | Silicon deltas (`OPT-47`..`OPT-56`) for `amd_rdna35_uma`, `apple_metal_uma`, `nvidia_cuda`, and `intel_xpu`. |
| **`T3:ENGINE`** | `ops/*.md` | Advisory | Version-pinned driver/engine errata carrying `versions:` and `reverify_by: YYYY-MM-DD`. |
| **`T4:CASE_STUDY`** | `case_studies/*.md` | No | Dated empirical dossiers providing end-to-end provenance; never cited as universal law. |

---

## 3. Quick Navigation Map

| Engineering Need | Destination | CLI / Executable Gate |
|---|---|---|
| Measure ceilings, cache knees & launch fill (`OPT-01..05`) | [core/01_hardware_ceilings.md](core/01_hardware_ceilings.md) | `python3 scripts/ceiling_calc.py --help` |
| Design paired ABBA & quiet-box trials (`OPT-06..11`) | [core/02_measurement_and_ab.md](core/02_measurement_and_ab.md) | `python3 scripts/verify_ab.py <run.json>` |
| Gate exactness, batch invariance & KLD (`OPT-12..16`) | [core/03_exactness_and_kld_gates.md](core/03_exactness_and_kld_gates.md) | `python3 scripts/verify_kld.py <report.json>` |
| Tune memory-bound decode GEMV & quants (`OPT-17..23`) | [core/04_memory_bound_decode.md](core/04_memory_bound_decode.md) | `python3 scripts/ceiling_calc.py --n-workgroups ...` |
| Optimize attention, rotated KV (`turbo6`) & LLC (`OPT-24..29`) | [core/05_attention_and_kv_codecs.md](core/05_attention_and_kv_codecs.md) | `python3 scripts/verify_kld.py <kv_report.json>` |
| Price single-bus speculative decoding (`OPT-30..35`) | [core/06_speculative_decoding.md](core/06_speculative_decoding.md) | `python3 scripts/ceiling_calc.py --draft-tokens ...` |
| Optimize compute-bound prefill & NPU split (`OPT-36..40`) | [core/07_compute_bound_prefill.md](core/07_compute_bound_prefill.md) | `python3 scripts/verify_ab.py <prefill_abba.json>` |
| Size UMA RAM, thermals, fans & host loop (`OPT-41..46`) | [core/08_serving_energy_and_thermals.md](core/08_serving_energy_and_thermals.md) | `python3 scripts/check_uma_env.py --model-gib ...` |
| Silicon-specific deltas (`OPT-47..56`) | [hardware/amd_rdna35_uma.md](hardware/amd_rdna35_uma.md) · [hardware/apple_silicon_uma.md](hardware/apple_silicon_uma.md) · [hardware/discrete_nvidia_cuda.md](hardware/discrete_nvidia_cuda.md) · [hardware/intel_arc_xpu.md](hardware/intel_arc_xpu.md) | `python3 scripts/optifer.py search "<q>" --tier T2:HW_DIFF` |
| Recursive symptom triage (`T1`..`T6`) | [playbooks/triage/00_master_triage_loop.md](playbooks/triage/00_master_triage_loop.md) | `python3 scripts/optifer.py triage --symptom <T1..T6>` |
| Standard-first terms & verified sources | [reference/glossary.md](reference/glossary.md) · [reference/bibliography.md](reference/bibliography.md) | `python3 scripts/optifer.py get <ID>` |
