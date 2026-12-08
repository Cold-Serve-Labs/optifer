---
doc_id: hw-intel-arc-xpu
tier: T2:HW_DIFF
scope: [uma, intel_xpu, kv_codec, spec_decode]
last_verified: 2026-12-08
---

# Hardware Diff — Intel Arc XPU & Integrated GPUs (Boundary Diff)

## 1. Crux & Routing

**Engineering question:** How do Optifer's universal rooflines, paired `ctl-cand-ctl` / ABBA statistics, DRM `fdinfo` shared-memory accounting, and fail-closed exactness/KLD/shingle gates pair with Intel Arc integrated and discrete XPU systems without duplicating flag-level XPU serving guides?

- **Read when:** Benchmarking or serving quantized LLMs, compressed KV caches, or speculative decoding on Intel Arc integrated GPUs (e.g., Arc B390 iGPU sharing system LPDDR5X) or discrete Intel Arc XPU cards (e.g., Arc Pro B70) on Linux.
- **Skip / Delegate when:** Performing iterative engine flag hill-climbing on `vLLM`, `SGLang`, `llama.cpp`, or `ExLlama` for Intel Arc B390/B70 — use [`sybil-solutions/inference-optimisation-skill`](https://github.com/sybil-solutions/inference-optimisation-skill) (which owns Intel Arc B390/B70 flag-level serving sweeps, `mem.sh` DRM `fdinfo` dedup, and `queue.sh` `ctl-cand-ctl` sandboxes) and pair it with Optifer's fail-closed exactness/KLD and roofline gates below.
- **Normative rule scope:** `OPT-55`, `OPT-56` (1:1 with [rules.yaml](../reference/rules.yaml)).

---

## 2. Mental Model & Invariants

Intel Arc spans both **unified-memory integrated GPUs** (Arc B390 iGPU sharing host DRAM and laptop/mini-PC package TDP) and **discrete XPU cards** (Arc Pro B70 with local VRAM over PCIe). Four concrete boundary invariants govern how Optifer complements [`sybil-solutions/inference-optimisation-skill`](https://github.com/sybil-solutions/inference-optimisation-skill) on Intel XPU:

1. **Unified-memory iGPUs share the Linux DRM/cgroup blind spot (`RAM-cgroup`, `OPT-55`):**
   - Just as AMD `gfx1151` GTT allocations bypass Linux cgroup `memory.max` (`DEAD-36`), Intel Arc iGPU shared-memory buffers are invisible to standard process RSS and cgroup memory limits, and naive `fdinfo` summation double-counts shared GEM/DMA-BUF handles across file descriptors.
   - Accurate shared-memory residency accounting requires deduplicating unique DRM buffer objects via `/proc/<pid>/fdinfo/*` (the pattern battle-tested on Intel Arc B390 in `sybil-solutions/inference-optimisation-skill`) alongside `/proc/meminfo` `MemAvailable >= 0.5 GiB` enforcement (`scripts/check_uma_env.py`).
2. **Paired `ctl-cand-ctl` / ABBA sandwiching with warm-up drop (`METHOD-abba`, `PEAK-paper`, `OPT-55`):**
   - Laptop and compact Intel Arc iGPUs experience the same cold-start ramp (warm-up pair 1 overhead, `DEAD-07`) and shared-TDP thermal drift as AMD APUs.
   - Anchor every throughput result to a named memory-bus ceiling (`PEAK-paper` + tuned pure-read probe) and evaluate every flag or kernel change in interleaved `ctl-cand-ctl` or ABBA pairs with warm-up pair 1 dropped, AC-power guard active, and `abs(d)/SE >= 2.0` (`scripts/verify_ab.py`).
3. **Throughput speedups are incomplete without fail-closed exactness, KLD, and shingle-loop gates (`SD-kld-cluster`, `N41`, `OPT-56`):**
   - Flag-level server sweeps (KV cache quantization, speculative draft flags, fast-math backend flags) can silently degrade output distributions or trigger degenerate repetition loops that artificially inflate measured `tok/s`.
   - Optifer closes that gap by pairing any Intel XPU flag or kernel win with:
     - **Shingle n-gram repetition-loop detection** (`verify_ab.py`, `max_shingle_repeat_ratio <= 0.25`) so degenerate loops never pass as fast arms.
     - **Fail-closed KLD and top-1 exactness gate** (`verify_kld.py`, `KL(ref || cand) < 5e-4`, `top-1 >= 99%` over `>= 224` positions, zero NaN/Inf tolerance, self-control `== 0.0` per `N41`) plus `B1..B8` batch-invariance verification.
4. **Clear division of labor with peer repositories:**
   - Use [`sybil-solutions/inference-optimisation-skill`](https://github.com/sybil-solutions/inference-optimisation-skill) for Intel Arc B390/B70 serving flags, SYCL/IPEX/llama.cpp engine recipes, and `flock` bench queuing; use Optifer for roofline ceiling math (`ceiling_calc.py`), below-the-flag decode/KV/spec-decode physics (`core/04..06`), and fail-closed ABBA + KLD release gates (`verify_ab.py`, `verify_kld.py`).

---

## 3. Decision Flowchart / Table

| Hardware Variant & Task | Primary Tooling Split | Required Optifer Check | Escalate / Delegate |
|---|---|---|---|
| **Intel Arc iGPU (UMA, e.g., B390)** — memory budgeting & OOM prevention | Deduplicated DRM `fdinfo` residency + `scripts/check_uma_env.py` | Confirm unique DRM residency + `MemAvailable >= 0.5 GiB`; never trust cgroup `memory.max` (`OPT-55`) | Use `sybil`'s `mem.sh` for Intel-specific `fdinfo` handle dedup |
| **Intel Arc iGPU or Discrete XPU (e.g., B70)** — engine flag tuning | Delegate flag sweep to [`sybil-solutions/inference-optimisation-skill`](https://github.com/sybil-solutions/inference-optimisation-skill) | Gate candidate vs control with `verify_ab.py` (`ctl-cand-ctl` / ABBA + shingle check) and `verify_kld.py` (`OPT-55`, `OPT-56`) | Escalate below-the-flag only after flag ceiling stalls `< 80%` of measured pure-read BW |
| **Quantized KV or speculative decoding on Intel XPU** | Measure ceiling via `ceiling_calc.py`, then validate quality & acceptance | Run `verify_kld.py` (`KLD < 5e-4`, `top-1 >= 99%`, `>= 224` pos; `>= 512` at depth) + multi-class chat suite (`OPT-56`) | Keep any lossy lever opt-in (`OPT-12`); never ship on short-prompt `tok/s` alone |
| **Intel Arc discrete XPU (local VRAM)** — memory isolation check | Compare device VRAM telemetry against process allocations | If device telemetry matches process allocations exactly, discrete VRAM bounds replace UMA `fdinfo` heuristics (`OPT-55` `wrong_if`) | Check PCIe spill if model exceeds local VRAM |

---

## 4. What to Do (Atomic Rule Cards)

### `OPT-55` — Use DRM `fdinfo` deduplicated residency accounting and `ctl-cand-ctl` ABBA on Intel Arc XPU/iGPU
- **Tier / Scope:** `T2:HW_DIFF` · `[uma, intel_xpu]`
- **Rule:** On Intel Arc integrated and discrete XPU systems, apply Optifer's ceiling probe, `ctl-cand-ctl` warm-up-dropped A/B, and DRM `fdinfo` unique-buffer residency accounting to prevent hidden shared-memory overcommit, delegating engine flag sweeps to flag-level serving skills.
- **Wrong if:** Discrete Intel XPU with isolated local VRAM shows exact agreement between device telemetry and process allocations.
- **Evidence:** `PEAK-paper`, `METHOD-abba`, `RAM-cgroup`
- **Gate:** [scripts/check_uma_env.py](../scripts/check_uma_env.py)

### `OPT-56` — Enforce Optifer exactness, KLD, and shingle-loop gates on Intel XPU quantized and speculative runs
- **Tier / Scope:** `T2:HW_DIFF` · `[intel_xpu, kv_codec, spec_decode]`
- **Rule:** Pair any Intel XPU flag or kernel optimization with Optifer's fail-closed exactness/KLD gate (`< 5e-4`, `top-1 >= 99%`) and shingle repetition-loop detector before accepting throughput gains on quantized weights, compressed KV, or speculative decoding.
- **Wrong if:** Change is verified bit-identical to the reference path across all served prompt lengths and widths.
- **Evidence:** `SD-kld-cluster`, `N41`, `METHOD-abba`
- **Gate:** [scripts/verify_kld.py](../scripts/verify_kld.py)

---

## 5. What NOT to Do (Anti-Patterns & Dead Ends)

| Dead End | Anti-Pattern on Intel Arc XPU / iGPU | Consequence | Why It Fails | Revisit When |
|---|---|---|---|---|
| `DEAD-07` | Scoring `ctl-cand-ctl` or ABBA arms without dropping warm-up position 1 | Phantom double-digit speedups from cold JIT/page-fault startup | Position 1 pays one-time shader compile, page faults, and clock ramp | Always drop warm-up pair 1 (`--drop-warmup 1`) |
| `DEAD-08` | Running flag sweeps without diffing full env/binary state between arms | Causal misattribution (`+14%` to `+27%` phantom wins) | Inherited SYCL/OneAPI env variables silently alter kernel paths | Audit full binary hash, CLI flags, and env diff before scoring |
| `DEAD-36` | Using Linux cgroup `memory.max` or naive RSS to cap Intel iGPU shared memory | Silent shared-memory overcommit and host OOM/swap thrash (`RAM-cgroup`) | DRM/GEM device-pooled memory is omitted from standard cgroup caps | Use deduplicated DRM `fdinfo` residency + `MemAvailable >= 0.5 GiB` |
| `DEAD-39` | Judging speculative decoding on Intel XPU using WikiText continuation or repeated prompts | Misleading acceptance and throughput claims | Chat drafters match chat distributions, and repeated prompts bypass realistic rejection | Use multi-category chat suites (`>= 5` prompts × `3` reps) plus long-context depth checks |

---

## 6. What to Check (Executable Gates & Exit Criteria)

```bash
# 1. Read-only Linux UMA/DRM preflight (MemAvailable >= 0.5 GiB, DRM residency, thermals, spinners)
python3 scripts/check_uma_env.py --model-gib 14.1 --kv-gib 2.0 --json

# 2. Anchor Intel Arc bandwidth ceiling against bus arithmetic & measured pure-read probe
python3 scripts/ceiling_calc.py --dram-bw-gbs 136.0 --model-type dense --active-weight-gib 8.5 --json

# 3. Analyze ctl-cand-ctl / ABBA runs with warm-up drop + automated 5-gram shingle loop detection
python3 scripts/verify_ab.py xpu_ab_run.json --drop-warmup 1 --min-pairs 9 --min-d-over-se 2.0 --json

# 4. Fail-closed KLD (< 5e-4), top-1 (>= 99%), and self-control (0.0) exactness verification
python3 scripts/verify_kld.py xpu_kld_report.json --max-kld 0.0005 --min-top1 0.99 --min-positions 224 --json
```

**Binary exit criteria (from [gates.yaml](../reference/gates.yaml)):**
- `uma_thermal_memory_gate`: deduplicated DRM residency + host usage leaves `MemAvailable >= 0.5 GiB`, zero kernel GPU faults (`klog == 0`), die temperature `< 90.0 C` caution (`< 95.0 C` abort).
- `ab_gate`: `>= 9` scored pairs after warm-up drop, `abs(d)/SE >= 2.0`, 95% t-CI excludes `0`, `max_shingle_repeat_ratio <= 0.25`.
- `kld_gate`: bit-identical (`max_abs_diff == 0.0`) for default mode, or `mean_kld < 5e-4` and `top-1 >= 99%` over `>= 224` positions for opt-in lossy modes, with zero NaN/Inf tolerance.

---

## 7. Common Traps & Symptom Hooks

| Observed Symptom on Intel Arc XPU / iGPU | Likely Hardware-Diff Trap | First Triage Playbook | Primary Rules |
|---|---|---|---|
| iGPU server hits sudden OOM / swap freeze while `top` RSS looks small | Unaccounted or double-counted DRM shared buffers (`RAM-cgroup`) | `playbooks/triage/T5_oom_or_uma_thrash.md` | `OPT-41`, `OPT-55` |
| Flag sweep reports huge `tok/s` jump, but replies repeat phrases endlessly | Degenerate repetition loop inflating decode speed — caught by shingle gate | `playbooks/triage/T4_exactness_or_kld_fail.md` | `OPT-10`, `OPT-56` |
| Candidate wins on first run only, then vanishes on repeat | Cold shader-compile / warm-up position 1 not dropped (`DEAD-07`) or AC/thermal drift | `playbooks/triage/T1_decode_below_ceiling.md` | `OPT-06`, `OPT-55` |
| Quantized KV or speculative flag passes short tests but degrades answers | Unchecked distribution drift exceeding `5e-4` KLD wall (`SD-kld-cluster`) | `playbooks/triage/T4_exactness_or_kld_fail.md` | `OPT-13`, `OPT-56` |
| Flag tweaks plateau well below measured pure-read DRAM ceiling | Reached the flag boundary (`sybil` scope) — drop below flags to kernel geometry (`core/04`) | `playbooks/triage/T1_decode_below_ceiling.md` | `OPT-02`, `OPT-17`, `OPT-55` |
