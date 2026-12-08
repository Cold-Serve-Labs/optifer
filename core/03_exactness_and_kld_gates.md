---
doc_id: core-03-exactness-and-kld-gates
tier: T1:UNIV
scope: [any, kv_codec, spec_decode]
last_verified: 2026-12-08
---

# Core 03 — Exactness-by-Default, Batch Invariance & Fail-Closed KLD Gates

## 1. Crux & Routing
- **Crux:** Keep default local serving bit-exact, separate distribution-altering optimizations behind explicit opt-in flags, and verify rounding, batch invariance, signed-zero edges, and KLD against a float64 reference without false rejections.
- **Read when:** Shipping any new decode/prefill kernel, quantized format, rotated KV codec, speculative verify width, or cross-backend port (CUDA <-> HIP <-> Metal).
- **Skip when:** Profiling read-only hardware ceilings or thermal/fan curves with identical unmodified inference binaries (jump to [core/01_hardware_ceilings.md](01_hardware_ceilings.md) or [core/08_serving_energy_and_thermals.md](08_serving_energy_and_thermals.md)).
- **Rule IDs:** `OPT-12` .. `OPT-16`

---

## 2. Mental Model & Invariants

Fast wrong inference is worthless — and subtle floating-point drift compounds across long contexts and greedy decoding trajectories. Optifer enforces a strict **four-rung shipping ladder**:

1. **Rung 1 — Pure permutation / reorder-exact:** Proved bitwise identical (`memcmp == 0`) against the reference path (e.g., 32-row load-time weight interleaving `W-interleave`, fused packed gate+up `N85`). **Ships ON by default.**
2. **Rung 2 — New arithmetic path, bitwise equal by test:** Matches reference greedy tokens and logit dump hashes across `>= 9` runs (or passes the paired float64 CPU reference gate below). **Ships ON by default.**
3. **Rung 3 — Non-bit-exact, clears strict KLD gate:** `KL(ref || cand) < 5e-4` AND `top-1 >= 99%` across `>= 224` positions (and `>= 512` at deep context for KV codecs), zero `NaN`/`Inf`.
4. **Rung 4 — Fails strict KLD gate or alters greedy IDs:** **Never default.** Must live behind an explicit opt-in `--speed-mode fast` flag that prints measured KLD and top-1 delta at startup (`SD-fastmode`).

### 2.1 The `1e-3` KLD Wall & Exact Contract Scope
Empirically, nearly every non-bit-exact optimization — altered accumulation order (`N40`, `DEAD-16`), chunked recurrent scan (`GDN-chunk`), width-6 speculative verify (`N80`), or alternative attention readers — clusters around **`KLD ~ 6e-4` to `1.5e-3`** with `top-1` in `96.9%–99.6%` (`SD-kld-cluster`). Because the harness self-control reads `0.0` (`N41`), a `< 5e-4` / `>= 99%` bar acts in practice as a clean **"bit-exact or explicit opt-in"** gate.

Always state **which exactness contract** holds (`SD-exact-scope`):
- **Run-to-run reference reproducibility:** Temp-0 text and logit dumps repeat identically across `>= 9` runs and match the served reference configuration.
- **Autoregressive-vs-speculative identity:** Greedy output under `B`-row speculative verify equals isolated `B = 1` autoregressive decode bit-for-bit. Never imply the second when only the first was tested.

### 2.2 Float64 CPU Reference Gate (Rounding-Improvement Protection)
When replacing a major GPU compute path (such as replacing a library GEMM with a custom WMMA prefill kernel), comparing `KL(old_gpu || new_gpu)` against a fixed `5e-4` threshold can falsely reject a kernel whose accumulation is actually **more accurate** than the legacy GPU path.

Instead, evaluate both GPU paths against a common **float64 CPU reference** (`W-kldsrc-1123`, `W-kld-region2-1124`, `METHOD-kld-paired`):

$$\Delta_i = \mathrm{KL}(p_{\text{fp64},i} \parallel p_{\text{new},i}) - \mathrm{KL}(p_{\text{fp64},i} \parallel p_{\text{old},i})$$

Require paired mean delta `mean(Delta) <= 2 * SE` (or upper 95% block-bootstrap CI `<= 10%` of `KL(fp64 || old)` over `n = 1024` tokens, because a single outlier token at `n = 256` can dominate cell averages). On real prefill replacements, two GPU paths drifted above `5e-4` from each other while the new path sat `-0.75` to `-1.10 SE` *closer* to the float64 reference (`W-kld-region2-1124`).

### 2.3 Width-Independent Batch Invariance (`B1..B8`)
When speculative verify output differs between draft width `6` and draft width `7` (or `B1` vs. `B8`), the root cause is rarely floating-point arithmetic inside a row — it is **width-keyed kernel selection** (`SD-b7`). In an audit of 19 verify-path sites, 11 were width-keyed, led by per-width GEMV geometry lookup tables and split-K attention plans derived from the last row index, whereas activation quantizers, padded attention merges (`max = -inf`, `sum = 0`), norms, and argmax were already bitwise width-invariant (`SD-binv-not-arith`).

**Invariant:** Resolve every kernel geometry choice and split plan at the fixed maximum verify width (invariant across `B1..B8`), then launch for the active width (`SD-fix-status`), gating on `max_abs_logit_diff == 0.0` across widths (`gates.yaml` -> `kld_gate`).

### 2.4 Signed-Zero (`-0.0`) & FP16 Contraction ISA Traps
Even IEEE-754 compliant source code without `-ffast-math` can silently lose bit-exactness across compilers, control-flow shapes, or GPU backends:
- **Runtime-branch contraction drift:** Wrapping a fused FP16 output tail inside a runtime `if (out16)` prevented compiler folding into single-rounding `v_fma_mixlo/hi_f16`, falling back to two-rounding `fmul` + `v_cvt_f16_f32` and introducing `1 ULP` diffs at exact FP16 ties (`W-f16mix-block-1124`). Keep basic-block shapes identical via compile-time dispatch (`if constexpr`).
- **Signed-zero (`-0.0`) loss in FP8/FP16 unpacking:** Unpacking FP8 E4M3FN byte `0x80` (`-0.0`) through `f2h(a * scale)` folded into `v_fma_mix_f16(a, scale, +0.0)`, where `-0.0 + (+0.0) = +0.0` destroyed the sign bit (`0x0000` instead of `0x8000`, `W-fp8negzero-1125`).
- **Rounding-carry exponent bug:** A buggy float-to-half helper that ORed the rounding carry into the exponent silently halved `~1 in 4096` values, including KV block norms (`KV-carrybug`). Always run exhaustive unit tests covering `-0.0`, subnormals, and exact half-way rounding ties.

---

## 3. Decision Flowchart / Table

```mermaid
flowchart TD
    C["Candidate kernel / codec / runtime change"] --> B1{"Bitwise identical to ref (memcmp == 0)?"}
    B1 -->|"Yes"| SHIP["PASS: Eligible for default serving"]
    B1 -->|"No"| B2{"Replaces major GPU compute path?"}
    B2 -->|"Yes"| F64["Gate vs FP64 CPU ref: mean(KL_new - KL_old) <= 2 SE"]
    F64 -->|"Pass"| SHIP
    F64 -->|"Fail"| OPTIN["Opt-in fast mode only (print KLD + top-1)"]
    B2 -->|"No"| K1{"KL < 5e-4 AND top-1 >= 99% (n>=224, depth)?"}
    K1 -->|"Yes"| C2{"Zero NaN/Inf & batch-invariant B1..B8?"}
    C2 -->|"Yes"| OPTIN2["Conditional pass (opt-in if greedy IDs move)"]
    C2 -->|"No"| FAIL["FAIL: Fix dispatch/NaN before shipping"]
    K1 -->|"No"| OPTIN
```

| Change Class | Required Reference | Mandatory Pass Predicate | Default Allowed? |
|---|---|---|---|
| Pure layout repack (`SN`) or reorder | Existing GPU path | `memcmp == 0`, identical logit hash (`OPT-12`) | Yes |
| New prefill/decode GPU compute path | Float64 CPU reference | `KL(fp64, new) <= KL(fp64, old) + 2 SE`, zero `NaN`/`Inf` (`OPT-14`) | Yes (if paired gate passes) |
| Rotated KV codec (`turbo6`) | FP16 KV reference at depth | `KL < 5e-4` & `top-1 >= 99%` across `>= 512` deep positions (`OPT-13`, `OPT-26`) | Opt-in or explicitly documented |
| Speculative verify width change | Fixed max-width reference | `max_abs_logit_diff == 0.0` across `B1..B8` (`OPT-15`) | Only if batch-invariant |
| Lossy fast preset / non-exact lookup | Served exact default | Explicit `--speed-mode fast` + startup KLD/top-1 banner (`OPT-12`) | **No (never default)** |

---

## 4. What to Do (Atomic Rule Cards)

- **ID & Scope:** `OPT-12` · `[T1:UNIV | any]`
  - **Title:** Keep default serving bit-exact and isolate lossy speed levers behind explicit opt-in flags
  - **Action:** Ship only bitwise-reproducible or permutation-identical optimizations enabled by default; any lever that alters logits or greedy token IDs must stay opt-in behind an explicit fast-mode flag that prints its measured KLD and top-1 delta at startup.
  - **Falsifier / Override (`wrong_if`):** The user explicitly opts into a documented lossy fast preset and accepts the printed KLD/task-accuracy trade-off.
  - **Gate:** `scripts/verify_kld.py`
  - **Evidence:** `SD-exact-scope`, `SD-fastmode`, `N85`, `DEAD-16`

- **ID & Scope:** `OPT-13` · `[T1:UNIV | any, kv_codec]`
  - **Title:** Enforce KLD `< 5e-4` and top-1 `>= 99%` across `>= 224` positions and depth with zero NaN tolerance
  - **Action:** Gate non-bit-exact candidates against `KL(ref || cand) < 5e-4` and `top-1` agreement `>= 99%` over at least `224` positions (and `>= 512` positions at deep context for KV codecs), failing closed on any `NaN`/`Inf` or `n = 0` input.
  - **Falsifier / Override (`wrong_if`):** Evaluating intentional distribution-shifting methods (such as contrastive decoding) where task benchmark accuracy replaces KL similarity.
  - **Gate:** `scripts/verify_kld.py`
  - **Evidence:** `SD-kld-cluster`, `N40`, `N41`, `W-qual-kld3-1124`

- **ID & Scope:** `OPT-14` · `[T1:UNIV | any]`
  - **Title:** Gate new GPU compute paths against a float64 CPU reference rather than two GPU paths alone
  - **Action:** When replacing a major GPU compute path (such as prefill GEMM), measure `KL(fp64_ref || new_gpu) <= KL(fp64_ref || old_gpu) + 2 SE` rather than gating new GPU vs. old GPU at a fixed `5e-4` threshold, so rounding improvements are not falsely rejected.
  - **Falsifier / Override (`wrong_if`):** Candidate and baseline execute strictly identical arithmetic operations and only permute memory layout (where `memcmp == 0` suffices).
  - **Gate:** `scripts/verify_kld.py`
  - **Evidence:** `W-kldsrc-1123`, `W-kld-region2-1124`, `METHOD-kld-paired`

- **ID & Scope:** `OPT-15` · `[T1:UNIV | any, spec_decode]`
  - **Title:** Preserve width-independent batch invariance by keeping kernel selection invariant across `B1..B8`
  - **Action:** Audit every dispatch table and split-K reduction plan across batch widths `B1`, `B4`, and `B8` so kernel geometry selection does not flip with batch size; verify batch invariance (`max_abs_logit_diff == 0.0` across widths) before claiming exact verify.
  - **Falsifier / Override (`wrong_if`):** Engine explicitly documents width-dependent non-determinism and runs under opt-in non-exact mode.
  - **Gate:** `scripts/verify_kld.py`
  - **Evidence:** `SD-b7`, `SD-binv-not-arith`, `SD-fix-status`, `DEAD-23`

- **ID & Scope:** `OPT-16` · `[T1:UNIV | any]`
  - **Title:** Verify signed-zero (`-0.0`) and FP16 contraction ISA stability on fused decode tails
  - **Action:** Test bit-exact kernel claims with negative-zero inputs (e.g., FP8 byte `0x80`) and inspect compiled ISA around multiply-plus-fptrunc tails; keep identical basic-block shapes via compile-time dispatch (`if constexpr`) rather than runtime branches that alter FMA contraction.
  - **Falsifier / Override (`wrong_if`):** Target ISA and compiler guarantees strict IEEE-754 single-rounding preservation across branch layouts verified by bitwise kernel tests.
  - **Gate:** `scripts/verify_kld.py`
  - **Evidence:** `W-f16mix-block-1124`, `W-fp8negzero-1125`, `KV-carrybug`

---

## 5. What NOT to Do (Anti-Patterns & Dead Ends)

| Dead End ID | Attempted Lever | Measured Delta | Root Failure Mechanism | Revisit When |
|---|---|---|---|---|
| `DEAD-16` | Shipping non-bit-exact SN IQ3 decode kernel as default (`N40`) | KLD `6.3e-4` to `1.1e-3`, top-1 `97.7%–99.6%` (failed gate) | Altered quantized accumulation order crossed the `5e-4` noise wall | Accumulation order is made bit-identical or explicit opt-in fast mode is selected |
| `DEAD-23` | Shipping draft width 6 instead of exact width 7 (`SD-draft6`) | Prose `+4.1%`, code `-10.1%`, JSON `-17.2%`; KLD `5.3e-4..1.33e-3` | Width-keyed kernel geometry tables broke batch invariance while hurting structured text | Kernel dispatch is made width-invariant across `B1..B8` and verified across all classes |

- **Never trust a KLD harness without a `0.0` self-control check:** Run the reference path against itself first; any non-zero self-KLD invalidates every downstream delta (`N41`).
- **Never rely on speculative acceptance rate as a quality gate:** Quantizing KV cache can collapse task/refusal fidelity while acceptance rate looks normal (`MAC-accept-not-gate`).

---

## 6. What to Check (Executable Gates & Exit Criteria)

Run the fail-closed exactness and KLD gate before enabling any kernel, codec, or verify width:

```bash
# 1. Verify fail-closed planted-fault self-tests (NaN, n=0, KLD>5e-4, batch diff>0)
python3 scripts/verify_kld.py --self-test

# 2. Gate a candidate exactness / KLD JSON report against reference/gates.yaml
python3 scripts/verify_kld.py path/to/kld_report.json \
  --max-kld 0.0005 --min-top1 0.99 --min-positions 224 --json

# 3. Search existing exactness rules & dead ends before designing a new fast path
python3 scripts/optifer.py triage --symptom T4 --json
```

**Binary Pass/Fail Exit Criteria (from `reference/gates.yaml` -> `kld_gate`):**
- `scripts/verify_kld.py` exits `0`: `mean_kld < 0.0005`, `top1_agreement >= 0.99`, `eval_positions >= 224` (`>= 512` deep KV), zero `NaN`/`Inf`, `n > 0`.
- Default-enabled paths require `exact_requires_bit_identical == true` (`allow_lossy_as_default == false`) or paired float64 CPU reference passage (`<= +2 SE`).
- Batch-invariant verify requires `max_batch_invariance_max_abs_diff == 0.0` across `B1`, `B4`, and `B8`.

---

## 7. Common Traps & Symptom Hooks

| Trap / Symptom | Root Mechanism | Cheapest Discriminating Probe | Triage Playbook |
|---|---|---|---|
| Greedy tokens diverge between `B1` and `B8` | Width-keyed GEMV geometry or attention split plan | Dump logits at `B1`, `B4`, `B8` and run `scripts/verify_kld.py` batch-invariance check | [T4_exactness_or_kld_fail.md](../playbooks/triage/T4_exactness_or_kld_fail.md) |
| Custom FP16 tail differs by `1 ULP` at ties | Runtime branch disabled `v_fma_mix_f16` single rounding | Inspect ISA around `fptrunc` and replace runtime `if` with `if constexpr` | [T4_exactness_or_kld_fail.md](../playbooks/triage/T4_exactness_or_kld_fail.md) |
| Sudden huge KLD (`> 1.0`) on rare layers | Signed-zero (`-0.0`) folded to `+0.0` or float-to-half carry bug | Run exhaustive unit test with `0x80` (`-0.0`) and tie-rounding patterns | [T4_exactness_or_kld_fail.md](../playbooks/triage/T4_exactness_or_kld_fail.md) |
| New prefill GEMM fails GPU-vs-GPU `5e-4` bar | New path rounds closer to FP64 than legacy GPU path | Compare both GPU paths against float64 CPU reference (`OPT-14`) | [T4_exactness_or_kld_fail.md](../playbooks/triage/T4_exactness_or_kld_fail.md) |
