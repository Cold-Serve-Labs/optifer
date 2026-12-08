---
doc_id: core-06-speculative-decoding
tier: T1:UNIV
scope: [any, uma, moe, dense_hybrid, spec_decode]
last_verified: 2026-12-08
---

# Core 06 — Single-Bus Speculative Decoding, Verify Widths & Acceptance Economics

## 1. Crux & Routing
- **Crux:** Price speculative decoding honestly on a single memory bus — counting drafter forward, double LM-head reads, MoE active-expert unions, and depth-scaled KV attention — and validate acceptance across content classes and long contexts before shipping.
- **Read when:** Deploying a trained speculative drafter (`DFlash2`, `DSpark`, `MTP`) or prompt-lookup route on dense or MoE models, tuning draft width or adaptive draft-or-not controllers, or diagnosing why speculative decoding slowed down at `16K–32K` context.
- **Skip when:** Serving high-concurrency batched workloads where the GPU is already compute-saturated without drafting, or tuning pure plain-decode kernels (jump to [core/04_memory_bound_decode.md](04_memory_bound_decode.md)).
- **Rule IDs:** `OPT-30` .. `OPT-35`

---

## 2. Mental Model & Invariants

Speculative decoding beats plain autoregressive decode **if and only if** expected committed tokens per round (`1 + E[accept]`) outrun the extra single-bus cost of drafting and verifying `B = N_draft + 1` rows concurrently:

$$\text{Speedup}(B, L) = \frac{1 + E[\text{accept}(B, L, c)]}{T_{\text{round}}(B, L) / T_{\text{plain}}(L)}$$

where `L` is context depth and `c` is content class (`prose`, `code`, `json`). Ignoring any term in `T_round(B, L)` turns apparent paper wins into served regressions.

### 2.1 Complete Single-Bus Round Cost Accounting
On a single-bus UMA or single-GPU box, every byte read by both drafter and target shares one wire:

$$B_{\text{round}}(B, L) = B_{\text{drafter}} + 2 \cdot B_{\text{lm\_head}} + B_{\text{shared}} + U_{\text{MoE}}(B) \cdot B_{\text{experts,1}} + f_{\text{KV}}(B) \cdot B_{\text{KV}}(L)$$

Three terms routinely surprise engineers who model dense single-token weights alone:
1. **Double LM-head read:** Both the drafter forward and the target verify pass stream the output head (`1.04 GB Q6_K` read twice = `4.53 + 4.73 = 9.26 ms`, `7.5%` of a reference verify round) and cannot be fused bit-exactly because `1.04 GB >> 32 MB` LLC (`HOST-lmhead`).
2. **MoE active-expert union `U_MoE(B)`:** Verifying `B` tokens touches the **union** of routed experts across all `B` rows. On real 128-expert MoE traffic (`k = 8`), consecutive tokens share experts naturally (`12.96` at `t=2`, `20.48` at `t=4` = `2.56x` single-token expert bytes vs. `3.64x` independent random, `30.91` at `t=8`, `W-inkling-route-overlap-1123`). Without **fused multi-row verify kernels** (N-row replay GEMVs that read each union expert once across all matching rows), MoE drafting regresses across every category (`-15.8%` overall on Spec-Bench, `W-mrv-plan-1125`, `W-specbench-t6-1125`, `DEAD-27`).
3. **Depth-scaled attention re-reads:** Each verify row pays context attention at depth `L`. A drafter that wins `+3.6%` on short Spec-Bench (`< 900` tokens) flipped to `-15.0%` (`30.32` vs. `35.50 tok/s`, `11.9 SE`) at `16K` context (`W-dfl2-long-mix-1126`, `DEAD-28`).

### 2.2 Acceptance Economics: Content Class & Context Depth
Acceptance is **not a single scalar**:
- **Content-class divergence:** At short context, code and JSON saturate block-8 (`7.7 / 8` tokens/round), whereas prose full-accepts only `17%–23%` of rounds at width `4–6` (`SD-ceiling-clip`). At `33.7K` depth (draft `7`), prose, code, and JSON settle to `2.255`, `2.236`, and `2.524` accepted tokens/round (`SD-accept`). Cutting draft width to `6` or `4` can nudge prose `+4.1%` while gutting code (`-10.1%`) and JSON (`-17.2%`) (`DEAD-23`, `DEAD-25`).
- **Context-depth decay:** On identical source articles where the drafter window covers the text in both arms, acceptance still falls sharply with depth (`63.8%` at `~625` tokens -> `49.6%` at `~8,580` tokens; replicated `63.1% -> 46.2%`, `SD-depth`). Always evaluate speculative decoding across prose, code, and JSON **and** at served long-context depth (`16K–32K`).

### 2.3 Cost-Gated Controllers, Drafter Kernels & Exact-Only Lookup
- **Refit cost gates on target silicon:** An optimal draft-or-not controller chooses `B` maximizing `E(B) / T_round(B)` using an **offline** table measured on the deployment chip (never live timings, which break deterministic greedy replay, `SD-policy`, and never discrete-GPU constants ported to UMA, `W-sweep-dspark-prose-1124`, `DEAD-29`). Preserve exact width-7 defaults unless adaptive width is proven batch-invariant (`OPT-15`, `SD-cap`).
- **Optimize drafter kernels bit-exact; do not quantize drafter activations lossily:** Native `sudot4` / planar N-row drafter kernels cut `DFlash2 B=8` GEMM `-21%` and head `-27%` with `100%` bit-exact target output and identical acceptance (`W-w5draft-sudot4-1128`, `W-dsc-deploy-1117`). By contrast, 4-bit drafter activations (`dot8-drafter`) saved `< 1 ms/round` while cutting acceptance `-1.9%` overall (`-4.6%` prose), losing net `tok/s` (`W-dact4-flip-1116`, `DEAD-26`).
- **Exact-match prompt lookup only:** Skipping the drafter via earlier-span lookup (`SD-lookup`) must verify bit-identically; a non-exact lookup preset that showed an apparent `+15.7%` single-prompt prose win collapsed to `0` net gain over 12 prompts with severe long-context KLD tails (`0.76` mean at `49K`, `SD-lookup-quality`, `SD-fastmode`, `DEAD-24`).
- **Natural MoE overlap beats lossy expert caps:** Because real adaptive MoE windows naturally overlap to `~25–26` unique experts per layer, capping expert budgets lossily (`M = 24`) broke draft chains faster than it saved bytes, losing both speed (`44.49` vs. `45.43 tok/s`, `-2.1%`) and accuracy (`90.1%` vs. `91.1%`, `W-s2fix-ab-1127`, `DEAD-30`).

---

## 3. Decision Flowchart / Table

```mermaid
flowchart TD
    S0["Evaluate speculative decoding candidate"] --> S1{"Model is MoE?"}
    S1 -->|"Yes"| M1{"Fused N-row expert-union verify kernel built?"}
    M1 -->|"No"| STOP1["STOP: Build N-row replay GEMV first (DEAD-27)"]
    M1 -->|"Yes"| S2["Compute single-bus ceiling via scripts/ceiling_calc.py (OPT-30)"]
    S1 -->|"No"| S2
    S2 --> S3["Run Spec-Bench (6 categories) + 16K/32K depth ABBA (OPT-31)"]
    S3 -->|"Wins short, loses depth"| S4["Fit chip-specific offline depth/cost gate (OPT-32)"]
    S3 -->|"Wins both"| S5{"Bit-exact / batch-invariant across B1..B8?"}
    S5 -->|"Yes"| SHIP["Ship exact default; tune drafter kernels bit-exact (OPT-33)"]
    S5 -->|"No"| OPTIN["Opt-in fast mode only after full KLD check (OPT-34)"]
```

| Speculative Lever | Exactness Status | Realized Outcome | Governing Rule |
|---|---|---|---|
| Native `sudot4` / planar N-row drafter GEMM | Bit-exact (`100%` identical target) | `-21%` drafter GEMM, `-27%` head, identical acceptance | `OPT-33` (`W-w5draft-sudot4-1128`) |
| Offline chip-calibrated cost gate (`SpecCtl`) | Deterministic if width-invariant | Prevents prose & deep-context regressions on UMA | `OPT-32` (`W-sweep-dspark-prose-1124`) |
| Exact-match prefix lookup route | Bit-exact only if verified identically | Zero-cost draft skip on repeated code/JSON spans | `OPT-34` (`SD-lookup`) |
| Lossy 4-bit drafter activations (`dot8-drafter`) | Lossy (`-1.9%` to `-4.6%` accept) | Net `tok/s` loss; rejected | `DEAD-26` (`W-dact4-flip-1116`) |
| Lossy MoE verify expert budget cap (`M=24`) | Lossy (`-1.0` pp accuracy) | `-2.1%` slower than exact due to broken chains | `OPT-35`, `DEAD-30` (`W-s2fix-ab-1127`) |
| `LoopCD-Logits` contrastive decoding | Distribution shift | `-11%..-14%` plain, `-7%..-12%` DFlash2, `+0.21 GiB` KV | `DEAD-40` (`W-loopcd-audit-1129`) |

---

## 4. What to Do (Atomic Rule Cards)

- **ID & Scope:** `OPT-30` · `[T1:UNIV | any, uma, moe, spec_decode]`
  - **Title:** Model single-bus speculative verify cost including drafter forward, LM head double-read, and MoE expert union
  - **Action:** Compute speculative round ceiling from total single-bus bytes per round (drafter forward + target weights + LM head read in both drafter and verify + MoE active-expert union across verify rows) divided by expected accepted tokens + 1; require real multi-row verify kernels before enabling MoE drafting.
  - **Falsifier / Override (`wrong_if`):** Target and drafter run on physically separate GPUs with independent memory buses.
  - **Gate:** `scripts/ceiling_calc.py`
  - **Evidence:** `HOST-lmhead`, `W-inkling-route-overlap-1123`, `W-mrv-plan-1125`, `DEAD-27`

- **ID & Scope:** `OPT-31` · `[T1:UNIV | any, spec_decode]`
  - **Title:** Measure speculative acceptance per content class and at long context depth before shipping
  - **Action:** Evaluate speculative decoding across prose, code, and JSON content classes AND at served long-context depth (e.g., `16K–32K`), because acceptance falls with depth and each verify row re-pays context attention; never deploy from short-prompt Spec-Bench alone.
  - **Falsifier / Override (`wrong_if`):** Serving context is strictly bounded below `2K` tokens for all production traffic.
  - **Gate:** `scripts/verify_ab.py`
  - **Evidence:** `SD-accept`, `SD-depth`, `SD-ceiling-clip`, `W-dfl2-long-mix-1126`, `DEAD-28`

- **ID & Scope:** `OPT-32` · `[T1:UNIV | any, uma, spec_decode]`
  - **Title:** Refit adaptive draft-or-not cost gates on the target chip and keep exact width defaults
  - **Action:** Fit cost-gated draft controllers using measured single-row vs. N-row verify timings on the exact deployment chip (never port discrete-GPU constants to UMA), and preserve width-7 exact defaults unless adaptive width preserves bit-exact batch invariance.
  - **Falsifier / Override (`wrong_if`):** Target hardware shares identical verify-to-plain latency ratios across widths as the reference calibration chip.
  - **Gate:** `scripts/ceiling_calc.py`
  - **Evidence:** `SD-cap`, `SD-policy`, `W-sweep-dspark-prose-1124`, `DEAD-25`, `DEAD-29`

- **ID & Scope:** `OPT-33` · `[T1:UNIV | any, spec_decode]`
  - **Title:** Optimize drafter GEMMs and attention kernels directly without quantizing drafter activations lossily
  - **Action:** Measure drafter propose latency against its weight-byte floor and replace slow library calls with native dot-product/planar N-row kernels (bit-exact target output); reject lossy 4-bit drafter activations when acceptance loss outweighs sub-millisecond propose savings.
  - **Falsifier / Override (`wrong_if`):** Quantization-aware drafter training keeps acceptance loss below `0.3%` across prose, code, and JSON.
  - **Gate:** `scripts/verify_ab.py`
  - **Evidence:** `W-w5draft-sudot4-1128`, `W-dsc-deploy-1117`, `W-dact4-flip-1116`, `DEAD-26`

- **ID & Scope:** `OPT-34` · `[T1:UNIV | any, spec_decode]`
  - **Title:** Restrict prompt-lookup speculative routes to exact-match verification only
  - **Action:** Allow prompt-lookup speculative drafting only when it guarantees bit-identical greedy token IDs against the target path; never ship non-exact lookup heuristics as default fast mode without full multi-prompt long-context KLD and ABBA proof.
  - **Falsifier / Override (`wrong_if`):** User explicitly requests a lossy draft mode and accepts documented long-context KLD divergence.
  - **Gate:** `scripts/verify_kld.py`
  - **Evidence:** `SD-lookup`, `SD-lookup-quality`, `SD-fastmode`, `DEAD-24`

- **ID & Scope:** `OPT-35` · `[T1:UNIV | moe, spec_decode]`
  - **Title:** Do not cap MoE verify expert unions lossily when natural window overlap already bounds active experts
  - **Action:** Measure real unique-expert counts per speculative window on live prompts before implementing lossy MoE expert-budget caps; when natural token overlap keeps unique experts near the cap, exact verify beats lossy capping on both `tok/s` and accuracy.
  - **Falsifier / Override (`wrong_if`):** Very wide speculative windows (`>= 8` rows) exhibit near-uniform random routing with `> 40` unique experts per layer.
  - **Gate:** `scripts/verify_ab.py`
  - **Evidence:** `W-s2fix-ab-1127`, `W-inkling-route-overlap-1123`, `DEAD-30`

---

## 5. What NOT to Do (Anti-Patterns & Dead Ends)

| Dead End ID | Attempted Lever | Measured Delta | Root Failure Mechanism | Revisit When |
|---|---|---|---|---|
| `DEAD-22` | WMMA verify tuned only at `8K` (`RETRACT-wmma-verify`) | Claimed `2.15x` at `8K`; fell to `0.90–1.0x` at `32K` | WMMA non-co-issue and full-context traffic erased short-context wins | Exact multi-row verify beats GEMV across `4K`, `16K`, and `32K` ABBA |
| `DEAD-24` | Non-exact prompt-lookup as default fast mode (`SD-lookup-quality`) | `0` net gain over 12 prompts; `0.76` mean KLD at `49K` | Single-prompt prose win was trajectory drift with severe deep KLD tails | Lookup guarantees bit-identical greedy verification only |
| `DEAD-25` | Fixed draft width `4` or static depth cap `4` (`SD-fixed4-retract`) | Won prose only; lost across 5 content types | Code and JSON saturate width `7` (`7.7 tok/round`), discarding throughput | Traffic is strictly low-acceptance prose with zero structured spans |
| `DEAD-26` | 4-bit drafter activations (`W-dact4-flip-1116`) | `-1.9%` acceptance (`-4.6%` prose), net slower | Acceptance loss cost more `tok/s` than `< 1 ms` propose savings | QAT drafter holds acceptance loss `< 0.3%` across all classes |
| `DEAD-27` | MoE drafting without multi-row verify kernels (`W-specbench-t6-1125`) | `-15.8%` on Spec-Bench (`-9%` to `-25%` across all 6 categories) | `4`-row window cost `3.3x` plain decode via unmerged expert/head reads | Fused N-row replay GEMV lowers `4`-row verify below `1.8x` plain |
| `DEAD-28` | Shipping `DFlash2` from short Spec-Bench alone (`W-dfl2-long-mix-1126`) | `+3.6%` short (`<900 tok`), `-15%` at `16K` context | Each verify row re-pays full-context attention at depth | Depth-aware cost gate disables drafting past measured crossover |
| `DEAD-29` | Porting RTX 3090 cost-gate constants to UMA (`W-sweep-dspark-prose-1124`) | Triggered drafting on prose where verify lost to plain | Discrete VRAM vs. single-bus UMA have distinct verify/plain ratios | Cost-gate table is refit on target silicon timings |
| `DEAD-30` | Lossy MoE expert cap `M=24` (`W-s2fix-ab-1127`) | `-2.1%` slower (`44.49` vs. `45.43`), `-1.0` pp accuracy | Natural window overlap (`~25–26` experts) left no surplus to trim | Width `>= 8` with near-uniform routing (`> 40` unique experts) |
| `DEAD-40` | `LoopCD-Logits` contrastive decoding (`W-loopcd-audit-1129`) | `-11%..-14%` plain, `-7%..-12%` DFlash2, `+0.21 GiB` KV | Extra coda passes + logit shift broke draft alignment and fluency | Task requires logit guidance with control masking + drafter alignment |

---

## 6. What to Check (Executable Gates & Exit Criteria)

Price the speculative roofline, run multi-class + long-context ABBA, and verify exactness:

```bash
# 1. Compute single-bus speculative verify roofline (dense or MoE)
python3 scripts/ceiling_calc.py \
  --dram-bw-gbs 256.0 --model-type moe --shared-weight-gib 1.80 \
  --lm-head-gib 0.55 --n-experts 128 --active-k 8 --expert-set-1tok-gib 1.65 \
  --union-multiplier 2.56 --kv-codec turbo6 --context 16384 \
  --kv-read-rows-factor 4 --draft-tokens 3 --expected-accept 1.5 \
  --drafter-weight-gib 0.35 --json

# 2. Score per-category Spec-Bench AND 16K-32K depth ABBA
python3 scripts/verify_ab.py path/to/spec_depth_abba.json --drop-warmup 1 --min-pairs 9 --json

# 3. Verify bit-identical greedy IDs and batch invariance across verify widths
python3 scripts/verify_kld.py path/to/spec_exactness.json --json
```

**Binary Pass/Fail Exit Criteria:**
- Single-bus roofline confirms positive expected speedup at the target context depth `L` (`OPT-30`).
- `scripts/verify_ab.py` passes across prose, code, and JSON **and** at served long context (`16K–32K`) (`OPT-31`).
- `scripts/verify_kld.py` confirms bit-identical greedy IDs (`exact_requires_bit_identical == true`) and `max_batch_invariance_max_abs_diff == 0.0` for default-enabled paths (`OPT-15`, `OPT-34`).

---

## 7. Common Traps & Symptom Hooks

| Trap / Symptom | Root Mechanism | Cheapest Discriminating Probe | Triage Playbook |
|---|---|---|---|
| Drafter wins Spec-Bench (`< 1K`) but loses at `16K–32K` | Depth-scaled KV attention re-read + acceptance decay with depth | Run `16K` ABBA and inspect `T_round(B, L) / T_plain(L)` (`OPT-31`) | [T3_spec_decode_regression.md](../playbooks/triage/T3_spec_decode_regression.md) |
| MoE speculative decoding slower in all 6 Spec-Bench categories | Missing fused N-row verify GEMV (`3.3x` verify cost) | Check expert union multiplier in `scripts/ceiling_calc.py` (`OPT-30`) | [T3_spec_decode_regression.md](../playbooks/triage/T3_spec_decode_regression.md) |
| Prose drafting triggers even when slower than plain | Discrete-GPU cost-gate constants ported onto UMA | Re-measure `T_plain` vs. `T_round(B)` on target chip (`OPT-32`) | [T3_spec_decode_regression.md](../playbooks/triage/T3_spec_decode_regression.md) |
| Greedy output varies run-to-run with drafting enabled | Timing-driven adaptive width policy or width-keyed dispatch | Switch to fixed/offline policy and test `B1..B8` via `scripts/verify_kld.py` | [T4_exactness_or_kld_fail.md](../playbooks/triage/T4_exactness_or_kld_fail.md) |
