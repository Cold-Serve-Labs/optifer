---
topic: Optifer v2 Writing Rules, Scope Contract, and Architecture Governance
status: active
updated: 2026-12-08
license: CC-BY-4.0 / Apache-2.0
---

# Optifer v2 — Writing Rules, Scope Contract & Architecture Governance

This document defines the mandatory **objective**, **competitive positioning boundary**, **4-tier quarantine architecture**, **L0–L3 SQLite FTS5 memory model**, **chapter anatomy**, **standard-first terminology**, and **CI-enforceable lint rules (`R01..R16`)** for `Cold-Serve-Labs/optifer` (v2+).

No chapter, skill, reference ledger, or script ships until it passes `python3 scripts/optifer.py lint --strict` and `pytest tests/` with exit code `0`.

---

## 1. Objective, Dual Audience & Positioning Boundary

### Objective
Build **one organized repository** serving two audiences cleanly:
1. **Humans (Textbook Layer):** A first-principles, Diataxis-clean local LLM inference optimization textbook covering below-the-flag kernel physics, quantized decode/prefill rooflines, rotated KV codecs, single-bus speculative verify rounds, fail-closed exactness/KLD gates, and shared-TDP energy/thermal/acoustic physics.
2. **Coding Agents (Executable Skill & Tool Layer):** A drop-in `SKILL.md` + `PROMPT.md` + SQLite FTS5 L0–L3 queryable evidence store + zero-dependency Python 3.10+ stdlib verification kit (`optifer.py`, `ceiling_calc.py`, `verify_ab.py`, `verify_kld.py`, `check_uma_env.py`) that enforces fail-closed gates and blocks agents from re-trying dead levers or citing retracted claims.

### Competitive Positioning Boundary (Complement, Never Clone)
- **`sybil-solutions/inference-optimisation-skill`**: Owns flag-level server hill-climbing (`vLLM`, `SGLang`, `llama.cpp`, `ExLlama`). Optifer does **not** duplicate flag sweeps; Optifer starts *below the flags* (quantized kernel design, launch-geometry fill, rotated KV codecs, exactness/KLD gates, shared-TDP energy/acoustics) and links to flag-level skills when flags suffice.
- **`alesha-pro/inference-optimization-playbook`**: Owns discrete multi-GPU PCIe RAM-offload MoE playbooks. Optifer focuses on **resident and unified-memory (UMA)** single-box inference physics and portable kernel methodology, citing PCIe-offload only as a hardware-diff boundary.
- **`amd/skills`**: Owns vendor tool-installation wrappers (`rocm-doctor`, `apu-memory-tuner`, `rocprof-compute`). Optifer teaches *what the counters distort* (for example, unserialized profiler overlap) and *which kernel or runtime changes move end-to-end latency*.
- **`infCraft/kopt` & `mit-han-lab/KernelWiki`**: Own discrete datacenter NVIDIA CUDA/Hopper single-kernel optimization and CUDA pattern indices. Optifer owns end-to-end served LLM rounds (prefill + decode + KV codec + speculative verify + host loop + shared-TDP thermals) across consumer UMA GPUs and Apple Silicon portability.

### Explicit Non-Goals
- **Not a lab diary:** Chronological session logs, private filesystem paths, internal issue-tracker IDs, agent names, and compute billing figures never appear anywhere in this repository.
- **Not un-scoped magic numbers:** Every empirical claim carries a controlled `scope` list, a `strength` rating, and a concrete `wrong_if` falsifier.
- **Not a single-engine flag dump:** Version-pinned engine and driver errata live exclusively in `ops/` with `versions:` and `reverify_by: YYYY-MM-DD`, never inside universal laws.

---

## 2. Repository Architecture (2 Layers x 4-Tier Quarantine)

```text
optifer/
├── README.md                              # <= 120 lines: 1-2 hop router + quickstart
├── SKILL.md                               # <= 300 lines: drop-in agent entry point
├── PROMPT.md                              # Harness-agnostic optimization contract
├── WRITING_RULES.md                       # Canonical governance contract (this file)
├── 00_mental_model.md                     # L3: 6 unifying physical laws + scope legend
├── LICENSE / LICENSE-APACHE               # Dual license (CC-BY-4.0 prose + Apache-2.0 code/skills)
│
├── skills/                                # Focused atomic sub-skills (<= 300 lines each)
│   ├── optifer-preflight/SKILL.md         # Situation card -> ceiling -> UMA/TDP/spinner -> baseline A/B
│   ├── optifer-kernel/SKILL.md            # Profile -> bottleneck -> launch fill -> VGPR/MALL -> ABBA + KLD
│   ├── optifer-serve-gate/SKILL.md        # Exactness/KLD/batch-invariance + ABBA CI + thermal deploy gate
│   └── evals/evals.json                   # >= 3 positive + >= 2 negative routing tests per skill
│
├── core/                                  # Tier 1 (T1:UNIV) — Universal inference physics & methodology
│   ├── 01_hardware_ceilings.md            # Measured DRAM BW, GEMM FLOPs, launch overhead, MoE & spec ceilings
│   ├── 02_measurement_and_ab.md           # Paired ABBA / ctl-cand-ctl, warm-up drop, 95% t-CI, anti-confound
│   ├── 03_exactness_and_kld_gates.md      # Bit-exactness, width-independent batch invariance, KLD gate
│   ├── 04_memory_bound_decode.md          # Launch-geometry last-round fill, register cliffs, repacking, profiling
│   ├── 05_attention_and_kv_codecs.md      # Decode/prefill attention, Hadamard-rotated KV (turbo4/5/6), long ctx
│   ├── 06_speculative_decoding.md         # Single-bus verify width (B1-B8), trained drafters vs lookup, acceptance
│   ├── 07_compute_bound_prefill.md        # Chunk sizing, matrix-unit efficiency, routed MoE GEMM, NPU/CPU split
│   └── 08_serving_energy_and_thermals.md  # UMA budgets, shared-TDP J/tok, non-ECC thermal cliffs, fan plateaus, spinners
│
├── hardware/                              # Tier 2 (T2:HW_DIFF) — Hardware diffs against core/
│   ├── amd_rdna35_uma.md                  # Scope: amd_rdna35_uma (gfx1151, LPDDR5X, 32 MB MALL, ROCm/KFD)
│   ├── apple_silicon_uma.md               # Scope: apple_metal_uma (Metal/MLX portability, wired limit, BW tiers)
│   ├── discrete_nvidia_cuda.md            # Scope: nvidia_cuda (boundary diff vs UMA; cites sybil/alesha/kopt)
│   └── intel_arc_xpu.md                   # Scope: intel_xpu (boundary diff; cites sybil B390/B70)
│
├── ops/                                   # Tier 3 (T3:ENGINE) — Version-pinned engine & driver errata
│   ├── rocm_kfd_errata.md                 # versions + reverify_by
│   └── engine_flag_errata.md              # versions + reverify_by
│
├── case_studies/                          # Tier 4 (T4:CASE_STUDY) — Non-normative dated empirical dossiers
│   ├── strix_halo_dense_hybrid_27b.md
│   ├── strix_halo_moe_inkling_2_mini.md
│   └── strix_halo_energy_acoustics.md
│
├── playbooks/                             # L2 How-Tos & Dual-Format Recursive Symptom Triage
│   ├── situation_card.md
│   ├── lever_selector.md
│   ├── deploy_gate_checklist.md
│   └── triage/                            # T1..T6 + 00_master_triage_loop.md
│
├── reference/                             # L1 Single Source of Truth (compiled into SQLite FTS5)
│   ├── rules.yaml                         # 56 normative rules (OPT-01..OPT-56), 1:1 with core/ + hardware/
│   ├── facts.jsonl                        # Schema-strict cleaned evidence & retraction ledger
│   ├── dead_ends.jsonl                    # Structured negative-result ledger (lever, delta, why, revisit_when)
│   ├── gates.yaml                         # Fail-closed acceptance thresholds
│   ├── glossary.md                        # Standard-first terminology glossary
│   └── bibliography.md                    # Verified manuals, papers, and peer repositories
│
├── queries/                               # Deterministic cross-reference indices generated by scripts/optifer.py build
│   ├── by-hardware.md
│   ├── by-bottleneck.md
│   └── by-symptom.md
│
├── scripts/                               # Zero-dependency Python 3.10+ stdlib CLI & fail-closed gates
│   ├── optifer.py                         # SQLite FTS5 L0-L3 builder, query CLI, triage, strict CI linter
│   ├── ceiling_calc.py                    # Physics roofline calculator (dense + MoE + rotated KV + DFlash2)
│   ├── verify_ab.py                       # Paired ABBA / ctl-cand-ctl analyzer + shingle loop & drift checks
│   ├── verify_kld.py                      # Exactness, KLD (<5e-4), top-1 (>=99%), batch-invariance gate
│   ├── check_uma_env.py                   # Read-only Linux/UMA preflight probe (meminfo, DRM, hwmon, spinners)
│   └── schemas/                           # JSON schemas (fail-closed validation)
│
├── tests/                                 # Full pytest suite + fail-closed & planted-fault tests
└── assets/                                # Swiss-Ulm Cryo-Monograph figures
```

### 4-Tier Quarantine Semantics

| Tier | Directory | Normative? | Rule |
|---|---|---|---|
| **`T1:UNIV`** | `core/*.md` | Yes | Universal inference physics and measurement laws. Zero hardware-only magic constants without explicit scope, zero lab diaries, zero version-specific driver flags. |
| **`T2:HW_DIFF`** | `hardware/*.md` | Yes (scoped) | Hardware-specific deltas against `core/`. States what carries unchanged, what changes, and what fails on that target silicon. |
| **`T3:ENGINE`** | `ops/*.md` | Advisory | Version-pinned driver, runtime, and engine errata. Every file MUST carry `versions:` and `reverify_by: YYYY-MM-DD`. |
| **`T4:CASE_STUDY`** | `case_studies/*.md` | No | Dated empirical dossiers providing provenance and worked end-to-end numbers. Linked from rules/facts, never treated as universal law. |

### L0–L3 Persistent-Memory Database (`build/optifer.db`)

Git-tracked Markdown, YAML, and JSONL files remain the sole human-editable source of truth. `python3 scripts/optifer.py build` compiles them deterministically (zero external dependencies, Python stdlib `sqlite3` + FTS5) into `build/optifer.db` and regenerates `queries/by-*.md`:

| Memory Layer | Content | Loading Contract |
|---|---|---|
| **L3 — Mental Model & Entry** | `SKILL.md`, `00_mental_model.md`, `PROMPT.md` | Cold-start always-load (~2–3 KB). Six physical laws + router. |
| **L2 — Scenario Packets** | `core/*.md`, `hardware/*.md`, `playbooks/**/*.md`, `skills/*/SKILL.md` | Loaded on demand by active hardware, bottleneck, or symptom (`T1..T6`). |
| **L1 — Atomic SSOT** | `reference/{rules.yaml, facts.jsonl, dead_ends.jsonl, gates.yaml}` | Queried via FTS5 BM25 + exact SQL scope/tier filters, hard `--max-bytes` cap, retracted excluded by default. |
| **L0 — Provenance & Errata** | `case_studies/*.md`, `ops/*.md` | Drill-down via `optifer.py trace <ID>` when verifying raw empirical context. |

---

## 3. Controlled Vocabulary & Standard-First Terminology

### Closed Enum Vocabularies
- **`tier`**: `T1:UNIV` · `T2:HW_DIFF` · `T3:ENGINE` · `T4:CASE_STUDY`
- **`scope`** (every fact, dead end, and rule carries a non-empty list drawn strictly from this set):
  - `any` — universal physics or measurement methodology
  - `uma` — unified-memory architectures (shared CPU/GPU DRAM pool and shared TDP)
  - `amd_rdna35_uma` — AMD RDNA 3.5 unified-memory APUs (e.g., `gfx1151`, LPDDR5X, 32 MB MALL, ROCm/KFD)
  - `apple_metal_uma` — Apple Silicon unified-memory GPUs (Metal / MLX)
  - `nvidia_cuda` — discrete NVIDIA CUDA GPUs
  - `intel_xpu` — Intel Arc discrete and integrated GPUs
  - `moe` — sparse mixture-of-experts models
  - `dense_hybrid` — dense transformer and recurrent/linear-attention hybrid models (e.g., GDN + full attention)
  - `spec_decode` — speculative decoding (trained drafters and prompt-lookup)
  - `kv_codec` — compressed and rotated KV cache codecs
  - `energy_thermal` — power efficiency (`J/tok`), thermal cliffs, fan acoustics, and host CPU spinners
- **`kind`** (`reference/facts.jsonl`): `measured` · `derived` · `method` · `retraction` · `design` · `external`
- **`strength`** (`reference/facts.jsonl`): `high` · `medium` · `low` · `retracted`
- **`category`** (`reference/dead_ends.jsonl`): `decode_kernel` · `attention_kv` · `spec_decode` · `prefill` · `serving_memory` · `energy_thermal` · `measurement_retraction`

### Standard-First Terminology Contract
Whenever a hardware-specific or Cold-Serve-specific shorthand is used in prose, rules, or ledgers, define it in standard terms on first use:
- **`turbo4` / `turbo5` / `turbo6`**: Hadamard-rotated scalar-quantized KV cache compression at `4.125` / `5.125` / `6.125` bits per value (`66` / `82` / `98` bytes per `128` values).
- **`SN`**: hardware-native repacked weight layout matching memory-bus coalescing geometry (zero extra weight bytes).
- **`MALL`**: AMD Memory-Attached Last-Level Cache (Infinity Cache, `32 MB` on Strix Halo `gfx1151`).
- **`DFlash2`**: block-diffusion speculative decoding drafter (trained draft head + top-k selector + Markov bias head).
- **`GDN`**: Gated DeltaNet recurrent/linear-attention layer in hybrid models.
- **`WHT`**: Walsh-Hadamard Transform orthogonal rotation used prior to scalar quantization.

---

## 4. Mandatory Chapter Anatomy (`core/` and `hardware/`)

Every chapter in `core/` and `hardware/` MUST contain YAML frontmatter (`doc_id`, `tier`, `scope`, `last_verified`) plus these 7 numbered sections:
1. `## 1. Crux & Routing` (one-sentence engineering question, Read when / Skip when, exact `OPT-XX` rule ID range)
2. `## 2. Mental Model & Invariants` (physical equations, exact denominators, mechanism)
3. `## 3. Decision Flowchart / Table` (branch on measured properties before selecting a lever)
4. `## 4. What to Do (Atomic Rule Cards)` (1:1 parity with every `OPT-XX` rule assigned to this `doc_path` in `reference/rules.yaml`)
5. `## 5. What NOT to Do (Anti-Patterns & Dead Ends)` (cites `DEAD-*` entries with measured delta, failure mechanism, and `revisit_when`)
6. `## 6. What to Check (Executable Gates & Exit Criteria)` (exact `scripts/*.py` commands and binary pass/fail predicates from `reference/gates.yaml`)
7. `## 7. Common Traps & Symptom Hooks` (table linking to `playbooks/triage/T1..T6`)

---

## 5. The 16 CI-Enforced Lint Rules (`scripts/optifer.py lint --strict`)

1. **`[R01]` SSOT & Schema Validity:** Every row in `facts.jsonl`, `dead_ends.jsonl`, `rules.yaml`, and `gates.yaml` validates cleanly against its JSON schema; zero duplicate IDs across all ledgers.
2. **`[R02]` Controlled Scope, Kind, Strength & 100% Falsifiers:** Every fact, dead end, and rule carries non-empty controlled `scope` tags, valid `kind`/`strength`/`tier`, and every fact and rule has a non-empty concrete `wrong_if` falsifier.
3. **`[R03]` Tier-1 Quarantine (`core/`):** `core/*.md` forbids un-scoped single-box lab diaries, raw chronological run logs, and internal codenames.
4. **`[R04]` Mandatory Chapter Anatomy:** Every `core/*.md` and `hardware/*.md` file has valid frontmatter and all 7 mandatory sections.
5. **`[R05]` Rule Actionability & Gate Refs:** Every rule in `reference/rules.yaml` defines `id`, `title`, `tier`, `scope`, `doc_path`, `rule`, `wrong_if`, `evidence_ids`, and any `gate_ref` resolves to an existing script in `scripts/` or gate key in `reference/gates.yaml`.
6. **`[R06]` 1:1 `rules.yaml` SSOT Parity Against Prose:** Whenever a rule's `doc_path` exists on disk, its `OPT-XX` ID MUST appear in that chapter, and no undefined `OPT-*` ID may appear in prose.
7. **`[R07]` Dead-End Ledger Integrity:** Every row in `reference/dead_ends.jsonl` has valid `category`, `scope`, `measured_delta`, `why_failed`, `revisit_when`, and a `fact_id` that exists in `reference/facts.jsonl`.
8. **`[R08]` Zero Phantom Code References:** Every `scripts/<name>.py` referenced in `rules.yaml`, `gates.yaml`, or documentation MUST exist on disk.
9. **`[R09]` Triage Playbooks & Gate Sanity:** Every `playbooks/triage/T*.md` (when present) includes both a Mermaid `flowchart TD` (`<= 15` nodes) and a Markdown State-Transition Table; all numeric thresholds in `reference/gates.yaml` are finite and in valid ranges.
10. **`[R10]` Version-Pinned Errata & Reference Completeness:** Every `ops/*.md` file carries `versions:` and `reverify_by: YYYY-MM-DD`; `reference/glossary.md` and `reference/bibliography.md` exist in full-repo builds.
11. **`[R11]` Agent-Ready Size & Formatting Bounds:** `README.md <= 120` lines, `SKILL.md <= 300` lines, `skills/*/SKILL.md <= 300` lines, `skills/evals/evals.json` has `>= 3` positive and `>= 2` negative cases per skill when present, and Markdown bullet lines are `<= 600` characters.
12. **`[R12]` Retraction & Anti-Leak Lock (Zero Exceptions):** Zero internal agent names, private filesystem paths, internal harness/mesh tool names, internal issue-tracker IDs, dollar/compute cost figures, or credential shapes anywhere in the repository; active rules in `rules.yaml` must never cite a `retracted` fact ID as live proof.
13. **`[R13]` GFM-Clean Anchors Only:** Pandoc `{#id}` heading suffixes are banned; use standard GFM heading slugs or `<a id="..."></a>`.
14. **`[R14]` Zero Dangling IDs & Links:** Every `evidence_ids` entry in `rules.yaml`, every `fact_id` in `dead_ends.jsonl`, and every relative Markdown file/anchor link across present files resolves cleanly.
15. **`[R15]` Escaped Pipes in Markdown Tables:** Literal `|` inside Markdown table cells (including inline backticks) must be escaped as `\|`.
16. **`[R16]` Schema Presence & Strength Calibration:** All 5 JSON schema files under `scripts/schemas/` exist and parse cleanly; `kind: retraction` facts MUST have `strength: retracted`, and non-retraction facts MUST NOT have `strength: retracted`.
