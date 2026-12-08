---
doc_id: case-strix-halo-dense-hybrid-27b
tier: T4:CASE_STUDY
scope: [uma, amd_rdna35_uma, dense_hybrid, kv_codec, spec_decode]
last_verified: 2026-12-08
status: non-normative
---

# Case Study — Dense 27B Hybrid (`GDN` + Full Attention) Single-User `DFlash2` on Strix Halo

> **Quarantine Notice (`T4:CASE_STUDY` / L0):** Non-normative dated empirical dossier (`2026-10` to `2026-11`). Provides concrete end-to-end numbers, dead ends, and retractions backing `core/01..08` and [amd_rdna35_uma.md](../hardware/amd_rdna35_uma.md). Do not treat hardware-specific timings below as universal laws; always re-measure on target silicon.

---

## 1. Platform & Workload Snapshot

- **Silicon:** AMD Ryzen AI Max+ 392 / Radeon 8060S (`gfx1151`, RDNA 3.5, 40 CU / 20 WGP, 32 MB MALL, 32 GB unified LPDDR5X-8000, 24 GiB practical GPU/GTT model budget).
- **Physical bus ceiling:** `256.0 GB/s` paper peak (`PEAK-paper`); `250.8 GB/s` (`98.0%`) tuned wide-vector pure-read (`PK-naive`, `N01`).
- **Model class:** Dense 27B hybrid architecture (`65` total layers: `49` Gated DeltaNet `GDN` recurrent/linear-attention layers + `16` full-attention layers), quantized around `~13.3–13.4 GiB` weights plus `DFlash2` block-diffusion drafter (`~1.18 GiB` weights + shared target `Q6_K` LM head `1.04 GiB`).
- **Why hybrid architecture matters for UMA (`RAM-hybrid`, `KV-maxctx`):** Only 16 of 65 layers accumulate KV cache, yielding `18,432 B/token` at 4-bit rotated KV (`~4x` smaller than a pure-attention 27B model) and enabling up to `90,112`-token served context (`23.46 GiB` peak) within a 24 GiB UMA cap (`KV-maxctx`).
- **Baseline survival barrier (`N76`, `SERVE-dfceiling`, `SD-ram-inverts`):** Unmodified serving could not load the drafter at 32K context on a 32 GB UMA box (`0/5` loads succeeded due to fixed `4 GiB` host reserve subtracting active page cache). Zeroing the engine RAM cache (`SERVE-cacheram`) and applying empirical residency budgeting (`RAM-formula`) unlocked stable 32K–64K single-user speculative serving.

---

## 2. Roofline & Round Loss Budget (`W-dfdeploy-b8w64`, `W-fastprice-1113`)

Every percentage below explicitly states both its **mode** (single-user `DFlash2` 8-row verify round, width 7 fixed) and its **denominator** (`256.0 GB/s` paper peak):

| Component | Bytes / Round | Ideal Floor (`@ 256 GB/s`) | Measured / Deployed Note | Fact ID |
|---|---:|---:|---|---|
| Target verify weights (8 rows) | `13.389 GB` | `52.30 ms` | Dominant term; `72/72` microbench cells `>= 210 GB/s` (`N27`), served census `73–76%` | `W-fastprice-1113`, `N27` |
| Drafter forward + target LM head re-read | `2.219 GB` (`1.176` + `1.043`) | `8.67 ms` | Target LM head is read twice per round (`HOST-lmhead`); drafter ran `12.07 ms` (`184 GB/s` = `72%`) | `W-fastprice-1113`, `HOST-lmhead` |
| **Weight-only round floor** | **`15.61 GB`** | **`60.97 ms`** | Deployed round `78.79 ms` = **`77.4%`** of `256 GB/s` (`95%` = `64.18 ms`) | `W-dfdeploy-b8w64`, `W-fastprice-1113` |
| **All-bytes round floor (+ state, replay, KV)** | **`16.16 GB`** | **`63.1 ms`** | Deployed round `78.79 ms` = **`80.1%`** of `256 GB/s` (`95%` = `66.4 ms`) | `W-fastprice-1113` |

- **Deployed single-user milestone (`W-dfdeploy-b8w64`):** `10/10` paired ABBA wins (`-2.740 +- 0.068 ms/round`, `-3.36%`), lifting served round `81.53 -> 78.79 ms` (`51.2 -> 53.0 tok/s`, acceptance `3.157` tokens/round identical across both arms, `T=0` hashes 100% bit-exact, `klog=0`).
- **Ceiling realism check (`W-fastprice-1113`):** Summing upper bounds of all remaining unbuilt levers on record (`~9.3 ms`) projects `69.45 ms` (`87.8%` weight-only / `90.9%` all-bytes), and historical realization of `40–68%` of paper bounds lands in the **`81–86%`** (`84–89%` all-bytes) band — proving `85%` is reachable via exact/structured work while `95%` at single-user requires structural cross-tensor changes beyond isolated kernel tweaks.
- **Multi-user comparison (`W-xeng-n8`, `W-bsamp3-ab`):** In 8-user batched no-spec serving (`fp16` KV), the same engine reached `91.9 tok/s` aggregate (`87.05 ms/step`, `2.30x` vs `llama.cpp` HIP at `40.0 tok/s`, `W-xeng-n8`), and moving batched greedy argmax into `ForwardTokenBatch`'s tail (`bsamp2`) cut step period `-0.761 +- 0.121 ms/step` (`9/9` pairs, reaching `~85.3 ms` = `~81.1%` whole-round, `W-bsamp3-ab`).

---

## 3. Verified Bit-Exact Levers That Moved the Needle

| Lever | Category | Measured Gain | Exactness Status | Fact IDs |
|---|---|---|---|---|
| **32-row load-time weight interleave (`SN`)** | Memory coalescing | `Q4_K` `B=1`: `156.7 -> 232.0 GB/s` (`+48%`); `B=8`: `150.7 -> 211.9 GB/s`; `0` extra bytes | Bit-exact pure permutation | `W-interleave`, `N27` |
| **Coalesced Markov bias kernel** | Host / drafter loop | `95 ms -> 12 ms` per round (wave32/row, LDS weights, fused add) | Drafts identical `133/133` | `HOST-markov` |
| **Drafter attention `16x` over-read fix (`DRAFTK=2`)** | Spec decode attention | Eliminated `269 MB` requested vs `16.78 MB` unique working set (`+2.45%` in-stack) | Bit-exact | `SD-draftk`, `SD-draftk-fix` |
| **Fused sibling projections (`gate+up`, `k+v`)** | Launch / tail reduction | Packed `IQ3` `+2.50%` (`n=9`); `IQ4_XS` B8 `+1.41%`; `KVFUSE` `-1.04 +- 0.82%` | Bit-exact (`memcmp == 0`) | `N85`, `W-kvfuse-deployed` |
| **Nontemporal GDN state streaming (`GDNNT`)** | MALL cache hygiene | `N=8` biz `-2.46 +- 0.40 ms/tok` (`9/9` pairs, equal `55.1 W`); `N=1` flip `-0.152 +- 0.069 ms/round` | Bit-exact (`12/12` replies) | `W-gdnnt-ab`, `W-gdnnt1-flip-1115` |
| **Batched projection + attention pipeline fix** | Host / launch overhead | `-3.9 ms/round` (`-2.8%`) | Bit-exact | `N39` |
| **Disk-backed full-context state restore** | Serving TTFT | `64,615`-token state (`2.0 GB`) restored in `4.1 s` vs `184.7 s` prefill | Bit-exact up to last row | `W-gate7-diskfull` |

---

## 4. Speculative Acceptance & Exactness Lessons (`SD-accept`, `SD-b7`, `SD-lookup`)

- **Per-class acceptance at 33.7K context (`SD-accept`, draft 7 fixed):** prose `2.255` accepted (`3.261` tok/round), code `2.236` (`3.236`), JSON `2.524` (`3.531`). Acceptance decays with depth (`63.8%` at `~625` tok → `49.6%` at `~8,580` tok, `SD-depth`), while short-context code/JSON saturate width 7 (`7.7/8.0` tok/round, `SD-ceiling-clip`).
- **Batch-invariance root cause (`SD-b7`):** Width 6 broke bit-exactness not because of floating-point arithmetic, but because `11/19` verify-path dispatch sites selected kernels by batch width.
- **Exact by default (`SD-exact-scope`, `SD-fastmode`, `SD-policy`):** Adaptive timing-driven draft policies change greedy text across runs; fixed width-7 stays default exact, while non-exact fast levers remain strictly opt-in.

---

## 5. Key Dead Ends & Retractions (Do Not Repeat)

### Measured Dead Ends
- **`DEAD-10` (`HOST-fuse-null`):** Fusing residual-add + RMSNorm removed `128` launches/round with `~0 ms` served speedup (and `+1.00 ms/tok` slower at `N=1` when starving a MALL preload window).
- **`DEAD-11` (`W-g1-noserved`):** Moving `attn_gate` GEMV to a side stream beside GDN recurrence saved `20 us/layer` in microbench but gave `0 ms` in served rounds (single DRAM bus is zero-sum).
- **`DEAD-16` (`N40`):** Non-bit-exact `SN IQ3` kernel failed the KLD gate (`6.3e-4` to `1.1e-3`, top-1 `97.7–99.6%`) and was barred from default exact mode.
- **`DEAD-17` / `DEAD-18` (`ATT-k95-miss`, `ATT-reader-v2`):** Issue-count and peak-cycle attention rewrites predicted `1.2–1.6x` / `146–219 GB/s` but measured `0.94–1.03x` / `35.5 GB/s` at 32K/8-row due to unmodeled LDS latency (`4.439 TB/s`, `PK-lds`) and WMMA non-co-issue (`ATT-wmma-noco`).
- **`DEAD-19` (`W-n1tile`):** Enlarging single-user split-K KV tiles regressed `+0.93 ms/tok` (`0/9` faster).
- **`DEAD-23` / `DEAD-24` / `DEAD-25` (`SD-draft6`, `SD-lookup-quality`, `SD-fixed4-retract`):** Width 6 lost code `-10.1%` / JSON `-17.2%` and failed KLD; prompt-lookup fast mode had `0` net gain on 12-prompt retest with `0.76` mean KLD tail at 49K; fixed width 4 lost across 5 content classes.
- **`DEAD-26` (`W-dact4-flip-1116`):** 4-bit drafter activations cut acceptance `-1.9%` (`-4.6%` prose), losing more `tok/s` than the `0.6–1.0 ms` saved.
- **`DEAD-31` / `DEAD-33` (`PF-fclk-fix`, `GDN-split`):** Pinning `FCLK` max reversed `+10%` to `-8.7%` + ring timeouts; bit-exact GDN chunk split regressed decode `-1.3%` to `-1.8%`.

### Historical Retractions (Quarantined — Never Cite as Current Truth)
- **`RETRACT-253` (RETRACTED):** `253.4 GB/s` was the `99%` line (`0.99 × 256.0`), not a measured DRAM ceiling; inflated `% of peak` claims by `~1` percentage point (`PEAK-99line`).
- **`RETRACT-warmup` (RETRACTED, `DEAD-07`):** A fake `-18 ms/round` (`+12%` tok/s) launch-fusion claim came from failing to drop cold warm-up position 1.
- **`RETRACT-armletter` (RETRACTED, `DEAD-08`):** Phantom `+14%` to `+27%` decode wins came from an unintended env-flag letter mismatch between arms.
- **`RETRACT-aluclaim` (RETRACTED, `DEAD-13`):** Claiming batch-8 decode GEMV was ALU-issue bound was disproved when removing `68` vector instructions made the kernel `11 us` slower.
- **`RETRACT-wmma-verify` (RETRACTED, `DEAD-22`):** A "2.15x WMMA verify from 8K" claim collapsed to `0.90–1.56 tok/s` at 32K context and was retracted the same morning.
- **`HOST-idle-retract` (RETRACTED):** Claiming "47 of 156 ms (30%) idle gaps" came from serialized profiler inflation; true host idle was `~1.3 ms/tok`.
- **`RETRACT-launchcount` (RETRACTED):** `1,714` kernels/round came from a 5-row round; a full 8-row served round issues `1,906` kernels.
