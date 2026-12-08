---
doc_id: triage-t1-decode-below-ceiling
tier: T1:UNIV
scope: [any, uma, amd_rdna35_uma, moe, dense_hybrid, kv_codec]
last_verified: 2026-12-08
---

# T1: Decode Below Bandwidth Ceiling Triage

**Symptom Scope:** Served decode runs below `82%` of paper DRAM peak (`scripts/ceiling_calc.py`), or a microbench kernel hits `> 210 GB/s` while end-to-end served rounds stay stuck well above the byte floor. Do **not** tune inner-loop prefetch or trim VALU instructions before checking denominator honesty, launch-geometry last-round fill, coalesced repacking (`SN`), and VGPR/LDS wave occupancy.

## 1. Visual Debugging Loop

```mermaid
flowchart TD
    S0["Decode Below 82% of Paper DRAM Peak"] --> L0{"L0: Denominator, Quiet Box, and Pure-Read Valid?"}
    L0 -->|"No"| F0["Fix Denominator, Drop Pair 1, Pause Noise"]
    L0 -->|"Yes"| L1{"L1: Last-Round Fill >= 0.85?"}
    L1 -->|"No (< 0.85)"| F1["Fix Launch Grid or Split-K Geometry"]
    L1 -->|"Yes"| L2{"L2: Stock Layout Uncoalesced or F32 Bloat?"}
    L2 -->|"Yes"| F2["Apply Load-Time SN Repack or Exact BF16 Ctrl"]
    L2 -->|"No"| L3{"L3: VGPR Spill, LDS Cap, or MALL Dirty?"}
    L3 -->|"Yes"| F3["Restore 12-16 Waves, Shrink LDS, or NT State"]
    L3 -->|"No"| L4{"L4: Served Profile Shows Attention or Bus Clash?"}
    L4 -->|"Yes"| F4["Fix Attn LDS/VALU or Remove Side-Stream Clash"]
    L4 -->|"At Floor"| DONE["Pass verify_ab + verify_kld -> DONE"]
    F0 --> V0{"Re-Run ceiling_calc + Served ABBA"}
    F1 --> V0
    F2 --> V0
    F3 --> V0
    F4 --> V0
    V0 -->|"Resolved"| DONE
    V0 -->|"Unresolved (< 3 Strikes)"| L0
    V0 -->|"3 Strikes"| STOP3["CIRCUIT BREAKER: Re-Profile Served Binary"]
```

## 2. Deterministic State-Transition Table

| State | Trigger | Minimal Probe | Threshold | Next State | Stop/Escalate |
|---|---|---|---|---|---|
| **S0** | Served decode `< 82%` DRAM peak | Run `python3 scripts/optifer.py triage --symptom T1` + `scripts/ceiling_calc.py` | Confirm gap vs paper DRAM peak (`OPT-01`) | L0 | Stop if die temp `>= 95 C` (`T6`) |
| **L0** | Entry from `S0` or retry | Verify `bus_width * rate` peak (`OPT-01`), tuned pure-read (`OPT-02`), quiet box (`OPT-09`), warm-up drop (`OPT-06`), and `AMD_SERIALIZE_KERNEL=3` served profile (`OPT-47`) | Tuned pure-read `>= 95%` paper peak; zero confounds (`DEAD-05`, `DEAD-06`, `DEAD-09`) | L1 or F0 | Never optimize against a naive read loop or `99%` line |
| **F0** | Confounded baseline or wrong denominator | Recompute `ceiling_calc.py`, pause background load, re-profile served binary with removal screening (`OPT-19`) | Clean baseline manifest locked | V0 | Re-check whether gap is real before touching kernels |
| **L1** | Baseline & denominator clean | Compute `rounds = ceil(n_workgroups / resident_slots)` and `last_round_fill` (`OPT-17`) | `last_round_fill >= 0.85` (`reference/gates.yaml`) | L2 or F1 | A `3.4`-round launch caps bandwidth near `85%` regardless of inner loop |
| **F1** | Tail-wave quantization (`< 0.85` fill) | Adjust workgroup tiling / split-K / persistent grid (`OPT-03`, `OPT-17`) without exceeding single-user KV tile limits (`DEAD-19`) | `last_round_fill >= 0.85` | V0 | Never touch inner-loop unrolling while fill is `< 0.85` |
| **L2** | Launch geometry balanced | Compare per-(format, shape, `B1..B8`) GB/s vs tuned pure-read (`OPT-18`, `OPT-21`) and check small controller dtypes (`OPT-23`) | All major shapes `>= 82%` peak; zero unnecessary `F32` exact-in-`BF16` controllers | L3 or F2 | Reject quant formats that cannot reach `>= 82%` BW (`OPT-21`) |
| **F2** | Uncoalesced reads or `F32` controller bloat | Apply load-time coalesced repacking `SN` (`OPT-18`, bit-exact permutation) or halve `BF16`-exact controller tensors (`OPT-23`) | Shape GB/s lifts into `>= 82%` band bit-exact | V0 | Never fuse across global dependencies (`DEAD-14`) or ship non-exact `SN` default (`DEAD-16`) |
| **L3** | Coalescing clean | Inspect compiled ISA VGPRs, scratch spills, LDS bytes/CTA, scalar-cache load, and `GDN` MALL evictions (`OPT-20`, `OPT-28`, `OPT-50`) | `>= 12-16` waves/SIMD, `0` spills, nontemporal (`slc`/`dlc`) streaming on dirty recurrent state | L4 or F3 | Never unroll past occupancy cliff (`DEAD-12`) or ship 6-wave MoE (`DEAD-15`) |
| **F3** | Occupancy cliff or MALL pollution | Cut VGPRs / shrink per-CTA LDS (e.g., `6496 -> 2400 B` for `16`-wave WGP, `OPT-25`), use `sudot4` (`OPT-49`), or add `slc`/`dlc` on `GDN` (`OPT-28`) | Zero scratch spills; wave residency restored | V0 | Re-screen downstream preloads after MALL hygiene improves |
| **L4** | Decode GEMVs healthy | Check `B1`/`B8` attention reader (`OPT-24`), side-stream contention (`OPT-22`), and small-kernel removal screen (`OPT-19`) | Attention reader not LDS/issue stalled; zero DRAM-zero-sum side streams | F4 or DONE | Never overlap two DRAM-bound kernels on one bus (`DEAD-11`) or fuse hidden launches (`DEAD-10`) |
| **F4** | Attention or side-stream stall | Shrink rotated-KV reader LDS/VALU (`OPT-25`) or serialize DRAM-bound side streams (`OPT-22`) | Served round ms drops `>= 2 SE` | V0 | Never trim VALU blindly on DRAM-bound GEMV (`DEAD-13`) |
| **V0** | Post-fix verification | Run `python3 scripts/verify_ab.py <ab.json> --json` and `python3 scripts/verify_kld.py <kld.json> --json` | `>= 9` pairs, `95%` CI excludes `0`, `abs(d)/SE >= 2.0`, bit-exact | DONE, L0, or STOP3 | `3` strikes -> `STOP3` circuit breaker |
| **DONE** | Decode efficiency cleared | Complete `playbooks/deploy_gate_checklist.md` and tear down idle server (`OPT-45`) | All gates exit `0` | DONE | Ready to deploy |
| **STOP3** | `3` consecutive misses | Stop kernel tuning; dump full served `AMD_SERIALIZE_KERNEL=3` profile + removal screen | Escalate for fresh design review | STOP3 | Log reproducible dead ends in `reference/dead_ends.jsonl` |

## 3. One-Variable Protocol & Dead-End Guards
- **Log `PREDICT` & `wrong_if` before every edit** (e.g., `PREDICT: shrinking sm_o LDS to 2400 B restores 16-wave occupancy and cuts 65K g_attn >= 1.2 ms bit-exact; wrong_if: served ABBA delta < 2 SE or memcmp != 0`).
- **Known dead ends to skip (`python3 scripts/optifer.py dead-ends --category decode_kernel`):** `DEAD-10` (launch-count-only fusion), `DEAD-11` (DRAM-zero-sum side streams), `DEAD-12` (K-template VGPR spill), `DEAD-13` (blind VALU trimming), `DEAD-14` (cross-CTA loop_gate fusion), `DEAD-15` (6-wave paired MoE), `DEAD-16` (non-exact SN default).
