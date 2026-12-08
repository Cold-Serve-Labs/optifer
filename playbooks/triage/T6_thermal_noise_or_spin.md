---
doc_id: triage-t6-thermal-noise-or-spin
tier: T1:UNIV
scope: [any, uma, amd_rdna35_uma, energy_thermal]
last_verified: 2026-12-08
---

# T6: Thermal Cliff, Fan Pumping, or Host CPU Spinner Triage

**Symptom Scope:** Die temperature crosses `90 C` caution or trips the `95 C` hard safety abort (near the `96 C` non-ECC single-bit VA hardware flip cliff), decode `J/tok` degrades, fan RPM pumps noisily, a host thread spins at `~95%` CPU stealing shared package TDP, or idle wall power stays elevated after benchmarking. Do **not** undervolt non-ECC silicon (`DEAD-02`) and do **not** set `AMD_DIRECT_DISPATCH=0` on `gfx1151` (`DEAD-04`).

## 1. Visual Debugging Loop

```mermaid
flowchart TD
    S0["Temp >= 90 C, Fan Pumping, High J/tok, or 95% CPU Spin"] --> L0{"L0: Die Temp >= 95.0 C or Non-ECC Undervolt Active?"}
    L0 -->|"Yes (HARD ABORT)"| F0["HALT Workload Immediately; Remove Undervolt & Performance Profile"]
    L0 -->|"Safe (< 95 C)"| L1{"L1: Power Profile = Performance or Manual Decode SCLK Pin?"}
    L1 -->|"Yes"| F1["Switch to Quiet or Balanced + Auto GPU SCLK"]
    L1 -->|"No"| L2{"L2: Host Worker Spinning (Missing BlockingSync)?"}
    L2 -->|"Worker Spin"| F2["Enable hipDeviceScheduleBlockingSync"]
    L2 -->|"ROCm AsyncEventsLoop"| F3["KEEP AMD_DIRECT_DISPATCH=1; Verify Single-CCD Affinity"]
    L2 -->|"No Spin"| L3{"L3: Steep Stock Fan Curve Causing >300 RPM/5s Pumping?"}
    L3 -->|"Yes"| F4["Verify EC Coupling; Apply Flat 55% Fan Plateau + 88 C Wall"]
    L3 -->|"No"| L4{"L4: Idle Server Leaking +4.23 W Between Sessions?"}
    L4 -->|"Yes"| F5["Tear Down / Unload Idle Server KFD Queues"]
    L4 -->|"Clean"| DONE["Pass check_uma_env + Step-Period ABBA -> DONE"]
    F0 --> V0{"Re-Run check_uma_env + Thermal/Energy Check"}
    F1 --> V0
    F2 --> V0
    F3 --> V0
    F4 --> V0
    F5 --> V0
    V0 -->|"Resolved"| DONE
    V0 -->|"Unresolved (< 3 Strikes)"| L0
    V0 -->|"3 Strikes"| STOP3["CIRCUIT BREAKER: Enforce Quiet Cap & Escalate"]
```

## 2. Deterministic State-Transition Table

| State | Trigger | Minimal Probe | Threshold | Next State | Stop/Escalate |
|---|---|---|---|---|---|
| **S0** | High die temp, fan pumping, high `J/tok`, or CPU spin | Run `python3 scripts/optifer.py triage --symptom T6` + `scripts/check_uma_env.py --json` | Read `Tgfx`/`Tctl`, power profile, CPU thread `%`/`wchan`, `klog` | L0 | Hard safety abort immediately at `>= 95.0 C` (`OPT-42`) |
| **L0** | Entry from `S0` or retry | Check die temp vs `90 C` caution / `95 C` abort and verify zero Curve Optimizer / SMU undervolting (`OPT-42`) | Temp `< 95.0 C`, zero non-ECC undervolting, `klog=0` | L1 or F0 | Two proven `96 C` single-bit VA flips on non-ECC `gfx1151` (`DEAD-02`) |
| **F0** | `>= 95 C` cliff or undervolt active | Halt workload, revert any undervolt (`DEAD-02`), exit `Performance` profile (`DEAD-03`), verify `klog=0` | Die temp cools `< 85 C` and zero VA/page faults | V0 | Never trade non-ECC bit integrity for `~1 W` savings |
| **L1** | Thermal emergency cleared | Inspect platform power profile and GPU SCLK pin state (`OPT-43`) | `Quiet` or `Balanced` profile with automatic GPU SCLK for UMA decode | L2 or F1 | `Performance` trips `96 C` (`DEAD-03`); manual SCLK pin loses `-5%..-28%` decode (`DEAD-01`) |
| **F1** | `Performance` profile or SCLK pin | Switch to `Quiet` (matches `Balanced` decode `-0.5%`, `-14.9%` J/tok, `-7.0 C`) or `Balanced` with auto SCLK (`OPT-43`) | Peak `Tgfx <= 87 C` (`80 C` in `Quiet`) and lower `J/tok` | V0 | Reserve high fixed SCLK (`2100 MHz`) strictly for compute-bound `>= 4K` prefill if thermal headroom allows |
| **L2** | Power profile optimal | Inspect per-thread CPU `%` and `/proc/<pid>/task/<tid>/wchan` (`OPT-45`, `OPT-48`, `OPT-50`) | Decode worker sleeping (`BlockingSync`); identify if spinner is `Runtime::AsyncEventsLoop` (`wchan=0`, `~95%` CPU) | L3, F2, or F3 | Distinguish application worker spin (fixable) from ROCm `AsyncEventsLoop` spin (DO NOT flip `AMD_DIRECT_DISPATCH=0`) |
| **F2** | Decode worker spinning (`~192%` CPU) | Enable `hipDeviceScheduleBlockingSync` (`OPT-45`) and keep host threads on the same physical CCD as the `amdgpu` IRQ (`OPT-50`) | Host CPU drops `192% -> ~102%`; decode lifts `+3.9%` to `+12.0%` via redirected TDP | V0 | Score host-sync levers on full **step period**, not inner forward ms (`OPT-09`) |
| **F3** | `libhsa` `AsyncEventsLoop` (`~95%` CPU) | **KEEP `AMD_DIRECT_DISPATCH=1`** (`OPT-48`, `DEAD-04`); document known ROCclr `ActiveSignal` spin until upstream fixes `DefaultSignal -> InterruptSignal` | Avoid `-15.6%` tok/s regression, `+16.8%` J/tok loss, and `0/3` `T=0` parity break | V0 | Setting `AMD_DIRECT_DISPATCH=0` is a confirmed dead end (`DEAD-04`) |
| **L3** | Host sync & dispatch clean | Measure `> 300 RPM / 5s` ramps and fan RPM standard deviation under bursty load (`OPT-44`) | Smooth fan acoustics; EC coupled to GPU IOD heat | L4 or F4 | Verify EC sensor sees GPU heat before applying a custom fan curve (`PWR-sensor-ec-1202`) |
| **F4** | Acoustic fan pumping | Replace steep stock curve with a flat mid-PWM plateau (`55%` across `55-82 C`) + hard `100%` safety wall at `88 C` (`OPT-44`) | `> 300 RPM/5s` ramps `29 -> 0`, fan1 sigma `-93%`, peak `Tgfx` `-3.0 C`, J/turn `-4.9%` | V0 | Request human sign-off before persisting OS-level fan-curve changes |
| **L4** | Active load thermals & acoustics green | Measure idle wall power with server loaded vs stopped (`OPT-45`, `DEAD-37`) | Idle server unloaded when no human session is active | F5 or DONE | Leaving open KFD queues leaks `+4.23 W` (`101.4 Wh/day`, `DEAD-37`) |
| **F5** | Idle GPU server loaded | Tear down or unload idle inference server between sessions (`OPT-45`) | Wall power returns to no-server baseline (`0` open KFD queues) | V0 | Make server teardown mandatory at end of every benchmark gate |
| **V0** | Post-fix verification | Run `python3 scripts/check_uma_env.py --json` + step-period ABBA (`scripts/verify_ab.py`, temp drift `<= 5 C`) | Exit code `0`, `Tgfx < 90 C`, `klog=0`, `T=0` parity intact | DONE, L0, or STOP3 | `3` strikes -> `STOP3` circuit breaker |
| **DONE** | Thermal, energy & spin state green | Record power-domain-labeled `J/tok` (`OPT-05`) in `playbooks/deploy_gate_checklist.md` | `check_uma_env.py` exits `0` | DONE | Cleared to run or deploy |
| **STOP3** | `3` consecutive misses | Lock `Quiet` profile + `95 C` abort monitor; pause heavy runs until cooling or upstream driver fix lands | Report telemetry log and power domain | STOP3 | Never bypass `95 C` thermal abort |

## 3. One-Variable Protocol & Dead-End Guards
- **Log `PREDICT` & `wrong_if` before every change** (e.g., `PREDICT: switching Balanced -> Quiet cuts J/tok >= 10% and peak Tgfx >= 5 C within 1% decode tok/s; wrong_if: decode drops > 3% or Tgfx >= 90 C`).
- **Known dead ends to skip (`python3 scripts/optifer.py dead-ends --category energy_thermal`):** `DEAD-01` (manual decode SCLK pinning), `DEAD-02` (non-ECC undervolting), `DEAD-03` (`Performance` profile for laptop UMA decode), `DEAD-04` (`AMD_DIRECT_DISPATCH=0` on `gfx1151`), `DEAD-37` (leaving idle GPU server loaded).
