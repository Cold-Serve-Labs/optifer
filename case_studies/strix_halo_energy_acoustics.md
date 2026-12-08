---
doc_id: case-strix-halo-energy-acoustics
tier: T4:CASE_STUDY
scope: [uma, amd_rdna35_uma, energy_thermal]
last_verified: 2026-12-08
status: non-normative
---

# Case Study — Shared-TDP Energy, Thermal Cliffs, Fan Acoustics & ROCm Spinners on Strix Halo

> **Quarantine Notice (`T4:CASE_STUDY` / L0):** Non-normative dated empirical dossier (`2026-11-30` to `2026-12-02`) from an AMD Strix Halo unified-memory laptop (`gfx1151`, 32 GB non-ECC LPDDR5X). Backs `core/08_serving_energy_and_thermals.md` (`OPT-42..OPT-45`), [amd_rdna35_uma.md](../hardware/amd_rdna35_uma.md) (`OPT-48`, `OPT-50`), and [rocm_kfd_errata.md](../ops/rocm_kfd_errata.md). Always verify chassis-specific power profiles and EC sensor coupling on new hardware.

---

## 1. Governing Physics on Shared-TDP Unified-Memory Silicon

Three measured physical laws govern efficiency, thermal safety, and acoustics on a shared-TDP APU:
1. **Decode is LPDDR5X bandwidth-bound, not CU-clock-bound:** Pushing extra socket PPT or static GPU SCLK raises voltage and silicon leakage heat toward the `96 °C` non-ECC bit-flip cliff without proportional `tok/s`.
2. **Host CPU spin-waits steal GPU package TDP:** Every spinning host core consumes shared socket wattage directly out of the GPU/fabric budget.
3. **Acoustic annoyance is dominated by fan-speed pumping (`RPM` variance), not steady mid-PWM airflow:** Flattening bursty stock fan ramps simultaneously reduces perceived noise, peak die temperature, and leakage joules per turn.

---

## 2. Power Profiles, SCLK Pareto & The `96 °C` Non-ECC Cliff

### Power-Profile Comparison (`PWR-profile-quiet-1202`, `DEAD-03`)
Measured across `3 × 256`-token turns (`1,138`-token prompt, `IK2_MEMTRIM=0x1f3`, `klog=0`, `95 °C` hard safety abort):

| Platform Profile | Decode `tok/s` | Prefill `tok/s` | Decode Energy (`J/tok`) | Energy / Turn (`J`) | Peak `Tgfx` | Outcome |
|---|---:|---:|---:|---:|---:|---|
| **Quiet** | **`47.94`** (`-0.5%`) | **`1,300.5`** | **`1.291`** (`-14.9%`) | **`378.3`** | **`80.0 °C`** (`-7.0 °C`) | **Winner** — best `J/tok`, coolest, fastest prefill |
| **Balanced** | `48.18` | `977.8` | `1.517` | `461.8` | `87.0 °C` | Baseline |
| **Performance** | Aborted | Aborted | N/A | N/A | **`96.0 °C`** | **Hard safety abort (`>= 95 °C`)** — hit non-ECC bit-flip cliff |

- **Why prior intuition failed:** Prior to measuring, `Quiet` was expected to worsen `J/tok` by stretching turn duration. Because unified-memory decode is bounded by LPDDR5X bandwidth rather than CU frequency, `Quiet` preserved `99.5%` of `Balanced` decode speed while cutting leakage watts (`-14.9% J/tok`) and dropping peak `Tgfx` by `7.0 °C`.

### Manual GPU SCLK Pinning Pareto (`PWR-sclk-pareto-1130`, `DEAD-01`)
- Pinning manual SCLK (`s0=s1` + top `FCLK`) across `1,400–2,000 MHz` saved **`0 W`** and regressed decode **`-5%` to `-28%`** versus `auto` (`62.40 tok/s @ 55 W = 0.882 J/tok`).
- Only compute-bound `4K` prefill benefited from high fixed SCLK (`2,100 MHz`: `+20.7%` prefill, `1,916.5` vs `1,588.2 tok/s`, at `~10%` lower `J/tok`, `klog=0`).

### Non-ECC Undervolting Ban (`PWR-noundervolt-1201`, `DEAD-02`)
- Two independent hardware faults at `96 °C` produced proven single-bit virtual-address flips (`1 << 38` and `1 << 35`) on non-ECC `gfx1151`.
- Global Curve Optimizer / SMU undervolting saves only `~1 W` while narrowing voltage margin die-wide — permanently prohibited (`OPT-42`) on non-ECC unified-memory silicon.

---

## 3. EC Sensor Coupling & Flat `55%` Fan Plateau (`PWR-sensor-ec-1202`, `PWR-fan-plateau-1202`)

- **EC sensor coupling verified first (`PWR-sensor-ec-1202`):** Matched GPU decode (`65.2 W` mean, `Tgfx max 94.0 °C`, `Tctl max 91.8 °C`) drove stock fans to `5,448 / 6,000 RPM` (`fan1`) and `5,326 / 5,800 RPM` (`fan2`), whereas short `~21 s` CPU-only bursts (`87.2 W`, `Tctl max 94.9 °C`, `Tgfx 54.7 °C`) lagged at `3,764 / 3,900 RPM` — proving the EC responds directly to GPU IOD heat even after `BlockingSync` quiets the CPU.
- **Flat `55%` PWM plateau (`55–82 °C`) + `100%` wall at `88 °C` (`PWR-fan-plateau-1202`):**

| Metric | Stock Steep Curve | Flat `55%` Plateau | Plateau + `+12%` Twin-Fan Detune | Delta (Plateau vs Stock) |
|---|---:|---:|---:|---|
| Pumping ramps (`> 300 RPM / 5s`) | `29` | **`0`** | `0` | **`-100%` (eliminated)** |
| `fan1` speed std-dev (`σ`) | `580 RPM` | **`42 RPM`** | — | **`-93%`** |
| `fan2` speed std-dev (`σ`) | `493 RPM` | **`0 RPM`** | — | **`-100%`** |
| Peak acoustic proxy (`50·log10(max RPM)`, relative dipole scaling) | `189.3` | **`184.5`** | — | **`-4.8 dB` (relative)** |
| Peak `Tgfx` (any sensor) | `84.0 °C` (`84.4 °C`) | **`81.0 °C`** (`81.9 °C`) | **`80.0 °C`** | **`-3.0 °C`** (`-4.0 °C` detuned) |
| Energy per turn | `693 J` | **`659 J`** | **`653 J`** | **`-4.9%`** (`-5.8%` detuned) |

- **Twin-fan beat detuning note (`PWR-fan-plateau-1202`):** Adding `+12%` PWM offset between CPU and GPU fans cooled `Tgfx` an extra `1.0 °C` (`-5.8%` J/turn) but yielded only `4.1%` actual RPM offset; a larger PWM offset is required to cross `>= 8%` RPM separation and eliminate `0.5–4 Hz` acoustic beating.

---

## 4. Loaded-Idle KFD Leak, `BlockingSync`, and the `AsyncEventsLoop` Spinner

### Loaded-Idle Power Tax (`PWR-idle-leak-1202`, `DEAD-37`)
- Keeping an inference server loaded at zero traffic (`4` open KFD queues, `19.26 GiB` GTT) drew **`25.82 W`** vs **`21.59 W`** baseline — a continuous **`+4.23 W` mean (`+3.96 W` median)** leak (`101.4 Wh/day`, equivalent to **`~17,248` decode tokens/hour** wasted at `0.882 J/tok`) because open KFD queues inhibit deep GFXOFF sleep. Always tear down or unload idle servers between sessions (`OPT-45`).

### `hipDeviceScheduleBlockingSync` Speedup (`PWR-blocksync-1130`)
- Replacing default HIP spin-wait with `hipDeviceScheduleBlockingSync` (`IK2_BLOCKING_SYNC=1`) cut process CPU usage from `192%` to `102%` (`-90%` host spin core) and returned shared APU TDP headroom to the GPU, lifting decode **`+3.9%` to `+12.0%`** across runs (e.g., `4K` code `50.7 -> 55.4 tok/s`, `+9.3%`; speculative code `46.7 -> 48.5 tok/s`, `+3.9%`).

### Root Cause of the Remaining `95%` Spinner & Experiment 4 ABBA Negative Result (`PWR-hsa-spinner-1202`, `PWR-direct-dispatch-neg-1202`, `DEAD-04`)
- **Live root cause (`PWR-hsa-spinner-1202`):** Even with `IK2_BLOCKING_SYNC=1` keeping the decode worker sleeping (`7.83%` CPU), `libhsa-runtime64.so.1` (`Runtime::AsyncEventsLoop`) still spins at **`94.8–97.6%` CPU** (`wchan=0`, `State=R`) and overrides `taskset` affinity back to `0-23` inside `os::CreateThread` unless `HSA_OVERRIDE_CPU_AFFINITY_DEBUG=0`. Under `AMD_DIRECT_DISPATCH=1`, `HwQueueTracker::ActiveSignal` skips converting `DefaultSignal` to `InterruptSignal` when `activeWait_==0`, leaving `EopEvent()==NULL`.
- **CCD topology trap (`PWR-hsa-spinner-1202`):** On dual-CCD Ryzen AI Max+ 392, physical CCDs are `[[0-5, 12-17], [6-11, 18-23]]` with `amdgpu` IRQ on CCD0 (`CPU 2`); naive `taskset -c 8-23` splits host workers across both L3 domains (`OPT-50`).
- **Experiment 4 Balanced ABBA (`Quiet <= 78 °C`, `klog=0`, `PWR-direct-dispatch-neg-1202`):**

| Metric | Control (`AMD_DIRECT_DISPATCH=1`) | Candidate (`AMD_DIRECT_DISPATCH=0` + `HSA_OVERRIDE_CPU_AFFINITY_DEBUG=0` + CCD0 pin) | Delta / Verdict |
|---|---:|---:|---|
| `AsyncEventsLoop` CPU / `wchan` | `94.8%` top (`103.8%` total), `wchan=0` | `9.5%` top (`14.4%` total), `wchan=kfd_wait_on_events` | Spinner killed |
| Indirect-dispatch threads | Baseline | **`50+` extra threads spawned** | High host overhead |
| Adaptive `DFlash2` proposals | `216` (r3) / `107` (r4) | `66` (r3) / `45` (r4) | **Collapsed** |
| Effective decode `tok/s` | **`49.49`** (`56.15` dec) | `41.78` | **`-15.6%` REGRESSION** |
| Package power (`W`) | `59.96 W` | `59.62 W` | `-0.34 W` (negligible) |
| Energy per token (`J/tok`) | **`1.228 J/tok`** | `1.434 J/tok` | **`+16.8%` WORSE** |
| `T=0` cross-run SHA-256 parity | **`3/3` identical** | **`0/3` (broken)** | **Exactness FAIL** |

- **Decision (`OPT-48`, `DEAD-04`):** **AVOID `AMD_DIRECT_DISPATCH=0`.** Keep `AMD_DIRECT_DISPATCH=1` until upstream ROCclr patches `HwQueueTracker::ActiveSignal` to create an `InterruptSignal` when `activeWait_==0`.
