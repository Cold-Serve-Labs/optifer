---
doc_id: core-08-serving-energy-and-thermals
tier: T1:UNIV
scope: [any, uma, energy_thermal]
last_verified: 2026-12-08
---

# Core 08 — Unified-Memory Residency, Shared-TDP Energy, Thermals & Host Loops

## 1. Crux & Routing
- **Crux:** Keep unified-memory local servers reliable, quiet, and energy-efficient by gating residency with the empirical UMA formula (never cgroups alone), enforcing a `95 C` thermal abort without non-ECC undervolting, running `Quiet`/`Balanced` profiles with flat mid-PWM fan plateaus, eliminating host CPU spin-waits and idle GPU leaks, and preventing stdio exit deadlocks and NVMe APST wake stalls.
- **Read when:** Sizing maximum context or concurrency on a unified-memory box (`32–128 GB`), tuning `J/tok` or fan acoustics, diagnosing GPU page faults / OOM thrash / thermal aborts, or debugging host-loop hangs and periodic step stalls.
- **Skip when:** You are tuning an isolated inner GPU kernel whose host loop, thermal margin, and UMA budget are already verified healthy (jump to [core/04_memory_bound_decode.md](04_memory_bound_decode.md) or [core/07_compute_bound_prefill.md](07_compute_bound_prefill.md)).
- **Rule IDs:** `OPT-41` .. `OPT-46`

---

## 2. Mental Model & Invariants

Unified-memory laptops, mini-PCs, and compact workstations bind CPU, GPU, memory fabric, and NVMe I/O inside **one shared DRAM pool and one shared thermal/power envelope (TDP)**. Four physical laws govern production serving stability:

### 2.1 Empirical Unified-Memory Residency Formula (Never Cgroups Alone)
On Linux UMA systems, graphics allocations in the Graphics Translation Table (`GTT`) / TTM page pool are **not** billed against standard process `cgroup` `memory.max` limits (`RAM-cgroup`, `DEAD-36`), and raw `/proc/meminfo` `MemAvailable` drops vary by `> 5 GiB` across identical loads due to page-cache eviction noise. Gate every model load using the empirical residency formula (`RAM-formula`):

$$\text{need}_{\text{GiB}} = 1.05 \times \text{filesize}_{\text{GiB}} + 0.67 + 0.50 \cdot \mathbb{I}_{\text{drafter}} + N_{\text{ckpt}} \cdot \frac{150 + 0.003925 \cdot \text{ctx}}{1024} + \text{cache\_ram}_{\text{GiB}} + \frac{\text{ctx} \cdot b_{\text{KV}}}{2^{30}}$$

- **Hybrid KV slope:** Compute `b_KV` strictly from full-attention layer count, never total parameter count (`RAM-hybrid`).
- **Hard residency bar:** Keep total GPU (`GTT`/`fdinfo`) + CPU (`RSS`) residency within `<= 95%` of the real GPU pool cap (`gates.yaml` -> `uma_thermal_memory_gate.max_gpu_pool_fraction`), and **hard-abort** if `MemAvailable < 0.5 GiB` (`min_available_mem_gib`). Every published memory figure must name **both** actual context fill and combined GPU + CPU totals (e.g., full `262,000`-token `turbo6` fill peaked at `21.02 GiB` GTT + `0.79 GiB` steady RSS = `~21.35 GiB` all-in with `609 MiB` min `MemAvailable`, `W-fullfill-262k-1127`).

### 2.2 Non-ECC `96 C` Thermal Cliff & Power-Profile Pareto Physics
On non-ECC unified-memory silicon, thermal headroom is a **correctness boundary**, not merely a comfort preference:
- **Hard `95 C` abort & zero undervolting:** Two independent single-bit virtual-address hardware flips (`1 << 38` and `1 << 35`) were proven at `96 C` (`Tjmax`) on non-ECC unified-memory silicon (`PWR-noundervolt-1201`; see [case_studies/strix_halo_energy_acoustics.md](../case_studies/strix_halo_energy_acoustics.md)). Enforce caution at `90 C` and hard abort at `95 C` (`uma_thermal_memory_gate`). Never apply global Curve Optimizer / SMU undervolting on non-ECC UMA silicon: it saves `~1 W` while narrowing voltage margins system-wide (`DEAD-02`).
- **`Quiet` / `Balanced` + `auto` SCLK beats `Performance` and manual pins:** Because UMA decode is DRAM-bandwidth-bound, pushing socket PPT via `Performance` raises voltage and leakage heat without adding `tok/s`, tripping the `95 C` abort at `96.0 C` (`DEAD-03`). Live `3 x 256` runs proved `Quiet` matched `Balanced` decode (`47.94` vs. `48.18 tok/s`), beat `Balanced` prefill (`1,300.5` vs. `977.8`), cut decode `J/tok` **`-14.9%`** (`1.291` vs. `1.517`), and ran **`-7.0 C`** cooler (`80.0` vs. `87.0 C`, `PWR-profile-quiet-1202`).
- **Avoid manual GPU SCLK pins for decode:** Pinning `s0=s1` (`1400–2000 MHz`) saved `0 W` and lost `-5%..-28%` decode vs. `auto` (`62.40 tok/s @ 55 W = 0.882 J/tok`, `PWR-sclk-pareto-1130`, `DEAD-01`).

### 2.3 Flat Mid-PWM Fan Plateaus Beat Steep Stock Curves
Human acoustic annoyance tracks rapid fan-speed modulation ("pumping"), not steady airflow — and hotter silicon draws more static leakage current. After verifying that the Embedded Controller (`EC`) actively responds to GPU IOD heat (`PWR-sensor-ec-1202`), replacing steep stock fan ramps with a **flat `55%` PWM plateau across `55–82 C` plus a `100%` safety wall at `88 C`** improved every metric simultaneously (`PWR-fan-plateau-1202`):
- Acoustic pumping (`> 300 RPM / 5 s` ramps): `29 -> 0`.
- Fan RPM variance (`sigma`): fan1 `580 -> 42 RPM` (`-93%`), fan2 `493 -> 0 RPM` (`-100%`).
- Peak die temperature (`Tgfx`): `84.0 -> 81.0 C` (`-3.0 C`).
- Energy per turn: `693 -> 659 J` (`-4.9%` via lower thermal leakage).

### 2.4 Host Spin-Waits, Idle Leaks, Stdio Deadlocks & NVMe APST Stalls
Four host-side defects silently steal `4%–12%` of throughput or hang serving loops:
1. **Blocking host-GPU synchronization:** Default busy-wait GPU sync pins a host CPU core at `100%`, stealing shared package TDP straight from the GPU. Enabling blocking host-GPU synchronization instead of spin-wait polling (e.g., blocking-sync device schedule flags in HIP or CUDA) frees the spinning core and returns shared power headroom to decode (`PWR-blocksync-1130`; concrete ROCm/HIP symbol and Strix Halo measurements live in [hardware/amd_rdna35_uma.md](../hardware/amd_rdna35_uma.md) and [case_studies/strix_halo_energy_acoustics.md](../case_studies/strix_halo_energy_acoustics.md)).
2. **Loaded-idle GPU context leak:** Leaving an idle inference server loaded with open GPU compute contexts prevents deep GPU sleep states and wastes continuous power (`PWR-idle-leak-1202`, `DEAD-37`; see [case_studies/strix_halo_energy_acoustics.md](../case_studies/strix_halo_energy_acoustics.md) for measured Strix Halo KFD queue draw). Tear down or unload servers between sessions.
3. **Stdio exit deadlock & file-backed `mmap` DMA:** A detached stdin reader thread sitting in `getline()` holds glibc's `FILE` lock; shutting down via `exit()` or `fflush(NULL)` deadlocks forever waiting on stdin (`W-prexit-1125`, `DEAD-38`). Flush `stdout`/`stderr` explicitly and terminate with `_Exit()`. During model load under memory pressure, never issue direct `hipMemcpyAsync` H2D from file-backed GGUF `mmap` (`2–58 MB/s` crawl); stage through a small pinned host-buffer ring (`HOST-mmap-h2d-1122`, `DEAD-35`).
4. **NVMe APST wake stalls:** If token embeddings are read from SSD on demand (`pread`), NVMe Autonomous Power State Transition (`APST`) sleeps after `>= 110 ms` idle and injects `~8.4 ms` wake spikes (`229` slow reads > `1 ms` per `1,087` steps). Capping APST latency tolerance (e.g., `5000 us`) cut slow reads `229 -> 0` and per-step decode fetch `1.828 -> 0.144 ms` (`W-embbuf-wake`, `W-apst-cap-step`).

---

## 3. Decision Flowchart / Table

```mermaid
flowchart TD
    U0["Prepare or audit UMA serving host"] --> U1["Run scripts/check_uma_env.py --model-gib X --kv-gib Y"]
    U1 --> U2{"MemAvailable >= 0.5 GiB AND residency <= 95% pool?"}
    U2 -->|"No"| MFIX["Shrink ctx, enable turbo6 KV, or reclaim page cache (OPT-41)"]
    U2 -->|"Yes"| U3{"Die temp >= 90 C or CPU spinner >= 85%?"}
    U3 -->|"Temp >= 95 C"| ABORT["HARD ABORT: switch Quiet/Balanced + flat 55% fan plateau (OPT-42..44)"]
    U3 -->|"Spinner"| SFIX["Enable BlockingSync; check HW diff OPT-48 if ROCm AsyncEventsLoop (OPT-45)"]
    U3 -->|"Clean"| U4{"Periodic ~8 ms step stalls or exit hang?"}
    U4 -->|"Yes"| HFIX["Cap NVMe APST tolerance; use _Exit() & pinned load ring (OPT-46)"]
    U4 -->|"No"| GO["PASS: Host ready for production serving or ABBA"]
```

| Serving Domain | Healthy Baseline | Fail / Abort Threshold (`gates.yaml`) | Primary Fix |
|---|---|---|---|
| UMA memory headroom | `need <= 95%` GPU pool, `MemAvail >= 0.5 GiB` | `MemAvail < 0.5 GiB` or pool `> 95%` | Empirical formula check; never rely on cgroups (`OPT-41`) |
| Thermal safety (non-ECC) | `<= 85 C` (`Quiet`/`Balanced`, `auto` SCLK) | Caution `90 C`, **Abort `95 C`** | Drop `Performance`; forbid undervolting (`OPT-42`, `OPT-43`) |
| Fan acoustics & leakage | Flat `55%` PWM (`55–82 C`) + `100%` at `88 C` | Steep stock ramps (`> 300 RPM / 5 s`) | Verify EC coupling then flatten curve (`OPT-44`) |
| Host CPU sync & idle | `BlockingSync=1`, server torn down when idle | CPU spinner `>= 85%` or `+4 W` idle leak | Enable `BlockingSync`; unload idle queues (`OPT-45`) |
| Shutdown & storage I/O | Explicit flush + `_Exit()`; pinned load ring; APST capped | Exit hang, `< 100 MB/s` load, `> 1 ms` pread | Fix stdio lock, ring buffer, APST cap (`OPT-46`) |

---

## 4. What to Do (Atomic Rule Cards)

- **ID & Scope:** `OPT-41` · `[T1:UNIV | uma]`
  - **Title:** Size unified-memory headroom with the empirical residency formula, never cgroups or `MemAvailable` drops alone
  - **Action:** Gate model loads using `need = filesize * 1.05 + compute_buffers + drafter + ctx * kv_bytes_per_token` against the real GPU/GTT pool cap (aborting if `MemAvailable < 0.5 GiB`), because Linux cgroup limits exclude device-pooled UMA memory and every memory claim must state both context fill and GPU+CPU totals.
  - **Falsifier / Override (`wrong_if`):** Discrete GPU deployment with dedicated VRAM and hard driver OOM boundaries where host cgroups do not mix with VRAM.
  - **Gate:** `scripts/check_uma_env.py`
  - **Evidence:** `RAM-formula`, `RAM-hybrid`, `RAM-cgroup`, `W-fullfill-262k-1127`, `DEAD-36`

- **ID & Scope:** `OPT-42` · `[T1:UNIV | uma, energy_thermal]`
  - **Title:** Enforce a hard `95 C` thermal abort and never undervolt non-ECC unified-memory silicon
  - **Action:** Monitor GPU/SoC temperature continuously with caution at `90 C` and hard abort at `95 C`, and forbid global Curve Optimizer / SMU undervolting on non-ECC unified-memory silicon where `96 C` single-bit VA hardware flips cause silent corruption.
  - **Falsifier / Override (`wrong_if`):** Server-class hardware provides full end-to-end ECC memory and verified thermal margin `> 15 C` below `Tjmax`.
  - **Gate:** `scripts/check_uma_env.py`
  - **Evidence:** `PWR-noundervolt-1201`, `PWR-profile-quiet-1202`, `DEAD-02`

- **ID & Scope:** `OPT-43` · `[T1:UNIV | uma, energy_thermal]`
  - **Title:** Prefer `Quiet` or `Balanced` power profiles over `Performance` and keep GPU SCLK on `auto` for UMA decode
  - **Action:** Run sustained unified-memory decode under `Quiet`/`Balanced` power profiles with automatic GPU SCLK rather than `Performance` or manual SCLK pins; bandwidth-bound decode preserves speed while cutting `J/tok` (`~15%`), die temperature (`~7 C`), and avoiding the `96 C` thermal cliff.
  - **Falsifier / Override (`wrong_if`):** Workload is continuous compute-bound long-prompt prefill on a chassis with ample sustained thermal headroom.
  - **Gate:** `scripts/check_uma_env.py`
  - **Evidence:** `PWR-profile-quiet-1202`, `PWR-sclk-pareto-1130`, `DEAD-01`, `DEAD-03`

- **ID & Scope:** `OPT-44` · `[T1:UNIV | uma, energy_thermal]`
  - **Title:** Replace steep stock fan curves with a flat mid-PWM plateau and an `88 C` safety wall
  - **Action:** After verifying EC sensor coupling to GPU heat, use a flat mid-PWM fan plateau (e.g., `55%` across `55–82 C` with a `100%` safety wall at `88 C`) instead of steep stock curves to eliminate acoustic pumping (`-93%` RPM variance), lower peak die temperature, and cut `J/turn` via reduced silicon leakage.
  - **Falsifier / Override (`wrong_if`):** Chassis fan controller lacks user-space curve control or already maintains flat RPM variance `< 50 RPM` under bursty prefill.
  - **Gate:** `scripts/check_uma_env.py`
  - **Evidence:** `PWR-sensor-ec-1202`, `PWR-fan-plateau-1202`

- **ID & Scope:** `OPT-45` · `[T1:UNIV | uma, energy_thermal]`
  - **Title:** Eliminate host CPU spin-waits via blocking host-GPU sync and tear down idle GPU contexts between sessions
  - **Action:** Enable blocking host-GPU synchronization instead of spin-wait polling (e.g., blocking-sync device schedule flags in HIP or CUDA) so spinning CPU cores do not steal shared package TDP from the GPU, and tear down or unload idle inference servers holding open GPU contexts to restore deep sleep states.
  - **Falsifier / Override (`wrong_if`):** Dedicated server with separate CPU/GPU power budgets and strict sub-10 ms cold-start SLA requiring hot residency.
  - **Gate:** `scripts/check_uma_env.py`
  - **Evidence:** `PWR-blocksync-1130`, `PWR-idle-leak-1202`, `DEAD-37`

- **ID & Scope:** `OPT-46` · `[T1:UNIV | any, uma]`
  - **Title:** Prevent clean-exit stdio deadlocks and NVMe APST wake stalls in served loops
  - **Action:** Never terminate a server holding a blocking stdin reader via `exit()` or `fflush(NULL)` (flush `stdout`/`stderr` and call `_Exit()`), avoid direct DMA H2D from file-backed GGUF `mmap`s under memory pressure, and bound NVMe APST latency tolerance if embedding reads wake the SSD mid-step.
  - **Falsifier / Override (`wrong_if`):** Server uses fully non-blocking I/O without stdin reader threads and stores all embeddings resident in GPU/RAM.
  - **Gate:** `scripts/check_uma_env.py`
  - **Evidence:** `W-prexit-1125`, `HOST-mmap-h2d-1122`, `W-apst-cap-step`, `W-embbuf-wake`, `DEAD-35`, `DEAD-38`

---

## 5. What NOT to Do (Anti-Patterns & Dead Ends)

| Dead End ID | Attempted Lever | Measured Delta | Root Failure Mechanism | Revisit When |
|---|---|---|---|---|
| `DEAD-01` | Manual GPU SCLK pinning (`s0=s1` + top FCLK) (`PWR-sclk-pareto-1130`) | `0 W` saved; `-5%` to `-28%` decode regression | Static SCLK steals shared package TDP from LPDDR5X memory fabric | Compute-bound `>= 4K` prefill where high fixed SCLK lifts WMMA |
| `DEAD-02` | Curve Optimizer / SMU undervolting on non-ECC UMA (`PWR-noundervolt-1201`) | `~1 W` saved; two proven `96 C` single-bit VA hardware flips | Global undervolt narrows margin on non-ECC addressing paths near Tjmax | Hardware provides full end-to-end ECC SRAM + DRAM |
| `DEAD-03` | `Performance` profile for sustained laptop decode (`PWR-profile-quiet-1202`) | Tripped `95 C` abort at `96.0 C`; `Quiet` won `-14.9% J/tok`, `-7.0 C` | Extra socket PPT adds voltage/leakage heat without lifting DRAM BW | Workstation chassis with `> 100 W` cooling on compute-bound prefill |
| `DEAD-35` | Direct `hipMemcpyAsync` H2D from file-backed GGUF `mmap` (`HOST-mmap-h2d-1122`) | Model load crawled at `2–58 MB/s` under memory pressure | Page-faulting `mmap` inside DMA loop serialized I/O and stalled copy engine | Weights staged via buffered reads into a pinned host ring |
| `DEAD-36` | Linux cgroup `memory.max` as UMA residency cap (`RAM-cgroup`) | GTT allocations bypassed cgroup silently until host OOM/thrash | Device-pooled GTT/TTM memory is excluded from standard process cgroups | Kernel DRM cgroup controller accounts GTT/UMA end-to-end |
| `DEAD-37` | Parking idle server loaded with open KFD queues (`PWR-idle-leak-1202`) | Leaked `+4.23 W` continuous (`101.4 Wh/day`) | Open user queues inhibit deep GPU `GFXOFF` sleep states | Driver cleanly suspends queues returning wall power within `0.2 W` |
| `DEAD-38` | `exit()` or `fflush(NULL)` with blocking stdin thread (`W-prexit-1125`) | Hung indefinitely on shutdown | Detached `getline()` thread holds glibc stdin lock; `fflush(NULL)` blocks forever | Non-blocking `poll`/`select` stdin with shutdown pipe |

---

## 6. What to Check (Executable Gates & Exit Criteria)

Run the read-only Linux/UMA preflight probe before loading models or starting benchmarks:

```bash
# 1. Verify fail-closed preflight self-tests (thermal abort, low MemAvail, spinner)
python3 scripts/check_uma_env.py --self-test

# 2. Audit live UMA host for a 14.16 GiB model + 5.0 GiB KV + drafter
python3 scripts/check_uma_env.py --model-gib 14.16 --kv-gib 5.0 --drafter --json

# 3. Query symptom triage T5 (OOM/UMA) or T6 (thermal/fan/spinner)
python3 scripts/optifer.py triage --symptom T6 --scope uma --json
```

**Binary Pass/Fail Exit Criteria (from `reference/gates.yaml` -> `uma_thermal_memory_gate`):**
- `scripts/check_uma_env.py` exits `0`: `MemAvailable >= 0.5 GiB`, predicted residency `<= 95%` of real GPU/GTT pool (`OPT-41`).
- Die temperature `< 90 C` (caution `90 C`, hard abort `>= 95 C`), kernel log clean (`require_clean_klog == true`, `OPT-42`).
- Zero unmitigated host CPU spinners `>= 85%` (`OPT-45`; see [hardware/amd_rdna35_uma.md](../hardware/amd_rdna35_uma.md) `OPT-48` for ROCm `AsyncEventsLoop`).

---

## 7. Common Traps & Symptom Hooks

| Trap / Symptom | Root Mechanism | Cheapest Discriminating Probe | Triage Playbook |
|---|---|---|---|
| Host OOM/thrash despite `cgroup` `memory.max` set | Device GTT/TTM memory bypasses Linux process cgroups | Run `scripts/check_uma_env.py --model-gib X --kv-gib Y --json` | [T5_oom_or_uma_thrash.md](../playbooks/triage/T5_oom_or_uma_thrash.md) |
| GPU hits `95–96 C` or silent corrupted tokens occur | `Performance` profile or non-ECC undervolting near `Tjmax` | Check hwmon temp & `dmesg`; switch to `Quiet` + `55%` fan plateau (`OPT-42..44`) | [T6_thermal_noise_or_spin.md](../playbooks/triage/T6_thermal_noise_or_spin.md) |
| Host process burns `~190%` CPU while decode lags | Default host-GPU spin-wait stealing shared APU TDP | Enable blocking host-GPU sync and re-check CPU% via `scripts/check_uma_env.py` | [T6_thermal_noise_or_spin.md](../playbooks/triage/T6_thermal_noise_or_spin.md) |
| Periodic `~8.4 ms` decode spikes or server exit hangs | NVMe APST sleep wake on `pread`, or `fflush(NULL)` stdin deadlock | Check NVMe APST latency tolerance (`5000 us`) and `_Exit()` path (`OPT-46`) | [T5_oom_or_uma_thrash.md](../playbooks/triage/T5_oom_or_uma_thrash.md) |
