---
doc_id: reference-bibliography
tier: T1:UNIV
scope: [any, uma, amd_rdna35_uma, apple_metal_uma, nvidia_cuda, intel_xpu]
last_verified: 2026-12-08
---

# Bibliography — Peer Repositories, Hardware Manuals & Primary Papers

Every external repository, hardware manual, engineering guide, and primary paper referenced in Cold-Serve Optifer v2 is listed below. Zero synthetic or unverified DOIs/URLs are included.

## 1. Peer Inference & Kernel Optimization Repositories (Positioning Boundary)

| Repository | Primary Scope | How Optifer v2 Complements It |
|---|---|---|
| `sybil-solutions/inference-optimisation-skill` (`https://github.com/sybil-solutions/inference-optimisation-skill`) | Flag-level server hill-climbing across `vLLM`, `SGLang`, `llama.cpp`, and `ExLlama` | Optifer starts *below the flags* (quantized kernel physics, launch-geometry fill, rotated KV codecs, KLD gates, shared-TDP thermals) and routes flag sweeps there when flags suffice. |
| `alesha-pro/inference-optimization-playbook` (`https://github.com/alesha-pro/inference-optimization-playbook`) | Multi-GPU discrete PCIe RAM-offload MoE playbooks and serving recipes | Optifer owns resident and unified-memory (`UMA`) single-box physics, citing PCIe RAM offload only as a `T2:HW_DIFF` boundary in [hardware/discrete_nvidia_cuda.md](../hardware/discrete_nvidia_cuda.md). |
| `amd/skills` (`https://github.com/amd/skills`) | Vendor ROCm tool-installation wrappers (`rocm-doctor`, `apu-memory-tuner`, `rocprof-compute`) | Optifer teaches what vendor counters distort (e.g., unserialized `rocprofv3` overlap, `OPT-47`) and which kernel/runtime levers move end-to-end latency. |
| `infCraft/kopt` (`https://github.com/infCraft/kopt`) | Discrete datacenter NVIDIA CUDA/Hopper single-kernel optimization skills | Optifer owns end-to-end served local LLM rounds (prefill + decode + KV codec + single-bus spec verify + host loop + thermals) across UMA GPUs and Apple Silicon. |
| `mit-han-lab/KernelWiki` (`https://github.com/mit-han-lab/KernelWiki`) | Structured CUDA kernel optimization pattern index and retrieval wiki | Optifer adapts structured symptom/hardware indices to full-stack local inference with fail-closed ABBA/KLD/UMA gate scripts and retraction tracking. |
| `jax-ml/scaling-book` (`https://jax-ml.github.io/scaling-book/`) | First-principles roofline, sharding, and accelerator throughput textbook (*How to Scale Your Model*) | Pedagogical inspiration for explicit roofline derivations; Optifer extends the method to quantized single-box consumer UMA inference. |
| `gpu-mode/lectures` (`https://github.com/gpu-mode/lectures`) | Open community GPU kernel programming and profiling lecture series | Complementary foundational GPU programming material; Optifer adds fail-closed exactness/KLD and end-to-end served-round gates. |

## 1b. Cold-Serve Evaluation Engines & Case-Study Models

| Name | Role & Provenance | Where Referenced |
|---|---|---|
| `tubo` (`https://coldservelabs.com`) | Cold-Serve Labs' HIP/ROCm local inference engine fork (coalesced `SN` repacking, `turbo4/5/6` rotated KV codecs, exactness & energy instrumentation). | `ops/engine_flag_errata.md`, `case_studies/` |
| `gufo` (v0.31–v0.35 snapshots) | Upstream open-source HIP/ROCm inference engine used as the base for `tubo` and dense-hybrid case-study measurements. | `ops/engine_flag_errata.md`, `case_studies/strix_halo_dense_hybrid_27b.md` |
| `maya-ik2` (`IK2_*` env prefix) | Custom HIP quantized decode and grouped-WMMA prefill kernel backend for sparse MoE evaluation (`IK2_*` controls runtime ablation/diagnostic toggles). | `ops/engine_flag_errata.md`, `case_studies/strix_halo_moe_inkling_2_mini.md` |
| `Inkling-2-Mini` | 26B-class looped sparse MoE model (`128` experts, `8` active, native `NVFP4`/`MXFP8` experts) evaluated on Strix Halo UMA (`T4:CASE_STUDY`). | `case_studies/strix_halo_moe_inkling_2_mini.md` |
| `EF-apex MiniPlus V3` | 27B-class dense hybrid (`GDN` + softmax attention) model evaluated for `DFlash2` speculative rounds and `turbo6` KV on Strix Halo UMA (`T4:CASE_STUDY`). | `case_studies/strix_halo_dense_hybrid_27b.md` |

## 2. Vendor Architecture Manuals & Official Performance Guides

| Area | Title | Source / Publisher | Verified URL | Relevance (`OPT-*`) |
|---|---|---|---|---|
| AMD RDNA 3 ISA | *AMD RDNA 3 Instruction Set Architecture Reference Guide* (70650) | AMD (Feb 2023 / rev. Aug 2024) | `https://docs.amd.com/v/u/en-US/rdna3-shader-instruction-set-architecture-feb-2023_0` | `OPT-04`, `OPT-16`, `OPT-20`, `OPT-47` |
| AMD RDNA 3.5 ISA | *AMD RDNA 3.5 Instruction Set Architecture (ISA) Reference Guide* (announcement & 70649 index) | AMD GPUOpen (Sep 2024) | `https://gpuopen.com/amd-rdna-3-5-isa/` | `OPT-04`, `OPT-47`, `OPT-49`, `OPT-50` |
| AMD Occupancy | *Occupancy Explained* | François Guthmann, AMD GPUOpen (Dec 2023 / upd. Jun 2024) | `https://gpuopen.com/learn/occupancy-explained/` | `OPT-20`, `OPT-25`, `OPT-50` |
| AMD LDS Bank Conflicts | *Understanding AMD GPU LDS and Bank Conflicts* (CK Tile) | AMD ROCm Composable Kernel Docs | `https://rocm.docs.amd.com/projects/composable_kernel/en/latest/conceptual/ck_tile/hardware/lds_bank_conflicts.html` | `OPT-04`, `OPT-25`, `OPT-50` |
| AMD LDS Swizzle | *Avoiding LDS Bank Conflicts on AMD GPUs Using CK-Tile Framework* | Haocong Wang et al., AMD ROCm Blogs (Jul 2025) | `https://rocm.blogs.amd.com/software-tools-optimization/lds-bank-conflict/README.html` | `OPT-25`, `OPT-37`, `OPT-50` |
| AMD Matrix Rates | *AMD Matrix Instruction Calculator* (MFMA / WMMA throughput & register layout) | AMD ROCm | `https://github.com/ROCm/amd_matrix_instruction_calculator` | `OPT-04`, `OPT-36`, `OPT-47` |
| AMD HIP Performance | *HIP Performance Guidelines* | AMD ROCm / HIP Docs | `https://rocm.docs.amd.com/projects/HIP/en/develop/_sources/how-to/performance_guidelines.rst` | `OPT-18`, `OPT-20`, `OPT-47` |
| AMD Profiler Model | *ROCm Compute Profiler (rocprofiler-compute) — RDNA 3 Performance Model* | AMD ROCm Docs | `https://rocm.docs.amd.com/projects/rocprofiler-compute/en/develop/conceptual/rdna/rdna-performance-model.html` | `OPT-03`, `OPT-24`, `OPT-47` |
| AMD Attention Decode | *Attention Decode on AMD MI450 GPUs: A Gluon Kernel Optimization Guide* | Pengzhan Zhao et al., AMD ROCm Blogs (Jul 2026) | `https://rocm.blogs.amd.com/software-tools-optimization/gluon-attention-decode-mi450/README.html` | `OPT-24`, `OPT-25`, `OPT-29` |
| NVIDIA CUDA Practice | *CUDA C++ Best Practices Guide* (v13.4) | NVIDIA (2026) | `https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html` | `OPT-18`, `OPT-53`, `OPT-54` |
| RDNA 3 Microbench | *Microbenchmarking AMD's RDNA 3 Graphics Architecture* | Chester Lam, Chips and Cheese (Jan 2023) | `https://chipsandcheese.com/p/microbenchmarking-amds-rdna-3-graphics-architecture` | `OPT-03`, `OPT-04`, `OPT-50` |
| First-Principles DL | *Making Deep Learning Go Brrrr From First Principles* | Horace He (2022) | `https://horace.io/brrr_intro.html` | `OPT-01`, `OPT-03`, `OPT-36` |
| CUDA Matmul Worklog | *How to Optimize a CUDA Matmul Kernel for cuBLAS-like Performance: a Worklog* | Simon Boehm (Dec 2022) | `https://siboehm.com/articles/22/CUDA-MMM` | `OPT-18`, `OPT-20`, `OPT-37` |
| Quantized Matvec PR | *Quantized dot products for CUDA mul mat vec* (`llama.cpp` PR #2067) | JohannesGaessler (Jul 2023) | `https://github.com/ggml-org/llama.cpp/pull/2067` | `OPT-18`, `OPT-21`, `OPT-33` |

## 3. Verified Primary Research Papers & Technical Reports

| Identifier | Title | Authors | Year | Verified URL | Relevance (`OPT-*`) |
|---|---|---|---|---|---|
| UCB/EECS-2008-134 | *Roofline: An Insightful Visual Performance Model for Floating-Point Programs and Multicore Architectures* | Samuel Williams, Andrew Waterman, David A. Patterson | 2008 | `https://www2.eecs.berkeley.edu/Pubs/TechRpts/2008/EECS-2008-134.html` | `OPT-01`, `OPT-03`, `OPT-04`, `OPT-36` |
| arXiv:1804.06826 | *Dissecting the NVIDIA Volta GPU Architecture via Microbenchmarking* | Zhe Jia, Marco Maggioni, Benjamin Staiger, Daniele P. Scarpazza | 2018 | `https://arxiv.org/abs/1804.06826` | `OPT-02`, `OPT-03`, `OPT-04` |
| arXiv:2205.14135 | *FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness* | Tri Dao, Daniel Y. Fu, Stefano Ermon, Atri Rudra, Christopher Ré | 2022 | `https://arxiv.org/abs/2205.14135` | `OPT-24`, `OPT-27` |
| arXiv:2307.08691 | *FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning* | Tri Dao | 2023 | `https://arxiv.org/abs/2307.08691` | `OPT-24`, `OPT-27` |
| Stanford CRFM Blog | *Flash-Decoding for Long-Context Inference* | Tri Dao, Daniel Haziza, Francisco Massa, Grigory Sizov | 2023 | `https://crfm.stanford.edu/2023/10/12/flashdecoding.html` | `OPT-24`, `OPT-29` |
| arXiv:2311.01282 | *FlashDecoding++: Faster Large Language Model Inference on GPUs* | Ke Hong et al. | 2023 | `https://arxiv.org/abs/2311.01282` | `OPT-24`, `OPT-25`, `OPT-29` |
| arXiv:2407.08608 | *FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision* | Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar, Pradeep Ramani, Tri Dao | 2024 | `https://arxiv.org/abs/2407.08608` | `OPT-24`, `OPT-27`, `OPT-53` |
| arXiv:2408.11743 | *MARLIN: Mixed-Precision Auto-Regressive Parallel Inference on Large Language Models* | Elias Frantar, Roberto L. Castro, Jiale Chen, Torsten Hoefler, Dan Alistarh | 2024 | `https://arxiv.org/abs/2408.11743` | `OPT-18`, `OPT-21`, `OPT-53` |
| arXiv:2412.06464 | *Gated Delta Networks: Improving Mamba2 with Delta Rule* | Songlin Yang et al. | 2024 | `https://arxiv.org/abs/2412.06464` | `OPT-28`, `OPT-36`, `OPT-40` |
| Elsevier Textbook | *Programming Massively Parallel Processors: A Hands-on Approach* (4th ed., ISBN 978-0-323-91231-0) | Wen-mei W. Hwu, David B. Kirk, Izzat El Hajj | 2022 | `https://shop.elsevier.com/books/programming-massively-parallel-processors/hwu/978-0-323-91231-0` | `OPT-01`, `OPT-17`, `OPT-18`, `OPT-20` |
