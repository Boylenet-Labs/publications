# Three Compute Engines, One Package: Concurrent CPU + Arc Vulkan + NPU 3720 Execution and Cross-Platform OpenVINO Numerical Bugs on Arrow Lake-S

*How much useful computation can we extract from hardware people already own?*

**Author:** Matthew Boyle (`132790785+mcboyle@users.noreply.github.com`) · Boylenet Labs  
**Date:** `2026-12-20` · **Status:** Local staged engineering article draft (zero external publication actions taken)  
**Companion Source:** `Boylenet-Labs/triad` `main` (`31c281e490c632c8ba0216be8ab9b6e07a77e59f`, Apache-2.0)  
**Receipts & Reproducer:** Bundled under [`receipts/`](receipts/), [`figures/`](figures/), and [`repro/`](repro/) (verified by [`SHA256SUMS`](SHA256SUMS))

---

> **Read This First — Scope, Telemetry & Limitations**
>
> Before citing any number in this article, note five concrete limits of the current dataset:
>
> 1. **RAPL telemetry, NOT external wall-meter power:** Every watt figure below comes from on-package Intel RAPL MSR counters (`pkg`, `psys`, `core`, and `uncore` exposed via Linux `powercap`; receipts record `"on-package Intel RAPL (not external wall meter)"`). `psys` coverage is platform-defined by firmware/SoC rails and has **not** been calibrated against an external AC wall meter; do not treat `psys` as AC wall draw.
> 2. **Short measurement windows:** The 3-node synchronized scaling experiment uses **3 × 32.0 s** NTP-aligned common windows (plus 3.0 s ramp-up and 3.0 s tail). It does **not** yet cover a 30-minute sustained thermal soak or multi-hour tail-latency study.
> 3. **Active PL1 capping and consecutive-phase soak:** `throttle_pl1_any=True` occurred on **all 12/12 per-node measurements** across all 6 phases of the 3-node run (`throttle_pl2_any=False`, `throttle_pl4_any=False`, `PROCHOT=False`, max `63.0–65.0°C`). Nodes running back-to-back active phases showed measurable PL1 soak (`61.954–62.973 W / 242.25–250.00 sent/s` dropping to `54.324–55.634 W / 222.22–231.35 sent/s`).
> 4. **Mixed serving runtime versions across nodes:** In the 3-node run, Nodes A and B ran Ollama `0.40.18` (loaded Vulkan model footprint `vulkan_size_vram_bytes = 460,817,693` bytes) while Node C ran Ollama `0.40.12` (`vulkan_size_vram_bytes = 460,062,719` bytes), though all three verified full Vulkan offload (`25/25 layers offloaded to Vulkan0`, `size_vram == size`).
> 5. **Empirical numerical agreement, NOT mathematical immunity:** On FP32 `all-MiniLM-L6-v2`, NPU 3720 static `batch=1` passed our `>= 0.99` FP32 parity gate (`cos_min = 0.999996` in v1.0, `0.999997` in v1.1), and Arc iGPU at default `f16` also passed (`cos_min = 0.999996`). Separately, on the QDQ INT8 model, `INFERENCE_PRECISION_HINT=f32` (tested on GPU and CPU) and `EXECUTION_MODE_HINT=ACCURACY` (tested on GPU only) eliminated all `NaN`s and matched the CPU-quantized `f32` reference (`cos_vs_cpu_quant_f32_pooled = 1.0`), while scoring **`cos_vs_cpu_fp32_pooled = 0.987687`** — below the `0.99` FP32 gate due to INT8 quantization error, not the `f16` overflow bug. Always validate outputs on your own model, compiler build, and input distribution.

---

## 1. Motivation: The Idle Silicon Inside a 35 W Desktop Package

A mainstream consumer Intel Core Ultra 5 235T (Arrow Lake-S, 35 W base TDP class) ships with **three distinct compute engines** sharing one package and DDR5 memory controller:

- **CPU:** 14 cores (6P + 8E, `intel64`), exposed to OpenVINO `2026.4.1` with `BF16`, `FP32`, `FP16`, `INT8`.
- **Integrated Arc GPU:** `0x8086:0x7d67` (48 EUs, `arch=v12.70.4`), exposed via Mesa `26.2.4` Vulkan (`Vulkan API 1.4.354`, conformance `1.4.0.0`, ANV driver) and Intel `compute-runtime` `libze-intel-gpu1 26.05.37020.3-1`.
- **NPU 3720 (`Intel(R) AI Boost`):** `0x8086:0xad1d`, driven by `intel_vpu` with `intel-level-zero-npu` / `intel-driver-compiler-npu` / `intel-fw-npu` `1.39.1` (`NPU_COMPILER_VERSION=524293`).

In default desktop deployments, at least two of those three engines sit idle while the third runs AI workloads. That leaves a practical engineering question directly aligned with the Boylenet Labs mission — *how much useful computation can we extract from hardware people already own?*

Two things have to be true before running all three engines concurrently is worth recommending:

1. **Performance and energy transparency:** Concurrency has to beat single-engine execution inside the same power envelope, with honest accounting for PL1/PL2/PL4 throttling, shared DDR5 bandwidth contention, and on-package RAPL boundaries.
2. **Numerical correctness:** Offloading embeddings or quantized models to an NPU or iGPU is worse than useless if the runtime silently emits duplicated batch rows or 100% `NaN` tensors.

This study measures both — single-node concurrency, 3-node counterbalanced horizontal scaling, and **two distinct silent numerical bugs** we reproduced and isolated in OpenVINO `2026.4.1` on Linux `7.0.0`.

---

## 2. Testbed & Experimental Methodology

All experiments ran on Ubuntu `26.04.1 LTS` (Linux `7.0.0`) across same-SKU Intel Core Ultra 5 235T machines (`arrow_lake_node_a`, `arrow_lake_node_b`, `arrow_lake_node_c`).

### 2.1 Software Stack & Checkpoints

- **OpenVINO:** `2026.4.1-22982-e213a147257-releases/2026/4` (`openvino==2026.4.1`, `tokenizers==0.23.3`, `numpy==2.5.5`).
- **NPU userspace:** `intel-level-zero-npu`, `intel-driver-compiler-npu`, `intel-fw-npu` `1.39.1.20261119-44517102376~ubuntu26.04`, `libze1 1.28.2-2`, `NPU_COMPILER_VERSION=524293`, `CompilerType.DRIVER`.
- **iGPU userspace:** `mesa-vulkan-drivers 26.2.4-1ubuntu1~26.04.1`, `libvulkan1 1.4.341.0-1` (`Vulkan API 1.4.354`), `libze-intel-gpu1 26.05.37020.3-1`, `intel-opencl-icd 26.05.37020.3-1`.
- **Embedding model:** `Xenova/all-MiniLM-L6-v2` (`seq=256`), SHA-256 verified in both `arrow_lake_npu_40411.json` and `arc_f16_nan_triage.json`:
  - `model.onnx`: `759c3cd2b7fe7e93933ad23c4c9181b7396442a2ed746ec7c1d46192c469c46e`
  - `model_quantized.onnx`: `afdb6f1a0e45b715d0bb9b11772f032c399babd23bfc31fed1c170afc848bdb1`
  - `tokenizer.json`: `da0e79933b9ed51798a3ae27893d3c5fa4a201126cef75586296df9b4d2c62a0`
- **LLM decode workload:** `qwen2.5-coder:0.5b` served by ephemeral Ollama Vulkan backend (`OLLAMA_VULKAN=1`, `OLLAMA_IGPU_ENABLE=1`, `num_predict=256`, `temperature=0`). The v1.0 single-node run used Ollama `0.40.18`; the v1.1 3-node run added `OLLAMA_NUM_PARALLEL=1`, `q8_0` KV cache, `seed=42`, and `stream=true` (Nodes A/B on `0.40.18`, Node C on `0.40.12`). Setting `OLLAMA_IGPU_ENABLE=1` alongside `OLLAMA_VULKAN=1` is required so Arrow Lake iGPU is not filtered out.

*Offload notation:* In `llama.cpp`/Ollama logs, `qwen2.5-coder:0.5b` prints `offloaded 25/25 layers to GPU` (24 repeating transformer blocks plus 1 output layer). On v1.0, `Vulkan0` (`Intel(R) Graphics (ARL)`, `pci_id=0000:00:02.0`, `total="22.6 GiB"`, `available="20.3 GiB"`) allocated `373.71 MiB` model buffer + `48.00 MiB` KV buffer. On v1.1, the receipt records `25/25 layers offloaded to Vulkan0` and `size_vram == size` on all three nodes (`460,817,693` B on A/B, `460,062,719` B on C) without logging a separate transformer-block count.

### 2.2 Power Accounting Rules

We read wrap-safe monotonic energy deltas from Linux `powercap` `intel-rapl:*` MSR domains (`pkg`, `psys`, `core`, `uncore`), preferring MSR domains over MMIO duplicates (`triad/rapl.py`). Because RAPL `pkg` measures package energy and `psys` reflects platform-defined SoC/board rails without external AC wall-outlet calibration, our primary tables report **both** `pkg` and `psys` and explicitly distinguish (note §4.2's per-node soak discussion reports `pkg` deltas directly):

- **Total power efficiency:** `throughput / measured_W`
- **Incremental power efficiency:** `throughput / (measured_W - idle_W)`

Reporting only incremental efficiency flatters low-power accelerators when idle draw is high; reporting only total efficiency hides marginal energy cost per additional job on an already-powered host. We publish both denominators side by side.

---

## 3. Single-Node Results: Orthogonal Pair vs Power-Capped Triad

The v1.0 single-node suite (`receipts/arrow_lake_triad_benchmark.json`) sweeps six phases on one Core Ultra 5 235T using 12-second aligned Intel RAPL `pkg` / `psys` averages: idle, each engine solo, the `NPU + Arc Vulkan` pair, and the full three-engine Triad.

![Arrow Lake-S Triad Throughput and Intel RAPL Power](figures/triad_throughput_power.png)

| Phase | CPU FP32 (`b=6`, `sent/s`) | CPU Util / Ret | NPU 3720 FP32 (`b=1`, `sent/s`) | NPU Util / Ret | Arc Vulkan (`tok/s` dec / pref) | Arc Act / Ret | Pkg Temp (avg / max) | Intel RAPL `pkg` / `psys` (12 s avg W) | Throttle Flags |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `idle_baseline` | — | `1.45%` util | — | `0.0%` util | — | `0.0%` act | 38.5 / 41.0°C | **12.21 W / 34.46 W** | none |
| `solo_cpu` | **153.28** | `85.88%` util (`100%`) | — | `0.0%` util | — | `0.0%` act | 59.0 / 66.0°C | **74.75 W / 127.89 W** | PL1, PL2 |
| `solo_arc_vulkan` | — | `13.47%` util | — | `0.0%` util | **22.05 / 1343.15** | `59.32%` act (`100%`) | 44.8 / 46.0°C | **21.73 W / 49.89 W** | PL4 |
| `solo_npu_3720` | — | `1.63%` util | **158.38** | `100.0%` util (`100%`) | — | `0.0%` act | **41.5 / 45.0°C** | **17.20 W / 44.14 W** | none |
| `pair_npu_plus_arc_vulkan` | — | `13.66%` util | **156.97** | `100.0%` util (`99.11%` ret) | **21.23 / 1163.77** | `58.76%` act (`96.28%` ret) | 43.3 / 46.0°C | **26.76 W / 59.26 W** | PL4 |
| `triad_cpu_plus_arc_vulkan_plus_npu` | **125.74** | `88.88%` util (`82.03%` ret) | **117.84** | `100.0%` util (`74.40%` ret) | **12.29 / 653.13** | `80.9%` act (`55.74%` ret) | 57.7 / 64.0°C | **66.63 W / 118.21 W** | PL1, PL2 |

*Legend & timing detail:* `util` / `act` denote hardware busy percentages from the receipt (`cpu_util_pct`, `npu_util_pct`, `gpu_active_pct`); `ret` denotes throughput retained relative to each engine's solo phase. Kernel decode rates (`eval_tok_per_s_kernel`) are shown in the table; corresponding wall-clock decode rates inside the receipt are `21.94` (`solo_arc_vulkan`), `21.13` (`pair_npu_plus_arc_vulkan`), and `12.23 tok/s` (`triad`). In `solo_arc_vulkan` and `pair_npu_plus_arc_vulkan`, the final 256-token request completed cleanly inside the inter-phase cooldown window with zero overlap. `30s` `core`/`uncore` subdomain windows are recorded inside the receipt where updated (with notes where windows span cooldown edges).

### 3.1 Solo NPU 3720 vs 14-Core CPU on FP32 Embeddings

Using static `batch=1` with `AsyncInferQueue(jobs=4)` (to avoid `openvino#40411`, detailed in Section 5), the NPU 3720 slightly **outperforms** all 14 CPU cores on `all-MiniLM-L6-v2` FP32 embeddings while leaving the CPU nearly idle (`1.63%` util) and 17.5°C cooler on average (`41.5°C` vs `59.0°C`):

| Metric (`all-MiniLM-L6-v2` FP32, `seq=256`) | NPU 3720 (`b=1`) | 14-Core CPU (`b=6`) | Ratio (NPU / CPU) |
| --- | ---: | ---: | ---: |
| Throughput (`sent/s`) | 158.38 | 153.28 | `1.033×` |
| Total RAPL `pkg` power (W) | 17.20 | 74.75 | `0.230×` |
| Incremental `pkg` above `12.21 W` idle (W) | 4.99 | 62.54 | `0.080×` |
| `sent/s` per total `pkg` W | **9.21** | 2.05 | **`4.49×`** |
| `sent/s` per incremental `pkg` W | **31.74** | 2.45 | **`12.95×`** |
| Total RAPL `psys` power (W) | 44.14 | 127.89 | `0.345×` |
| Incremental `psys` above `34.46 W` idle (W) | 9.68 | 93.43 | `0.104×` |
| `sent/s` per total `psys` W | **3.59** | 1.20 | **`2.99×`** |
| `sent/s` per incremental `psys` W | **16.36** | 1.64 | **`9.97×`** |

Even after stepping up from package-only `pkg` to the broader platform domain `psys` (still on-platform RAPL telemetry rather than AC wall draw), the NPU delivers **`2.99×`** total and **`9.97×`** incremental efficiency over the CPU — with zero throttling flags.

### 3.2 Near-Orthogonal Pair vs Full Triad

![Triad Engine Retention and Incremental RAPL pkg Power Additivity](figures/triad_retention_and_additivity.png)

When **only** the NPU and Arc iGPU run together (`pair_npu_plus_arc_vulkan`), they barely interfere:

- **Throughput retention:** NPU retains **`99.11%`** (`156.97` vs `158.38 sent/s`); Arc Vulkan retains **`96.28%`** (`21.23` vs `22.05 tok/s` kernel; prompt eval `1163.77` vs `1343.15 tok/s`).
- **Linear incremental power additivity:**
  - RAPL `pkg`: `+4.99 W` (solo NPU) + `+9.52 W` (solo Arc) = **`+14.51 W`** predicted vs **`+14.55 W`** measured (`26.76 W` total, `+0.04 W` residual).
  - RAPL `psys`: `+9.68 W` (solo NPU) + `+15.43 W` (solo Arc) = **`+25.11 W`** predicted vs **`+24.80 W`** measured (`59.26 W` total, `-0.31 W` residual).

When the CPU joins (`triad_cpu_plus_arc_vulkan_plus_npu`), aggregate output climbs sharply:

- **`243.58 sent/s`** combined embeddings (`125.74` CPU + `117.84` NPU — **`+58.91%`** over solo CPU) **plus `12.29 tok/s`** concurrent `qwen2.5-coder:0.5b` decode (`653.13 tok/s` prompt).
- **Lower RAPL power than `solo_cpu` in this 12 s window:** The full Triad drew **`66.63 W pkg` / `118.21 W psys`** — **`8.12 W` lower `pkg` and `9.68 W` lower `psys`** than `solo_cpu` (`74.75 W / 127.89 W`). Both `solo_cpu` and full Triad were `PL1`/`PL2`-limited during their respective 12-second aligned windows, so absolute watts depend on PL budget state and window placement rather than representing an unconstrained energy reduction.

Why did full Triad slow each individual engine (`82.03%` CPU, `74.40%` NPU, `55.74%` Arc retention)? **Package power capping, not thermal panic.** `PROCHOT` remained `False` (`57.7°C` avg / `64.0°C` max), while `throttle_pl1_any=True` and `throttle_pl2_any=True` engaged, pulling NPU mean clock from `1595.5 → 1233.1 MHz` and Arc active mean clock from `489.6 → 353.7 MHz` alongside shared DDR5 bandwidth contention.

---

## 4. Three-Node Synchronized Scaling (v1.1)

Even `solo_cpu` alone already triggered `PL1` and `PL2` capping on a single package, and running all three engines together shares that same power ceiling. Scaling out across **three same-SKU Arrow Lake-S machines** eliminates *cross-node* shared-package contention (each node remains constrained inside its own per-package PL1 limit).

To avoid ordering bias, `receipts/triad_3node_scaling.json` (SHA-256 `73b44661d57f57847c26b14b1807a08e702ace01182986b6f0eb49e38e16c914`) runs **three counterbalanced trials** (`1→3`, `3→1`, `1→3`) across `arrow_lake_node_a`, `arrow_lake_node_b`, and `arrow_lake_node_c`:

- **Synchronization:** Two peer nodes synced directly to Node A via `chrony` NTP. Measured offsets at ready were `2.2624e-05 s` (Node A), `-3.325e-06 s` (Node B), and `1.7e-08 s` (Node C) — max absolute offset across all trials: **`0.0226 ms`**.
- **Measurement window:** `3.0 s` ramp-up + **`32.0 s`** common wall-clock window (`measured_rapl_dt_s` `31.9986–32.0000 s`) + `3.0 s` tail.
- **Pre-flight gates:** Every node verified `25/25 layers offloaded to Vulkan0` (`size_vram == size`: `460,817,693` B on Nodes A/B running Ollama `0.40.18`; `460,062,719` B on Node C running Ollama `0.40.12`) and passed NPU FP32 vs CPU FP32 parity (**`cos_min = 0.999997`**, `max_abs_diff = 0.261539` across 6 deterministic samples on compiler `524293`, gate `>= 0.99`; `Boylenet-Labs/triad`'s README attributes the `max_abs_diff` difference from v1.0's `0.135443` to different input sentences).

![Three-Node Concurrent Arrow Lake-S Triad Scaling](figures/triad_3node_scaling.png)

| Phase / Trial | Order | Sync Common-Window `sent/s` | Full-Run Sum `sent/s` | Sync Streamed `tok/s` | Kernel Eval `tok/s` | Combined Intel RAPL `pkg` / `psys` (W) | `sent/s` per Total `pkg` W |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `idle_baseline` (3 nodes, `16.0 s`) | simultaneous | — | — | — | — | **31.48 W / 95.22 W** | — |
| `t1_1node_a` (`node_a`) | `1 → 3` | 249.57 | 248.82 | 8.03 | 10.92 | 62.24 W / 110.64 W | 4.01 |
| `t2_1node_b` (`node_b`) | `3 → 1` | 222.22 | 224.94 | 7.78 | 10.82 | 54.43 W / 97.20 W | 4.08 |
| `t3_1node_c` (`node_c`) | `1 → 3` | 247.19 | 246.29 | 8.06 | 10.83 | 62.26 W / 111.24 W | 3.97 |
| **1-Node Mean (A/B/C)** | — | **239.66** | — | **7.96** | **10.86** | **59.64 W / 106.36 W** | **4.02** |
| `t1_3node_sync` | `1 → 3` | **722.65** | 722.96 | **24.12** | **32.71** | 180.07 W / 320.47 W | 4.01 |
| `t2_3node_sync` | `3 → 1` | **685.79** | 692.46 | **23.47** | **32.53** | 166.46 W / 300.88 W | 4.12 |
| `t3_3node_sync` | `1 → 3` | **720.10** | 720.57 | **24.10** | **32.63** | 179.02 W / 319.60 W | 4.02 |
| **3-Node Mean (3 trials)** | — | **709.51** | **712.00** | **23.90** | **32.62** | **175.18 W / 313.65 W** | **4.05** |

### 4.1 Scaling Ratios & Combined RAPL Efficiency

- **Embeddings (common-window):** `709.51 sent/s` (`stdev = 20.58 sent/s`, trials `[722.65, 685.79, 720.10]`), **`2.960×` (`98.68%` of `3×`)** vs the same-session 1-node mean (`239.66 sent/s`), and `97.10%` of `3×` vs the v1.0 single-node reference (`243.58 sent/s`).
- **Arc Vulkan LLM decode:**
  - Streamed common-window: **`23.90 tok/s`** (`stdev = 0.37 tok/s`), **`3.003×` (`100.11%` of `3×`)** vs same-session 1-node mean (`7.96 tok/s`).
  - Kernel eval: **`32.62 tok/s`** (`stdev = 0.09 tok/s`), **`3.005×` (`100.16%` of `3×`)** vs same-session 1-node mean (`10.86 tok/s`; `88.48%` of `3×` vs v1.0's `12.29 tok/s` reference). Values slightly above `100%` are run-to-run noise, not superlinear speedup. (All ratios come from unrounded receipt values; recomputing from displayed rounded means yields `3.004×` and `97.09%`.)
  - Note the gap between streamed common-window `tok/s` (`23.90`) and kernel eval `tok/s` (`32.62`): GPU active duty was `82–86%`, and every request verified `chunk_to_eval_ratio = 1.0`. The receipt records `llm_prompt_tok_per_s_kernel` per node, though total prompt-eval and inter-request streaming wall time are not broken out separately.
- **Aggregate combined Intel RAPL efficiency (mean of 3 trials):**
  - `pkg`: **`4.050 sent/s/W`** total · **`4.937 sent/s/W`** incremental above `31.48 W` idle (`+143.70 W` delta).
  - `psys`: **`2.262 sent/s/W`** total · **`3.248 sent/s/W`** incremental above `95.22 W` idle (`+218.43 W` delta).

### 4.2 Why Trial 2 Dropped to `685.79 sent/s` (Consecutive-Phase PL1 Soak)

Our counterbalancing immediately paid for itself by exposing a real transient thermal/PL1 memory effect. Look at the **12/12 per-node measurements** — every single one flagged `throttle_pl1_any=True` (`throttle_pl2_any=False`, `throttle_pl4_any=False`, `PROCHOT=False`, max `63.0–65.0°C`). Whenever a node ran **back-to-back active phases** without an extended idle cool-down, its PL1-regulated power dropped from `61.954–62.973 W` (`242.25–250.00 sent/s`) into a **`54.324–55.634 W` (`222.22–231.35 sent/s`)** plateau:

- **Trial 1 (`1→3`):** `arrow_lake_node_a` ran `t1_1node_a` (`62.239 W`, `249.57 sent/s`) immediately before `t1_3node_sync`, where it soaked down to **`54.324 W`, `228.75 sent/s`** while fresh Nodes B and C ran at `62.773 W / 243.90` and `62.973 W / 250.00`.
- **Trial 2 (`3→1`):** All three nodes came straight off Trial 1's 3-node phase and soaked at **`55.37–55.634 W`** (`55.37 W / 231.35 sent/s` A, `55.458 W / 224.84 sent/s` B, `55.634 W / 229.60 sent/s` C) during `t2_3node_sync` (total `685.79 sent/s`, `166.46 W pkg`), and `arrow_lake_node_b` soaked further in `t2_1node_b` (**`54.429 W`, `222.22 sent/s`**).
- **Trial 3 (`1→3`):** `arrow_lake_node_c` ran `t3_1node_c` (`62.263 W`, `247.19 sent/s`) immediately before `t3_3node_sync`, soaking to **`54.652 W`, `227.97 sent/s`** while Nodes A and B recovered to `62.417 W / 249.88` and `61.954 W / 242.25`.

That explains nearly the entire `20.58 sent/s` standard deviation across trials — and shows why `sent/s` per total `pkg` W actually *rose* slightly during Trial 2 (`4.12` vs `4.01–4.02 sent/s/W`), consistent with Intel's voltage-frequency curve running slightly lower under sustained PL1 clamping. It also reinforces why a **30-minute sustained run** is needed before publishing steady-state throughput numbers without the short-window caveat.

---

## 5. Two Silent Numerical Bugs Caught in OpenVINO `2026.4.1`

Running the Triad workload cleanly required solving **two separate silent correctness failures** — one on the NPU and one shared by Arc iGPU and CPU `f16` — both documented in full JSON receipts.

![OpenVINO 2026.4.1 Correctness Matrix and MatMulInteger int32 to f16 Overflow](figures/npu_40411_and_f16_matrix.png)

### 5.1 Bug 1: Independent Linux Reproduction of `openvinotoolkit/openvino#40411`

Upstream issue `openvinotoolkit/openvino#40411` originally reported NPU corruption on Windows (driver compiler versions `524289` and `524291`). On Linux with newer driver compiler **`524293`** (`intel-level-zero-npu 1.39.1`, `receipts/arrow_lake_npu_40411.json`, gate `cos_min >= 0.99` vs CPU FP32), we **reproduced both failure regimes on Linux**:

| Cell | Device | Model | Batch | `cos_min` vs CPU FP32 | `max_abs_diff` | Verdict |
| --- | --- | --- | ---: | ---: | ---: | --- |
| `cpu_fp32_b6` | CPU | FP32 | 6 | 1.000000 | 0.000000 | PASS |
| `gpu_fp32_b6` | GPU | FP32 | 6 | 0.999996 | 0.146738 | PASS |
| `npu_default_fp32_b1` | NPU | FP32 | 1 | **0.999996** | **0.135443** | PASS |
| `npu_concurrent_b1` (`AsyncInferQueue(4)`) | NPU | FP32 | 1×4 | **0.999996** | **0.135443** | PASS |
| `npu_default_fp32_b2` | NPU | FP32 | 2 | **0.320548** | 5.011270 | FAIL (Regime 1) |
| `npu_default_fp32_b3`..`b6` | NPU | FP32 | 3..6 | 0.316282..0.368286 | 5.077432..5.179971 | FAIL (Regime 1) |
| `npu_default_quant_b1` / `b2` / `b6` | NPU | QDQ INT8 | 1 / 2 / 6 | 0.238512 / 0.238407 / 0.244643 | 6.197520..6.437732 | FAIL (Regime 2) |
| `gpu_quant_b1` / `b6` (default `f16`) | GPU | QDQ INT8 | 1 / 6 | `null` (`100% NaN`) | `null` | FAIL (see §5.2) |

In Regime 1 (FP32 `batch >= 2`), our `odd_b_identical_row_test` confirms the exact `odd(b)` row-replication pattern when fed identical copies of sample 0:

- `b = 1`: `1` distinct output (`row_clusters=[0]`, `cos=0.999998`)
- `b = 2`: `1` distinct output (`row_clusters=[0, 0]`, both rows corrupted and identical)
- `b = 3`: `3` distinct outputs (`row_clusters=[0, 1, 2]`, all corrupted)
- `b = 4`: `1` distinct output (`row_clusters=[0, 0, 0, 0]`, all four corrupted and identical)
- `b = 5`: `5` distinct outputs (`row_clusters=[0, 1, 2, 3, 4]`, all corrupted)
- `b = 6`: `3` distinct outputs (`row_clusters=[0, 1, 2, 0, 1, 2]`, periodic mod 3 and corrupted)

Note also an unrelated Linux packaging snag captured in the receipt: all five `CompilerType.PLUGIN` cells returned `ERROR` because the PyPI `openvino==2026.4.1` Linux wheel looks for `libopenvino_intel_npu_compiler_loader.so` inside `site-packages/openvino/libs/`, whereas the Ubuntu system package installs it under `/usr/lib/x86_64-linux-gnu/`. Default resolution falls back to `CompilerType.DRIVER` (`524293`).

**Operational mitigation & scope caveat:** Running FP32 static `batch=1` via `AsyncInferQueue(4)` (or sequential `InferRequest`) matched CPU FP32 with `cos_min = 0.999996`, `max_abs_diff = 0.135443`. Separately, a structural check on `OpenVINO/bge-m3-int8-ov` confirmed static `[1, 256]`, weights-only `u8` (`group_size=-1`, `0 FakeQuantize` ops, `144 MatMul`). Tested static `batch=1`, weights-only INT8 (`0 FakeQuantize`) avoided both observed `#40411` failure modes across evaluated inputs — an **empirical observation** on the tested model/driver/inputs, not a universal safety guarantee. Note that `triad/scheduler.py` enforces both rules based on caller-declared `precision`/`fake_quantize_ops` metadata (it does not inspect ONNX graphs directly).

### 5.2 Bug 2: Root-Cause Diagnosis of `MatMulInteger` (`int32 → f16`) Overflow

When we ran `model_quantized.onnx` on Arrow Lake Arc iGPU (`libze-intel-gpu1 26.05.37020.3-1`, default `f16` precision), it returned **100% `NaN`** — `98,304/98,304` elements at `batch=1` and `589,824/589,824` at `batch=6`. Passing `INFERENCE_PRECISION_HINT=f32` (tested on GPU and CPU) or `EXECUTION_MODE_HINT=ACCURACY` (tested on GPU only) eliminated every `NaN` (`0/98,304`) and matched CPU quantized `f32` identically (`cos_vs_cpu_quant_f32_pooled = 1.0`, while `cos_vs_cpu_fp32_pooled = 0.987687` reflects INT8 quantization error relative to FP32).

Rather than blaming the Intel GPU driver blindly, we ran controlled attribution experiments (`receipts/arc_f16_nan_triage.json`):

| Hypothesis | Verdict | Direct Evidence |
| --- | --- | --- |
| `intel/compute-runtime` (`neo 26.05`) Xe-LPG driver bug | **Ruled out** | `CPU` with `INFERENCE_PRECISION_HINT=f16` produces the exact same **100% `NaN`** (`98,304/98,304` at `b=1`, `589,824/589,824` at `b=6`). `GPU` with `INFERENCE_PRECISION_HINT=f32` or `EXECUTION_MODE_HINT=ACCURACY` yields `0` `NaN`s. |
| `openvino#40715` shared `>65,504` Constant `NoClamp` | **Ruled out for this model** | OpenVINO `2026.4.1` *does* reproduce `#40715`'s synthetic test (`16/16 NaN` on both `CPU f16` and `GPU f16` when `exp_branch=True`). However, `model_quantized.onnx` has only one constant `>65,504.0` (`/Constant_1 = -3.4028e38`, single consumer `/Mul`), `model.onnx` (FP32) contains the identical constant and passes on `GPU f16` and `CPU f16`, and clamping `/Constant_1` to `-65,504.0` **still returns `98,304/98,304 NaN`** on both `GPU f16` and `CPU f16`. |
| Same defect class as `openvino#41305` (FP16 activation overflow past `65,504.0`) | **Confirmed (distinct op pattern)** | Unlike `#41305`'s `ReduceSum`-mean cases, here OpenVINO `f16` compression narrows `Convert(int32 → f32)` `MatMulInteger` accumulators into `f16` *before* dequantization scaling (`output_scale`). Valid `CPU f32` accumulators reach **`[-107,629, +120,880]`** in `layer.4/output/dense/MatMul_quant` and **`[-156,570, +228,606]`** in `layer.5/output/dense/MatMul_quant`. Casting those valid `int32` values into IEEE `f16` overflows to `±Inf` (`inf=22` on `CPU f16`, `inf=21` on `GPU f16` after `layer.4` cast; `inf=2,048` on `CPU f16`, `inf=12,288` on `GPU f16` after `layer.5` cast), then propagates through `LayerNorm` / `DynamicQuantizeLinear` into 100% `NaN`. |

**Causal intervention check:** Clamping all 36 `Convert(int32 → f32)` `MatMul_quant` cast inputs to `[-65504, 65504]` dropped `NaN`s from 100% to **`0`** on both `GPU f16` and `CPU f16` at both `batch=1` (`cos_vs_cpu_quant_pooled = 0.985802` GPU / `0.985197` CPU) and `batch=6` (`cos_min_vs_cpu_quant_pooled = 0.988701` GPU / `0.990098` CPU, mild drift from peak clipping). That proves the overflow happens at the `int32 → f16` cast boundary.

**Full-accuracy workaround:** Pass `{"INFERENCE_PRECISION_HINT": "f32"}` when deploying QDQ `MatMulInteger` models on OpenVINO `GPU` or `CPU f16` (tested on both `GPU` and `CPU`), or `{"EXECUTION_MODE_HINT": "ACCURACY"}` on `GPU` (tested on `GPU` only in `arc_f16_nan_triage.json`; passing *both* `INFERENCE_PRECISION_HINT=f16` and `EXECUTION_MODE_HINT=ACCURACY` on `GPU` still returned `98,304/98,304 NaN`).

### 5.3 Minimal 58-Line Standalone Reproducer (Zero Downloads)

To isolate this bug without requiring external downloads, [`repro/repro_openvino_matmul_int32_f16_nan.py`](repro/repro_openvino_matmul_int32_f16_nan.py) (58 lines, SHA-256 `81cdca1aefecea4ea652e703ec2fea76408045b79e696811e6d7ce816a5a7f56`) constructs a 2-layer ONNX `MatMulInteger` (`int8 × int8 → int32 → Cast(f32) → Mul(scale)`) graph whose valid unscaled accumulator hits **`±122,880`** (`> 65,504.0`) while the scaled output is `±1.0`:

| Config | `y1` (Layer 1 scaled output) | `out` (2-layer output) |
| --- | --- | --- |
| `CPU f32` | `[[1.0, -1.0]]` | `[[1.0]]` |
| `CPU f16` (`INFERENCE_PRECISION_HINT=f16`) | `[[inf, -inf]]` | `[[nan]]` |
| `GPU` default (`f16`) | `[[inf, -inf]]` | `[[nan]]` |
| `GPU f32` (`INFERENCE_PRECISION_HINT=f32`) | `[[1.0, -1.0]]` | `[[1.0]]` |
| `GPU` `EXECUTION_MODE_HINT=ACCURACY` | `[[1.0, -1.0]]` | `[[1.0]]` |

*Receipt status:* Neither the live OpenVINO output table above nor the `x = 50` control outputs below have a separate JSON receipt in this bundle; both reflect outputs documented in `Boylenet-Labs/triad`'s README. Because `main()` in the SHA-pinned script hard-codes `x = 120` and calls `build_model()` with no arguments, run the `x = 50` positive controls on a **temporary copy** rather than editing the pinned file.

**Exact positive control (`x = 50`, unscaled `±51,200 <= 65,504`):** Two variants matter if you run this check yourself:

- **Default `build_model(scale1=1.0 / 122880.0)` (analytic):** `y1 ≈ ±0.4167` (`±0.416667` fp32 / `±0.417969` fp16), `q2 = Cast(y1, int8) = [0, 0]`, and `out ≈ 0.2083` (`0.208333` fp32 / `0.208984` fp16) — finite in both precisions.
- **Overridden `build_model(scale1=1.0 / 51200.0)` (live OpenVINO run reported in Triad README):** Scales `y1` to `±1.0` (matching the `x=120` run's scaled dynamic range); all five configurations stayed finite (`1.0`–`1.001953125`).

---

## 6. Reproducing & Verifying This Bundle

Every figure, JSON receipt, and reproducer script referenced above is bundled directly in this directory and pinned to `Boylenet-Labs/triad` commit `31c281e490c632c8ba0216be8ab9b6e07a77e59f`:

```bash
# 1. Verify SHA-256 checksums of all bundled figures, receipts, and reproducer
cd articles/01-arrow-lake-triad
sha256sum -c SHA256SUMS

# 2. Run automated numeric-parity, manifest, citation, and OPSEC tests from repo root
cd ../..
pytest -v
ruff check tests articles/01-arrow-lake-triad/repro

# 3. Run the standalone MatMulInteger int32->f16 reproducer (requires onnx + openvino + numpy)
python3 articles/01-arrow-lake-triad/repro/repro_openvino_matmul_int32_f16_nan.py
```

On Arrow Lake-S hardware with `Boylenet-Labs/triad` installed:

```bash
triad discover
triad power --duration 5
triad plan --embed-batch 6 --with-llm --with-cpu-embed --pkg-temp-c 45 --available-mem-gb 20
```

*Harness scope note:* `triad/bench.py` at `Boylenet-Labs/triad@31c281e4` provides a simpler single-node benchmark runner (`solo_npu` naming, whole-phase RAPL deltas, `stream: False`, no `hw_summary`/throttle flags, and no 3-node NTP harness). The bundled JSON receipts verify every published receipt figure directly, while regenerating the full v1.0 12 s aligned telemetry or v1.1 3-node `chrony`-aligned run requires an equivalent multi-phase / multi-node harness.

| Artifact | SHA-256 |
| --- | --- |
| `receipts/arrow_lake_triad_benchmark.json` | `6de66529bcc743cc1335aeeccaf3082965cbbfc059257a3a1011a985c1aded05` |
| `receipts/triad_3node_scaling.json` | `73b44661d57f57847c26b14b1807a08e702ace01182986b6f0eb49e38e16c914` |
| `receipts/arrow_lake_npu_40411.json` | `f8f97f1e113e6dd0ec67d77d589026b8df7d4c60fa477db06a172aa579b43977` |
| `receipts/arc_f16_nan_triage.json` | `dc5a6fcc0093f6a1a1b4bb15a3167b57e1a93e352081a200f1d4dfe5bbdcabdd` |
| `repro/repro_openvino_matmul_int32_f16_nan.py` | `81cdca1aefecea4ea652e703ec2fea76408045b79e696811e6d7ce816a5a7f56` |

---

## 7. Open Work & What Remains Unmeasured

1. **External wall-meter calibration:** Pair Intel RAPL `pkg` and `psys` against an external PDU / wall meter across idle, solo, pair, and triad operating points so readers can bound PSU and chassis overhead quantitatively.
2. **Sustained-duration runs:** Replace `3 × 32.0 s` windows with a 30-minute+ sustained soak after reaching thermal/PL1 equilibrium, capturing per-request `TTFT` / `TPOT` percentiles alongside RAPL power.
3. **Uniform software stack & broader model coverage:** Align Node C onto Ollama `0.40.18` (matching Nodes A and B), and expand beyond `all-MiniLM-L6-v2` + `qwen2.5-coder:0.5b` to larger embeddings and quantized LLMs.
4. **Upstream issue tracking for `MatMulInteger int32 → f16`:** Submit the 58-line reproducer as a standalone `openvinotoolkit/openvino` issue (separate from `#40411`, `#40715`, and `#41305`) after final human review and approval, and attach a JSON receipt for §5.3's live outputs including the `x = 50` positive control.
5. **Cross-platform NPU coverage:** Verify whether NPU 3720 compiler revisions newer than `524293` (and Meteor Lake / Lunar Lake / Panther Lake parts) alter Regime 1/2 behavior.

---

## 8. AI-Assisted Engineering & Disclosure

This article draft, its companion bundle packaging, and `tests/test_article_01_consistency.py` were produced with AI-assisted drafting and automated verification under direct human authorship and review by Matthew Boyle (`132790785+mcboyle@users.noreply.github.com`). Key headline throughput, scaling, power, soak, parity, citation, and manifest figures are machine-checked against the bundled immutable strict RFC 8259 JSON receipts by `tests/test_article_01_consistency.py`; §5.3 algebraic/live reproducer outputs have no separate JSON receipt in this bundle. No external posts, upstream issues, or public releases have been made from this staged draft.

---

## 9. Citation

Structured citation metadata is provided in [`CITATION.cff`](CITATION.cff), [`references.bib`](references.bib), and [`.zenodo.json`](.zenodo.json).
