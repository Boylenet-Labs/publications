# Publication #3 Technical Addendum — Validated 32K Long-Context Turing (`sm_75`) Decode Attention (`E35` vs Corrected `E34`) and Unbenchmarked `E36-INT8` Single-Pass PTX Roofline Design

**Companion to:** [Article 03 — Extracting Useful Computation from Legacy Turing (`sm_75`) Silicon](../03-turing-sm75/ARTICLE.md)  
**Author:** Matthew Boyle (`132790785+mcboyle@users.noreply.github.com`)  
**Affiliation:** Boylenet Labs  
**Date:** December 25, 2026  
**Version:** `1.0.0`  
**License:** Apache-2.0 (see repository [`LICENSE`](../../LICENSE))  
**Verified Receipt Bundle:** [`receipts/e35_validated_vs_e34_32k_receipt.json`](receipts/e35_validated_vs_e34_32k_receipt.json) (file SHA-256 `b7bb766a37bf85c65d8c0512dac82f0d4236b251e51044e6c4326501c22bd337`; canonical internal `receipt_sha256` `3d41828b60db034ccb68e39bbbe4526a8d6afc47f3d7d2f5cf38f0fb4386b01f`; `script_sha256` `f3556d06f5b82463fd8653e7acfb8185d12b8aaa48bbab616c4b98e35c24e379`; `cuda_source_sha256` `b2e266f5da4a82a09fd052c3d89ab5c20c42e0b8db76b3b58ae617fcfc1dc1db`)

---

> **Epistemic Boundary — Read Before Citing**
>
> This addendum contains **two strictly separated technical parts**:
>
> - **Part I (Sections 1–4) — VERIFIED LIVE SILICON MEASUREMENTS (`E35` vs Corrected `E34`):** Empirically measured on a single power-capped NVIDIA Tesla T4 (`sm_75`, `70 W` TDP, `15,360 MiB` / `15.00 GiB` GDDR6) at `S = 32,768` context across `M ∈ {1, 2, 4, 8, 16}` and `3` paired seeds (`3501`, `7717`, `90210`; `126` arm-trials, `252` timed blocks, `103,635` timed iterations). Every measured metric in Part I is mechanically verified against the bundled strict RFC 8259 receipt and audited by an independent cross-model code and receipt review.
> - **Part II (Sections 5–8) — UNBENCHMARKED / DESIGN ONLY (`E36-INT8` Theoretical Architecture):** A pre-measurement root-cause diagnosis and analytical PTX kernel blueprint derived from the `E35` telemetry and source audit. **`E36-INT8` has NOT been compiled, profiled, unit-tested, or executed on live silicon.** Every `E36` cycle count, latency range, and energy figure in Part II is a theoretical roofline hypothesis and must **never** be cited or conflated with measured data.

---

## Abstract

This addendum extends [Article 03](../03-turing-sm75/ARTICLE.md) to long-context (`S = 32,768`) multi-token decode and speculative-verification workloads (`M ∈ {1, 2, 4, 8, 16}`) on legacy NVIDIA Turing (`sm_75`) Tesla T4 silicon (`Llama-3-8B`-shaped synthetic layer: `D_MODEL = 4096`, `H_Q = 32`, `H_KV = 8`, `GQA_G = 4`, `D = 128`, `D_FF = 14336`).

In **Part I (Measured Silicon Results)**, we compare the `E35` CUDA WMMA INT8-KV attention hybrid (`BLOCK_S = 32`, `0x6400` bit-trick INT8 unpack, `30,016 B` declared shared memory targeting `2` blocks/SM) against a same-process, Hadamard-corrected `E34` hybrid (`BLOCK_S = 64`, float-cast unpack, `41,920 B` declared shared memory) and two PyTorch FP16 SDPA (`mem_efficient`) comparators. Leading with **unadjusted raw wall-time**, `E35` wins **`24/24` scored `M >= 2` cells (`0` ties, `0` losses)** over corrected `E34`: **`1.185×–1.211×`** raw wall-time attention speedup, **`1.055×–1.137×`** raw wall-time full decode-layer speedup, **`16.73%–19.27%`** (`16.7%–19.3%`) estimated attention board-energy reduction (`mJ/tok`), and **`5.78%–13.39%`** (`5.8%–13.4%`) estimated layer board-energy reduction, while maintaining `cos >= 0.999976` (attention) and `cos >= 0.996379` (`0.9964`, full layer) against FP16 SDPA.

Every material qualification surfaced during independent cross-model audit is disclosed up front: (1) **`122/126` arm-trials (`60/60` hybrid arm-trials) triggered NVML `0x4` (`SwPowerCap`) under the `70 W` board limit**, depressing `E35` SM clocks by `8.6%–13.4%` relative to paired `E34` and rendering clock-normalized ratios (`1.309×–1.368×` attention, `1.167×–1.304×` layer) **secondary estimates** rather than measured equal-clock speedups; (2) against the stronger **`fp16_gqa_shared`** baseline (which shares KV heads across GQA groups without copying), **`E35` loses at `M = 8` attention (`0.879×`), `M = 16` attention (`0.505×`, `~1.98×` slower), and `M = 16` full decode layer (`0.773×`, `~1.29×` slower)**, refuting any universal FP16 superiority claim; and (3) **archived `E34` layer evidence remains performance-only** because the archived receipt lacked layer correctness measurements and original `E34` source was outside the audited artifact set.

In **Part II (Unbenchmarked Theoretical Design)**, forensic analysis of the measured `E35` scaling curve explains why `E35` degrades linearly from `M = 4` to `M = 16` (`1.105 → 2.175 → 4.090 ms`) while `fp16_gqa_shared` stays nearly flat (`1.868 → 1.911 → 2.065 ms`): `E35` hard-codes `A_MG = 16` query rows per CTA along outermost `blockIdx.z`, causing `2×` (`136.3 MB`) and `4×` (`272.6 MB`) full GDDR6 KV re-reads with `0%` L2 reuse, compounded by `16,640 B` (`55.4%`) of intermediate SMEM scratchpads (`~117 KB/tile` SMEM traffic), a single-warp `16/128`-thread serial softmax with 4-way bank conflicts, and `7` `__syncthreads()` barriers per 32-token tile. We present an **unbenchmarked, design-only `E36-INT8` blueprint** using native Turing PTX `mma.sync.aligned.m16n8k8` + `ldmatrix` (`x2`/`x4`/`x4.trans`), register-resident `Q`/`S`/`P`/`O`, `16,640 B` (`16.25 KiB`) conflict-free XOR-swizzled SMEM, and a 2-barrier single-pass KV loop for all `M <= 16`, accompanied by a rate-distortion analysis explaining why INT8 KV (`68.16 MB = 65.00 MiB`) rather than INT4 KV is targeted to preserve `cos >= 0.9999`.

---

# PART I — VERIFIED LIVE MEASURED RESULTS (`E35` vs CORRECTED `E34`)

> **Verification Status:** `MEASURED ON LIVE TESLA T4 SILICON` (`simulation_only = false`, `status = COMPLETE`, `verdict = E35_BEATS_E34`, independent review disposition: `BOARD` for qualified archival publication).

## 1. Experimental Setup & Provenance

All Part I measurements come from experiment `SILICON-E35-VALIDATED-VS-E34-32K-M1-TO-M16` (`schema_version = boylenet.silicon.e35.validated_vs_e34_32k.v1`), executed on `2026-12-25` (`12:59:14Z`–`13:04:51Z`) in a single continuous GPU session:

| Parameter | Value Recorded in Receipt |
| --- | --- |
| **GPU** | NVIDIA Tesla T4 (`sm_75`, compute capability `7.5`, `gpu_uuid_sha8 = 05deab6d`) |
| **Memory & Power Cap** | `15,360 MiB` (`15.00 GiB`) GDDR6 (`320 GB/s` peak), `70.0 W` board power limit, initial temperature `44°C` |
| **Software Stack** | Driver `580.82.07`, PyTorch `2.14.1+cu130` (CUDA `13.0`), `nvcc V13.0.88` (`4.183 s` compile), Triton `3.8.0`, Python `3.13.18` |
| **Workload Shape** | Synthetic `Llama-3-8B`-shaped decode layer: `D_MODEL = 4096`, `H_Q = 32`, `H_KV = 8`, `head_dim = 128`, `D_FF = 14336`, `seq_len = 32768`, `M ∈ {1, 2, 4, 8, 16}` |
| **Paired Protocol** | `3` seeds (`3501`, `7717`, `90210`), `2` timed blocks/arm/trial (`252` total blocks, `126` arm-trials, `103,635` total timed iterations, min `78` iters/block), `1.0 s` block window, `0.2 s` per-block warm-up, randomized forward/reverse block order |
| **Energy Telemetry** | `nvml_total_energy_counter` with edge alignment (`is_fallback = false`; counter probe advanced `69,046 mJ` in `1.01 s` of load; total board energy including idle draw) |
| **SDPA Comparator Backend** | PyTorch `mem_efficient` (`fp16_baseline` = archived E34 definition; `fp16_gqa_shared` = KV shared across GQA groups without copying) |
| **Hybrid Arms** | `e34_hybrid` (`M = 1`: E17 Triton SIMT; `M >= 2`: E33/E34 CUDA WMMA, `BLOCK_S = 64`, float-cast unpack) vs `e35_hybrid` (`M = 1`: E17 Triton SIMT; `M >= 2`: E35 CUDA WMMA, `BLOCK_S = 32`, `0x6400` unpack, targeting `2` blocks/SM) |
| **Pre-Registered Verdict Rule** | Fixed before measurement across `24` scored cells (`{attention, layer} × M ∈ {2, 4, 8, 16} × {raw ms, clock-normalized ms, mJ/tok}`). A `WIN` or `LOSS` requires the paired 3-seed geometric mean to exceed the noise margin (`max(1%, worst M = 1 A/A deviation)`: `1.00%` for all attention cells and layer latency cells, `2.03%` for layer `mJ/tok`) with all `3/3` trials in the same direction. |

**Exact Artifact Provenance:**
- Bundled receipt file SHA-256: `b7bb766a37bf85c65d8c0512dac82f0d4236b251e51044e6c4326501c22bd337` (`309,746` bytes)
- Canonical internal `receipt_sha256` (UTF-8 JSON excluding `receipt_sha256`, `sort_keys=True, separators=(",", ":")`): `3d41828b60db034ccb68e39bbbe4526a8d6afc47f3d7d2f5cf38f0fb4386b01f`
- Harness script SHA-256: `f3556d06f5b82463fd8653e7acfb8185d12b8aaa48bbab616c4b98e35c24e379`
- Embedded CUDA source SHA-256: `b2e266f5da4a82a09fd052c3d89ab5c20c42e0b8db76b3b58ae617fcfc1dc1db`

---

## 2. Primary Measured Results — Raw Wall-Time & Board Energy (`E35` vs Corrected `E34`)

We lead exclusively with **raw unadjusted wall-time** and **NVML board energy**, because every hybrid arm-trial operated under the Tesla T4 `70 W` power cap (`0x4`). Clock-adjusted ratios (`ms × SM MHz / 1335`) are shown in a clearly labeled **secondary estimate** column for diagnostic transparency only.

### 2.1 Same-Process Head-to-Head Summary (`E35` vs Corrected `E34`, 3-Seed Paired Geomeans)

Arithmetic mean wall latency is reported in milliseconds (`ms`). Speedups (`E34 / E35`) are three-seed paired geometric means recomputed directly from per-trial records; maximum discrepancy between synchronized wall-clock timing and CUDA event timing across all `126` arm-trials was `0.345%` relative to wall-clock time (`0.347%` relative to CUDA event time). Board-energy savings use the receipt's edge-aligned NVML `mJ/tok` metric (`32L` values equal `1` measured layer multiplied by `32`, not a 32-layer run).

| Regime | `M` | `E34` Wall Mean (ms) | `E35` Wall Mean (ms) | **Raw Wall Speedup (`×`)** | CUDA Event Speedup (`×`) | Clock-Adj. Ratio (`×`, *Secondary Est.*) | `E34 → E35` Mean SM Clock (MHz, Gap) | `E34 → E35` 32L Energy (`mJ/tok`) | **Board Energy Saved** | Scored Outcome |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Attention | `1` *(A/A)* | `1.297` | `1.295` | `1.001×` | `1.002×` | `1.003×` | `580.1 → 579.4` (`−0.11%`) | `2,759.1 → 2,761.8` | `−0.11%` | `AA_CONTROL` |
| Attention | `2` | `1.282` | `1.081` | **`1.187×`** | `1.188×` | `1.309×` | `1513.5 → 1373.0` (`−9.28%`) | `1,419.9 → 1,164.9` | **`+18.00%`** | `3/3 E35_WIN` |
| Attention | `4` | `1.309` | `1.105` | **`1.185×`** | `1.185×` | `1.315×` | `1490.6 → 1343.5` (`−9.87%`) | `717.5 → 597.5` | **`+16.73%`** | `3/3 E35_WIN` |
| Attention | `8` | `2.592` | `2.175` | **`1.192×`** | `1.191×` | `1.324×` | `1474.5 → 1326.3` (`−10.05%`) | `706.2 → 584.8` | **`+17.20%`** | `3/3 E35_WIN` |
| Attention | `16` | `4.954` | `4.090` | **`1.211×`** | `1.211×` | `1.368×` | `1430.2 → 1266.2` (`−11.46%`) | `677.3 → 546.8` | **`+19.27%`** | `3/3 E35_WIN` |
| Layer | `1` *(A/A)* | `2.122` | `2.119` | `1.002×` | `1.002×` | `1.003×` | `749.9 → 749.0` (`−0.12%`) | `4,549.1 → 4,510.6` | `+0.73%` | `AA_CONTROL` |
| Layer | `2` | `2.566` | `2.432` | **`1.055×`** | `1.055×` | `1.167×` | `1215.6 → 1100.1` (`−9.51%`) | `2,741.0 → 2,583.1` | **`+5.78%`** | `3/3 E35_WIN` |
| Layer | `4` | `2.661` | `2.512` | **`1.059×`** | `1.059×` | `1.170×` | `1183.4 → 1071.3` (`−9.48%`) | `1,423.5 → 1,332.9` | **`+6.37%`** | `3/3 E35_WIN` |
| Layer | `8` | `4.031` | `3.692` | **`1.092×`** | `1.092×` | `1.226×` | `1266.6 → 1127.6` (`−10.97%`) | `1,061.0 → 977.5` | **`+7.84%`** | `3/3 E35_WIN` |
| Layer | `16` | `6.566` | `5.777` | **`1.137×`** | `1.137×` | `1.304×` | `1298.2 → 1131.9` (`−12.82%`) | `875.3 → 758.1` | **`+13.39%`** | `3/3 E35_WIN` |

**Headline Measured Findings (Strictly Within `E35` vs Corrected `E34` Scope):**
- **Scored cells:** **`24/24` `E35_WIN`** (`0` ties, `0` losses) across `{attention, layer} × M ∈ {2, 4, 8, 16} × {raw ms, clock-normalized ms, mJ/tok}`, with directional agreement in all `3/3` seeds for every scored cell.
- **Raw wall-time speedup (`M >= 2`):** **`1.185×–1.211×`** (attention) and **`1.055×–1.137×`** (full decode layer).
- **Estimated board-energy reduction (`M >= 2`):** **`16.73%–19.27%`** (`16.7%–19.3%`, attention) and **`5.78%–13.39%`** (`5.8%–13.4%`, full decode layer). Raw unaligned NVML counter deltas independently preserve every `M >= 2` paired win.
- **`M = 1` A/A control & direct-CUDA diagnostic:** At `M = 1`, both `e34_hybrid` and `e35_hybrid` dispatch the identical `E17` Triton SIMT kernel (`1.001×` attention / `1.002×` layer A/A ratio). Separately, forcing the CUDA kernels directly at `M = 1` (`e35_cuda_direct` `1.070 ms` vs `e34_cuda_direct` `1.275 ms`, excluded from the hybrid verdict) measured **`1.193×`** raw E35/E34 speedup (`[1.237×, 1.168×, 1.176×]`).

---

## 3. Shared-KV FP16 Comparator (`fp16_gqa_shared`) — Refutation of Universal FP16 Dominance

While `E35` beats both corrected `E34` and the legacy `fp16_baseline` across most operating points, comparing `E35` against the stronger **`fp16_gqa_shared`** baseline (PyTorch `mem_efficient` SDPA sharing KV across GQA groups without copying) reverses the conclusion at larger token batch sizes (`M = 8` attention and `M = 16` both attention and full layer):

| Regime | `M` | `E35` Wall Mean (ms) | `fp16_gqa_shared` Wall Mean (ms) | **`E35` vs `fp16_gqa_shared` CUDA (`×`)** | `E35` vs `fp16_gqa_shared` Wall (`×`) | `E35` vs `fp16_gqa_shared` Board Energy Saved | `E35` vs Legacy `fp16_baseline` CUDA (`×`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Attention | `1` | `1.295` | `1.854` | `1.448×` | `1.447×` | `+30.40%` | `2.260×` |
| Attention | `2` | `1.081` | `1.857` | `1.720×` | `1.719×` | `+41.71%` | `2.702×` |
| Attention | `4` | `1.105` | `1.868` | `1.691×` | `1.690×` | `+41.68%` | `2.686×` |
| Attention | `8` | `2.175` | `1.911` | **`0.879×`** | **`0.879×`** | **`−11.29%`** *(loss)* | `1.406×` |
| Attention | `16` | `4.090` | `2.065` | **`0.505×`** | **`0.505×`** | **`−96.62%`** *(loss)* | **`0.774×`** *(loss)* |
| Layer | `1` | `2.119` | `3.964` | `1.882×` | `1.882×` | `+47.08%` | `5.502×` |
| Layer | `2` | `2.432` | `4.011` | `1.651×` | `1.651×` | `+40.61%` | `4.721×` |
| Layer | `4` | `2.512` | `4.084` | `1.626×` | `1.627×` | `+39.15%` | `4.659×` |
| Layer | `8` | `3.692` | `4.226` | `1.144×` | `1.145×` | `+12.88%` | `3.273×` |
| Layer | `16` | `5.777` | `4.468` | **`0.773×`** | **`0.773×`** | **`−28.55%`** *(loss)* | `2.185×` |

**Explicit Refutation:** At `M = 16`, `E35` takes **`~1.98×`** the `fp16_gqa_shared` attention time (`4.090 ms` vs `2.065 ms`, consuming `+96.62%` more attention energy: `546.8` vs `278.1 mJ/tok`) and **`~1.29×`** the `fp16_gqa_shared` full decode-layer time (`5.777 ms` vs `4.468 ms`, consuming `+28.55%` more layer energy: `758.1` vs `589.7 mJ/tok`). Even at `M = 8` attention, `E35` is slower than `fp16_gqa_shared` (`0.879×`). **Any claim of universal superiority over FP16 SDPA is refuted by the receipt.**

---

## 4. Numerical Correctness & Independent Audit Qualifications

### 4.1 Measured Numerical Fidelity & Controls

| Audit Metric (Across All 3 Seeds & `M ∈ {1, 2, 4, 8, 16}`) | Attention | Full Decode Layer |
| --- | ---: | ---: |
| `E35` minimum cosine similarity vs FP16 SDPA reference | `0.999976` | `0.996379` *(rounds to `0.9964`)* |
| `E35` maximum absolute error vs FP16 SDPA reference | `0.00262734` | `0.0561829` |
| `E35` maximum relative L2 error vs FP16 SDPA reference | `0.6952%` | `8.5312%` |
| `E35` vs `E34` direct maximum absolute difference | `0.00009742` | `0.000488281` |
| Minimum layer cosine excluding residual input (`M = 1`, seed `3501`, both hybrids) | — | **`0.989863`** |

- **Positive controls:** FWHT kernel vs exact Hadamard matrix max absolute error `9.44 × 10⁻⁶` (`9.43989 × 10⁻⁶`); INT8 KV round-trip cosine `0.999979` (`max_abs_err = 0.00380206`, `rel_l2_err = 0.00645662`, `pass = true`); both FP16 SDPA comparators agree exactly (`cosine = 1.0`, `max_abs_err = 0.0`). An independent exhaustive `1,024/1,024` lane/value test verified the `0x6400` INT8 unpack bit-trick (`0/1,024` pass on an incorrect-bias negative control).
- **Negative controls:** All **`15/15`** deliberately unrotated attention outputs (`5` values of `M` × `3` seeds) were rejected by the cosine gate, scoring between **`−0.040202`** and **`0.018681`**.
- **Shared layer weight error:** Because the FP16 SDPA reference does not quantize projection weights, full-layer error (`max_rel_l2 = 8.5312%`) includes W4 weight quantization error shared identically by `E34` and `E35`; direct `E35` vs `E34` comparison (`max_abs_diff = 0.00009742` attention, `0.000488281` layer) isolates the attention-kernel change.

### 4.2 Mandatory Independent Reviewer Qualifications (P1 & P2)

Every material qualification identified by the independent cross-model audit is retained verbatim in scope:

1. **`70 W` `0x4` (`SwPowerCap`) Throttling Makes Clock-Adjusted Ratios Secondary Estimates:**
   - **`122/126` arm-trials** and **`60/60` hybrid arm-trials** recorded NVML throttle reason `0x4` (software power cap) under the T4 `70 W` limit.
   - At `M >= 2`, `E35` averaged `8.6%–13.4%` lower SM clocks than its paired `E34` arm (`−8.60%` to `−13.36%` across individual trials), because higher per-cycle work density hit the `70 W` cap earlier. `E35` still won every unadjusted raw wall-time comparison.
   - The linear normalization `ms × SM MHz / 1335` is arithmetically exact, but its inverse-frequency scaling assumption is unverified for mixed compute-and-memory kernels (it over-corrects memory-bound paths). **Clock-adjusted ratios (`1.309×–1.368×` attention, `1.167×–1.304×` layer) are secondary estimates and must not be reported as measured equal-clock speedups.**
   - GPU temperature was recorded only once initially (`44°C`), so thermal drift across the 5.6-minute session cannot be excluded (no thermal-throttle bit was recorded alongside `0x4`).

2. **Hadamard Output-Projection Folding & Archived `E34` Layer Evidence Remaining Performance-Only:**
   - For a normalized symmetric Hadamard matrix `H` (`H² = I`), rotating `Q` and `K` leaves `QKᵀ` invariant, whereas rotating `V` produces `AH`, requiring the output projection to fold `H` into `W_o(I ⊗ H)` prior to W4 packing. Independent CPU linear-algebra control confirmed maximum error `1.39 × 10⁻¹⁷` with folding versus `0.06082` without folding.
   - `build_weights()` applies this transformation correctly for **both** same-process measured hybrids (`e34_hybrid` and `e35_hybrid`).
   - However, the archived `E34` receipt (`a6736e0906af32026588650fe49d936a2ffa569b37aa9d243bf5378f14ec6083`) contained only three attention correctness controls and **zero layer correctness measurements**, and original `E34` source code was outside the audited artifact set. Consequently, **archived `E34` layer results remain performance-only evidence**. Note also that absolute archived `E34` layer timings at `M = 2, 4, 8` (`2.262`, `2.298`, `3.566 ms` at `1464–1482 MHz`) were faster than the new power-capped `E35` wall means (`2.432`, `2.512`, `3.692 ms` at `1071–1128 MHz`) under different operating conditions.

3. **Correctness Gate Limitations & Harness `decide()` Defect:**
   - The implemented `0.990` gate checks **flattened cosine similarity alone** (`max_abs_err` and `rel_l2_err` are diagnostic only; cosine is scale-invariant, so a uniformly scaled output could still score `1.0`).
   - Removing the input residual exposes one sub-threshold reading (`cosine_without_residual_input = 0.989863 < 0.990`) at `M = 1`, seed `3501`, in both `e34_hybrid` and `e35_hybrid`.
   - Independent source audit and in-memory mutation testing showed that `decide()` gated only `E35` arms despite the stated rule that every correctness check pass (mutating an `E34` or `FP16` correctness flag to failure still returned `E35_BEATS_E34`, while mutating `E35` properly failed closed). Because all `126/126` arm-trials in this receipt genuinely passed, the defect does **not** alter this receipt's verdict, but **must be fixed before using the harness for future automated promotion decisions**.

4. **Measurement, Profiling, Occupancy, and Scope Boundaries:**
   - **Register spills & achieved occupancy — `COULD NOT LOOK`:** `E35` declares `30,016 B` static shared memory vs `E34`'s `41,920 B`; two `E35` blocks (`60,032 B <= 65,536 B`) fit Turing's `64 KiB` shared-memory configuration on paper, but no `ptxas -v` resource report, SASS dump, or Nsight occupancy trace was supplied. Zero register spills and achieved two-block residency cannot be certified.
   - **Multi-change attribution:** `E35` combines `BLOCK_S = 32`, `0x6400` unpack, and split-QK partitioning simultaneously; isolating each factor requires dedicated ablations.
   - **Workload & session limits:** Measurements come from a single GPU session with `3` seeds (directional consistency and heuristic A/A margins, not multi-session confidence intervals), fixed ascending `M` order, warmed L2 cache (no L2 flush), planted synthetic queries/weights/KV cache, omitted RMSNorm and RoPE, new KV rows quantized without cache append, and `32L` throughput/energy extrapolated as `1 layer × 32`.

### 4.3 Exact Publishable Claim & Mandatory Exclusions

> **Exact Publishable Claim:** On one power-capped Tesla T4 (`sm_75`), using synthetic `Llama-3-8B`-shaped inputs at `32,768` context positions and three paired seeds, `E35` achieved **`1.185×–1.211×`** measured raw attention speedup and **`1.055×–1.137×`** measured raw layer speedup over the corrected, same-process `E34` hybrid at `M = 2, 4, 8, 16`. Estimated board-energy reductions were **`16.73%–19.27%`** and **`5.78%–13.39%`**, respectively. Both hybrids passed the implemented FP16-reference cosine gate.

**Mandatory Exclusions:** Do **not** cite Part I as evidence of: `M = 1` hybrid improvement, universal FP16 superiority, measured equal-clock performance, certified two-block occupancy, zero register spills, production-model perplexity/accuracy, or measured 32-layer end-to-end throughput/energy.

---

# PART II — THEORETICAL ARCHITECTURE DESIGN (`E36-INT8` — UNBENCHMARKED / DESIGN ONLY)

> **STRICT STATUS WARNING: `UNBENCHMARKED / DESIGN ONLY — PRE-MEASUREMENT HYPOTHESIS`**
>
> Everything in Sections 5–8 below is a **root-cause analysis of measured `E35` data** followed by a **theoretical pre-measurement kernel blueprint (`E36-INT8`)**. Zero `E36` CUDA binaries have been compiled, zero `ptxas -v` register counts have been observed, and **zero live Tesla T4 benchmarks have been run for `E36`**. All `E36` cycle counts, projected latencies, and projected energy numbers are analytical estimates subject to live silicon falsification.

## 5. Forensic Root-Cause Diagnosis of `E35` `M = 8..16` Scaling Failure

Why did `e35_hybrid` attention scale nearly linearly across `M = 4 → 8 → 16` (`1.105 → 2.175 → 4.090 ms` wall; `1.111 → 2.161 → 3.879 ms` at `1335 MHz`), whereas `fp16_gqa_shared` stayed almost flat (`1.868 → 1.911 → 2.065 ms`)?

### 5.1 Telemetry & Wave-Quantization Analysis

Inspecting the measured `E35` receipt alongside the `E35` CUDA launch configuration accounts for the observed scaling curve:

| `M` | `4M` (`Q` Rows / KV Head) | `E35` `n_mg_tiles` | `E35` `NUM_SPLITS` | `E35` CTAs (Assumed Waves @ 80 Slots*) | `E35` Attn CUDA Raw / `@1335` (ms) | `E35` Eff. BW (`GB/s`) | `fp16_gqa_shared` Attn Raw (ms) | `E35` Non-Attn Layer (`Layer − Attn`, ms) | `fp16_gqa_shared` Non-Attn Layer (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `1` *(direct)* | `4` | `1` | `32` | `256` (`3.2 → 4`) | `1.070 / 1.110` | `63.9` | `1.854` | — | — |
| `2` | `8` | `1` | `32` | `256` (`3.2 → 4`) | `1.080 / 1.109` | `63.2` | `1.856` | `1.352` | `2.154` |
| `4` | `16` | `1` | `32` | `256` (`3.2 → 4`) | `1.104 / 1.111` | `61.8` | `1.867` | `1.407` | `2.217` |
| `8` | `32` | **`2`** | `16` | `256` (`3.2 → 4`) | `2.175 / 2.161` | `62.7` | `1.911` | `1.517` | `2.314` |
| `16` | `64` | **`4`** | `16` | `512` (`6.4 → 7`) | `4.090 / 3.879` | `66.7` | `2.064` | **`1.687`** | **`2.403`** |

*\*Analytical occupancy assumption: `80` concurrent CTA slots (`2` blocks/SM × `40` SMs) is conditioned on `E35`'s unmeasured register count and effective SMEM carveout actually achieving `2` blocks/SM (marked `COULD NOT LOOK` in §4.2 because no `ptxas -v` report or Nsight occupancy trace was collected).*

Three quantitative diagnostics account for the scaling curve:
1. **Wave-quantization fit (`0.23%` discrepancy, conditional on analytical `2` blocks/SM assumption):** Assuming `2` blocks/SM (`80` concurrent CTA slots on `40` T4 SMs — an **unverified analytical assumption** conditional on unmeasured register count and SMEM carveout, `COULD NOT LOOK` in §4.2): moving `M = 4 → 8` keeps `256` CTAs (`4` waves) while doubling tokens per CTA (`1,024 → 2,048`, model `2.00×`, measured `@1335 MHz` `2.161 / 1.111 = 1.945×`); moving `M = 8 → 16` doubles CTAs from `256` (`4` waves) to `512` (`6.4 → 7` waves, model `7 / 4 = 1.750×`, measured `3.879 / 2.161 = 1.795×`). Combined `M = 4 → 16`: model `2.00 × 1.75 = 3.500×` vs measured **`3.8788 / 1.1108 = 3.4919×`** (`0.23%` discrepancy). Note that the `2×` and `4×` KV re-read multiplier (`n_mg_tiles = 2, 4`) is an exact launch-grid property independent of occupancy, while the wave-tail factor (`7 / 4`) depends on this unprofiled `2` blocks/SM assumption.
2. **SM-execution-bound even at `M = 4`:** A single INT8 KV pass (`68.16 MB = 65.00 MiB`) has a `0.213 ms` peak GDDR6 floor (`320 GB/s`), yet `E35` takes `1.111 ms` at `1335 MHz` (`5.2×` above memory roofline, only `61.8 GB/s`) with `0.21%–0.45%` CV across trials on `ms_at_1335mhz` despite SM clock swings (`1393 → 1315 MHz`), showing `E35` scales nearly `1:1` with SM clock rather than GDDR6 bandwidth.
3. **Full-layer loss at `M = 16` is 100% attention:** Subtracting attention from full-layer CUDA means at `M = 16`, `E35`'s W4A16 linears + FWHT + SwiGLU take **`1.687 ms`** vs `fp16_gqa_shared`'s **`2.403 ms`** (`−30%` faster). The entire `M = 16` layer deficit (`5.776` vs `4.467 ms`) comes from `E35` attention (`+2.03 ms`).

### 5.2 Six Structural Bottlenecks in `E35`

1. **KV Re-Reads & Zero L2 Reuse (`A_MG = 16` on Outermost `blockIdx.z`):** `n_mg_tiles = ceil(4M / 16)` launches `2` passes (`136.3 MB`) at `M = 8` and `4` passes (`272.6 MB` — **`2.03×` more bytes than `fp16_gqa_shared`'s `134.2 MB`**) at `M = 16`. Placing `n_mg_tiles` in outermost `blockIdx.z` streams `68.2 MB` (`17×` T4's `4 MB` L2) per tile before the next tile starts, guaranteeing `0%` L2 reuse. By contrast, `fp16_gqa_shared` reshapes `Q` to `(1, 8, 4M, 128)` so PyTorch `mem_efficient` (CUTLASS FMHA, `kQueriesPerBlock = 64`) launches `8` CTAs covering all `4M <= 64` rows in a single `134.2 MB` KV pass.
2. **`16,640 B` (`55.4%`) SMEM Scratchpad Bloat & `~117 KB/tile` SMEM Traffic:** Because `nvcuda::wmma::fragment` hides per-lane element layout, `E35` allocates `16,640 B` of scratchpads (`sAcc` `8,704 B`, `sOut` `4,096 B`, `sS` `2,560 B`, `sP` `1,280 B`) out of `30,016 B` total SMEM. Every 32-token tile spills `QKᵀ → sOut → sS → softmax → sP`, rescales all `2,048` floats of `sAcc`, spills `PV → sOut`, and merges `sOut + sAcc → sAcc` (`~117 KB` SMEM traffic/tile). This also prevents scaling `A_MG` from `16 → 64` inside `sm_75`'s `64 KiB` SMEM limit (`4 × 21.1 KB = 84.4 KB > 64 KiB`).
3. **Single-Warp Half-Active (`16/128` Threads) Serial Softmax with 4-Way Bank Conflicts:** Only `tid < 16` runs softmax (`87.5%` of the CTA idle) over stride `A_SPAD = 40` (`gcd(40, 32) = 8` → 4-way bank conflicts) with `33` serial `expf()` calls on one warp's SFU sub-partition.
4. **`7` `__syncthreads()` Barriers per 32-Token Tile:** `224` barriers per 1,024-token CTA (`448` at `M = 8, 16`), including two extra barriers from 2-way `D = 128` split-QK reduction via `sOut` and a dedicated barrier for loading `32` `Vs` floats.
5. **Serialized `LDG.E.128`/WMMA & ~11-Instruction Unpack:** Global KV loads do not overlap Tensor Core execution, and mask/shift/or INT8 unpack takes `~11` instructions per 4 elements versus `5` instructions using Turing `PRMT` (`__byte_perm`).
6. **Wave-Tail Waste (Under Assumed `2` Blocks/SM) & `M = 1` E17 4× KV Re-Read:** Under the unprofiled `2` blocks/SM (`80`-slot) analytical assumption, `256` CTAs (`256 = 3 × 80 + 16`) leaves `64/80` (`80%`) of CTA slots idle in wave `4` (`64/320 = 20%` across all `4` waves; `64/256 = 25%` wave-tail overhead relative to active CTAs); at `M = 1`, `E17` Triton maps `program_id(1)` to `H_Q = 32`, reading KV `4×` (`272.6 MB`) and pulling SM clocks down to `~580 MHz`.

---

## 6. Rate-Distortion Precision Analysis: Why `E36` Targets INT8 KV, Not INT4 KV

In `E35`, projection weights are **W4A16**, while the KV cache is **per-token Hadamard-rotated INT8** (measured KV round-trip `cos = 0.999979`, measured attention output `cos = 0.999976`). Before proposing narrower KV precision, elementary rate-distortion theory constrains per-vector **KV-tensor reconstruction** accuracy:

- Achieving a reconstruction `cos >= 0.9999` on an equal-norm vector requires `rel_l2 <= sqrt(2 × 10⁻⁴) = 0.01414` (`SQNR >= 37.0 dB`).
- For a Hadamard-rotated Gaussian KV vector, 4-bit Max-Lloyd optimal scalar quantization has a reconstruction floor of `MSE = 0.00950 σ² → rel_l2 >= 0.0975 → cos <= 0.9952` (`~0.995–0.996` in practice with per-group scaling); even the Shannon rate-distortion limit `D = 2⁻²ᴿ = 1/256` bounds per-vector KV reconstruction at `cos <= 0.9980`.
- Consequently, this KV-tensor reconstruction cosine bound (`~0.995–0.996` scalar floor, `<= 0.9980` Shannon limit vs `0.9999` target) provides **strong analytical and empirical evidence** against meeting a `0.9999` attention cosine target with INT4 scalar KV — particularly under sharply peaked attention (such as needle-in-a-haystack queries where softmax concentrates weight on a single `V` row) — rather than a formal mathematical impossibility proof on post-softmax attention output cosine (since diffuse attention weights can partially average independent per-token `V` quantization noise across tokens).
- Meanwhile, a single zero-re-read pass of **INT8 KV** transfers only **`68.16 MB` (`65.00 MiB`)** (`2 × 8 × 32768 × 128 B` data + `2 × 8 × 32768 × 2 B` FP16 scales), corresponding to a **`0.213 ms` peak GDDR6 floor** (`0.284 ms` at `240 GB/s` sustained) and `126.0 FLOP/B` arithmetic intensity at `M = 16` (`8.590 GFLOPs` / `68.16 MB`) — just below T4's `170.9 FLOP/B` ridge point at `1335 MHz` (`54.68 TFLOPS / 320 GB/s`).

Therefore, the primary unbenchmarked design is **`E36-INT8`** (preserving `E35`'s exact INT8 Hadamard KV quantization and FP32 accumulation math). An optional **`E36-INT4` (group-32, `37.75 MB = 36.00 MiB`)** unpack adapter is documented strictly as a secondary ablation for relaxed-cosine (`~0.995`) long-context experiments; at `M = 16`, INT4 KV crosses the ridge point (`227.6 FLOP/B`, compute-bound), reducing the analytical roofline delta to `< 0.12 ms` while risking substantial cosine degradation toward `~0.995` relative to INT8's measured `0.999976`.

---

## 7. `E36-INT8` Single-Pass PTX Architecture (`UNBENCHMARKED / DESIGN ONLY`)

### 7.1 Unified Single-Pass Template (`M ∈ {1, 2, 4, 8, 16}`)

`E36-INT8` replaces `nvcuda::wmma` and all `16,640 B` of SMEM scratchpads with **native Turing PTX `mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32`** and **`ldmatrix.sync.aligned.m8n8.{x2, x4, x4.trans}`** in one parameterized 4-warp (`128`-thread) kernel template (`B_N = 32`):

| Regime (`M`) | `4M` (`Q` Rows) | Template `<WARPS_M, WARPS_N>` | `B_M` | Tokens / Warp (`B_N / WARPS_N`) | KV Passes (`n_mg_tiles`) | `QKᵀ` + `PV` MMAs / Warp / Tile | Epilogue Merge |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | --- |
| `1, 2, 4` | `4, 8, 16` | `<1, 4>` | `16` | `8` (`1` N-tile) | **`1` (`68.16 MB`)** | `16 + 16` | 4-warp merge once in epilogue via `sK + sV` |
| `8` | `32` | `<2, 2>` | `32` | `16` (`2` N-tiles) | **`1` (`68.16 MB`)** | `32 + 32` | 2-warp merge once in epilogue via `sK + sV` |
| `16` | `64` | `<4, 1>` | `64` | `32` (`4` N-tiles) | **`1` (`68.16 MB`)** | `64 + 64` | None (direct coalesced `float2` stores) |

Intra-CTA split-S (`WARPS_N > 1`) keeps all `4` warps active at `M = 1, 2, 4, 8` with **zero inter-warp communication inside the 32K loop** — each warp maintains an independent `(m_w, l_w, O_w)` accumulator and merges once in the CTA epilogue, also eliminating the `M = 1` `E17` Triton 4× KV re-read fallback.

### 7.2 Register-Resident Dataflow, `16.25 KiB` XOR-Swizzled SMEM, and 2-Barrier Pipeline

1. **Zero-Scratchpad Register Mapping (`~134–148` peak estimated 32-bit regs/thread; SM75 limits: `168` for `3` blk/SM, `255` for `2` blk/SM):**
   - `Q_reg[16][2]` (`32` regs/thread FP16) loaded once in the prologue via `sK` and `8 × ldmatrix.m8n8.x4` → zero SMEM reads of `Q` inside the 32K loop.
   - `O_reg[16][4]` (`64` regs/thread FP32) held in registers across the entire loop.
   - In `sm_75` `mma.m16n8k8`, `C/D` (`S`) fragment lane mapping matches `A` (`P`) directly: packing `(p0, p1)` and `(p2, p3)` via `__float22half2_rn` converts `S → P` in registers with **zero SMEM spills and zero shuffles**.
   - **4-lane warp-shuffle online softmax (`100%` threads active, `0` SMEM, `0` barriers):** Each thread owns two rows (`g = lane >> 2`, `g + 8`) shared across `4` lanes `{4g..4g+3}`; row-max and row-sum require only two `SHFL.BFLY` instructions (`^1`, `^2`), `exp2f` (`ex2.approx.ftz.f32`) in `log2` domain (multiplying `m_final` by `ln(2)` once at epilogue to keep Stage-2 split-K reduction unchanged), and a warp-uniform `__all_sync` rescale-skip fast path when `m_new == m_old`.
   - **`V` hardware transpose:** `ldmatrix.m8n8.x4.trans` transposes four `8 × 8` `V` tiles in hardware per instruction.
2. **`16,640 B` (`16.25 KiB`) Shared Memory & Machine-Verified Conflict-Free XOR Swizzle:**
   - Only `sK[32][128]` (`8,192 B`), `sV[32][128]` (`8,192 B`), and `sKs`/`sVs` (`256 B`) occupy SMEM → **`16,640 B` (`16.25 KiB`)**, fitting **`3` blocks/SM (`49,920 B = 48.75 KiB <= 65,536 B = 64 KiB`)** with `cudaFuncAttributePreferredSharedMemoryCarveout = 100`.
   - Separate `sK` and `sV` buffers allow a **2-barrier** software-pipelined main loop (down from `7` barriers in `E35`) overlapping `LDG.E.128` fetches of `V[t]` with `QKᵀ` MMA and `K[t+1]` with `PV` MMA.
   - Mapping 16-byte chunk `col16 ∈ [0..15]` at row `r ∈ [0..31]` via `phys_col16 = col16 ^ (r & 7) ^ (col16 >> 3)` is an exact bijection on `[0..15]` with **0 bank conflicts** on both 8-thread `STS.128` unpack writes and 8-thread `ldmatrix` reads (analytically verified over all `32 × 16` coordinates in this addendum's test suite).
3. **5-Instruction `PRMT + HADD2 / __hsub2` Unpack & Wave-Aligned `NUM_SPLITS`:**
   - `w ^ 0x80808080u` + two `__byte_perm(..., 0x00000064u, ...)` + two `__hsub2(..., 1152.0)` (equivalent to `HADD2` with `-1152.0`) unpacks 4 INT8 values to `half2` in `5` instructions (down from `~11`).
   - Querying `cudaOccupancyMaxActiveBlocksPerMultiprocessor` at init sets `NUM_SPLITS = 5 * active_blocks_per_sm` (`15` → `120` CTAs = `1.00` exact wave at `3` blk/SM; `10` or `20` fallback → `80` or `160` CTAs at `2` blk/SM if `ptxas -v` spills under `<= 168` regs), eliminating wave-tail waste.

---

## 8. Analytical Roofline Projections (`UNVERIFIED / PRE-MEASUREMENT`) & Pre-Launch Gate

> **DO NOT CITE AS MEASURED DATA:** The numbers below are **pre-measurement analytical estimates** from the SM75 cycle and roofline model (incorporating an assumed `1.45×–1.75×` overlap/TDP margin plus `0.017 ms` Stage-2 reduce and `E35`'s measured non-attention layer times). They remain unverified until compiled and measured on live Tesla T4 silicon.

### 8.1 Analytical Cycle-Model Comparison at `M = 16` (`S = 32,768`, 4 Warps/CTA, Hypothetical)

| Stage per 32 KV Tokens | `E35` (`A_MG = 16`, 4× Re-Reads) | `E36-INT8` Hypothesis (`A_MG = 64`, 1× Pass) | Analytical Bottleneck Removed |
| --- | ---: | ---: | --- |
| K + V unpack + `STS.128` | `~420 × 4 = ~1,680` clks | `~128` clks *(est.)* | 5-insn `PRMT + HADD2`, 0-conflict swizzle, 1× pass |
| `QKᵀ` TC + `sK` loads | `~650 × 4 = ~2,600` clks | `512` clks *(est.)* | `Q` in regs (`0` SMEM), `V` `LDG` overlapped |
| Online softmax + `O` rescale | `~2,100 × 4 = ~8,400` clks | `~220` clks *(est.)* | 128 threads active, 2 `SHFL.BFLY`, `exp2f`, rescale skip |
| `PV` TC + `sV` loads | `~2,150 × 4 = ~8,600` clks | `512` clks *(est.)* | `O` in regs (saves `48 KB` SMEM traffic/tile), `ldmatrix.trans` |
| `__syncthreads()` barriers | `~140 × 4 = ~560` clks (`7` bars) | `~40` clks (`2` bars) *(est.)* | Separate `sK`/`sV` + register softmax |
| **Estimated SM cycles / 32 tokens** | `~21,840` clks *(est.)* | **`~1,412` clks** (`~1,700` w/ 20% stalls) *(est.)* | `~12.8×` fewer estimated SM cycles / 32 KV tokens |

### 8.2 Pre-Measurement Latency & Energy Hypotheses vs Measured Part I Baselines

| `M` | Dominant Theoretical Regime (`E36-INT8`) | **HYPOTHESIS ONLY:** `E36-INT8` Attn Proj Raw / `@1335` (ms) | Measured `E35` Attn CUDA Raw (ms) | Measured `fp16_gqa_shared` Attn CUDA Raw (ms) | **HYPOTHESIS ONLY:** `E36-INT8` Layer Proj Raw (ms) | Measured `fp16_gqa_shared` Layer CUDA Raw (ms) |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| `1` | GDDR6-bound (`0.29 ms` mem, `0.08 ms` SM) | `0.34–0.42 / 0.28–0.36` *(est.)* | `1.294` *(E17)* | `1.854` | `1.16–1.24` *(est.)* | `3.963` |
| `2` | GDDR6-bound (`0.29 ms` mem, `0.08 ms` SM) | `0.35–0.43 / 0.29–0.37` *(est.)* | `1.080` | `1.856` | `1.70–1.78` *(est.)* | `4.010` |
| `4` | GDDR6-bound (`0.30 ms` mem, `0.08 ms` SM) | `0.36–0.44 / 0.30–0.38` *(est.)* | `1.104` | `1.867` | `1.77–1.85` *(est.)* | `4.084` |
| `8` | GDDR6-bound (`0.31 ms` mem, `0.13 ms` SM) | `0.40–0.50 / 0.34–0.44` *(est.)* | `2.175` | `1.911` | `1.92–2.02` *(est.)* | `4.225` |
| `16` | Balanced ridge (`0.33 ms` mem, `0.33 ms` SM) | `0.50–0.68 / 0.42–0.58` *(est.)* | `4.090` | `2.064` | `2.19–2.37` *(est.)* | `4.467` |

At `M = 16` under `~67 W` board power, the analytical hypothesis projects `~79 mJ/tok` attention and `~305 mJ/tok` full layer (`32L` single-layer extrapolation) — strictly contingent on live verification under real `70 W` `SwPowerCap` behavior.

### 8.3 Mandatory Pre-Measurement Verification & Bring-Up Checklist

Before any `E36-INT8` claim can be promoted from **Design Only** to **Measured Silicon**:

1. **Fix Harness `decide()` Gate First:** Patch `decide()` so **every** arm's correctness check (`E34`, `E35`, `E36`, and `FP16`) plus residual-excluded and relative-L2 diagnostics fail closed.
2. **PTX, Spill & Occupancy Audit:** Compile with `nvcc -O3 --use_fast_math -arch=sm_75 --ptxas-options=-v` and record the exact `ptxas` report confirming `0` spill stores/loads, `smem == 16,640 B`, and verified `active_blocks_per_sm` (`3` blk/SM at `<= 168` regs, or explicit `2` blk/SM fallback at `<= 255` regs with `NUM_SPLITS = 5 * active_blocks_per_sm`).
3. **Fragment & Epilogue Merge Unit Tests:** Validate `<1, 4>`, `<2, 2>`, and `<4, 1>` against `E35` and FP32 SDPA at `S ∈ {64, 128, 1024, 32768}` and `M ∈ {1, 2, 4, 8, 16}` with planted needles (`cos(E36, fp16_ref) >= 0.99995`, `max_abs_err(E36, E35) < 1e-3`, and negative unrotated control rejected).
4. **Live Paired Head-to-Head Silicon Run:** Benchmark `fp16_gqa_shared` vs `e35_hybrid` vs `e36_unified` on live Tesla T4 across all `M ∈ {1, 2, 4, 8, 16}`, logging per-block GPU temperatures, `0x4` power-cap events, raw wall-time, CUDA event latency, and NVML board energy, and publishing the resulting strict RFC 8259 receipt alongside independent cross-model audit.

---

## 9. Reproducibility & AI-Assisted Drafting Disclosure

All deliverables in this addendum bundle (`ADDENDUM.md`, `README.md`, `CITATION.cff`, `.zenodo.json`, `receipts/MANIFEST.json`, and `receipts/e35_validated_vs_e34_32k_receipt.json`) are locked by [`SHA256SUMS`](SHA256SUMS) and mechanically verified by [`tests/test_turing_sm75_e35_e36_addendum.py`](../../tests/test_turing_sm75_e35_e36_addendum.py), which recomputes every Part I measured table cell (Tables 2.1, 3, and 4.1) and the measured telemetry and baseline columns of Tables 5.1 and 8.2 directly from the bundled receipt's raw per-trial records (while checking Section 1 setup metadata and A/A noise margins against the receipt), verifies the `E36` XOR-swizzle bijection and bank-conflict property exhaustively over all `32 × 16` coordinates, enforces hype-free and OPSEC hygiene with positive controls, and checks strict epistemic labeling separating Part I measured results from Part II unbenchmarked design.

*Disclosure:* Independent code/receipt verification, architectural roofline derivation, and technical editing were assisted by AI engineering agents under operator supervision. All Part I measured numbers originate verbatim from the bundled live Tesla T4 receipt (`b7bb766a37bf85c65d8c0512dac82f0d4236b251e51044e6c4326501c22bd337`) with zero synthetic substitution.
