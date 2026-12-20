# Extracting Useful Computation from Legacy Turing (`sm_75`) Silicon: Three-Way Kernel Attribution, Evidence-Based Dispatch Boundaries, Quantization Ceilings, and Synthetic 25GbE RoCEv2 Transport

**Author:** Matthew Boyle (`132790785+mcboyle@users.noreply.github.com`)  
**Affiliation:** Boylenet Labs  
**Date:** December 20, 2026  
**Version:** `1.0.0` (local staged companion bundle)  
**License:** Apache-2.0  
**Source Repository & Commit:** [`mcboyle/boylenet-turing`](https://github.com/mcboyle/boylenet-turing) at `da38d6222c5765f6c509d1daa2ede67fd46c9c7e` (`52` strict RFC 8259 JSON receipts + `1` PCIe offload text receipt = `53` receipt files; `9` verified PNG figures)

---

## Abstract

*How much useful computation can we extract from hardware people already own?* Six years after NVIDIA's Turing (`sm_75`) architecture shipped, millions of Tesla T4 (`70 W` passive datacenter) and GeForce RTX 2080 Ti (`250 W` active workstation) GPUs remain deployed in labs, closets, and homelabs. Modern inference frameworks increasingly assume Ampere-or-newer hardware (`>=100 KiB` shared memory, `cp.async`, native BF16, `m16n8k16` / `m16n8k32` / `m16n8k64` Tensor Core instructions), causing legacy `sm_75` stacks to crash on launch, silently fall back to scalar FP16 CUDA cores, or ship unattributed performance claims contaminated by thermal throttling.

This engineering study audits `52` JSON receipts and `1` text receipt from `mcboyle/boylenet-turing` (`da38d6222c5765f6c509d1daa2ede67fd46c9c7e`) across four workload layers—**isolated CUDA/PTX kernels**, **synthetic 28-layer Transformers**, **pretrained `Qwen/Qwen3-1.7B` models**, and **real serving engines (`FreeToken`, `vLLM`, `ExLlamaV3`, and `FlashAttention-Turing`)**—alongside host-staged **25GbE `RoCEv2` synthetic KV-slab transport** and a companion **Arrow Lake CPU-vs-Vulkan edge MoE** comparison. Key findings include:

1. **Three-way attribution separates upstream gains from our patch.** On `Qwen3-1.7B` FP16 prefill (`S=4096`), unmodified upstream `ssiu/flash-attention-turing` (`9ef98fc`) already delivers `3.58x` (`12,045.0 pp tok/s`, `3,500.73 MiB`) over PyTorch `2.11.0` SDPA `MATH` (`3,363.8 pp tok/s`, `5,900.79 MiB`) on RTX 2080 Ti. Our patched fork (`4558dc3`) adds **`+0.77%` (`1.0077x`, `3.61x` vs `A_sdpa`)** with **`0.00 MiB`** VRAM delta versus upstream (`-2.34 GiB` / `-2,400.1 MiB` saved is strictly versus `A_sdpa` `MATH`, not versus upstream) and **`-3.81%` (`0.9633x`)** at `S=512`. On Tesla T4—after rejecting `76` throttled trials including a spurious `10.89x` reading (`residual_ge80c_or_throttled_after_rerun_count=0`, with pre-temp and `SwPowerCap` caveats disclosed below)—`C_patched` achieves `C/A=3.67x` at `S=4096` and `C/A=6.43x` at `S=8192` (`C/B=1.0129x` and `1.0017x`), with `128/128` greedy parity and PPL `30.9371 / 30.9371 / 30.9389 / 30.9388`. The primary engineering value of our fork is **correctness**: `0/6 -> 6/6` CUDAGraph mutation tracking, async stream race repair (`7 -> 45`), `2/7 -> 7/7` input guards, `20 -> 0` redundant `cudaFuncSetAttribute` calls, and exact SMEM sizing (`65,536 -> 32,768 B` at `D=64`, `49,152 B` at `D=128`).
2. **Evidence-based dispatch beats blind microbenchmark promotion.** Across a `72`-shape `M=1..4096` sweep of `ExLlamaV3` `hgemm_f16acc` (`9dfc771`), `Config<64,true>` wins only **`7/72` shapes on RTX 2080 Ti** (six clustered in `M=96–128, N=4096` at `1.26–1.36x` due to a cuBLAS dip plus isolated `(1,4096,4096)` at `1.064x`) and **`71/72` shapes lose on Tesla T4** (the lone win occurs at `(4096,11008,4096)` where cuBLAS drops to `5.71 TF`). `Config<128,true>` wins **`0/72`** on RTX 2080 Ti (and **`1/72`** on Tesla T4, solely at that same cuBLAS cliff at `10.357 TF`) and is rejected. We ship `EXL3_HGEMM_F16ACC=1` strictly opt-in behind `batch==1 && 96 <= M <= 128 && blocks*2 >= sms && blocks <= sms`.
3. **Full quantization ladder versus disciplined `NO-GO`.** Fixing `humming`'s `64 KiB` SMEM heuristics (`e78ec9e`) unlocks `W4A4` (`m8n8k32`) up to **`155.86 TOPS`** on RTX 2080 Ti (`gs=0`, `M=2048`; `137.34 TOPS` at `gs=128`) and **`54.21 TOPS` peak (`M=512`) / `48.16 TOPS` (`M=2048`, `2.46x` vs FP16)** on Tesla T4, while exposing `-14.5%` to **`-95.7%`** decode-bandwidth regressions when the cubin patch is disabled (`W4A16_f32acc`/`W4A16_f16acc` `M=1` on RTX 2080 Ti; `-95.5%` for `W8A16`/`W8A8`) and `MXFP4xFP16 NONFINITE_OUTPUT` on both GPUs. Conversely, a static Amdahl roofline kills a `SageAttention` (`eed55af`) INT8-QK/FP16-PV port before writing CUDA code: theoretical ceiling **`1.29x` kernel** (`8.86 / 6.89 ps·N²`) and **`1.05x–1.14x` LLM prefill**.
4. **Workarounds and synthetic transport have sharp boundaries.** Clamping `FreeToken`'s extend-tile SMEM (`98,304 -> <=65,536 B`, `c50c63e`) rescues it from launch crash to `582.5` (2080 Ti) / `181.3` (T4) out tok/s. Bypassing Triton `3.6.0`'s scalar-FMA lowering wall via inline-PTX `qsa_sm75_tc` recovers `12.25x–52.12x` on T4 and `20.59x–40.16x` (up to `48.78 TFLOPS`) on RTX 2080 Ti (`52/52` checks). On dual-pair 25GbE `RoCEv2`, synchronized common-window `ib_write_bw` reaches **`49.705 Gbps` peak (`24.856 + 24.849 Gbps`, `99.41%` of `50G`) / `49.667 Gbps` median** on **synthetic KV slabs**—distinct from end-to-end serving, where `mag-roce-kv-bench` apples-to-apples server wire RDMA/TCP ratios are **`1.50x / 1.20x / 1.08x`** (`fp16` / `k8v4` / `k4v4`) after removing an `85.0%–89.1%` Broadwell `no_sha_ni` double-SHA-256 client-timer artifact.

This paper makes no record-setting claims. Every metric preserves binary `GiB = MiB / 1024`, retains explicit skip/failure states (`SKIPPED_VRAM_SPILL`, `SKIPPED_THERMAL`, `NONFINITE_OUTPUT`, `OutOfResources`, `RLIMIT_MEMLOCK`, and `NO-GO`), and discloses thermal/clock anomalies verbatim.

---

## 1. Introduction: Working With Silicon People Already Own

When frontier inference papers publish new kernels, they almost always assume `sm_80` (A100), `sm_90` (H100), or newer architectures. That assumption creates silent rot for existing fleets: pull requests raise default tile sizes above `64 KiB` of shared memory, emit `cp.async` or `m16n8k16` instructions directly, assume native `nv_bfloat162` arithmetic, or let compiler backends quietly downgrade `tl.dot` to scalar CUDA-core FMAs.

Extracting practical value from legacy Turing (`sm_75`) GPUs—and neighboring consumer silicon like Intel Arrow Lake—requires answering a harder, less glamorous question than *"what is the peak microbenchmark?"*:

> **How much useful computation can we extract from hardware people already own—without fooling ourselves with misattributed upstream speedups, throttled baselines, mismatched averaging windows, or synthetic benchmarks masquerading as serving latency?**

This article synthesizes all verified receipts collected in `mcboyle/boylenet-turing` (`da38d6222c5765f6c509d1daa2ede67fd46c9c7e`, `52` JSON receipts plus `1` PCIe copy-bandwidth text receipt). Section 2 maps Turing's immutable hardware ceilings. Section 3 presents our three-way `FlashAttention-Turing` attribution and thermal-audit protocol on both GPUs. Section 4 dissects the `72`-shape `ExLlamaV3` `hgemm_f16acc` crossover and `fa75`. Section 5 covers the `Humming` precision ladder, cubin-patch regression, and static `SageAttention` `NO-GO` roofline. Section 6 reports the real `4`-engine serving matrix, `qsa_sm75_tc` (`M1`), PCIe 3.0 x16 offload, and dual-Turing upstream regression validations. Section 7 evaluates synthetic 25GbE `RoCEv2` KV-slab transport, `ΔPPL` codec trade-offs, and matched-window Arrow Lake edge economics. Section 8 consolidates every limitation, preserved skip/failure state, and reproducibility receipt.

---

## 2. Turing (`sm_75`) Microarchitectural Constraints and Testbed

All GPU experiments ran on PyTorch `2.11.0+cu128`, CUDA `12.8` runtime (`nvcc 12.4.131` for `FlashAttention-Turing` extension builds), and Triton `3.6.0` on two contrasting Turing boards, complemented by Arrow Lake edge nodes and dual-socket Xeon RDMA hosts:

| Node Label | Silicon | SMs | Memory (Binary) | Power Basis | Architectural Role |
| --- | --- | ---: | ---: | --- | --- |
| **Tesla T4 Node A** | NVIDIA Tesla T4 (`sm_75`, TU104) | `40` | `15,095.1 MiB` GDDR6 | `70 W` rated TDP (passive) | Datacenter Turing (`1x` FP16-acc HMMA rate) |
| **GeForce RTX 2080 Ti Workstation** | NVIDIA GeForce RTX 2080 Ti (`sm_75`, TU102) | `68` | `11,263.6 MiB` GDDR6 | `250 W` rated TDP (active) | Consumer Turing (`2x` FP16-acc HMMA rate), PCIe 3.0 x16 |
| **Arrow Lake Edge Nodes 1–3** | Intel Core Ultra 5 235T + Arc iGPU (Vulkan 1.4) | — | `30.1 GiB` usable RAM | Intel RAPL `pkg` / `psys` *(not wall meter)* | Edge MoE decode (`Gemma-4-26B-A4B-Q3_K_L`, `qwen35moe` 34.7B) |
| **Dual-Socket Xeon Host Pairs** | Dual-socket x86-64 + ConnectX-4 Lx 25GbE | — | Host DDR | — | Host-staged synthetic KV-slab `RoCEv2` transport |

Note that **binary `GiB = MiB / 1024`** is used strictly throughout this study (`15,095.1 MiB = 14.74 GiB`; `11,263.6 MiB = 11.00 GiB`), and **RAPL `pkg`/`psys` counters are kept strictly separated from NVIDIA rated TDP watts**.

### 2.1 The `64 KiB` Shared-Memory Wall
Unlike Ampere (`sm_80`: `164 KiB`, `sm_86`: `99 KiB`) or Hopper (`sm_90`: `228 KiB`), Turing caps both per-SM total shared memory and opt-in dynamic shared memory per block (`CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN`) at **`65,536` bytes (`64 KiB`)**. Every major failure we debugged traces back to exceeding this wall:

- **`humming`:** Default `block_shape=(64, 256, 256)` requested `81,920–92,160 B`, failing `cuFuncSetAttribute` with `CUDA_ERROR_INVALID_VALUE` on both GPUs.
- **`FreeToken`:** Un-clamped Triton QSA (`BLOCK_N=64, num_stages=2, head_dim=256`) triggers `6/6` `CompilationError` (`freetoken_qsa_2080ti.json`), and dense extend attention crashes serving `Qwen3-1.7B` with `OutOfResources: 98304 > 65536 B SMEM` (`p1a_freetoken_serve_2080ti.json`).
- **`ExLlamaV3` (`hgemm_f16acc`):** `Config<128,false>` requires `71,680 B` (invalid). `Config<128,true>` fits exactly at `65,536 B` (`236` regs, `25%` occ) yet wins `0/72` shapes on RTX 2080 Ti (`1/72` on Tesla T4 solely at a cuBLAS cliff). XOR-swizzled `Config<64,true>` uses `49,152 B` (`48 KiB`, `16 KiB` headroom) and is still SMEM-limited to `1` CTA/SM (`252` regs = `50%` of the register file).
- **`qsa_sm75_tc` (`M1`):** Designed from scratch inside **`32,768 B` (`32 KiB`) static SMEM** (`8 KiB` `sK` + `8 KiB` `sV` + `16 KiB` persistent `QH`), fitting **`2` CTAs/SM** with zero opt-in calls.
- **`flash-attention-turing` (`4558dc3`):** Replacing hardcoded `65,536 B` drops `fwd D=64` to **`32,768 B`** (still register-limited at `254` regs/thread × `256` threads = `1` CTA/SM per `ptxas_compare.json`), `D=96` to **`36,864 B`**, and `D=128` to **`49,152 B`**.

### 2.2 MMA Shapes, Absent `cp.async` / BF16, and the `2x` Consumer HMMA Split
Turing implements none of Ampere's `m16n8k16` FP16, `m16n8k32` INT8, or `m16n8k64` INT4 Tensor Core shapes, no `cp.async` global-to-shared DMA, and no native BF16 ALU or Tensor Cores (`__hadd2`/`__hsub2` on `nv_bfloat162` and `cvt.*.bf16` fail to compile on `sm_75`):

| Precision | Ampere+ (`sm_80+`) | Turing Native (`sm_75`) | Equivalence / Hardware Note |
| --- | --- | --- | --- |
| FP16 (`f32` or `f16` acc) | `mma.sync.aligned.m16n8k16` | `2× mma.sync.aligned.m16n8k8` | Identical warp-lane fragments; `ldmatrix.m8n8.{x2,x4}[.trans]` is native |
| INT8 (`s32` acc) | `mma.sync.aligned.m16n8k32` | `8× mma.sync.aligned.m8n8k16` | Bit-identical `RS[0..7]` accumulator layout |
| INT4 (`s32` acc) | `mma.sync.aligned.m16n8k64` | `m8n8k32` | Unlocked in `mcboyle/humming`: `155.86 TOPS` 2080 Ti / `54.21 TOPS` T4 peak |
| Async global→SMEM | `cp.async` | **Absent** | Synchronous `uint4` (16 B) loads + `__syncthreads()` |
| BF16 ALU/TC | Native | **Absent** | Lowered to bit-shift / round-to-nearest-even FP32 soft-BF16 (`magnitude` `0d44acf`) |

Crucially, **consumer and datacenter Turing diverge on FP16-accumulate HMMA**: GeForce RTX 2080 Ti executes FP16-accumulate HMMA at **`1.9918x`** the rate of FP32-accumulate HMMA, whereas Tesla T4 executes both at **`1.0002x`**. Any kernel hardcoding FP16 accumulation across all `sm_75` therefore risks accuracy drift on T4 for zero throughput gain.

### 2.3 The Triton `3.6.0` Scalar-FMA Lowering Wall
On `sm_75`, Triton `3.6.0` lowers `tl.dot(fp16, fp16)` to **scalar CUDA-core FP16 FMA instructions with zero `mma.sync` ops**. In `m1_qsa_t4.json` and `m1_qsa_2080ti.json`, that collapses `head_dim=256` sparse QSA prefill to `0.26–0.73 TFLOPS` on Tesla T4 and `0.60–1.62 TFLOPS` on RTX 2080 Ti—wasting over `95%` of Tensor Core capacity.

---

## 3. `FlashAttention-Turing` Three-Way Attribution & Thermal Purity

A common failure mode in systems forks is comparing *our patched fork* directly against *PyTorch's slowest fallback* and claiming the full speedup. In `p0a_2080ti_3way.json` and `p0a_t4_3way.json`, we run a **four-arm, randomized-round-order (`3` rounds) three-way attribution** on `Qwen/Qwen3-1.7B` FP16 (`28` layers, `logits_to_keep=1`, `28/28` FA calls/fwd):

- **`A_sdpa`:** PyTorch `2.11.0` default SDPA (which selects `MATH` because `enable_gqa=True` disqualifies `EFFICIENT_ATTENTION` in this path).
- **`A_sdpa_eff`:** PyTorch `2.11.0` `EFFICIENT_ATTENTION` enabled via `repeat_interleave`.
- **`B_upstream`:** Unmodified `ssiu/flash-attention-turing` (`9ef98fcb506bb1e2fe3cece50935e2935bf6b124`).
- **`C_patched`:** Our fork `mcboyle/flash-attention-turing` (`4558dc36ecd503fd26057bce1f19aac73956f1d0`).

![Three-way attribution of FlashAttention-Turing on RTX 2080 Ti and Tesla T4](figures/fa_turing_3way_attribution.png)

### 3.1 Rejecting `76` Throttled T4 Trials (Including a Fake `10.89x`)
Passive `70 W` Tesla T4 cards hit thermal/clock collapse under sustained sweeps. In `p0a_t4_3way.json`, our thermal purity gate audited every trial and **rejected `76` throttled original trials** (`temp >= 80°C` or throttle events such as `clk=750.0 MHz`), including an earlier spurious `S=8192` `10.89x` reading caused by a hot `A_sdpa` baseline, and re-ran them cool (`rerun_cool_target_c=66.0°C`). After rerun, **`residual_ge80c_or_throttled_after_rerun_count=0`**.

**Honest residual thermal caveat:** Even with zero `>=80°C` residuals, **`19/23` accepted T4 e2e prefill rows started `>66°C` (up to `73°C`) and `22/23` recorded NVML `SwPowerCap` (`0x04`)**—standard under passive `70 W` power capping. `S=8192` `A_sdpa` cool reruns started cleanly at `60.0°C` and finished at `76.0°C` (`14,863.4 ms` median, `13,246.92 MiB`). We report both the clean `p0a_t4_3way.json` measurement and the legacy `e2e_turing_llm_t4.json` file where `S=8192` retains `SKIPPED_THERMAL`.

### 3.2 Pretrained `Qwen/Qwen3-1.7B` Prefill Attribution (`S=512..16384`)

**GeForce RTX 2080 Ti (`p0a_2080ti_3way.json`, pre-temps `44–53°C`, no thermal throttling; `138` NVML `SwPowerCap` hits, including all `S=4096` arms and `A_sdpa_eff`/`B`/`C` at `S=8192,16384`):**

| `S` | `A_sdpa` (`MATH`) ms (tok/s) | `A_sdpa_eff` ms (tok/s) | `B_upstream` ms (tok/s) | `C_patched` ms (tok/s) | `B/A` | `C/A` | `C/A_eff` | **`C/B` (Fork Delta)** | Peak VRAM (`A` / `B` / `C` MiB) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `512` | `79.29` (`6,457.1`) | `117.30` (`4,364.7`) | `68.77` (`7,445.5`) | `71.39` (`7,171.9`) | `1.1531x` | `1.1107x` | `1.6431x` | **`0.9633x` (`-3.81%`)** | `3,357.93` / `3,316.93` / `3,316.93` |
| `1024` | `144.58` (`7,082.8`) | `83.46` (`12,269.5`) | `82.69` (`12,383.6`) | `82.52` (`12,409.4`) | `1.7484x` | `1.7521x` | `1.0114x` | **`1.0021x` (`+0.21%`)** | `3,499.20` / `3,343.18` / `3,343.18` |
| `2048` | `386.25` (`5,302.3`) | `169.94` (`12,051.2`) | `165.43` (`12,380.0`) | `163.98` (`12,489.4`) | `2.3349x` | `2.3555x` | `1.0364x` | **`1.0088x` (`+0.88%`)** | `4,003.73` / `3,395.70` / `3,395.70` |
| `4096` | `1,217.67` (`3,363.8`) | `358.10` (`11,438.0`) | `340.06` (`12,045.0`) | `337.47` (`12,137.2`) | `3.5808x` | **`3.6082x`** | `1.0611x` | **`1.0077x` (`+0.77%`)** | `5,900.79` / `3,500.73` / `3,500.73` |
| `8192` | `SKIPPED_VRAM_SPILL` | `825.14` (`9,928.0`) | `753.49` (`10,872.1`) | `749.16` (`10,934.9`) | — | — | `1.1014x` | **`1.0058x` (`+0.57%`)** | — / `3,710.79` / `3,710.79` |
| `16384` | `SKIPPED_VRAM_SPILL` | `2,132.16` (`7,684.2`) | `1,824.33` (`8,980.8`) | `1,808.34` (`9,060.3`) | — | — | `1.1791x` | **`1.0088x` (`+0.88%`)** | — / `4,130.92` / `4,130.92` |

*Attribution lesson:* At `S=4096`, **`-2.34 GiB` (`-2,400.1 MiB`) VRAM savings is versus `A_sdpa` (`MATH`), NOT versus upstream**. `B_upstream` and `C_patched` allocate the exact same **`3,500.73 MiB` (`0.00 MiB` fork delta)**, and upstream `ssiu` already captures `3.58x` of the `3.61x` speedup! (Note rounding: `+0.77%` reflects the `1.0077x` speedup ratio; the receipt field `delta_C_vs_B_pct` reports `0.76%`.) Native `S=8192` runs cleanly in `3.62 GiB` (`3,710.8 MiB`; `e2e_turing_llm_2080ti.json` reports `3,711.4 MiB` with `A_sdpa` = `SKIPPED_VRAM_SPILL`). At `S=512`, `C_patched` is actually `3.81%` slower than `B_upstream` (`0.9633x`, within `n=3` run jitter `65.3–78.1 ms` vs `59.4–72.5 ms`).

**Tesla T4 (`p0a_t4_3way.json`, `residual_ge80c_or_throttled_after_rerun_count=0`, `19/23` pre-temp `>66°C`, `22/23` `SwPowerCap`):**

| `S` | `A_sdpa` ms (tok/s) | `A_sdpa_eff` ms (tok/s) | `B_upstream` ms (tok/s) | `C_patched` ms (tok/s) | `C/A` | `C/A_eff` | **`C/B`** |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `512` | `171.9` (`2,978.5`) | `122.6` (`4,176.4`) | `120.4` (`4,252.4`) | `120.7` (`4,243.1`) | `1.4246x` | `1.0160x` | `0.9978x` |
| `1024` | `412.8` (`2,480.4`) | `244.5` (`4,188.3`) | `237.8` (`4,306.5`) | `237.5` (`4,311.4`) | `1.7382x` | `1.0294x` | `1.0011x` |
| `2048` | `1,174.1` (`1,744.3`) | `539.0` (`3,799.8`) | `512.3` (`3,997.9`) | `512.0` (`4,000.2`) | `2.2933x` | `1.0527x` | `1.0006x` |
| `4096` | `3,840.0` (`1,066.7`) | `1,116.8` (`3,667.5`) | `1,059.4` (`3,866.3`) | `1,045.9` (`3,916.4`) | **`3.6716x`** | **`1.0679x`** | **`1.0129x`** |
| `8192` | `14,863.4` (`551.2`) | `2,577.2` (`3,178.6`) | `2,314.7` (`3,539.1`) | `2,310.8` (`3,545.1`) | **`6.4321x`** | **`1.1153x`** | **`1.0017x`** |
| `16384` | `SKIPPED_VRAM_SPILL` | `7,366.7` (`2,224.1`) | `5,856.8` (`2,797.5`) | `5,887.3` (`2,782.9`) | — | **`1.2513x`** | `0.9948x` |

**Quality & Decode Parity (both GPUs):** Across `3,123` tokens (`3,122` scored), perplexity is virtually identical across all four backends: **`30.9371 / 30.9371 / 30.9389 / 30.9388`** (`A_sdpa` / `A_sdpa_eff` / `B_upstream` / `C_patched`). All five decode suites (`technical_systems_nat`, `python_code_nat`, `math_reasoning_nat`, `S=1024`, `S=4096`) record **`128/128` exact greedy token parity** for `C_vs_B`, and `S=4096` prefill logits achieve cosine similarity `0.99998868` (`max_abs=0.023438`, `5/5` top-5 overlap) on RTX 2080 Ti. **T4 greedy parity vs PyTorch SDPA disclosure:** On Tesla T4 `math_reasoning_nat` (`p0a_t4_3way.json`), while `C_vs_B` stays `128/128`, both `B_upstream` and `C_patched` match `A_sdpa` on only **`48/128`** tokens (first divergence index `43`), `C_patched` matches `A_sdpa_eff` on **`14/128`** tokens (first divergence index `1`), and `Aeff_vs_A` matches on **`17/128`** tokens.

**Unexpected T4 decode (`T_q=1`) bonus:** Simply enabling `A_sdpa_eff` with `repeat_interleave` lifts T4 autoregressive decode by **`+9.9%–24.0%`** over default `A_sdpa` (`18.56–19.06` short / `15.60` at `S=4096` vs `16.67–16.95` / `12.70` tok/s)—a zero-extension PyTorch dispatch gain available immediately on stock T4 stacks.

### 3.3 `54`-Shape Kernel Attribution & Why Our Fork Exists: Correctness
Across `54` isolated kernel shapes (`18` per head dim `D=64/96/128`, both GPUs):
- **RTX 2080 Ti `C/B`:** `D=64` `1.0093x–1.7817x` (**median `1.0293x`**; note the `1.7817x` peak at `B=1,S=512,D=64` non-causal reflects bimodal `B_upstream` trial variance `[0.0523, 0.0543, 0.2057, 0.2099, 0.0759] ms` vs tight `C_patched` `[0.0417..0.0448] ms`, **`-43.87%` median latency drop**), `D=96` `1.0127x–1.5725x` (**median `1.0508x`**), `D=128` `0.8999x–1.2153x` (**median `1.0292x`**).
- **Tesla T4 `C/B`:** `D=64` `0.9250x–1.1627x` (**median `1.0324x`**), `D=96` `0.9835x–1.2487x` (**median `1.0739x`**), `D=128` `0.8492x–1.1050x` (**median `1.0418x`**).

More importantly, `p0a_cudagraph_and_guards.json` proves **identical correctness fixes on both GPUs**:

| Correctness / Overhead Metric | `B_upstream` (`9ef98fc`) | `C_patched` (`4558dc3`) |
| --- | :---: | :---: |
| CUDAGraph `replay_tracks_mutation` | **`0/6`** (`max_abs_diff = 0.510–4.309`; T4 `d64_causal.replay2` = `2.941406`) | **`6/6`** (`max_abs_diff <= 0.001154` 2080 Ti; `<= 0.001109` T4) |
| Async stream isolation (`s_work` vs default `s0`) | **FAIL** (stream `7`, `47.9%–48.2%` match, `max_err = 3.37–3.69`) | **PASS** (stream `45`, `100%` match, `max_err = 0.0010`) |
| Input / edge-case guards | **`2/7`** *(passed `sq_gt_sk` & `cpu_tensor`)* | **`7/7`** *(adds `hd=256`, non-contig, `fp32`, `bf16`, `fp16 lse`)* |
| `cudaFuncSetAttribute` calls (`20` iters, `D=128` warm / `D=64` cold) | **`20` / `20`** | **`0` / `0`** |
| Profiler dynamic SMEM (`D=64` / `D=128`) | `65,536 B` / `65,536 B` | **`32,768 B` / `49,152 B`** |
| Tiny dispatch (`S=64, D=64`) avg µs/call | `64.56 µs` (2080 Ti) / `76.18 µs` (T4) | **`32.73 µs` (`1.97x`)** / **`54.42 µs` (`1.40x`)** |

*Upstream PR status:* `mcboyle/flash-attention-turing` is marked **`SPLIT_PR` (blocked)** because upstream `ssiu/flash-attention-turing` lacks a `LICENSE` file and has an open PR `#27` `hd=256` clash.

---

## 4. `ExLlamaV3` `hgemm_f16acc` `M=1..4096` Crossover & `fa75`

If `FlashAttention-Turing` taught us to separate upstream gains from fork gains, `ExLlamaV3` (`mcboyle/exllamav3`, commit `9dfc771`) taught us to **never promote a kernel from one sweet-spot microbenchmark to a global default**.

![ExLlamaV3 hgemm_f16acc M=1..4096 crossover and Config<128,true> rejection](figures/exl3_hgemm_m_crossover.png)

### 4.1 Why `7/72` Wins on 2080 Ti and `71/72` Losses on T4 Demand a Tight Gate
We swept **`72` `(M, N, K)` GEMM shapes** (`M=1..4096` across Llama/Qwen projection shapes) comparing `exl3_cfg64` (`Config<64,true>`, `49,152 B` SMEM, `252` regs/thread) and `exl3_cfg128` (`Config<128,true>`, `65,536 B` SMEM, `236` regs/thread) against **all three baselines**: `cublas_fp32acc`, `cublas_fp16acc`, and `ext_hgemm`.

**All `7/72` RTX 2080 Ti `Config<64,true>` wins (`p0c_2080ti_crossover.json`):**

| `(M, N, K)` | `cfg64` (TF) | `cuBLAS fp32` (TF) | `cuBLAS fp16` (TF) | `ext_hgemm` (TF) | Speedup vs Best Baseline |
| --- | ---: | ---: | ---: | ---: | ---: |
| `(1, 4096, 4096)` | `0.25` | `0.22` | `0.23` | `0.23` | `1.064x` |
| `(96, 4096, 4096)` | `21.55` | `15.81` | `15.80` | `15.81` | **`1.363x`** |
| `(128, 4096, 4096)` | `30.63` | `23.79` | `23.81` | `23.81` | **`1.286x`** |
| `(96, 4096, 11008)` | `31.86` | `23.61` | `23.61` | `23.62` | **`1.349x`** |
| `(128, 4096, 11008)` | `39.25` | `30.96` | `30.92` | `31.07` | **`1.263x`** |
| `(96, 4096, 14336)` | `31.49` | `23.45` | `23.27` | `23.49` | **`1.341x`** |
| `(128, 4096, 14336)` | `39.47` | `30.84` | `30.85` | `30.84` | **`1.279x`** |

*Exact `(M,N,K)` win mechanism:* On RTX 2080 Ti at `N=4096, K=11008`, **`cuBLAS fp16acc` suffers a tile-selection dip** as `M` rises (`M=64 -> 96 -> 128`: `33.31 -> 23.61 -> 30.92 TF`). `Config<64,true>` rides straight through that valley (`31.86` and `39.25 TF`), **then immediately collapses once `M >= 160` (`23.44` vs `36.80 TF`) and stays behind through `M=4096` (`37.19` vs `57.30 TF`)**. Meanwhile, `Config<128,true>` wins **`0/72` shapes** on RTX 2080 Ti (`65,536 B` SMEM exact ceiling, `236` regs, `25%` occupancy) and is rejected.

**Tesla T4 (`p0c_t4_crossover.json`):** **`71/72` shapes lose** to cuBLAS/ext_hgemm (`Config<64,true>` hits `9.012 TF` vs `13.999 / 14.001 / 15.072 TF` on the `(4096,4096,4096)` control). The lone swept win is `(4096, 11008, 4096)`, where `cfg64` reaches `8.169 TF` (`1.431x`, `45.21 ms`) and `Config<128,true>` also wins **`1/72`** at **`10.357 TF`** (`1.815x`) only because all three cuBLAS baselines suffer an anomalous cliff to **`5.707 TF`** (`64.72 ms`)!

That evidence produced our strict opt-in dispatch guard in `mcboyle/exllamav3` (`9dfc771`): **`EXL3_HGEMM_F16ACC=1`**, enabled only when `batch == 1 && 96 <= M <= 128 && blocks * 2 >= sms && blocks <= sms`.

![ExLlamaV3 fa75 vs PyTorch 2.11 SDPA on Turing](figures/fa75_vs_sdpa_turing.png)

### 4.2 `ExLlamaV3 fa75` Flash Attention
In contrast to `hgemm_f16acc`, `ExLlamaV3`'s native `sm_75` attention kernel (`fa75_t4.json`, `fa75_2080ti.json`) is a clear, broad win over PyTorch `2.11.0` SDPA across Turing: **`15.43x`** max speedup on Tesla T4 (`12.81 TF`; peak `13.35 TF` at `9.45x`) and **`13.81x`** max speedup on RTX 2080 Ti (`42.83 TF`; peak **`47.84 TF`** at `9.48x`).

---

## 5. `Humming sm_75` Precision Ladder & `SageAttention` `NO-GO`

Good systems engineering combines two habits: **unlocking real hardware headroom** and **killing low-ROI ports before writing code**.

![Humming sm_75 precision ladder and cubin patch regression](figures/humming_sm75_precision_ladder.png)

### 5.1 `Humming sm_75` Precision Ladder (`N=K=4096`)
`vllm-project/humming` failed on Turing for two independent reasons: (1) `Sm75Heuristics.get_base_config` doubled `warp_shape_k` even for 4-bit activations (`81,920–92,160 B > 65,536 B`), triggering `CUDA_ERROR_INVALID_VALUE`, and (2) `init_humming_launcher` hardcoded `-lcuda`, breaking WSL2 hosts that only ship `libcuda.so.1`. Our fork (`mcboyle/humming`, `e78ec9e`) fixes both with `_fit_smem_budget` and `-l:libcuda.so.1`:

| Rung (MMA Shape) | Tesla T4 `M=1` BW (`humming_t4_patch.json`) | Tesla T4 Peak TOPS (`humming_fork4_t4_full.json`, unless noted) | RTX 2080 Ti `M=1` BW (`humming_2080ti_patch.json`) | RTX 2080 Ti Peak TOPS (`humming_2080ti_patch.json`; `*` = `humming_fork4_2080ti.json`) | Verification |
| --- | ---: | ---: | ---: | ---: | :---: |
| `cuBLAS FP16` | `184.29 GB/s` | `26.22 TOPS` (`M=512`, `t4_patch`; `19.60` @ `M=2048`) | `441.07 GB/s` | `62.08 TOPS` (`M=2048`) | Baseline |
| `W8A16` (`m16n8k8`) | `208.67 GB/s` | `27.84 TOPS` (`M=512`; `19.32` @ `M=2048`) | `396.91 GB/s` | `52.83 TOPS` (`M=2048`) | `3/3 PASS` |
| `W4A16_f32acc` (`m16n8k8`) | `165.88 GB/s` | `27.99 TOPS` (`M=128`; `20.02` @ `M=2048`) | `316.71 GB/s` | `58.43 TOPS` (`M=512`) | `3/3 PASS` |
| `W4A16_f16acc` (`m16n8k8`) | `167.97 GB/s` | `26.47 TOPS` (`M=128`; `21.06` @ `M=2048`) | `321.95 GB/s` | **`95.61 TOPS`** (`M=512`) | `3/3 PASS` |
| `W8A8` (`m8n8k16`) | `211.80 GB/s` | **`40.68 TOPS`** (`M=512`; `37.87` @ `M=2048`) | `400.03 GB/s` | **`116.65 TOPS`** (`M=2048`) | `3/3 PASS` |
| `W4A8` (`m8n8k16`) | `110.54 GB/s` | **`46.19 TOPS`** (`M=512`; `36.50` @ `M=2048`) | `13.84 GB/s` (`M=32`: `236.33`) | **`126.69 TOPS`** (`M=2048`) | `3/3 PASS` |
| `MoE_W4A16_64E_top8` | `225.20 GB/s` | **`14.16 TOPS`** (`M=512`; `13.85` in `t4_patch`) | `446.66 GB/s` | `46.19 TOPS` (`M=512`) | `3/3 PASS` |
| `W8A8_MoE_64E_top8` | — | *(not in `fork4_t4_full` schema)* | — | **`66.68 TOPS`**\* (`M=512`) | `3/3 PASS` |
| **`W4A4` (`m8n8k32`)** | — | **`54.21 TOPS` peak (`M=512`) / `48.16 TOPS` (`M=2048`, `2.46x` vs FP16)** | — | **`155.86 TOPS`**\* (`gs=0`) / **`137.34 TOPS`**\* (`gs=128`, `M=2048`) | `3/3 PASS` |
| `MXFP4xFP16` (`m16n8k8`) | — | **`NONFINITE_OUTPUT`** | — | **`NONFINITE_OUTPUT`** | **FAIL** *(corr `3/3 PASS`)* |

*Receipt audit notes:* (a) `2.46x` (`48.16 / 19.60`) and `2.51x` (`155.86 / 62.08`) compare INT4 TOPS against FP16 TFLOPS; (b) `MXFP4xFP16` records `correctness: PASS (3/3)` alongside `NONFINITE_OUTPUT` on all six benchmark shapes (`M=1..2048`), so `FAIL` in the table is the conservative reading; (c) `humming_fork4_t4.json` is retained solely as a superseded historical harness error (`LayerConfig.__init__` unexpected keyword `group_size`); (d) fork PR notes cite `1,869` CPU-stubbed pytest cases vs `1,655` on T4 (raw pytest logs not bundled inside `benchmarks/receipts/`).

**Critical cubin-patch finding:** Disabling Humming's cubin patch (`patch_cubin_disabled="1"`) collapses low-batch decode bandwidth across both GPUs:
- **Tesla T4:** `W8A16 M=1` `208.67 -> 178.50 GB/s` (**`-14.5%`**), `M=8` **`-15.6%`**, `M=32` **`-18.0%`**; `W8A8 M=1` **`-15.9%`**, `M=8` **`-15.3%`** *(mixed effect at large `M`: `W4A16_f16acc M=512` was actually `+13.6%` with patch off, `28.73` vs `25.28 TOPS`)*.
- **RTX 2080 Ti:** `W4A16_f32acc M=1` `316.71 -> 13.60 GB/s` (`0.0274 -> 0.6384 ms`, **`-95.7%`**), `W4A16_f16acc M=1` `321.95 -> 13.93 GB/s` (`0.0270 -> 0.6235 ms`, **`-95.7%`**), `W8A16 M=1` `396.91 -> 17.80 GB/s` (`0.0424 -> 0.9451 ms`, **`-95.5%`**), `W8A8 M=1` `400.03 -> 17.90 GB/s` (**`-95.5%`**), `MoE_W4A16 M=1` `446.66 -> 218.86 GB/s` (**`-51.0%`**), `W4A16_f16acc M=512` `95.61 -> 78.31 TOPS` (**`-18.1%`**).

![SageAttention sm_75 Amdahl roofline NO-GO proof](figures/sage_attention_amdahl_roofline.png)

### 5.2 Static Amdahl Roofline: Why `SageAttention` INT8 on Turing Is `NO-GO`
A static source audit of `thu-ml/SageAttention` (`eed55af`, v2.2.0) evaluated porting `qk_int8_sv_f16` (~240–900 LOC) to `sm_75`. It *could* compile (`m16n8k32.s8 -> 8× m8n8k16.s8`, `40 KiB` SMEM at `D=128`), yet **the promised `2x` INT8 speedup evaporates under Amdahl's Law**. Only `QK^T` (`50%` of FLOPs) is quantized to INT8; `PV` (`50%`) stays FP16 and online softmax `exp2` stays on T4's SFU (`~1.02 T-exp2/s`):

- **Ideal FP16 FlashAttention (T4, `D=128`):** `3.94 (QK^T) + 3.94 (PV) + 0.98 (exp2) = 8.86 ps·N²`
- **Ideal Sage INT8-QK / FP16-PV:** `1.97 (QK^T) + 3.94 (PV) + 0.98 (exp2) = 6.89 ps·N²`
- **Optimistic theoretical kernel ceiling:** `8.86 / 6.89 =` **`1.29x`** (`1.25x` at `D=64`)—*before* quantization overhead, missing `cp.async`, or `1`-CTA/SM occupancy loss!
- **End-to-end ceilings:** LLM prefill (GQA-8, `D=128`) caps at **`1.05x`** (`16K`), **`1.09x`** (`32K`), **`1.14x`** (`64K`); video DiT (non-causal FP16 MHA) caps at **`1.10x–1.20x`** (`16K–64K`), and modern DiTs are BF16-native (non-compiling on `sm_75`); LLM decode has zero decode/split-K/paged-KV kernels (`10x–100x` regression risk).

**Evidence boundary:** `COULD NOT LOOK` — no `sm_75` SageAttention port was built or run precisely because the optimistic static roofline itself fails ROI. **VERDICT: `NO-GO`.**

---

## 6. Real Serving Matrix, Inline-PTX Sparse QSA, PCIe Offload & Upstream Validations

### 6.1 Four-Engine Real Serving Matrix (`Qwen3-1.7B`, `in=512, c=1..8`)
Microbenchmarks stop short of real schedulers, KV caches, and CUDAGraph serving loops. We measured all four engines side-by-side (`out=128` RTX 2080 Ti, `out=64` Tesla T4; `c=8` output throughput shown):

| Engine & Variant | RTX 2080 Ti `c=8` (out tok/s) | 2080 Ti VRAM | Tesla T4 `c=8` (out tok/s) | T4 VRAM | Key Outcome / Thermal Disclosure |
| --- | ---: | ---: | ---: | ---: | --- |
| **`FreeToken` upstream (`7406070` / `c1574b3`)** | **CRASH** | — | **CRASH** | — | `OutOfResources: 98304 > 65536 B SMEM` |
| **`FreeToken` (`fix/sm75-extend-tile-smem`, `c50c63e`)** | **`582.5`** | `8.49 GiB` | **`181.3`** | `11.37 GiB` | Isolated 2-file fix (`+23/-3`); T4 `<=75°C` (`SwPowerCap`), after rejecting `82–89°C` / `300 MHz` attempt 1 |
| **`vLLM 0.35.0` (`TRITON_ATTN`, `fp16_auto`)** | `503.5` | `8.64 GiB` | `156.8` | `11.64 GiB` | T4 `<=78°C`; `fp8_e5m2` blocked on `TRITON_ATTN` |
| **`ExLlamaV3` (`async0x42/Qwen3-1.7B-exl3_4.0bpw`; `upstream` / `fork2` / `f16acc=1`)** | `497.7 / 496.1 / 529.1` | **`2.71 GiB`** | `229.2 / 227.5 / 230.8` | **`2.47 GiB`** | `PPL=11.162 / 11.1596`; receipt `exllamav3_version` unrecorded |
| **`StaticCache` CUDAGraph `A_sdpa` / `A_sdpa_eff` (PyTorch SDPA)** | `543.9 / 543.3` *(eager `85.8 / 126.7`)* | `4.81 / 4.71 GiB` *(tel)* | `159.9 / 163.5` *(eager `87.2 / 128.0`)* | `4.63 / 4.56 GiB` *(tel)* | Stock SDPA matches or exceeds `FA-Turing` under CUDAGraph! |
| **`StaticCache` CUDAGraph `FA-Turing` `B` / `C`** | `541.8 / 541.2` *(eager `94.0 / 122.2`)* | `4.72 GiB` (`4,835 MiB` tel) | `176.4 / 163.0` *(eager `96.8 / 94.9`)* | **`4.59 GiB`** (`4,697 MiB` tel) | **`FORCED28` mutation tracking: `B=0/4` vs `C=4/4` both GPUs**; **T4 `80–84°C` clock drop!** |

**CUDAGraph attribution (NOT an FA-Turing-vs-SDPA speedup):** Comparing `C_patched` CUDAGraph against `C_patched` eager yields **`4.43x`** on RTX 2080 Ti (`541.2 / 122.2`) and **`1.72x`** on Tesla T4 (`163.0 / 94.9`), **but that jump comes from CUDAGraph capture removing Python and kernel-launch overhead—not from the `FA-Turing` attention kernel outperforming stock PyTorch SDPA under CUDAGraph**. Under identical CUDAGraph capture on RTX 2080 Ti (`p1a_fa_turing_serve_2080ti.json`), stock **`A_sdpa = 543.9`** and **`A_sdpa_eff = 543.3 tok/s`** slightly exceed `B_upstream = 541.8` and `C_patched = 541.2 tok/s`. On Tesla T4 (`p1a_fa_turing_serve_t4.json`), **`A_sdpa = 159.9`** and **`A_sdpa_eff = 163.5 tok/s`** match `C_patched = 163.0 tok/s` (`B_upstream = 176.4 tok/s` ran cooler; see below). VRAM figures shown for `StaticCache` are NVML `telemetry.peak_vram_mib` (`4,835 MiB` = `4.72 GiB` on 2080 Ti, `4,697 MiB` = `4.59 GiB` on T4 for `B`/`C`); PyTorch `peak_alloc_mib` is `4,126.09 MiB` (`4.03 GiB`) and `4,066.84 MiB` (`3.97 GiB`), respectively.

**Mandatory T4 `FA-Turing` serving disclosure:** Despite NVML `SwThermalSlowdown` staying clear, `p1a_fa_turing_serve_t4.json` recorded **`12` telemetry blocks (of `48` total) at `80–84°C` with dynamic SM clock drops (`410.9–990.0 MHz`)**. On `c=8` decode, `C_patched` ran at **`83°C / 617.3 MHz`** while `B_upstream` ran at **`80°C / 745.4 MHz`**, explaining `163.0` vs `176.4 tok/s`. Do **not** treat T4 `FA-Turing` serving as thermal-pure. (Similarly, `p1a_freetoken_serve_t4.json` retains `rejected_throttled_fix_sm75_att1`, where FreeToken's first T4 attempt hit `82–89°C` and `300.0 MHz` at `c=4,8` before being re-run cool.) Meanwhile, `ExLlamaV3` (`async0x42/Qwen3-1.7B-exl3_4.0bpw`) demonstrates why quantization matters for constrained VRAM: `2.47–2.71 GiB` fits comfortably inside legacy cards with `PPL=11.1596–11.162` identical across variants. (Also note: `f16acc=1` uses an opt-in `96<=M<=128` gate that should not fire during `c=8` decode; `c=2,4` were slightly slower.)

![qsa_sm75_tc vs Triton 3.6 scalar-FMA baseline](figures/m1_qsa_tc_vs_triton36.png)

### 6.2 `qsa_sm75_tc` (`M1`): Escaping Triton `3.6.0`'s Scalar-FMA Wall
Our standalone Apache-2.0 inline-PTX extension (`kernels/qsa_sm75_tc/`) targets `m16n8k8` + `ldmatrix.m8n8.x4(.trans)` inside **`32,768 B` static SMEM** (`2` CTAs/SM) with fused `k8v5` quantized paged-KV dequantization:
- **Tesla T4 (`m1_qsa_t4.json`):** **`12.25x–52.12x`** FP16 (`0.427 ms`, `20.16 TF` at `tq1024_sel16_dense_causal`), **`13.91x–24.43x`** K8V5 (`2.951 ms`, `10.84 TF`), **`52/52` verification checks PASS**.
- **RTX 2080 Ti (`m1_qsa_2080ti.json`):** **`20.59x–37.46x`** FP16 (up to **`48.78 TFLOPS`**, `0.704 ms`, `30.20x` on `tq1024_sel32_gqa8_noncausal`), **`22.30x–40.16x`** K8V5 (`0.359 ms`, `23.95 TF`), **`52/52` PASS**.
- **Synthetic 28-layer Transformer (non-pretrained weights, `D=256`):** **`7.09x`** whole-model on RTX 2080 Ti (`S=4096`: `1,563.7 -> 11,080.1 pp tok/s`, attention share `89.8% -> 22.5%`) and **`7.54x`** on Tesla T4 (`S=2048`: `132.4 -> 997.5 pp tok/s`, attention share `94.7% -> 32.1%`; caveat: T4 `qsa28` telemetry recorded **`84.0°C`, `34.95–37.6 W`**).
- **Honest scope boundary:** When effective KV window is tiny (`tq512_sel16_gqa8_causal`), dense SDPA `EFFICIENT_ATTENTION` remains faster (`0.247 ms` vs `0.929 ms` on T4; `0.142 ms` vs `0.285 ms` on 2080 Ti) because sparse-page gather overhead dominates.

### 6.3 PCIe 3.0 x16 MoE Offload & Dual-Turing Upstream Validations
- **`FreeToken` PCIe 3.0 x16 copy ceiling (`freetoken_offload_2080ti.txt`):** Streaming `qwen3.5-35B` BF16 experts (`6.00 MiB/expert`, `cache_slots=256` = `1.5 GiB`) saturates at **`13.0–13.2 GB/s`** across `bs=1..32` (`13.0` and `13.1 GB/s` at `bs=1`, `25%` and `50%` miss rates; `0.965 ms/layer` at `25%` miss = `38.59 ms/tok`; `3.819 ms/layer` at `100%` miss = `152.77 ms/tok`). Requesting `cache_slots=4096` (`24.0 GiB`) OOMs the `11.00 GiB` RTX 2080 Ti.
- **Upstream SM75 validations:** `FlashInfer 0.7.7` on Tesla T4 (`vllm_47549_t4_receipt.json`) passes **`59/59`** (`18/18` prefill, `6/6` qlen repack, `18/18` decode, `13/13` edge/Qwen3.6-27B, `4/4` bs16/32; decode `e5m2/fp16 = 1.07–1.10x`, `e4m3fn/fp16 = 2.78–5.41x`). `CTranslate2 4.7.0 / 4.8.0 / 4.9.4` (`ctranslate2_2064_t4_receipt.json`) passes **`54/54`** on physical T4 across CUDA `12.4` and `12.8` (`6/6` positive controls, verdict `NOT_REPRODUCED`).

---

## 7. Synthetic 25GbE `RoCEv2` KV-Slab Transport, `ΔPPL` Codecs & Edge Economics

Kernel speed only solves compute; multi-node serving also depends on moving KV caches and matching silicon to workload size. **All `RoCEv2` transport throughput figures below measure *synthetic KV slabs* (`qwen4-32b` `S=4096` payloads: `1,024 / 448 / 268 MiB`), NOT end-to-end live LLM serving latency.**

![25GbE RoCEv2 KV-slab server-wire vs client double-SHA latency and 49.7 Gbps sync window](figures/rocev2_kv_transfer_latency.png)

### 7.1 Synchronized Common-Window Dual-Pair Fabric Ceiling (`49.705 Gbps`)
Superseding the unaligned `ws3e_dual_pair_roce_uncontended.json` run (Round 3 sender sum: **`24.319 + 22.179 = 46.498 Gbps`**; earlier prose mixed Round 2 RX with Round 3 TX), `p1b_rdma_sync_window.json` aligned both ConnectX-4 Lx `25GbE` pairs to a shared NTP future epoch (`start_skew <= 0.06 ms` clean, `<=0.54 ms` all rounds) over `CW ≈ 9.25 s` interior windows using NIC hardware counters (`port_xmit_data * 4` / `port_rcv_data * 4`, zero error-counter deltas):

- **Clean dual-pair `ib_write_bw` (synthetic RDMA):** Round 0 peak **`24.856 + 24.849 = 49.705 Gbps` RX** (`49.704 Gbps` TX, **`99.41%` of `50G`**); 3-round median **`49.667 Gbps` RX** (`99.33%`) at `4.4%–5.3%` single-core CPU.
- **CRC32C-verified `bd_roce_kv_xfer` (`36/36 = 144 GiB` bit-exact synthetic slabs):** Clean CW HW median **`17.93 Gbps`** (`15.58 Gbps` app duty-cycled goodput). *(Caveat: `crc32c_verify_ms` records `0.0` on `4 GiB` slabs in `p1b_rdma_sync_window.json`, so CRC verification wall time was not separately timed.)*
- **Raw `iperf3` TCP (`MTU 9000`, `0` retransmits):** `15.97 Gbps` (1-stream) / `24.36 Gbps` (4-stream) vs `24.85 Gbps` single-pair `ib_write_bw`.

### 7.2 Separating Synthetic Transport from Serving: The Double-SHA-256 Artifact
In `mag-roce-kv-bench` (`p1b_tcp_vs_rdma_equiv.json`), `TcpFallbackTransport::send_snapshot` stopped its client timer *after* the server completed **two** single-threaded pure-Rust SHA-256 passes on a Broadwell host lacking SHA-NI (`no_sha_ni`: **`152.5 / 154.7 / 158.8 MiB/s`**, consuming **`85.0%–89.1%`** of TCP wall time), whereas `RdmaRoceV2Transport` stopped *before* server double-SHA-256. Reporting apples-to-apples **server wire receive** removes that client-timer illusion:

| Encoding (Synthetic Slab) | Payload (MiB) | TCP Client (ms / Gbps) | **TCP Server Wire Recv (ms / Gbps)** | RDMA `slots=8` Client (ms / Gbps) | Client Ratio *(artifact)* | **Server Wire Ratio (RDMA/TCP)** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `fp16` (`iters=3`) | `1,024.0` | `15,800.6 / 0.544` | **`2,370.8 / 3.623`** | `1,577.3 / 5.446` | `10.02x` | **`1.50x`** |
| `k8v4` (`iters=5`) | `448.0` | `6,508.6 / 0.577` | **`716.9 / 5.242`** | `598.4 / 6.280` | `10.88x` | **`1.20x`** |
| `k4v4` (`iters=5`) | `268.0` | `3,788.5 / 0.593` | **`414.2 / 5.428`** | `383.7 / 5.859` | `9.87x` | **`1.08x`** |

Cross-encoding `tcp fp16` vs `rdma k4v4` drops from the illusory `41.18x` client ratio (`39.45x` in earlier `m2_roce_kv_*.json`) to **`6.17x`** using RDMA **server** median (`2,370.8 / 384.5 = 6.165x`)—or **`6.18x`** if dividing by RDMA **client** median (`2,370.8 / 383.7 = 6.179x`, matching the same-encoding column convention above).

![25GbE RoCEv2 KV transfer vs prefill recomputation and KV-codec ΔPPL rescue](figures/rocev2_kv_vs_recompute_crossover.png)

### 7.3 Real `Qwen3-1.7B` KV-Codec Quality (`ΔPPL`) & Recomputation Crossover `S*`
Tested on RTX 2080 Ti (`p1b_kv_codec_ppl_2080ti.json`, `p1b_bonus_2080ti.json`; unseen split `S_ctx=2048, S_eval=512`, **`n=511` tokens** — expect `±0.5–0.8 pt` sampling noise floor):

| Codec | Shrink (`32B 4K` Size) | PPL | `ΔPPL` | KL Mean (nats) | Top-1 Agree | 128-Tok Greedy Match |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `fp16` (baseline) | `1.00x` (`1,024 MiB`) | `9.3411` | `+0.00%` | `0.00000` | `100.00%` | `128/128` |
| **`k8v4` (`AffineK8V4`)** | **`2.29x` (`448 MiB`)** | **`9.3348`** | **`-0.07%`** | **`0.00065`** | **`97.65%`** | **`128/128`** |
| `k4v4` (`RotatedK4V4` surrogate) | `3.82x` (`268 MiB`) | `10.7398` | **`+14.97%`** | `0.21804` | `83.76%` | `43/128` |
| `k4_rot_only` (ablation) | — | `10.5021` | `+12.43%` (`83%` of `k4v4`) | `0.18955` | `84.15%` | `37/128` |
| `k4v4_sink4` / `k4v4_sink16` | — | `10.8161` / `10.7966` | `+15.79%` / `+15.58%` | `0.2059` / `0.2047` | `83.56%` / `83.37%` | `46/128` |
| **`k4v4_L01_fp16`** (`2/28` L K FP16) | `~+10.7%` raw 4b bits | `9.4673` | **`+1.35%`** (**`11x` improvement**) | **`0.02480`** | **`93.35%`** | `56/128` |

Sink-token preservation failed to rescue `k4v4`, whereas keeping just **Layers 0–1 Keys in FP16** cuts `ΔPPL` **`11x`** because Layer 0 keys exhibit heavy kurtosis (`191.02` vs `37.76` at Layer 14). **`k8v4` (`AffineK8V4`) is the recommended production default.**

**Transfer vs recomputation crossover `S*` (`wire+OOB`, `p1b_kv_transfer_vs_recompute.json`):** Measured `Qwen3-1.7B` prefill starts at `S=512`. Linearly extrapolating ideal zero-overhead raw `ib_write_bw` below `S=512` gives `S* = 14 / 9 / 8` tokens (`13.7 / 8.7 / 7.9`) on RTX 2080 Ti (`2–3` on T4). Replacing ideal wire speed with **measured end-to-end `mag-roce-kv` (`roce_mag_kv_slots8`)** shifts RTX 2080 Ti `S*` sharply to **`40,172.6 / 154.3 / 46.3` tokens** (`fp16` / `k8v4` / `k4v4`). At measured `S=32768` on RTX 2080 Ti (`4,947.24 ms` FA-Turing prefill), `k8v4` ideal wire+OOB takes `529.68 ms` (`9.34x`), measured `mag-roce-kv` wire+OOB takes `2,095.98 ms` (`2.36x`), and full unoptimized eager codec + PCIe estimate takes `3,533.8 ms` (`1.40x`). Cross-scale `S*=4,725` (`1.7B` prefill vs `32B` `fp16` KV) is non-monotonic and must not be treated as a single threshold.

![Heterogeneous silicon efficiency: Arrow Lake RAPL pkg/psys gross & net-of-idle vs Turing TDP](figures/tok_per_watt_crown.png)

*Chart annotation note:* The embedded label `"CPU wins gross & matched net!"` in `tok_per_watt_crown.png` (pinned verbatim from `boylenet-turing` `da38d622`) summarizes a single `n=1` comparison where net `pkg` differs by `~3%` (`2.01` vs `2.07 J/tok`).

### 7.4 Companion Edge Context: Arrow Lake CPU-Only vs Arc Vulkan 1.4
On three Intel Core Ultra 5 235T nodes (`30.1 GiB` RAM, Mesa `26.2.4` / Vulkan `1.4.354`) running `Gemma-4-26B-A4B-Q3_K_L` (`13 GiB` GGUF; UMA/single-node Ollama digest `gemma-4-26b-a4b-it-ultra-uncensored-heretic-q3_k_l:21998d43485e`), `ollama-vulkan` scales cleanly across 3 nodes to **`16.51 tok/s` summed (`2.996x`) / `16.09 tok/s` sync-wall median (`2.926x`)** at steady `52.81 W pkg / 132.10 W psys` RAPL (superseding `magnitude 0.3.43`'s `i915` `VK_ERROR_DEVICE_LOST` failure). However, **on matched whole-run sustained windows** (`cold_idle = 10.93 W pkg / 32.43 W psys` from `p1b_arl_cpu_diag_followup.json`), **CPU-only `OLLAMA_VULKAN=0` (`13.51 tok/s`, `38.06 / 74.87 W`; ended with swap full at `15900/15900`) beats Vulkan 1.4 (`5.41 tok/s`, `22.12 / 51.16 W`) on BOTH gross (`2.82 / 5.54` vs `4.09 / 9.46 J/tok`) and net-of-idle (`2.01 / 3.14` vs `2.07 / 3.46 J/tok`) RAPL energy**. *(Mixing CPU's `steady_half2` `43.78/82.45 W` against Vulkan's whole-run window would create an artifact flip `2.43/3.70`.)* Vulkan's real niche is **memory headroom**: it runs `qwen35moe` 34.7B `Q4_K_M` (`20 GiB`, Ollama tag `qwen3-coder-30b-a3b:16k`, receipt metadata `Huihui Qwen3.6 35B A3B Claude 4.7 Opus Abliterated`) at `4.78–5.29 tok/s`, whereas CPU-only (`n=1`, 100% swap + resident runners) OOM-killed at **`5.04 + 14.66 = 19.70 GiB` (`20,175.71 MiB`)**. Controlled `magnitude 0.3.43` UMA testing (`p1b_mag_uma_experiments.json`, `n=1`/arm, same `...ultra-uncensored-heretic` Gemma quant) also disproved the `1.37 GB` shortfall hypothesis: `clamp_16gib_host_and_vram` failed with `device lost` (`1` timeout) during tuning, `host.maxBytes=14 GiB` (`12.63 GiB` / `13.56 GB` SI allocated) completed with `0` `i915` timeouts, whereas `devices["vulkan:..."].maxBytes=14 GiB` silently stripped to `{}` (`13.90 GiB` / `14.93 GB` SI), emitted `<pad>` garbage output, and hit `4` `i915` fence timeouts.

---

## 8. Limitations, Preserved Skips/Failures & Reproducibility

### 8.1 Consolidated Preserved Failure & Skip Registry
No inconvenient data point is silently dropped:

| Status / Failure Label | Component & Silicon | Exact Receipt Evidence |
| --- | --- | --- |
| **`SKIPPED_VRAM_SPILL`** | `A_sdpa` at `S=8192` / `S=16384` (RTX 2080 Ti) and `S=16384` (T4) | `e2e_turing_llm_2080ti.json`, `p0a_2080ti_3way.json`, `p0a_t4_3way.json` |
| **`SKIPPED_THERMAL`** | `A_sdpa` at `S=8192` (Tesla T4 legacy run) | `e2e_turing_llm_t4.json` *(replaced by cool rerun in `p0a_t4_3way.json`)* |
| **`NONFINITE_OUTPUT`** | `Humming` `MXFP4xFP16` (`m16n8k8`) on both GPUs (`correctness: 3/3 PASS`, `M=1..2048` nonfinite) | `humming_2080ti_patch.json`, `humming_t4_patch.json`, `humming_fork4_t4_full.json` |
| **`OutOfResources: 98304 > 65536 B`** | `FreeToken` upstream `7406070` / `c1574b3` serving | `p1a_freetoken_serve_2080ti.json`, `p1a_freetoken_serve_t4.json` |
| **`CompilationError` (`6/6`)** | `FreeToken` Triton QSA `BLOCK_N=64, num_stages=2` | `freetoken_qsa_2080ti.json` |
| **`NO-GO` (`COULD NOT LOOK`)** | `SageAttention` INT8-QK/FP16-PV (`eed55af`) | Static Amdahl roofline (`1.29x` kernel, `1.05x–1.14x` LLM) |
| **`RLIMIT_MEMLOCK` fail-closed** | `mag_roce_kv` RDMA transport | C source `transport/mag_roce_kv/csrc/roce_rdma_xfer.c:958,960,1000` *(enforced in source, not emitted in `m2_roce_kv_*.json`)* |
| **`VK_ERROR_DEVICE_LOST`** | `magnitude 0.3.43` on Arrow Lake i915 | `m3_arc_vulkan_swarm_clean.json` (`1` hit); `device lost` in `p1b_mag_uma_experiments.json` |
| **Thermal / Power-Cap Caveats** | `p1a_fa_turing_serve_t4.json` (`12/48` blocks `80–84°C`, `410.9–990.0 MHz`), `qsa28` (`84°C`), `p0a_t4_3way` (`19/23 >66°C`, `22/23 SwPowerCap`), `p0a_2080ti_3way` (`138` `SwPowerCap` hits), FreeToken T4 attempt 1 (`82–89°C`, `300 MHz`) | Explicit disclosures retained verbatim |
| **Missing Metadata / Upstream Blockers** | `ssiu/flash-attention-turing` lacks `LICENSE` + PR `#27` clash; `exllamav3_version` unrecorded in `p1a_exllamav3_serve_*.json`; `humming_fork4_t4.json` harness `TypeError` | Retained in `receipts/MANIFEST.json` |
| **Mixed Versions / `n=1` Arms** | `edge-node-2` Ollama `0.40.12` vs `0.40.18` (`<1.5%` spread); CPU OOM & UMA A/B/C are `n=1`/arm; `n=511` KV `ΔPPL` tokens (`±0.5–0.8 pt` noise floor) | `p1b_arl_3x_scaling.json`, `p1b_kv_codec_ppl_2080ti.json` |

### 8.2 Practical Placement Rules for Legacy Silicon
- **Compute-bound prefill & quantized GEMM:** RTX 2080 Ti (`68` SMs, `2x` f16acc) or Tesla T4 (`40` SMs, `70 W` TDP), pairing `FlashAttention-Turing` (`4558dc3` for CUDAGraph/stream safety) or `ExLlamaV3` `fa75` + `EXL3` (`2.47–2.71 GiB` footprint). Keep `Humming`'s cubin patch **enabled**.
- **Low-memory edge MoE (`<=30.1 GiB` RAM):** Use CPU-only when the model fits RAM (beats Arc Vulkan in throughput *and* matched whole-run RAPL `pkg`/`psys` energy); reserve Arc Vulkan 1.4 for models like `20 GiB` `qwen35moe` that exceed CPU-plus-runner headroom.
- **Multi-node KV handoff:** Use `k8v4` (`AffineK8V4`, `2.29x` shrink, `-0.07%` `ΔPPL`, `128/128` greedy parity) over `25GbE` `RoCEv2`—and measure *wire+codec+PCIe* end-to-end rather than assuming `ib_write_bw` line rate.
- **What to skip:** `SageAttention` INT8 on `sm_75` (`NO-GO`), `ExLlamaV3` `Config<128,true>` (`0/72` on RTX 2080 Ti; `1/72` on Tesla T4 solely on a `5.707 TF` cuBLAS cliff), and un-gated `hgemm_f16acc` across `M >= 160`.

### 8.3 Reproducibility & AI-Assisted Drafting Disclosure
Every figure (`figures/*.png`) and receipt hash (`receipts/MANIFEST.json`, `52` JSON + `1` text file) is pinned to `mcboyle/boylenet-turing` commit `da38d6222c5765f6c509d1daa2ede67fd46c9c7e` and verified via `SHA256SUMS` (covering all tracked deliverables). Running `pytest -v` always executes standalone checks for: `CITATION.cff` CFF 1.2.0 `jsonschema` validation (with a positive control rejecting root `type: report`), uniform `1.0.0` version alignment, `SHA256SUMS` completeness, figure manifest/links, binary `MiB -> GiB` conversions, preserved failure/disclosure tokens, hype-term bans, zero absolute symlinks, and an embedded self-contained regex OPSEC scan with Rule 7 positive controls (plus external `boylenet-bench opsec-check` when installed or in a sibling checkout, explicitly skipped otherwise). When `BOYLENET_TURING_REPO` (or the default local checkout) is present, `pytest -v` additionally cross-checks the core headline metrics and table cells in `ARTICLE.md` against the `53` source receipts (`p0a_*_3way`, `p0a_cudagraph_and_guards`, `p0c_*_crossover`, `p0c_occupancy_ptxas`, `fa75_*`, `humming_*`, `m1_qsa_*`, `p1a_*_serve_*`, `freetoken_offload_2080ti.txt`, `vllm_47549_t4_receipt`, `ctranslate2_2064_t4_receipt`, `p1b_rdma_sync_window`, `ws3e_dual_pair_roce_uncontended`, `p1b_tcp_vs_rdma_equiv`, `m2_roce_kv_*`, `p1b_kv_codec_ppl_2080ti`, `p1b_bonus_2080ti`, `p1b_kv_transfer_vs_recompute`, `p1b_arl_*`, `m3_arc_vulkan_swarm_clean`, and `SageAttention` arithmetic). Claims citing unbundled source files or external PR text (`roce_rdma_xfer.c`, Humming PR pytest counts, upstream `LICENSE`/PR `#27` status, and raw `SageAttention` CUDA source) are `COULD NOT LOOK` in this standalone bundle and rely on the cited upstream repository commits.

*Disclosure:* Draft structuring, arithmetic cross-checks, and consistency-test generation were assisted by AI engineering agents under operator direction. All hardware measurements, receipt JSON files, and git provenance originate directly from the pinned `mcboyle/boylenet-turing` repository (`da38d6222c5765f6c509d1daa2ede67fd46c9c7e`) with zero GPU or SSH mutations during drafting.
