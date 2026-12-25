# Zero-Spill Sub-3-Bit KV Attention Kernels for Turing GPUs: 512K Residency, Real-LLM Evaluation, and the Limits of Unbiased Inner-Product Key Scaling

**Authors:** Boylenet Labs  
**Target Hardware:** Single NVIDIA Tesla T4 (`sm_75`, Turing, `70.0 W` TDP, `15,360.0 MiB` / `15.00 GiB` NVML total GDDR6, `320 GB/s` peak bandwidth; `14,912.7 MiB` / `14.56 GiB` `cudaMemGetInfo` usable pool measured across `6` readings on driver `580.82.07` in a separate Tesla T4 session)  
**Artifact Provenance:** Eight frozen, self-sealed live-Tesla-T4 JSON receipts (`E36`–`E41`, `E43`, `E43b`), checked programmatically by `verify_paper_claims_v4.py` (`0` mismatches across numeric data cells and checked verdict/flag columns in Tables 1–15 and selected headline prose assertions, `0` register spills across `65/65` compiled PTX kernels, `450/450` kernel negative controls rejected, `0.0 W` idle-power subtraction)

---

## Abstract

Serving long-context decoding for an 8B GQA Transformer (Llama-3-8B: $H_q=32$, $H_{kv}=8$, $d_h=128$, $32$ layers) on a single 70 W NVIDIA Tesla T4 (`sm_75`, `15,360.0 MiB` NVML GDDR6) hits hard capacity walls: a `512K` (`L = 524,288`) FP16 KV cache alone takes `64.00 GiB`. Across **eight frozen live-T4 receipts**, we pair real-LLM PyTorch simulation on **`Qwen2.5-1.5B-Instruct`** (`<= 8K`, `16` WikiText-2 windows, `100` paired NIAH trials/arm, `20`-seed fixed-V sweep) with `65/65` zero-spill `sm_75` PTX kernels (`E36`–`E41`, `2,910` paired blocks across six T4 boards).

Building on prior randomized-rotation unbiased inner-product (UIP) theory (EDEN, RaBitQ, RaBitQCache, TurboQuant), we show five real-LLM boundaries: (1) Qwen2.5's Layer-0 `k_proj.bias` (`norm = 821.164`, `41.72x` norm inflation) collapses raw 4-bit KV (`4,190.33` PPL, `0/20` NIAH), fixed by softmax-invariant `K - \mu_k` (`14.0 KiB`/seq); (2) `SignFWHT128` cuts 4-bit $\Delta\mathrm{NLL}$ `4.50x` vs. format-matched unrotated asymmetric INT4 (`136 B/kv`, $p \le 0.0002$); (3) at 2 bits (`s4r64`), constant `MMSE × 1.1348` captures `97.1%–100.2%` of UIP's PPL gain (`p = 0.2430`–`0.9154`), while UIP wins sharp needles (`cos >= 0.9`, `1.12x–1.34x`) and obeys the exact **`1/\rho`** RMS (`1/\rho^2` MSE) isotropic crossover (`cos = 0`: `1.2445`/`1.0646`/`1.0196` vs. `1.2533`/`1.0653`/`1.0193` at 1–3 bits, `<1%` fit; `1/\rho^4` governs orthogonal residual alone); (4) at `84 B/kv`, `K3V2` nearly halves KL vs. `K2V3` (`0.01808` vs. `0.03461`, disjoint CIs), wins `16/16` MMSE windows ($p \le 0.0002$), and is directional in UIP PPL (`7.5049` vs. `7.5887`, window $p = 0.0600$); and (5) 1-bit `K1V1` UIP degrades PPL vs. MMSE (`14.0948` vs. `12.4966`, $p = 0.0038$; `15/100` NIAH).

Our zero-spill `mma.m16n8k8` + `lop3.b32` kernels win **`120/120` latency conditions** (`128K`–`512K`; `42/120` NVML energy wins, `78/120` ties). On synthetic 32L weights at `512K`, `K2V3` achieves **`8.57 tok/s`** ($M=1$) and **`65.60 tok/s`** ($M=16$, shared KV) projected 32L (1 layer × 32) and **`9.35` / `72.49 tok/s`** live 32L synthetic-residency in `14,786.2 MiB` NVML (`573.8 MiB` free; `2,004.0 MiB` FP16 untied embeddings require CPU `embed_tokens` + `258.3 MiB` W4 `lm_head`), while `K2V2` achieves **`9.51` / `68.21 tok/s`** projected 32L (1 layer × 32) and **`10.20` / `79.84 tok/s`** live 32L synthetic-residency in `12,746.2 MiB` (`2,613.8 MiB` free, fitting FP16 embeddings). We retain two negative silicon results (`30/30` RMSNorm parity; `0.9833x` warp-shuffle LUT slowdown) and note that our CUDA kernels do not yet integrate `K - \mu_k` or `s4r64`.

---

## 1. Introduction & Contributions

Long-context Transformer decoding is governed by two physical walls: **KV-cache VRAM capacity** and **DRAM memory bandwidth**. On 80–192 GB HBM3 datacenter GPUs, ample capacity often masks the microarchitectural cost of register spills, bank-conflicting dequantization, and suboptimal key-value quantization objectives. On a single legacy **NVIDIA Tesla T4 (`sm_75`, Turing, `70.0 W` TDP, `15,360.0 MiB` = `15.00 GiB` NVML total GDDR6, `320 GB/s` peak bandwidth; `14,912.7 MiB` = `14.56 GiB` `cudaMemGetInfo` usable pool measured across `6` readings on driver `580.82.07` in a separate Tesla T4 session)**, every wasted byte and stalled instruction immediately caps context length and throughput.

For a 32-layer Llama-3-8B-shaped GQA decoder ($d_{\mathrm{model}}=4096$, $H_q=32$, $H_{kv}=8$, $d_h=128$, $d_{\mathrm{ff}}=14336$, GQA ratio $G=4$), FP16 transformer-block weights alone require `13.0005 GiB` (`416.016 MiB/layer`), plus `2,004.0 MiB` (`1.957 GiB`) for untied FP16 `embed_tokens` + `lm_head` (`128,256 × 4,096 × 2 B` each). Even with shared-KV GQA, FP16 attention overflows a T4 at `32K` (`17.00 GiB` weights+KV) and demands `77.00 GiB` at `512K` (`64.00 GiB` KV alone, or `67.35 GiB` with W4A16 transformer weights).

At the same time, pushing KV caches below 3 bits/element raises hard algorithmic questions that synthetic benchmarks alone cannot answer: (i) Do unbiased inner-product key rescaling identities from distributed communication and vector search (EDEN, RaBitQ, RaBitQCache, TurboQuant) actually improve real pretrained LLMs over a single global temperature constant? (ii) What exact scaling law governs the isotropic-query accuracy regression of unbiased rescaling at 1–3 bits? (iii) At a fixed `84 B/kv` sub-3-bit budget, should extra precision go to Values (`K2V3`) or Keys (`K3V2`)? (iv) Can sub-3-bit rotated dequantization execute on Turing `sm_75` Tensor Cores with zero register spills?

### Summary of Contributions

We explicitly distinguish what builds on prior theory from our concrete engineering and empirical contributions:

1. **Central Real-LLM Evaluation & Theory-to-Practice Characterization (`E43`, `E43b`, §3–§4):** Evaluating `Qwen2.5-1.5B-Instruct` across `16` non-overlapping WikiText-2 windows (`4,096` eval tokens, 10k paired bootstrap CIs), `100` paired NIAH trials/arm (`4K` + `8K`, 95% Wilson CIs), and a `20`-seed fixed-FP16-V alignment sweep (`cos = 1.0..0.0`), we:
   - Derive and empirically validate both exact isotropic-query error laws: total isotropic logit MSE inflates by **$1/\rho^2$** (RMS ratio **$1/\rho$**: `1.2533` 1-bit, `1.0653` 2-bit, `1.0193` 3-bit, matching measured `cos = 0.0` $L_1$ ratios `1.2445`, `1.0646`, `1.0196` to `<1%`), while the orthogonal-residual-only variance component inflates by **$1/\rho^4$** (`2.47x` 1-bit, `1.29x` 2-bit, `1.08x` 3-bit), alongside softmax log-partition bias;
   - Show that **fixed-constant `MMSE × 1.1348` already captures `97.1%–100.2%` of per-row UIP's 2-bit WikiText-2 $\Delta\mathrm{NLL}$ gain** (`p = 0.2430`–`0.9154`), while per-row UIP still wins on sharp high-alignment needles (`cos >= 0.9`, `1.12x–1.34x`, $p \le 0.0002$);
   - Establish the **1-bit `K1V1` negative noise-floor result** (unbiased 1-bit scaling degrades real WikiText-2 PPL from `12.4966` to `14.0948`, $p = 0.0038$, and recovers only `15/100` NIAH trials);
   - Diagnose `Qwen2.5-1.5B-Instruct`'s **Layer-0 static `k_proj.bias` catastrophe** (`norm = 821.164`, `99.959%` energy in low-frequency RoPE pairs `48–63`, `41.72x` norm explosion) and verify the `14.0 KiB`/seq softmax-invariant `K - \mu_k` fix (`cos = 1.000000`);
   - Show a **`4.50x` $\Delta\mathrm{NLL}$ reduction** ($p \le 0.0002$, `15/16` windows) from `SignFWHT128` against format-matched unrotated asymmetric INT4 (`136 B/kv`), and characterize the **byte-iso `84 B/kv` key-vs-value bit-allocation tradeoff**: `K3V2_uip` achieves statistically separated lower next-token KL than `K2V3_uip` (`0.01808` vs. `0.03461`, disjoint 95% CIs), `K3V2_l2` beats `K2V3_l2` on `16/16` windows ($p \le 0.0002$), and `K3V2_uip` shows a directional WikiText-2 PPL advantage (`7.5049` vs. `7.5887`, window $p = 0.0600$, `CI_CROSSES_ZERO`, `10/16` windows).
2. **Zero-Spill End-to-End Turing `sm_75` PTX Kernels up to `512K` (`E36`–`E41`, §5–§7):** We design and verify `65/65` zero-register-spill (`stack=0`, `spill_store=0`, `spill_load=0`, runtime `local_bytes=0`) Turing PTX kernels combining single-pass `mma.sync.aligned.m16n8k8` + `ldmatrix` split-KV attention, zero-shift IEEE-754 FP16 `lop3.b32` W4A16 linear/SwiGLU fusion, zero-inner-loop-overhead asymmetric zero-point folding, and contiguous `4+2` (`K4V6`) and `2+1` (`K2V3`) ALU bitplane unpacking (`158` regs for `K2V3`, `161` regs for `K2V2`). On synthetic 32-layer Llama-3-8B weights at `512K`, `K2V3` achieves `8.57 tok/s` single-stream ($M=1$) and `65.60 tok/s` shared-KV ($M=16$) projected 32L (1 layer × 32) sustained throughput and `9.35 tok/s` ($M=1$) / `72.49 tok/s` ($M=16$) live 32L synthetic-residency throughput while physically allocating all 32 distinct layers in `14,786.2 MiB` NVML (`573.8 MiB` NVML free; `K2V2`: `9.51` / `68.21 tok/s` projected 32L (1 layer × 32) and `10.20` / `79.84 tok/s` live 32L synthetic-residency at $M=1$ / $M=16$ in `12,746.2 MiB` NVML, `2,613.8 MiB` free), with consistent NVML/CUDA-usable memory reconciliation and complete `embed_tokens` + `lm_head` (`2,004.0 MiB` FP16) budgeting.
3. **Honest Microarchitectural Disconfirmations (`E38`, `E40`, §6):** We retain two negative/parity silicon findings rather than pruning them: (a) fusing L2-resident RMSNorms yields `0/30` wins and `30/30` ties against an optimal vectorized standalone CUDA RMSNorm baseline under 70 W power capping (`E38`), and (b) 16-lane warp-shuffle Lloyd-Max 4-bit LUT dequantization (`e40_lm4_g32`) executes slower than INT8 (`0.9833x` attention geomean) despite reading `44.6%` fewer DRAM bytes (`E40`).

---

## 2. Related Work & Honest Positioning

### 2.1 Unbiased Inner-Product Quantization & Orthogonal Rotations

**The closed-form unbiased inner-product rescaling estimator $s_K = \|k\|_2^2 / \langle k, u\rangle$ used in this work is established prior art; we do NOT claim algorithmic novelty for the estimator itself.**

- **DRIVE (Vargaftik et al., NeurIPS 2021)** and **EDEN (Vargaftik et al., ICML 2022, Theorem 2.1)** introduced randomized Hadamard rotation followed by exact unbiased inner-product rescaling $S = \|x\|_2^2 / \langle R(x), Q(\eta R(x))\rangle$ for both 1-bit ($\pi/2$ Gaussian factor) and multi-bit scalar quantization in distributed mean estimation. Our per-row key scale $s_K = \|k\|_2^2 / \langle k, u\rangle$ is **algebraically identical to EDEN Theorem 2.1**.
- **RaBitQ (Gao & Long, SIGMOD 2024)** applied randomized orthogonal rotation with the equivalent unbiased inner-product estimator $\langle \bar{o}, q\rangle / \langle \bar{o}, o\rangle$ to high-dimensional approximate nearest-neighbor (ANN) search, and **RaBitQCache (Li et al., ICML 2026, `arXiv:2606.31519`)** combined rotated binary KV-cache quantization with sparse-attention retrieval, using the rotated binary estimator to score and select individual top-relevance tokens via adaptive Top-$p$ for long-context LLM inference.
- **QJL (Zandieh et al., AAAI 2025)** proposed 1-bit Johnson-Lindenstrauss asymmetric unbiased inner-product estimation for KV keys with zero quantization overhead, while **TurboQuant (Zandieh et al., 2025, `arXiv:2504.19874`)** combined random orthogonal rotation and near-optimal scalar quantizers with a 1-bit QJL residual correction stage to achieve unbiased inner-product estimation near the distortion-rate bound.
- **QuaRot (Ashkboos et al., NeurIPS 2024)** and **SpinQuant (Liu et al., ICLR 2025)** demonstrated that randomized or learned orthogonal Hadamard rotations eliminate heavy-tail activation and KV-cache outliers across Transformer layers.

### 2.2 Asymmetric & Outlier-Aware KV-Cache Quantization

- **KIVI (Liu et al., ICML 2024)** identified channel-wise Key outliers vs. token-wise Value structure, proposing tuning-free asymmetric 2-bit per-channel Key / per-token Value quantization with an FP16 recent residual buffer.
- **KVQuant (Hooper et al., NeurIPS 2024)** introduced pre-RoPE per-channel Key quantization, sensitivity-weighted non-uniform centroids, dense-and-sparse outlier isolation, and channel-wise offset handling to scale toward ultra-long contexts.
- **StreamingLLM (Xiao et al., ICLR 2024)** established the necessity of preserving initial attention-sink tokens alongside a recent sliding window (`s4r64` in our real-LLM evaluation).

### 2.3 Long-Context Attention & Quantized Decode Kernels

- **FlashAttention-2 (Dao, ICLR 2024)** and **FlashDecoding (Dao et al., 2023)** established IO-aware tiled attention and split-KV sequence-parallel decoding.
- **FlashInfer (Ye et al., MLSys 2025)** provides high-performance customizable attention kernels explicitly listing Turing `sm_75` (Tesla T4) support, and **llama.cpp (Gerganov et al.)** provides widely deployed quantized KV-cache inference on consumer and Turing GPUs. As disclosed in §9, we benchmark our `sm_75` kernels directly against PyTorch SDPA and our own step-by-step Turing champions (`E35`–`E40`), and mark direct head-to-head T4 benchmarking against FlashInfer, FlashDecoding, llama.cpp, KIVI, KVQuant, TurboQuant, and RaBitQCache at matched total bytes (including scales and FP16 windows) as essential future work.

### 2.4 Honest Differentiation of Our Contributions

Relative to EDEN, RaBitQ/RaBitQCache, and TurboQuant, our distinct contributions are:
1. **Single-Stage Zero-Overhead `sm_75` Fused Kernels:** Unlike TurboQuant's two-stage scalar-quantizer + 1-bit QJL residual pipeline or RaBitQCache's sparse-attention token-retrieval pipeline, our single-stage `SignFWHT128` + `lop3.b32` dense-attention bitplane kernels store one 2-byte FP16 scale per token-head (`0` extra inner-loop instructions, `0` register spills across `65/65` kernels) and execute end-to-end on legacy 70 W Turing Tensor Cores up to physical 32-layer `512K` residency (noting in §9 that key centering `K - \mu_k` and `s4r64` are not yet fused into these CUDA kernels).
2. **Dual-Objective K-Unbiased / V-MMSE Split, Exact `1/\rho` Crossover, & Constant-Scale Decomposition:** We separate the K-unbiased vs. V-MMSE objective, derive both the $1/\rho^2$ total isotropic logit MSE ($1/\rho$ RMS) crossover law and the $1/\rho^4$ orthogonal-residual-only variance ratio, and show empirically on real `Qwen2.5-1.5B-Instruct` weights that (i) fixed-constant `MMSE × 1.1348` already recovers `97.1%–100.2%` of per-row UIP's 2-bit WikiText-2 PPL gain, (ii) per-row UIP retains measurable gains on sharp needles (`cos >= 0.9`), (iii) single-stage 1-bit UIP hits a hard variance-inflation noise floor, and (iv) at byte-iso `84 B/kv`, `K3V2` cuts next-token KL nearly in half (`0.01808` vs. `0.03461`, disjoint 95% CIs), wins `16/16` windows under MMSE ($p \le 0.0002$), and shows a directional WikiText-2 PPL edge under UIP (`7.5049` vs. `7.5887`, window $p = 0.0600$, `CI_CROSSES_ZERO`).
3. **Real-Model Failure Diagnosis:** We quantify how Qwen2.5's Layer-0 static `k_proj.bias` (`norm = 821.164`) interacts with `rope_theta = 10^6` to break even rotated 4-bit/6-bit KV quantization without channel-wise key mean centering (`14.0 KiB`/seq FP16).

---

## 3. Theory of Unbiased Inner-Product Key Scaling & Its Isotropic Variance Tradeoff

Let $k \in \mathbb{R}^{d_h}$ ($d_h = 128$) be a rotated key vector ($k \leftarrow R k$, where $R = D H_{128}$ is a Rademacher-signed Walsh-Hadamard transform) whose coordinates are approximately zero-mean Gaussian $k_i \sim \mathcal{N}(0, \sigma^2)$. For $b$-bit odd-symmetric uniform quantization with grid $u \in \{-(2^b-1), \dots, +(2^b-1)\}^{128}$ (e.g., $\{-7,\dots,+7\}$ at $b=3$ with optimal Gaussian step $\Delta_3 = 0.5860 \cdot \mathrm{rms}(k)$; $\{-3,-1,+1,+3\}$ at $b=2$ with $\Delta_2 = 0.9957 \cdot \mathrm{rms}(k)$; $\{-1,+1\}$ at $b=1$), denote the cosine alignment between $k$ and its quantized lattice vector $u$ by $\rho = \cos(k, u) = \langle k, u\rangle / (\|k\|_2 \|u\|_2)$, so the normalized MSE distortion is $D_b = 1 - \rho^2$ ($D_3 \approx 0.0374$, $\rho^2 \approx 0.9626$ at 3-bit; $D_2 \approx 0.1188$, $\rho^2 \approx 0.8812$ at 2-bit; $D_1 = 1 - 2/\pi \approx 0.3634$, $\rho^2 = 2/\pi \approx 0.6366$ at 1-bit).

### 3.1 Multiplicative Logit Shrinkage Under Per-Row MMSE

The exact per-row Minimum Mean-Squared Error (MMSE) scale minimizing $\|k - s u\|_2^2$ is:
$$s_{\mathrm{MMSE}} = \frac{\langle k, u\rangle}{\|u\|_2^2}, \qquad \hat{k}_{\mathrm{MMSE}} = s_{\mathrm{MMSE}} u = \rho^2 k + r_{\mathrm{MMSE}}, \qquad \langle r_{\mathrm{MMSE}}, k\rangle = 0,$$
where the orthogonal residual energy satisfies $\|r_{\mathrm{MMSE}}\|_2^2 / \|k\|_2^2 = \rho^2 (1 - \rho^2)$. Decomposing any query $q \in \mathbb{R}^{128}$ along $k$ as $q = \alpha k + q_\perp$ ($\langle q_\perp, k\rangle = 0$), the MMSE-quantized attention dot product is:
$$\langle q, \hat{k}_{\mathrm{MMSE}}\rangle = \rho^2 \langle q, k\rangle + \langle q_\perp, r_{\mathrm{MMSE}}\rangle.$$
**Crucial property of softmax mechanics:** *Every* key's true inner product $\langle q, k\rangle$ — not just sharp needles — is shrunk by the factor $\rho^2$ (`0.9626` at 3-bit, `0.8812` at 2-bit, `0.6366` at 1-bit). Consequently, per-row MMSE acts predominantly as an **effective softmax temperature increase** ($T_{\mathrm{eff}} \approx 1/\rho^2 \approx 1.1348$ at 2-bit, $\pi/2 \approx 1.5708$ at 1-bit), flattening attention distributions across all tokens and attenuating high-logit needles relative to the background partition sum. This directly explains why multiplying $s_{\mathrm{MMSE}}$ by the single global Gaussian constant $1/\rho^2 \approx 1.1348$ already corrects the dominant temperature bias (§4.2).

### 3.2 Unbiased Inner-Product Rescaling & Required Distributional Assumption

Following EDEN (Vargaftik et al., 2022, Theorem 2.1) and RaBitQ (Gao & Long, 2024), rescaling $\hat{k}_{\mathrm{MMSE}}$ by $1/\rho^2$ yields the closed-form unbiased inner-product scale:
$$s_K = \frac{\|k\|_2^2}{\langle k, u\rangle} = \frac{s_{\mathrm{MMSE}}}{\rho^2}, \qquad \hat{k}_{\mathrm{unb}} = s_K u = k + r_{\mathrm{unb}}, \qquad \langle r_{\mathrm{unb}}, k\rangle = 0.$$
Under $s_K$:
1. **Exact Aligned Identity:** Whenever $q = \alpha k$, $\langle q, \hat{k}_{\mathrm{unb}}\rangle = \alpha \|k\|_2^2 = \langle q, k\rangle$ identically (eliminating row-to-row $\rho_t^2$ jitter across different keys $t$).
2. **Exact Condition for Unbiasedness:** Taking expectations over $q_\perp$, $\mathbb{E}[\langle q, \hat{k}_{\mathrm{unb}}\rangle \mid \alpha] = \langle q, k\rangle$ holds **if and only if $\mathbb{E}[\langle q_\perp, u\rangle] = 0$** (independence of $q_\perp$ from the residual alone is insufficient unless the mean vanishes). Whereas EDEN and RaBitQ enforce $\mathbb{E}[\langle q_\perp, u\rangle] = 0$ by sampling a fresh random rotation per vector, our `SignFWHT128` uses a **fixed deterministic Rademacher sign pattern** (`0x0FDB90A4`, `0xC10CE303`, `0x9F83877A`, `0xADE3DF97`) to avoid per-token seed storage. Unbiasedness therefore rests on a distributional symmetry assumption on $q_\perp$ after `SignFWHT128`. On real `Qwen2.5-1.5B-Instruct` attention layers, `top_middle_logit_ratio_mean` rises from `0.884383` (2-bit MMSE) to `0.999693` (2-bit UIP) and from `0.636094` (1-bit MMSE) to `0.991478` (1-bit UIP) (§4.1); however, because this metric inspects only each query's top middle key with `|logit| > 1` rather than low-logit background keys, it is a partial high-alignment empirical check rather than a full distribution-wide proof of $\mathbb{E}[\langle q_\perp, u\rangle] = 0$.
3. **Zero Kernel Overhead & Dual K/V Objective:** $s_K$ occupies the exact same 2-byte FP16 per-row scale slot as $s_{\mathrm{MMSE}}$, adding zero memory bytes and zero inner-loop instructions. Because Values enter attention linearly ($o = \sum_t p_t v_t$), inflating $\|v\|$ by $1/\rho^2$ increases MSE; we therefore apply $s_K$ exclusively to Keys and exact per-row MMSE $s_V = \langle v, u_V\rangle / \|u_V\|_2^2$ exclusively to Values.

### 3.3 Exact Isotropic Error Crossover ($1/\rho^2$ MSE / $1/\rho$ RMS) vs. Orthogonal-Residual Inflation ($1/\rho^4$)

Unbiased inner-product rescaling trades bias removal for higher total quantization variance on unaligned keys. Carefully distinguishing **total key error** from **orthogonal-residual-only error** yields two exact closed-form laws:

1. **Total Isotropic-Query Error Law ($1/\rho^2$ Variance, $1/\rho$ RMS):** Under MMSE, the total error vector $e_{\mathrm{MMSE}} = \hat{k}_{\mathrm{MMSE}} - k = -(1-\rho^2)k + r_{\mathrm{MMSE}}$ sums two perpendicular components — **shrinkage error** $(1-\rho^2)^2$ and **orthogonal residual** $\rho^2(1-\rho^2)$ — giving total normalized MSE:
$$\frac{\|e_{\mathrm{MMSE}}\|_2^2}{\|k\|_2^2} = (1-\rho^2)^2 + \rho^2(1-\rho^2) = 1 - \rho^2.$$
Under unbiased scaling, shrinkage error vanishes and $e_{\mathrm{unb}} = r_{\mathrm{unb}}$ has total normalized MSE $(1-\rho^2)/\rho^2$. Consequently, for an isotropic query $q$ independent of $k$ ($\cos(q,k) = 0$), the **total logit MSE ratio** is:
$$\frac{\mathbb{E}\big[(\langle q, \hat{k}_{\mathrm{unb}}\rangle - \langle q, k\rangle)^2\big]}{\mathbb{E}\big[(\langle q, \hat{k}_{\mathrm{MMSE}}\rangle - \langle q, k\rangle)^2\big]} = \frac{(1-\rho^2)/\rho^2}{1-\rho^2} = \mathbf{\frac{1}{\rho^2}}, \qquad \text{and the RMS (first-order } L_1\text{) error ratio is } \mathbf{\frac{1}{\rho}}.$$
2. **Orthogonal-Residual-Only Variance Ratio ($1/\rho^4$):** Isolating strictly the orthogonal residual component $r_{\mathrm{unb}} = r_{\mathrm{MMSE}} / \rho^2$ (excluding MMSE's parallel shrinkage error $(1-\rho^2)^2$) gives:
$$\frac{\|r_{\mathrm{MMSE}}\|_2^2}{\|k\|_2^2} = \rho^2(1-\rho^2), \qquad \frac{\|r_{\mathrm{unb}}\|_2^2}{\|k\|_2^2} = \frac{1-\rho^2}{\rho^2}, \qquad \frac{\|r_{\mathrm{unb}}\|_2^2}{\|r_{\mathrm{MMSE}}\|_2^2} = \mathbf{\frac{1}{\rho^4}}.$$

| Bit-Width (Gaussian $\mathcal{N}(0,1)$) | Distortion $D_b = 1-\rho^2$ | Total Isotropic MSE Ratio ($1/\rho^2$) | Isotropic RMS Ratio ($1/\rho$) | Measured `E43b` `cos=0` $L_1$ Ratio | MMSE Orth. Residual $\rho^2(1-\rho^2)$ | Unbiased Orth. Residual $(1-\rho^2)/\rho^2$ | Orth.-Only Variance Ratio ($1/\rho^4$) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **3-bit** ($\Delta_3 = 0.5860$) | `0.0374` | `1.0389x` | **`1.0193`** | **`1.0196`** | `0.0360` | `0.0389` | `1.0793x` |
| **2-bit** ($\Delta_2 = 0.9957$) | `0.1188` | `1.1349x` | **`1.0653`** | **`1.0646`** | `0.1047` | `0.1349` | `1.2879x` |
| **1-bit** ($\mathrm{sign}$) | `0.3634` | `1.5708x` ($\pi/2$) | **`1.2533`** | **`1.2445`** | `0.2313` | `0.5708` | `2.4674x` |

*Table 1: Exact Gaussian error ratios for unbiased inner-product key rescaling vs. exact per-row MMSE. Total isotropic logit error scales as $1/\rho^2$ in variance and **$1/\rho$ in RMS**, matching `E43b` Suite 3's measured `cos = 0.0` softmax $L_1$ ratios (`uip / mmse`) across all three bit-widths to within `<1%` (`+0.03%` at 3-bit, `-0.07%` at 2-bit, `-0.70%` at 1-bit). The $1/\rho^4$ factor applies strictly to the orthogonal-residual-only component $\|r_{\mathrm{unb}}\|_2^2 / \|r_{\mathrm{MMSE}}\|_2^2$ (whose square root $1/\rho^2 = 1.0389, 1.1349, 1.5708$ overpredicts the isotropic $L_1$ ratio because it omits MMSE's $(1-\rho^2)^2$ shrinkage error).*

**Softmax Remains Biased:** Even when logits $\hat{\ell}_t = \langle q, \hat{k}_{\mathrm{unb}, t}\rangle / \sqrt{d_h}$ are conditionally unbiased, the softmax operator is nonlinear. By Jensen's inequality / Gaussian moment-generating functions, adding zero-mean orthogonal quantization noise of variance $\sigma_r^2 = \sigma^2 (1-\rho^2)/\rho^2$ to isotropic background logits of variance $\sigma^2$ inflates the expected log-partition function $\log \sum_t \exp(\hat{\ell}_t)$ by approximately $\frac{\sigma^2}{2}\left(\frac{1}{\rho^2} - 1\right)$. At 2 bits (orthogonal residual energy `0.1349 ||k||^2`, total isotropic MSE inflation `1.1349x`), bias removal wins decisively on real LLMs; at 1 bit (orthogonal residual energy `0.5708 ||k||^2`, total isotropic MSE inflation `1.5708x` and orthogonal-residual variance inflation `2.4674x`), the amplified background logit noise overwhelms softmax and **degrades real-LLM perplexity relative to plain 1-bit MMSE** (§4.2, §4.4).

---

## 4. Real-LLM Evaluation on `Qwen2.5-1.5B-Instruct` (`E43` & `E43b`)

To evaluate end-to-end language modeling and retrieval quality on real pretrained weights rather than synthetic tensors, we executed two frozen live-T4 validation suites on **`Qwen/Qwen2.5-1.5B-Instruct`** (`1.54B` params, `28` layers, $H_q=12$, $H_{kv}=2$, $d_h=128$, `rope_theta = 1,000,000.0`, FP16, `Salesforce/wikitext` `wikitext-2-raw-v1/test`): **`E43`** (layer-by-layer activation diagnostics, `2K`/`4K` single-window PPL, `s0r0` vs. `s4r64` separation, `10`-trial NIAH) and **`E43b`** (`16`-window WikiText-2 PPL over `4,096` eval tokens with `10,000`-resample paired bootstrap CIs, `100` paired NIAH trials/arm at `4K` + `8K` with 95% Wilson CIs and exact McNemar tests, and a `20`-seed fixed-FP16-V alignment sweep). In both receipts, arm names follow the sequential format prefixes `e39_*` (4-bit K4V4), `e40_*` (4b/6b K4V6), `e41_*` (sub-3-bit K2V3/K2V2/K3V2), and **`e42_*`** (the 1-bit `K1V1` scalar format evaluated inside `E43`/`E43b`).

**Methodological Scope Disclosure:** Both `E43` and `E43b` apply **bit-exact PyTorch simulate-pack/unpack quantization after an FP16 prefill** (verified `max_int_err = 0` across all `1/2/3/4/6`-bit pack/unpack formats, `fwht_orthogonality_max_err = 5.96e-8`, dual-KV vs. sequential decode hook equivalence `cos = 0.999998`, `KL = 1.45e-5`, `100.0%` top-1 agreement across all 28 layers, and static-vs-dynamic 10-step cache `max_logit_diff = 0.0`). They do **not** invoke the `E39`–`E41` CUDA kernels, which currently lack both `K - \mu_k` centering and the `s4r64` FP16 sink+recent window (§9). All real-LLM claims in this section are strictly bounded to **`<= 8K` context** on **`Qwen2.5-1.5B-Instruct`**.

### 4.1 Layer-0 Static `k_proj.bias` Catastrophe & `14.0 KiB`/seq Softmax-Invariant `K - \mu_k` Fix (`E43`)

Inspecting real `Qwen2.5-1.5B-Instruct` KV activations (`L = 4,096`, `64` eval queries across all 28 layers) revealed an immediate failure mode that breaks every per-token quantized KV format unless mitigated:
- **Massive Low-Frequency Static Key Bias:** `Qwen2.5-1.5B-Instruct`'s Layer-0 `k_proj.bias` has `max_head_l2_norm = 821.164` (`max_abs = 316.0`), with **`99.959%` of its energy concentrated in the lowest-frequency RoPE coordinate pairs (`pairs 48–63`, RMS norm `779.589` vs. `7.48–9.83` in higher-frequency pairs)**. Under `rope_theta = 10^6`, these pairs rotate negligibly across `4K`–`8K` tokens, producing an almost constant shared vector across all positions with mean L2 norm **`778.808`** vs. **`18.666`** after mean subtraction — a **`41.72x`** norm inflation! Layers 1 (`max_head_l2_norm = 153.474`, `4.44x` norm inflation) and 15 (`91.931`, `3.64x`) exhibit smaller instances of the same phenomenon.
- **Catastrophic Failure Without Key Centering:** Because per-token quantization scales are sized to the `778.8` static bias instead of the `18.7` token-varying signal, raw uncentered quantization collapses Layer-0 attention cosine to `0.388–0.487` and explodes `4K` WikiText-2 PPL to **`15,732.70`** (unrotated K4V4), **`4,402.41`** (`E39` rotated K4V4), **`4,190.33`** (`E40` rotated K4V6), and **`2,570.98`** (`E41` K2V3 UIP `s4r64`), yielding **`0/20` NIAH** on all four.
- **Exact Softmax-Invariant Fix (`K - \mu_k`, `14.0 KiB`/seq FP16):** Subtracting the per-layer, per-KV-head prefill mean vector $\mu_k \in \mathbb{R}^{128}$ (per-sequence storage: $28 \times 2 \times 128 \times 2\text{ B} = 14{,}336\text{ B} = \mathbf{14.0\text{ KiB}}$ per active sequence for Qwen2.5-1.5B; `64.0 KiB`/seq for Llama-3-8B) shifts every key logit by the identical query-dependent constant $-\langle q, \mu_k\rangle$, which cancels identically inside $\mathrm{softmax}(\cdot)$. During autoregressive decode append, holding the prefill $\mu_k$ fixed and subtracting the same $\mu_k$ from every newly appended key preserves exact softmax invariance across all past and newly generated tokens without re-quantizing prior cache entries (with negligible scale drift when the dominant static offset is a constant layer bias such as Layer-0 `k_proj.bias`; for very short prefills, $\mu_k$ can instead be initialized directly from post-RoPE `k_proj.bias`). `fp16_mc_invariance_check` confirms exact invariance: mean attention cosine **`1.000000`** across all 28 layers (`softmax_mean_centering_invariance_max_err = 4.47e-6`), `4K` PPL `14.4196` vs. `14.4199` (`KL = 1.47e-5`), and `20/20` NIAH.
- **Kurtosis Gaussianization & Empirical UIP Scale Ratios:** Across all 28 layers, `SignFWHT128` reduces mean key kurtosis from `10.68 -> 2.85` (raw) and `4.48 -> 2.93` (centered; max `92.42 -> 8.20`) and value kurtosis from `5.88 -> 2.90` (max `123.19 -> 7.96`) — matching Gaussian kurtosis (`3.0`). Empirically on centered rotated real keys, the ratio $s_{\mathrm{UIP}} / s_{\mathrm{L2}}$ averages **`1.1313 ± 0.0206`** at 2-bit (theoretical Gaussian `1.1348`) and **`1.5639 ± 0.0754`** at 1-bit (theoretical `1.5708`), restoring `top_middle_logit_ratio_mean` (each query's top middle key with `|logit| > 1`) from `0.8844 -> 0.9997` (2-bit) and `0.6361 -> 0.9915` (1-bit).

Table 2 reports `E43`'s diagnostic breakdown, cleanly separating uncentered (`raw_*`), centered pure-quantized (`s0r0`), and sink+recent (`s4r64`, preserving 4 FP16 sink tokens accounting for `30.7%` mean attention mass across the 28 layers + 64 recent FP16 tokens) regimes.

| Method (`E43`, `Qwen2.5-1.5B-Instruct`) | Asymp. B/kv | K-Centered? | Sink/Rec. | 28L Mean Attn Cos | Worst-Layer Cos | `2K` 1-Win PPL | `4K` 1-Win PPL | NIAH (`4K`, `8K` /10) |
|---|---:|:---:|---|---:|---:|---:|---:|---:|
| `fp16_ref` | 512 | No | `s0r0` | `1.000000` | `1.0000` (L1) | `8.56` | `14.42` | `10/10`, `10/10` |
| `fp16_mc_invariance_check` | 512 | **Yes** | `s0r0` | `1.000000` | `1.0000` (L3) | `8.56` | `14.42` | `10/10`, `10/10` |
| `raw_unrot_k4v4__s0r0` | 132 | No | `s0r0` | `0.909182` | `0.3880` (L0) | `6596.60` | `15732.70` | `0/10`, `0/10` |
| `raw_e39_fwht_k4v4__s0r0` | 136 | No | `s0r0` | `0.965490` | `0.4074` (L0) | `2574.93` | `4402.41` | `0/10`, `0/10` |
| `raw_e40_fwht_k4v6__s0r0` | 168 | No | `s0r0` | `0.967657` | `0.4093` (L0) | `2146.96` | `4190.33` | `0/10`, `0/10` |
| `raw_e41_fwht_k2v3_uip__s4r64` | 84 | No | `s4r64` | `0.931648` | `0.4869` (L0) | `725.27` | `2570.98` | `0/10`, `0/10` |
| `unrot_k4v4` (sym INT4) | 132 | Yes | `s0r0` | `0.968239` | `0.9254` (L19) | `9.25` | `15.06` | `10/10`, `10/10` |
| `e39_fwht_k4v4` | 136 | Yes | `s0r0` | `0.990707` | `0.9840` (L13) | `8.61` | `14.61` | `10/10`, `10/10` |
| `e40_fwht_k4v6` | 168 | Yes | `s0r0` | `0.992945` | `0.9865` (L13) | `8.57` | `14.74` | `10/10`, `10/10` |
| `unrot_k2v2_l2__s0r0` | 68 | Yes | `s0r0` | `0.800206` | `0.7094` (L14) | `6592.79` | `17069.30` | `0/10`, `0/10` |
| `unrot_k2v2_l2__s4r64` | 68 | Yes | `s4r64` | `0.957891` | `0.8732` (L14) | `12.51` | `25.27` | `1/10`, `0/10` |
| `e41_fwht_k2v3_l2__s0r0` | 84 | Yes | `s0r0` | `0.917649` | `0.8113` (L3) | `11.22` | `21.39` | `10/10`, `10/10` |
| `e41_fwht_k2v3_l2__s4r64` | 84 | Yes | `s4r64` | `0.987359` | `0.9641` (L14) | `9.58` | `15.93` | `10/10`, `9/10` |
| `e41_fwht_k2v3_uip__s0r0` | 84 | Yes | `s0r0` | `0.915831` | `0.8244` (L5) | `11.36` | `20.01` | `10/10`, `10/10` |
| `e41_fwht_k2v3_uip__s4r64` | 84 | Yes | `s4r64` | `0.982913` | `0.9379` (L10) | `9.19` | `15.28` | `10/10`, `10/10` |
| `e41_fwht_k2v2_l2__s0r0` | 68 | Yes | `s0r0` | `0.897268` | `0.7870` (L3) | `12.16` | `26.66` | `10/10`, `8/10` |
| `e41_fwht_k2v2_l2__s4r64` | 68 | Yes | `s4r64` | `0.983787` | `0.9553` (L14) | `9.89` | `16.47` | `10/10`, `9/10` |
| `e41_fwht_k2v2_uip__s0r0` | 68 | Yes | `s0r0` | `0.892786` | `0.8029` (L5) | `11.71` | `22.69` | `10/10`, `9/10` |
| `e41_fwht_k2v2_uip__s4r64` | 68 | Yes | `s4r64` | `0.980756` | `0.9377` (L10) | `9.39` | `15.20` | `10/10`, `10/10` |
| `e42_fwht_k1v1_l2__s0r0` | 36 | Yes | `s0r0` | `0.701423` | `0.5025` (L5) | `1094.14` | `1365.34` | `0/10`, `0/10` |
| `e42_fwht_k1v1_l2__s4r64` | 36 | Yes | `s4r64` | `0.937604` | `0.8359` (L14) | `13.86` | `30.62` | `0/10`, `0/10` |
| `e42_fwht_k1v1_uip__s0r0` | 36 | Yes | `s0r0` | `0.639928` | `0.4512` (L5) | `1060.37` | `2148.15` | `0/10`, `0/10` |
| `e42_fwht_k1v1_uip__s4r64` | 36 | Yes | `s4r64` | `0.831953` | `0.7027` (L22) | `16.26` | `39.75` | `4/10`, `0/10` |
| `neg_ctrl_zero_kv` | 0 | No | `s0r0` | `0.000000` | `0.0000` (L0) | `6545160.00` | `6513260.00` | `0/10`, `0/10` |
| `neg_ctrl_rand_kv` | 0 | No | `s0r0` | `-0.002217` | `-0.0383` (L20) | `4708040.00` | `6736200.00` | `0/10`, `0/10` |

*Table 2 (`E43` receipt): Complete 25-arm diagnostic sweep on `Qwen2.5-1.5B-Instruct` separating uncentered (`raw_*`), centered `s0r0`, and centered `s4r64` (4 FP16 sink + 64 FP16 recent tokens; effective overhead `+7.11 B/kv` at `4K` for 84 B, `+7.37 B/kv` for 68 B, `+7.90 B/kv` for 36 B; `+0.06 B/kv` at `512K`). Note that `s4r64` is essential at `<= 2`-bit for low PPL (reducing `K2V3_uip` `4K` PPL from `20.01` to `15.28` vs. FP16 `14.42`, whereas 4-bit `s0r0` works without any FP16 window), and at matched `68 B/kv` `s0r0`, `SignFWHT128` keeps rotated `K2V2` at `18/20` (`l2`)–`19/20` (`uip`) NIAH while unrotated `K2V2` drops to `0/20`.*

### 4.2 Multi-Window WikiText-2 Perplexity & Controlled Ablations (`E43b` Suite 1)

Single-window 256-token PPL (`E43` Suite B) lacks statistical power. `E43b` Suite 1 therefore evaluates `18` arms across **`16` non-overlapping WikiText-2 test windows** (`1,792` prefill + `256` evaluated tokens/window = **`4,096` total eval tokens**, stride `18,555`), adding all critical missing controls: **format-matched unrotated asymmetric INT4 (`unrot_k4v4_asym`, `136 B/kv`)**, **unbiased 4-bit K (`e39_fwht_k4v4_uip`)**, **fixed-constant `MMSE × 1.1348` (`k2v3_l2_const`, `k2v2_l2_const`)**, **1-bit `MMSE × (\pi/2)` (`k1v1_l2_const`)**, and **byte-iso `84 B/kv` `K3V2` (`k3v2_l2`, `k3v2_uip`)**. Every arm reports exact asymptotic `B/kv` alongside **effective `B/kv` at `L = 1,920`** (midpoint of the `1,792..2,048` eval span, accounting for all `68` FP16 sink+recent tokens in `s4r64`), plus `10,000`-resample window-level paired bootstrap 95% CIs (Table 3). With `10,000` bootstrap resamples, the smallest nonzero two-sided empirical p-value is `0.0002`, so zero-crossing-free contrasts are reported as **$p \le 0.0002$**; all `16` paired contrasts in `E43b` Suite 1 report nominal uncorrected two-sided p-values and 95% CIs.

| Method (`E43b` Suite 1, `16` Windows / `4,096` Eval Tokens) | Asymp. B/kv | Eff. B/kv (`L=1920`) | PPL | $\Delta$PPL | $\Delta$NLL vs. FP16 (Window 95% CI) | Mean KL | Top-1 Agree (%) |
|---|---:|---:|---:|---:|---|---:|---:|
| `fp16_ref` | 512 | 512.00 | `7.3322` | `+0.0000` | `+0.00000` `[+0.00000, +0.00000]` | `0.00000` | `100.00%` |
| `unrot_k4v4_sym` (`s0r0`) | 132 | 132.00 | `7.6867` | `+0.3545` | `+0.04722` `[+0.03297, +0.06159]` | `0.05363` | `89.06%` |
| `unrot_k4v4_asym` (`s0r0`, matched to E39) | 136 | 136.00 | `7.5841` | `+0.2519` | `+0.03378` `[+0.02822, +0.04012]` | `0.02851` | `92.11%` |
| **`e39_fwht_k4v4_l2`** (`s0r0`) | 136 | 136.00 | **`7.3875`** | **`+0.0553`** | **`+0.00751` `[+0.00193, +0.01340]`** | `0.01404` | `94.36%` |
| `e39_fwht_k4v4_uip` (`s0r0`) | 136 | 136.00 | `7.4037` | `+0.0715` | `+0.00970` `[+0.00457, +0.01454]` | `0.01289` | `94.43%` |
| `e40_fwht_k4v6` (`s0r0`) | 168 | 168.00 | `7.4178` | `+0.0856` | `+0.01160` `[+0.00567, +0.01762]` | **`0.01231`** | **`94.85%`** |
| `e41_fwht_k3v2_l2__s4r64` (84 B iso) | 84 | 99.16 | `7.5847` | `+0.2525` | `+0.03386` `[+0.02665, +0.04091]` | `0.02629` | `93.31%` |
| **`e41_fwht_k3v2_uip__s4r64`** (84 B iso) | 84 | 99.16 | **`7.5049`** | **`+0.1726`** | **`+0.02327` `[+0.01644, +0.02942]`** | **`0.01808`** | **`93.87%`** |
| `e41_fwht_k2v3_l2__s4r64` (true MMSE) | 84 | 99.16 | `7.8776` | `+0.5454` | `+0.07174` `[+0.05868, +0.08591]` | `0.06139` | `90.26%` |
| `e41_fwht_k2v3_l2_const__s4r64` ($\times 1.1348$) | 84 | 99.16 | `7.5880` | `+0.2557` | `+0.03428` `[+0.02280, +0.04550]` | `0.03617` | `90.45%` |
| **`e41_fwht_k2v3_uip__s4r64`** (per-row UIP) | 84 | 99.16 | `7.5887` | `+0.2564` | `+0.03437` `[+0.02305, +0.04599]` | `0.03461` | `90.94%` |
| `e41_fwht_k2v2_l2__s4r64` (true MMSE) | 68 | 83.72 | `8.0970` | `+0.7648` | `+0.09922` `[+0.08494, +0.11625]` | `0.08682` | `88.04%` |
| `e41_fwht_k2v2_l2_const__s4r64` ($\times 1.1348$) | 68 | 83.72 | `7.6966` | `+0.3643` | `+0.04850` `[+0.03650, +0.06048]` | `0.04232` | `89.89%` |
| **`e41_fwht_k2v2_uip__s4r64`** (per-row UIP) | 68 | 83.72 | `7.6849` | `+0.3527` | `+0.04698` `[+0.03544, +0.05897]` | `0.04164` | `90.23%` |
| `e42_fwht_k1v1_l2__s4r64` (1-bit MMSE) | 36 | 52.86 | `12.4966` | `+5.1643` | `+0.53317` `[+0.46070, +0.61189]` | `0.51383` | `74.05%` |
| `e42_fwht_k1v1_l2_const__s4r64` ($\times \pi/2$) | 36 | 52.86 | `14.4903` | `+7.1581` | `+0.68120` `[+0.62531, +0.73470]` | `0.65440` | `65.09%` |
| `e42_fwht_k1v1_uip__s4r64` (1-bit UIP) | 36 | 52.86 | `14.0948` | `+6.7626` | `+0.65353` `[+0.59312, +0.71281]` | `0.63908` | `65.38%` |
| `neg_ctrl_zero_kv` | 0 | 0.00 | `5836350.00` | `+5836340.00` | `+13.58730` `[+13.39270, +13.83090]` | `13.55270` | `0.22%` |

*Table 3 (`E43b` Suite 1 receipt): 16-window WikiText-2 perplexity, paired $\Delta\mathrm{NLL}$ with 10,000-resample window bootstrap 95% CIs, KL divergence, and Top-1 agreement on `Qwen2.5-1.5B-Instruct`. All quantized arms use K mean-centering (`K - \mu_k`).*

**Four Decisive Paired Findings from `E43b` Suite 1:**
1. **Format-Matched 4-Bit Rotation Benefit (`4.50x` $\Delta\mathrm{NLL}$ Reduction):** Comparing `e39_fwht_k4v4_l2` directly against format-matched `unrot_k4v4_asym` (both asymmetric INT4, `136 B/kv`, `s0r0`) cuts $\Delta\mathrm{NLL}$ by **`4.50x`** (`+0.03378 -> +0.00751`, paired $\Delta\mathrm{NLL} = -0.02626$, window 95% CI `[-0.03568, -0.01748]`, $p \le 0.0002$, winning `15/16` windows) and halves KL (`0.02851 -> 0.01404`). Adding UIP on top of 4-bit K (`e39_fwht_k4v4_uip`) yields no significant PPL improvement (`+0.00219`, window $p = 0.3348$), since $\rho^2 \approx 0.993$ at 4 bits leaves negligible shrinkage.
2. **Global Constant `MMSE × 1.1348` Captures `97.1%–100.2%` of 2-Bit UIP's Perplexity Gain:** Both per-row UIP and `MMSE × 1.1348` decisively beat true per-row MMSE (`K2V3`: paired $\Delta\mathrm{NLL} = -0.03737$ and $-0.03746$, window $p \le 0.0002$, `15/16` and `14/16` windows; `K2V2`: $-0.05224$ and $-0.05072$, $p \le 0.0002$, `15/16` windows). Directly contrasting per-row UIP vs. fixed `MMSE × 1.1348` reveals **no statistically significant PPL difference** (`K2V3`: $\Delta\mathrm{NLL} = +0.00009$, window 95% CI `[-0.00211, +0.00212]`, $p = 0.9154$; `K2V2`: $\Delta\mathrm{NLL} = -0.00151$, window 95% CI `[-0.00434, +0.00088]`, $p = 0.2430$). Thus, `MMSE × 1.1348` captures **`100.2%`** (`K2V3`) and **`97.1%`** (`K2V2`) of the WikiText-2 $\Delta\mathrm{NLL}$ reduction — empirically validating §3.1's temperature-rescaling mechanism. Per-row UIP costs zero extra bytes/instructions and has slightly lower point-estimate mean KL (`0.03461` `[0.02981, 0.03952]` vs. `0.03617` `[0.03125, 0.04109]`, `-4.3%` on `K2V3`; `0.04164` `[0.03650, 0.04669]` vs. `0.04232` `[0.03725, 0.04747]`, `-1.6%` on `K2V2` — note these marginal 95% window CIs overlap heavily with no paired KL test, so they are point-estimate edges only), slightly higher Top-1 (`90.94%` vs. `90.45%`; `90.23%` vs. `89.89%`), and statistically significant gains on controlled sharp needles (§4.4).
3. **Byte-Iso `84 B/kv` Bit-Allocation Tradeoff (`K3V2` vs. `K2V3`):** At identical `84 B/kv` (`99.16 B/kv` effective at `L = 1,920`), allocating the third bit to Keys (`K3V2`) rather than Values (`K2V3`) yields two statistically separated advantages and a directional UIP perplexity edge:
   - *Statistically Separated KL Divergence:* `e41_fwht_k3v2_uip__s4r64` achieves nearly half the next-token KL of `e41_fwht_k2v3_uip__s4r64` (**`KL = 0.01808`** `[0.01600, 0.02017]` vs. **`0.03461`** `[0.02981, 0.03952]`, wide non-overlapping 95% window CIs; Top-1 `93.87%` vs. `90.94%`);
   - *MMSE-Arm `16/16` Window Win:* Under exact per-row MMSE, `K3V2_l2` (`7.5847`) decisively beats `K2V3_l2` (`7.8776`) on **`16/16` windows** (paired $\Delta\mathrm{NLL} = -0.03789$, window 95% CI `[-0.04951, -0.02692]`, $p \le 0.0002$);
   - *Directional UIP WikiText-2 PPL Edge:* On the independent window-level test (`N = 16`), `K3V2_uip` (`PPL = 7.5049`) vs. `K2V3_uip` (`7.5887`) yields paired $\Delta\mathrm{NLL} = -0.01110$, winning `10/16` windows with window-bootstrap **`p = 0.0600`** and 95% CI **`[-0.02315, +0.00040]`** (`CI_CROSSES_ZERO` — directional rather than statistically significant at $\alpha = 0.05$; a secondary token-level bootstrap gives `[-0.02013, -0.00191]`, $p = 0.0168$, which treats correlated tokens within a window as independent and is therefore not our primary test). UIP also significantly improves 3-bit K (`K3V2_uip` vs. `K3V2_l2`: $\Delta\mathrm{NLL} = -0.01058$, window 95% CI `[-0.01453, -0.00632]`, $p \le 0.0002$, `14/16` windows). Together, these results motivate building a fused `sm_75` `K3V2` kernel alongside `K2V3` (§7.1, §9).
4. **Honest 1-Bit `K1V1` Negative Noise-Floor Result:** At 1 bit (`36 B/kv` asymptotic, `52.86 B/kv` effective), all three variants suffer severe language-modeling degradation (`+5.16` to `+7.16` PPL), AND **unbiased 1-bit scaling (`PPL = 14.0948`) and `MMSE × (\pi/2)` (`14.4903`) are statistically WORSE than plain 1-bit MMSE (`12.4966`)** (`k1v1_uip_vs_l2`: paired $\Delta\mathrm{NLL} = +0.12035$, window 95% CI `[+0.03693, +0.20141]`, $p = 0.0038$; `k1v1_l2_const_vs_l2`: $+0.14803$, $p = 0.0006$). Per-row 1-bit UIP still modestly beats `MMSE × (\pi/2)` ($\Delta\mathrm{NLL} = -0.02767$, window 95% CI `[-0.05478, -0.00251]`, $p = 0.0284$), but both confirm §3.3's analytical warning: `1.57x` total isotropic logit MSE inflation (`2.47x` orthogonal-residual variance inflation, residual energy `0.571 ||k||^2`) pushes single-stage 1-bit scalar KV quantization past the usable language-modeling noise floor.

### 4.3 High-N Passkey Retrieval (`100` Paired Trials/Arm at `4K` & `8K`, `E43b` Suite 2)

To address the wide confidence intervals of 10-trial NIAH (`10/10` has a 95% Wilson lower bound of `72.2%`), `E43b` Suite 2 runs **`50` paired passkey trials at `4,096` tokens and `50` at `8,192` tokens (`100` paired trials per arm)** uniformly spanning needle depths `5%–95%`, reporting exact 95% Wilson confidence intervals and two-sided exact McNemar tests (Table 4).

| Method (`E43b` Suite 2, `100` Paired NIAH Trials/Arm) | Eff. B/kv (`4K` / `8K`) | `4K` Exact (`/50`) | `8K` Exact (`/50`) | Combined (`/100`) | 95% Wilson CI (Combined) |
|---|---|---:|---:|---:|---|
| `fp16_ref` | `512.00` / `512.00` | `50/50` (`100.0%`) | `50/50` (`100.0%`) | **`100/100`** (`100.0%`) | `[96.3%, 100.0%]` |
| `unrot_k4v4_asym` (`s0r0`) | `136.00` / `136.00` | `50/50` (`100.0%`) | `50/50` (`100.0%`) | **`100/100`** (`100.0%`) | `[96.3%, 100.0%]` |
| `e39_fwht_k4v4_l2` (`s0r0`) | `136.00` / `136.00` | `50/50` (`100.0%`) | `50/50` (`100.0%`) | **`100/100`** (`100.0%`) | `[96.3%, 100.0%]` |
| `e39_fwht_k4v4_uip` (`s0r0`) | `136.00` / `136.00` | `50/50` (`100.0%`) | `50/50` (`100.0%`) | **`100/100`** (`100.0%`) | `[96.3%, 100.0%]` |
| `e41_fwht_k3v2_l2__s4r64` | `91.11` / `87.55` | `50/50` (`100.0%`) | `50/50` (`100.0%`) | **`100/100`** (`100.0%`) | `[96.3%, 100.0%]` |
| `e41_fwht_k3v2_uip__s4r64` | `91.11` / `87.55` | `50/50` (`100.0%`) | `50/50` (`100.0%`) | **`100/100`** (`100.0%`) | `[96.3%, 100.0%]` |
| `e41_fwht_k2v3_l2__s4r64` | `91.11` / `87.55` | `50/50` (`100.0%`) | `50/50` (`100.0%`) | **`100/100`** (`100.0%`) | `[96.3%, 100.0%]` |
| `e41_fwht_k2v3_l2_const__s4r64` | `91.11` / `87.55` | `50/50` (`100.0%`) | `50/50` (`100.0%`) | **`100/100`** (`100.0%`) | `[96.3%, 100.0%]` |
| `e41_fwht_k2v3_uip__s4r64` | `91.11` / `87.55` | `50/50` (`100.0%`) | `50/50` (`100.0%`) | **`100/100`** (`100.0%`) | `[96.3%, 100.0%]` |
| `e41_fwht_k2v2_l2__s4r64` | `75.37` / `71.69` | `50/50` (`100.0%`) | `48/50` (`96.0%`) | `98/100` (`98.0%`) | `[93.0%, 99.4%]` |
| `e41_fwht_k2v2_l2_const__s4r64` | `75.37` / `71.69` | `50/50` (`100.0%`) | `50/50` (`100.0%`) | **`100/100`** (`100.0%`) | `[96.3%, 100.0%]` |
| `e41_fwht_k2v2_uip__s4r64` | `75.37` / `71.69` | `50/50` (`100.0%`) | `50/50` (`100.0%`) | **`100/100`** (`100.0%`) | `[96.3%, 100.0%]` |
| `e42_fwht_k1v1_l2__s4r64` | `43.90` / `39.95` | `0/50` (`0.0%`) | `0/50` (`0.0%`) | `0/100` (`0.0%`) | `[0.0%, 3.7%]` |
| `e42_fwht_k1v1_l2_const__s4r64` | `43.90` / `39.95` | `9/50` (`18.0%`) | `2/50` (`4.0%`) | `11/100` (`11.0%`) | `[6.3%, 18.6%]` |
| `e42_fwht_k1v1_uip__s4r64` | `43.90` / `39.95` | `10/50` (`20.0%`) | `5/50` (`10.0%`) | `15/100` (`15.0%`) | `[9.3%, 23.3%]` |
| `neg_ctrl_zero_kv` | `0.00` / `0.00` | `0/50` (`0.0%`) | `0/50` (`0.0%`) | `0/100` (`0.0%`) | `[0.0%, 3.7%]` |

*Table 4 (`E43b` Suite 2 receipt): Exact 6-digit passkey retrieval across `100` paired trials/arm (`50` at `4K` + `50` at `8K`) with 95% Wilson CIs on `Qwen2.5-1.5B-Instruct`. Claims are strictly limited to `<= 8K` single-needle passkey retrieval.*

All rotated 4-bit, `K3V2`, `K2V3`, and rescaled `K2V2` (`uip` and `l2_const`) arms sit at the **`100/100` ceiling (`95%` Wilson CI `[96.3%, 100.0%]`)**; unrescaled `K2V2_l2` drops `2` trials at `8K` (`98/100`, exact McNemar $p = 0.50$, not individually significant). Because single-needle passkey retrieval at `<= 8K` saturates at ceiling for nearly every $\ge 2$-bit arm, it serves as a non-catastrophic retrieval gate rather than a ranking separator among 2–4 bit formats. At 1 bit, `K1V1_uip` (`15/100`) and `K1V1_l2_const` (`11/100`) both significantly beat `K1V1_l2` (`0/100`, exact McNemar $p = 6.1 \times 10^{-5}$ and $p = 9.8 \times 10^{-4}$; `uip` vs. `const` $p = 0.424$), yet `15%` retrieval confirms that single-stage 1-bit KV quantization is unusable for accurate retrieval even at `4K`–`8K`.

### 4.4 Controlled 20-Seed Alignment Sweep with Exact FP16 Values (`E43b` Suite 3)

Single-draw synthetic needle tests with $k = c \cdot q$ are tautologically favorable to UIP, and changing Value scaling simultaneously confounds attention cosine. `E43b` Suite 3 removes every confound: **Values are held at exact unquantized FP16 across all arms**, keys are rotated with bit-exact `SignFWHT128`, needle norms are matched to background unit RMS across `20` independent seeds (`L = 4,096`, `8` heads $\times$ `16` queries = `128` queries/seed), and needle alignment is swept monotonically across $\cos(q, k) \in \{1.0, 0.9, 0.8, 0.7, 0.6, 0.0\}$ comparing `k2_fixed_rms`, **true per-row `k2_mmse`**, `k2_mmse_const`, `k2_uip`, plus 1-bit, 3-bit, and 4-bit controls (Table 5).

| Key Quantizer (Exact FP16 V, `20` Seeds, `L=4096`) | `cos = 1.0` Softmax $L_1$ | `cos = 0.9` Softmax $L_1$ | `cos = 0.8` Softmax $L_1$ | `cos = 0.7` Softmax $L_1$ | `cos = 0.6` Softmax $L_1$ | `cos = 0.0` (Isotropic) $L_1$ |
|---|---:|---:|---:|---:|---:|---:|
| `k2_fixed_rms` (fixed $0.5 \Delta_2 \mathrm{rms}$) | `0.30138` | `0.47659` | `0.49613` | `0.37735` | `0.30469` | `0.27219` |
| `k2_mmse` (true $\langle k,u\rangle/\lVert u\rVert_2^2$) | `0.29499` | `0.47698` | `0.49023` | `0.37929` | `0.30519` | **`0.27069`** |
| `k2_mmse_const` ($\times 1.1348$) | `0.03738` | `0.09899` | `0.18702` | `0.25714` | `0.28193` | `0.28864` |
| **`k2_uip`** (per-row $\lVert k\rVert_2^2/\langle k,u\rangle$) | **`0.02791`** | **`0.08818`** | **`0.18148`** | **`0.25294`** | **`0.28012`** | `0.28818` |
| `k1_mmse` | `1.43623` | `1.36994` | `1.03670` | `0.70652` | **`0.54899`** | **`0.47167`** |
| `k1_mmse_const` ($\times \pi/2$) | `0.10101` | `0.24360` | `0.41932` | `0.53700` | `0.57562` | `0.58812` |
| `k1_uip` | `0.07674` | `0.21469` | `0.40106` | `0.52437` | `0.57165` | `0.58699` |
| `k3_mmse` | `0.06514` | `0.12971` | `0.17212` | `0.17041` | `0.15883` | **`0.15107`** |
| `k3_uip` | `0.01324` | `0.04511` | `0.09432` | `0.13432` | `0.14984` | `0.15404` |
| `k4_asym` | `0.01455` | `0.03313` | `0.05797` | `0.07378` | `0.07867` | `0.07944` |
| `k4_asym_uip` | **`0.00636`** | **`0.02268`** | **`0.04842`** | **`0.06909`** | **`0.07652`** | **`0.07886`** |

*Table 5 (`E43b` Suite 3 receipt): 20-seed mean softmax $L_1$ error across needle alignments with exact FP16 Values (`10,000`-resample bootstrap CIs verify every highlighted pairwise contrast below at $p \le 0.0004$).*

Table 5 cleanly resolves the full bias-variance phase diagram:
- **High Alignment ($\cos \ge 0.9$):** At `cos = 1.0`, `k2_uip` cuts softmax $L_1$ error by **`10.57x`** over true `k2_mmse` (`0.29499 -> 0.02791`, $p \le 0.0002$) AND by **`1.34x`** over `k2_mmse_const` (`0.03738 -> 0.02791`, $p \le 0.0002$) by removing row-to-row $\rho_t^2$ variance; at `cos = 0.9`, gains remain **`5.41x`** over `k2_mmse` and **`1.12x`** over `k2_mmse_const` ($p \le 0.0002$).
- **Imperfect Alignment ($\cos = 0.8 \to 0.6$):** As alignment decreases, the gain of `k2_uip` over true `k2_mmse` tapers smoothly from **`2.70x`** (`cos = 0.8`) to **`1.50x`** (`cos = 0.7`) and **`1.09x`** (`cos = 0.6`), while its edge over `k2_mmse_const` shrinks to `1.03x` ($p = 0.0004$), `1.02x`, and `1.01x`.
- **Isotropic Cross-Over ($\cos = 0.0$, Matching the Exact $1/\rho$ RMS Law to `<1%`):** With zero aligned needles, **`k1_uip` (`0.58699`) is `1.2445x` worse than `k1_mmse` (`0.47167`, `0.8035x` reduction, $p \le 0.0002$)**, **`k2_uip` (`0.28818`) is `1.0646x` worse than `k2_mmse` (`0.27069`, `0.9393x`, $p \le 0.0002$)**, and **`k3_uip` (`0.15404`) is `1.0196x` worse than `k3_mmse` (`0.15107`, `0.9807x`, $p \le 0.0002$)**. Across all three bit-widths, these measured `cos = 0.0` $L_1$ ratios match the exact total isotropic RMS law **$1/\rho$** derived in §3.3 (`1.2533`, `1.0653`, `1.0193`) to within `<1%` (`-0.70%`, `-0.07%`, `+0.03%`) — whereas the orthogonal-residual-only $1/\rho^4$ law governs strictly the perpendicular component $r$ (Table 1).
- **4-Bit Strictly Dominates 2-Bit:** Across every alignment from `cos = 1.0` (`0.00636` vs. `0.02791`) to `cos = 0.0` (`0.07886` vs. `0.28818`), `k4_asym_uip` strictly dominates `k2_uip` by `3.6x–4.4x`.

---

## 5. Turing `sm_75` Architectural Constraints & Zero-Spill Methodology (`E36`–`E41`)

### 5.1 Microarchitectural Envelope of Tesla T4 (`sm_75`)

Table 6 summarizes the physical hardware constraints shared across all six kernel experiments (`E36`–`E41`), executed on six distinct physical cloud-hosted Tesla T4 GPUs (driver `580.82.07`, CUDA `13.0`, `nvcc V13.0.88`, PyTorch `2.14.1+cu130`).

| Hardware Property | Tesla T4 (`sm_75`) Value | Systems Implication for `32K`–`512K` Decode |
|---|---|---|
| Streaming Multiprocessors (SMs) | `40` SMs | Split-KV CTAs sized to exact wave multiples (`120` = `3`/SM, `80` = `2`/SM) |
| 32-bit Register File / SM | `65,536` registers | At `128` threads/CTA (`4` warps): $\le 168$ regs/thread $\Rightarrow$ `3` CTAs/SM (`120`/wave); $\le 255$ $\Rightarrow$ `2` CTAs/SM (`80`/wave) |
| Shared Memory (SMEM) / SM | `64 KiB` max (opt-in carveout) | `16,640–16,896 B/CTA` fits `3` CTAs/SM (`~49.5 KiB < 64 KiB`) with zero bank conflicts |
| L2 Cache | `4 MiB` | $M \le 16$ activations (`8–128 KiB`) stay L2-resident; flushed via `32 MiB` buffer pre-block |
| Global Memory & Peak BW | `15,360.0 MiB` (`15.00 GiB`) NVML total; `320 GB/s` (`14,912.7 MiB` / `14.56 GiB` `cudaMemGetInfo` measured on driver `580.82.07` in a separate T4 session) | Hard ceiling for 32L weights + KV + measured `0.588–0.595 GiB` NVML runtime overhead + `embed_tokens`/`lm_head` |
| Board Power Limit (`sw_power_cap`) | `70.0 W` | Dense kernels hit `70.0 W` capping (`3/3` seeds), dynamically scaling per-seed SM clock (`301.8–1,588.9 MHz`) |
| Tensor Core Instruction | `mma.sync.aligned.m16n8k8` (FP16 $\to$ FP32) | Native Turing matrix shape; paired with `ldmatrix.sync.aligned.m8n8.x2/.x4` |
| Execution Pipe Separation | INT32 ALU (`LOP3`) vs. shared MIO (`SHFL`, `LDS`, `STS`, `LDSM`) | `lop3.b32` runs on INT32 ALU without stalling `ldmatrix`/SMEM; `SHFL.IDX` shares the MIO pipe |

*Table 6: Verified NVIDIA Tesla T4 (`sm_75`) microarchitectural envelope across `E36`–`E41`, `E43`, and `E43b`. All eight frozen receipts log NVML `15,360.0 MiB` total GDDR6 without calling `cudaMemGetInfo` directly; `14,912.7 MiB` (`14.56 GiB`, `14.563 GiB`) is the `cudaMemGetInfo` usable pool measured identically across `6` readings on driver `580.82.07` in a separate Tesla T4 session (`E42`, §7.1).*

**Definition of Query Batch Parameter $M$:** Throughout `E36`–`E41`, **$M$ denotes the number of queries reading ONE shared KV cache** inside a single attention call:
- **$M = 1$** is **single-stream autoregressive decode** (one active sequence generating one token per step).
- **$M \in \{2, 4, 8, 16\}$** models **shared-prefix decoding or speculative-decoding tree verification** across $M$ queries reading the *same* resident KV cache — **not** $M$ independent user sequences with separate KV caches! Every headline summary and table below leads with single-stream $M = 1$ first.

**Zero-Spill Enforcement:** Every kernel across `E36`–`E41` is compiled with `nvcc -O3 --use_fast_math -arch=sm_75 --ptxas-options=-v` and verified statically via `ptxas` (`stack_bytes == 0`, `spill_store_bytes == 0`, `spill_load_bytes == 0`) and dynamically via `cudaFuncGetAttributes` (`local_bytes == 0`). In the final `E41` binary, **`65/65`** compiled kernels have `0` spill bytes.

**Power-Cap Clock Dynamics & Cross-Board Variance:** Executing identical `e38_int8_kv` `layer_32k` code on two distinct physical T4 boards (`E38` vs. `E39`) yielded `0.9512 ms` (`484.9 MHz` at $M=1$) on one board vs. `0.7880 ms` (`719.3 MHz`) on another — a `~20%` inter-board boost-clock gap under the identical `70.0 W` power cap. Consequently, **all speedup ratios are strictly same-process, same-board paired forward/reverse**, headline metrics use raw `wall_ms` (`perf_counter_ns`), raw CUDA `event_ms`, and raw NVML board energy `mj_per_tok_32L` (including idle power draw, `is_fallback = false`, `0.0 W` idle subtraction), and clock-adjusted latency is reported strictly as a secondary diagnostic.

### 5.2 Fail-Closed Harness & Statistical Protocol (`E36`–`E41`)

- **Paired Forward/Reverse Blocking:** For each of `3` deterministic seeds (`{3601, 7717, 90210}` in `E36`; `{42, 137, 2026}` in `E37`–`E41`), arms are shuffled inside each `(context, regime, M)` group, then run in exact reverse order (`6` paired blocks/cell; `2,910` timed blocks = `1,455` paired trials across `E36`–`E41`). Each "sustained" block runs for **`~0.32–0.36 s`** (short burst blocks, not multi-minute thermal steady state) after a `32 MiB` L2 flush.
- **Timing Integrity Gate:** All `1,455/1,455` paired trials pass `abs(wall_ms - event_ms) / event_ms <= 2.0%` (worst trial gaps: `0.3122%` `E36`, `0.3547%` `E37`, `0.5740%` `E38`, `1.8401%` `E39`, `1.0882%` `E40`, `1.6642%` `E41`; `9/2,910` individual sub-blocks briefly exceeded `2.0%` up to `3.64%` due to host VM jitter, §9).
- **Statistical Decision Rule (Tightened at `E37`):** `E36` required paired geomean $\ge 1 + \text{noise\_margin}$ (with $\text{noise\_margin} = \max(1\%, \text{worst fwd-vs-rev block deviation})$), `3/3` seeds $> 1.0\times$, and Student-$t$ 95% CI $> 1.0\times$. Starting at `E37` (`E37`–`E41`), the rule was tightened to require a **`10,000`-resample deterministic paired bootstrap 95% lower bound $> 1.0\times$** alongside the noise-margin and `3/3`-seed checks (symmetric condition for `LOSS`; otherwise `TIE`).
- **Positive & Negative Controls:** Positive controls verify `SignFWHT128` orthogonality ($\|R^\top R - I\|_\infty = 5.96 \times 10^{-8}$), bit-exact `lop3.b32` unpacking (`100%` exact on legal patterns), and kernel-vs-dequantized-FP32 equivalence (`cos = 1.000000`, max `rel_l2 = 0.00032623 <= 0.000327` across all `E39`–`E41` variants). Negative controls deliberately inject corruptions (dropped inverse rotation, perturbed scales/zero-points, shifted bitplanes), rejecting **`450/450`** injected faults (`45 + 60 + 75 + 90 + 90 + 90`).

---

## 6. Kernel Fusion Roofline, Power-Cap Parity & K/V Bitplane Engineering (`E36`–`E40`)

### 6.1 `E36`: Zero-Spill Single-Pass `mma.m16n8k8` + `ldmatrix` GQA Attention

Prior Turing split-KV attention (`e35_hybrid`) switched between a Triton SIMT kernel at $M=1$ and a multi-pass WMMA kernel at $M \ge 2$ whose latency spiked at $M=16$ (`3.9585 ms`), losing to PyTorch shared-KV FP16 SDPA (`2.0167 ms`). `E36-INT8` unifies all $M \in \{1..16\}$ into a single-pass native Turing PTX kernel (`mma.sync.aligned.m16n8k8` + `ldmatrix`, `16,640 B/CTA` SMEM, `0` spills across `13` kernels) specialized by `(WARPS_M, WARPS_N)`: `<1,4>` (`160` regs, `3` CTAs/SM, `120` CTAs/wave) for $M \in \{1,2,4\}$, `<2,2>` (`161` regs, `3`/SM) for $M=8$, and `<4,1>` (`194` regs, `2`/SM, `80` CTAs/wave) for $M=16$.

`E36-INT8` wins **`60/60`** verdict cells (`0` ties, `0` losses) across `{attention, layer} x {M=1..16} x {e35_hybrid, fp16_gqa_shared} x {wall_ms, event_ms, mj_per_tok_32L}` (plus `30/30` vs. `fp16_baseline`) with attention cosine `>= 0.999974` (Table 7).

| Regime (`32K`) | $M$ (Queries/KV) | `fp16_baseline` (ms) | `fp16_gqa_shared` (ms) | `e35_hybrid` (ms) | `e36_int8` (ms) | `e36` 32L tok/s | `e36` mJ/tok | vs. `e35` | vs. `fp16_gqa` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Attention | **1** (1-stream) | 2.8904 | 1.8345 | 1.2828 | **0.3762** | 83.13 | 807.4 | 3.41x | 4.88x |
| Attention | 2 (shared KV) | 2.9082 | 1.8515 | 1.0900 | **0.3990** | 156.72 | 422.5 | 2.73x | 4.64x |
| Attention | 4 (shared KV) | 2.9229 | 1.8677 | 1.1043 | **0.4158** | 300.78 | 220.7 | 2.66x | 4.49x |
| Attention | 8 (shared KV) | 2.9466 | 1.8958 | 2.1414 | **0.4988** | 501.58 | 133.2 | 4.29x | 3.80x |
| Attention | 16 (shared KV) | 2.9988 | 2.0167 | 3.9585 | **0.6644** | 753.21 | 88.2 | 5.96x | 3.04x |
| Full Layer | **1** (1-stream) | 11.4169 | 3.9511 | 2.1174 | **1.2171** | **25.69** | 2573.4 | 1.74x | 3.25x |
| Full Layer | 2 (shared KV) | 11.4231 | 4.0086 | 2.4304 | **1.8933** | 33.02 | 2006.8 | 1.28x | 2.12x |
| Full Layer | 4 (shared KV) | 11.5304 | 4.0704 | 2.5008 | **1.9864** | 63.00 | 1064.5 | 1.26x | 2.05x |
| Full Layer | 8 (shared KV) | 11.5336 | 4.1365 | 3.5795 | **2.1479** | 116.43 | 571.9 | 1.67x | 1.93x |
| Full Layer | 16 (shared KV) | 11.9498 | 4.3548 | 5.6094 | **2.4636** | 203.11 | 324.6 | 2.28x | 1.77x |

*Table 7 (`E36` receipt): Raw `wall_ms`, projected 32L throughput/energy, and same-board paired geomean speedups (`60/60` wins, `0` spills across `13` kernels).*

### 6.2 `E37`: Unified Zero-Shift `lop3.b32` W4A16 SwiGLU + QKV Fusion

With attention reduced to `0.3762–0.6644 ms`, `69.1%–79.1%` of `E36`'s layer time sat in W4A16 projections (`1.2171 -> 1.8933 ms` cliff at $M=2$). `E37` repacks all W4A16 weights once offline into a unified `[N/8, K/128, 32] uint4 + [N/8, K/128, 8] FP16` layout (preserving exact mathematical W4 equivalence: component cosine `= 1.000000`, max `rel_l2 = 0.00090006 <= 0.000901`), unpacking 8 nibbles into 4 `half2` pairs in registers via zero-shift IEEE-754 exponent-injection `lop3.b32 (0xEA)` (`0x6400` exponent = `1024.0`, zero SMEM for weights). Fusing `QKV`, `O_proj+Res`, `Gate+Up+SiLU*mul`, and `Down+Res` with native warp-shuffle FWHT128 (`0` spills across `26` kernels) sweeps **`90/90` wins** (`0` ties, `0` losses), reaching **`34.15 tok/s`** single-stream ($M=1$) and **`344.66 tok/s`** (`192.1 mJ/tok`) shared-KV ($M=16$) at `32K` (`3.58x` geomean layer speedup vs. `fp16_gqa_shared`, `10.00x` vs. `fp16_baseline`, Table 8).

| Regime (`32K`) | $M$ | `e36_int8` (ms) | `e37_fused` (ms) | `e37` 32L tok/s | `e37` mJ/tok | vs. `e36_int8` | vs. `fp16_gqa` | vs. `fp16_base` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `mlp_proj` | **1** | 0.8375 | **0.5464** | 57.41 | 1159.9 | 1.53x | 8.74x | 8.39x |
| `mlp_proj` | 2 | 1.4709 | **0.6676** | 94.02 | 704.1 | 2.20x | 3.08x | 3.09x |
| `mlp_proj` | 4 | 1.5215 | **0.6985** | 179.84 | 373.3 | 2.18x | 3.05x | 3.04x |
| `mlp_proj` | 8 | 1.5951 | **0.7468** | 336.55 | 198.0 | 2.13x | 2.98x | 2.98x |
| `mlp_proj` | 16 | 1.7086 | **0.8170** | 615.14 | 107.8 | 2.09x | 2.92x | 2.93x |
| `layer_32k` | **1** | 1.2025 | **0.9203** | **34.15** | 1966.9 | 1.31x | 4.30x | 12.32x |
| `layer_32k` | 2 | 1.8221 | **1.0361** | 60.60 | 1093.3 | 1.76x | 3.82x | 10.74x |
| `layer_32k` | 4 | 1.8926 | **1.0842** | 115.82 | 574.9 | 1.75x | 3.71x | 10.37x |
| `layer_32k` | 8 | 2.0873 | **1.2420** | 202.09 | 329.5 | 1.68x | 3.30x | 9.15x |
| `layer_32k` | 16 | 2.3944 | **1.4576** | 344.66 | 192.1 | 1.64x | 2.94x | 7.98x |

*Table 8 (`E37` receipt): Unified `lop3.b32` W4A16 fusion sweep (`90/90` wins, `0` spills across `26` kernels).*

### 6.3 `E38`: Honest Parity Disconfirmation on L2-Resident RMSNorm Fusion & `64K` Scaling

Adding both Llama-3-8B RMSNorms and extending to `64K` (`7.415 GiB` 32L total), `E38` compares fused RMSNorm (`e38_fused`, `9->7` / `11->9` launches) against a non-strawman vectorized `float4` standalone CUDA RMSNorm baseline (`41` regs, `32 B` SMEM, `0` spills). Against `e37_fused`, `e38_fused` records **`0/30` wins, `30/30` TIE, `0` losses** (`layer_32k` geomean `1.0004x` [`0.9955x–1.0023x`]; `layer_64k` `1.0005x` [`0.9970x–1.0034x`]), while sweeping `75/75` wins vs. `e36_int8` and FP16 (Table 9).

| Suite | $M$ | `e37_fused` (ms) | `e37` SM MHz | `e38_fused` (ms) | `e38` SM MHz | Raw Ratio | Clock-Adj Ratio | Call | `e38` 32L tok/s | vs. `fp16_gqa` |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| `layer_32k` | **1** | 0.9525 | 494.4 | 0.9512 | 484.9 | 1.0013x | 1.0209x | TIE | **32.86** | 4.19x |
| `layer_32k` | 16 | 1.5165 | 587.2 | 1.5130 | 594.2 | 1.0023x | 0.9904x | TIE | 330.48 | 2.89x |
| `layer_64k` | **1** | 1.3300 | 479.0 | 1.3306 | 471.5 | 0.9996x | 1.0154x | TIE | **23.49** | 4.40x |
| `layer_64k` | 16 | 2.1587 | 599.2 | 2.1591 | 599.4 | 0.9998x | 0.9995x | TIE | 231.59 | 2.97x |

*Table 9 (`E38` receipt): Honest `30/30` TIE parity between fused `e38_fused` and vectorized standalone RMSNorm `e37_fused` across `32K` and `64K` (`0` spills across `39` kernels).*

**Nuanced Mechanism:** For $M \in \{1..16\}$, each residual activation ($8\text{–}128\text{ KiB}$) remains completely resident inside Turing's `4 MiB` L2 cache, so standalone vectorized RMSNorm adds zero DRAM traffic (`~15–20 us` cycle-equivalent, `<2%` of layer time). At $M=1$, removing those low-power launches coincides with a `7.5–9.5 MHz` SM clock dip under the `70.0 W` cap (`494.4 -> 484.9 MHz` at `32K`; `479.0 -> 471.5 MHz` at `64K`). **However, at `M = 16`, `32K`, `e38_fused`'s clock actually rose (`587.2 -> 594.2 MHz`) while raw wall time still tied (`1.0023x`)**, demonstrating that clock down-throttling is not the sole mechanism — at larger $M$, the `~15–20 us` L2-resident RMSNorm cost simply falls below the `~1%` run-to-run measurement floor. We keep `e38_fused` as the `E39`–`E41` backbone because it eliminates two launches and two scratch buffers with zero regression.

### 6.4 `E39`: `SignFWHT128` + Zero-Overhead Zero-Point Folding to `128K`

Prepending a fixed deterministic 128-bit Rademacher sign mask (`0x0FDB90A4`, `0xC10CE303`, `0x9F83877A`, `0xADE3DF97`) to FWHT128 ($R = D H_{128}$) spreads both heavy-tail channel spikes and coordinate-0 DC means uniformly across all 128 dimensions while folding $R^\top$ offline into $W_o$. For asymmetric per-token-head INT4 (`136 B/kv` = `4.25 b/elem`), K zero-points fold once in the prologue via $\sum_{i=1}^{128} q_i$ (`1` scalar `fmaf`/tile) and V zero-points fold once in the `MidO` epilogue via two scalar accumulators (`0` extra MMA instructions; `167–196` regs, `0` spills across `46` kernels).

Across `32K`/`64K`/`128K`, `e39_k4v4_int4` wins **`58/60` latency timer checks vs. `e38_int8_kv`** (`28/30` attn `1.2602x` gm, `30/30` layer `1.1345x` gm, `0` losses; NVML energy **`23/30` WIN, `7/30` TIE**) and `60/60` vs. `fp16_gqa_shared` (`6.2626x` attn, `4.9275x` layer), fitting 32L `128K` in **`7.602 GiB` (`50.68%` of `15.00 GiB` NVML total)** at **`23.12 tok/s`** single-stream ($M=1$) and **`200.45 tok/s`** (`326.7 mJ/tok`) shared-KV ($M=16$). Timed needle+outlier checks preserved top-8 softmax masses of `90.65%–94.24%` (`32K`), `83.71%–88.72%` (`64K`), and `73.17%–80.72%` (`128K`).

### 6.5 `E40`: Warp-Shuffle Lloyd-Max Slowdown vs. `4+2` `lop3.b32` K4V6 at `256K`

Because `E39`'s 4-bit synthetic stress suite showed `K8V4` barely improved cosine over `K4V4` (`0.99502 -> 0.99507` Gaussian), `E40` raced two contrasting designs across `64K`/`128K`/`256K` (`720` timed blocks, `61` zero-spill kernels):
1. **Negative Microarchitectural Finding (`e40_lm4_g32`, `144 B/kv`):** A 16-level $\mathcal{N}(0,1)$ Lloyd-Max LUT at `g=32` RMS sub-groups stored across 16 warp lanes and unpacked via `__shfl_sync` (`168–213` regs, `0` spills). On single-vector Gaussian quantization, Lloyd-Max MSE $D_{\mathrm{LM4}} = 0.009501$ corresponds to a per-vector cosine indicator of $\approx 1 - \frac{1}{2}D_{\mathrm{LM4}} \approx 0.99525$ (note: this per-vector indicator is *not* a hard mathematical upper bound on attention-output cosine, since softmax averaging allows `e40_lm4_g32` to reach `0.995821` on `llama_outlier_needle` — still short of `0.998`). Worse, despite reading **`44.6%` fewer DRAM bytes** than INT8 (`144` vs. `260 B/kv`), `e40_lm4_g32` ran **slower than INT8** (`0.9833x` attention geomean, `0/30` attn wins, `4/30` attn timer losses; `0.7616x` attn / `0.8309x` layer geomean vs. `e39_k4v4_g128`, `0/60` wins, `60/60` timer losses). We **infer** from Turing's documented pipe architecture that heavy `SHFL.IDX` issue contends with `LDS`/`STS`/`LDSM` on the shared MIO pipe (not directly confirmed via hardware `ncu` MIO stall counters, §9).
2. **Zero-Shuffle `4+2` `lop3.b32` K4V6 (`e40_k4v6_pack`, `168 B/kv` = `5.25 b/elem`):** Keeping 4-bit K (`68 B`) and elevating V to 6-bit asymmetric precision in contiguous 32-token tiled `4+2` bitplanes (`100 B/row`) unpacks purely on INT32/FP16 ALU pipes via chained `lop3.b32 (0xEA)` + `lop3.b32 (0xF8)` (`167` regs for `<1,4>`, `3` CTAs/SM, `0` spills). `e40_k4v6_pack` exceeds `cos >= 0.998` across all 4 synthetic stress distributions (`0.999680–0.999709` core, `0.998372` extreme 30x competing needles), wins **`58/60` latency timer checks vs. INT8** (`1.1436x` attn gm, `1.0913x` layer gm, `0` losses; NVML energy **`14/30` WIN, `16/30` TIE**), and physically allocates and executes all 32 distinct layers at **`256K`** in **`13.8596 GiB` PyTorch (`14,192.2 MiB`) / `14,788.2 / 15,360.0 MiB` NVML (`571.8 MiB` free)** with `output_finite = True` at both $M=1$ (`14.71 tok/s` live / `11.70 tok/s` sustained 32×1L) and $M=16$ (`124.91 tok/s` live / `104.85 tok/s` sustained; top-8 mass `57.71%–70.64%` at `256K`, Table 10).

| Variant (`E40` Stress Suite, `32K`, $M=4$) | B/kv (b/el) | Gaussian Cos | Sharp Needle Cos | Llama 16x Cos | Hard 30x Cos | Hard Softmax $L_1$ | `attn_256k` $M=16$ (ms) | `layer_256k` $M=1$ / $M=16$ (tok/s) | 32L 256K Fits T4? |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `e38_int8_kv` | 260 (8.125) | 0.999979 | 0.999976 | 0.999976 | 0.999945 | 0.00630 | 4.4438 | `10.40*` / `97.79*` | **NO** (`19.60 GiB`, `+4.60 GiB` OOM) |
| `e39_k4v4_g128` | 136 (4.250) | 0.995024 | 0.995381 | 0.995565 | 0.993967 | 0.04476 | 3.7326 | `13.16` / `113.39` | **YES** (`11.85 GiB`) |
| `e40_lm4_g32` (`SHFL` LUT) | 144 (4.500) | 0.995628 | 0.995627 | 0.995821 | 0.994504 | 0.04753 | 4.5125 | `10.21` / `95.42` | **YES** (`12.35 GiB`) |
| **`e40_k4v6_pack` (`4+2` `lop3`)** | **168 (5.250)** | **0.999680** | **0.999690** | **0.999709** | **0.998372** | **0.04476** | **4.0298** | **`11.70` / `104.85`** | **YES (`13.85 GiB` / `14,788.2 MiB` NVML)** |
| `ablation_norot_k4v6` | 168 (5.250) | 0.999684 | 0.999687 | 0.999700 | 0.993558 | 0.09943 | — | — | — |

*Table 10 (`E40` receipt): `e40_k4v6_pack` vs. `e40_lm4_g32` and `e38_int8_kv`. \*`e38_int8_kv` 256K throughput is 1L × 32 projection only (32L OOMs T4 by `+4.60 GiB`). As disclosed in §9, `E40`'s live `256K` proof used zero-initialized KV and chained `8 x 32` passes without resetting `x_in`, causing FP16 overflow at $M=1$ for `e39_k4v4_g128` and `e40_lm4_g32` (both fixed in `E41`).*

---

## 7. Sub-3-Bit Contiguous `2+1` Bitplane Kernels & Physical 32-Layer `512K` Residency (`E41`)

### 7.1 Consistent `512K` Memory Accounting (NVML vs. CUDA-Usable Pool & `embed_tokens` + `lm_head`)

At **`512K` (`L = 524,288`)**, every $\ge 4$-bit KV cache overflows a Tesla T4 even before accounting for token embeddings: FP16 KV needs `67.352 GiB` (`+52.35 GiB` OOM), `e38_int8_kv` needs `35.852 GiB` (`+20.85 GiB` OOM), `e40_k4v6_pack` needs `24.352 GiB` (`+9.35 GiB` OOM), and `e39_k4v4_g128` needs `20.352 GiB` (`+5.35 GiB` OOM).

**Primary Receipt-Bound Accounting Frame (NVML v1) & Reconciliation with Measured `14,912.7 MiB` `cudaMemGetInfo`:** All eight frozen receipts query NVML v1 (`nvmlDeviceGetMemoryInfo`, reporting `15,360.0 MiB` = `15.00 GiB` total GDDR6 after hardware ECC) together with `torch.cuda.memory_allocated()`; **`E41` itself logged NVML total `15,360.0 MiB` and did not call `cudaMemGetInfo` directly**. We therefore adopt **NVML v1 (`15,360.0 MiB` total)** as our single primary accounting frame and reconcile it explicitly against the **measured Tesla T4 driver `580.82.07` `cudaMemGetInfo` usable pool (`14,912.7 MiB` = `14.563 GiB` / `14.56 GiB`)**, recorded identically across all `6` readings in a separate same-driver Tesla T4 session (`E42`, a separate 1M-context 1-bit session outside the eight primary receipts in Tables 14–15, bundled as a companion receipt in `receipts/`; applying `14,912.7 MiB` to `E41`'s board is a same-GPU, same-driver inference):
- **NVML v1 Frame (Receipt-Bound Primary):** In `E41`'s live 32-layer `512K` residency proof, `e41_k2v3_pack` allocates `13.8596 GiB` (`14,192.2 MiB`) in PyTorch (`+7.7 MiB` above projected `13.852 GiB` = `14,184.6 MiB`) and uses **`14,786.2 MiB`** in NVML (`+594.0 MiB` above PyTorch-allocated; `+601.6 MiB` = **`0.588 GiB`** above projected weights+KV), leaving **`573.8 MiB` NVML headroom** (`15,360.0 - 14,786.2 = 573.8 MiB`). Likewise, `e41_k2v2_pack` allocates `11.8596 GiB` (`12,144.2 MiB`) in PyTorch and uses **`12,746.2 MiB`** in NVML (`+609.7 MiB` = **`0.595 GiB`** above projected `11.852 GiB`), leaving **`2,613.8 MiB` NVML headroom**.
- **CUDA-Usable Frame Reconciliation (`14,912.7 MiB`, Measured Separate Same-Driver T4 Session `E42`):** Across all `6` readings in the separate Tesla T4 driver `580.82.07` session (`E42`), `cudaMemGetInfo` reported `14,912.7 MiB` (`14.563 GiB` / `14.56 GiB`) — **`447.3 MiB`** below NVML's `15,360.0 MiB` (`15,360.0 - 14,912.7 = 447.3 MiB`) — because NVML v1 folds the GPU driver/firmware reservation (`447.3 MiB`) into `used_mib`, whereas `cudaMemGetInfo` excludes that reserve from `total`. Under active GPU load in that same-driver session, NVML free equaled `cudaMemGetInfo` free identically (`939.8 MiB` post-allocation and `709.8 MiB` mid/peak decode), empirically confirming that both frames share identical free headroom. Inside the `14,912.7 MiB` CUDA-addressable pool, `K2V3`'s `14,192.2 MiB` PyTorch allocation plus the non-driver CUDA/PyTorch context overhead (`14,786.2 - 14,192.2 - 447.3 = 146.7 MiB`) sums to **`14,338.9 MiB`** (`14,192.2 + 146.7 = 14,338.9 MiB`), yielding the **identical `573.8 MiB` headroom** (`14,912.7 - 14,338.9 = 573.8 MiB`). One must never subtract NVML `used_mib` (`14,786.2 MiB`, which already includes the `447.3 MiB` driver reserve) from `cudaMemGetInfo` `total` (`14,912.7 MiB`, which already excludes it), as doing so double-counts the driver reserve.
- **Exact `512K` Transformer-Only KV Byte Budgets:** At `512K` (`32 × 8 × 524,288 = 128 MiB` per `1 B/kv`), subtracting `3.352 GiB` of 32L W4A16 transformer weights and `0.588 GiB` (`601.6 MiB`) of measured NVML overhead leaves **`11.060 GiB` (`~88.5 B/kv`)** against the `15.00 GiB` NVML ceiling (or **`10.624 GiB` / `~85.0 B/kv`** under a conservative worst-case bound charging the entire `0.588 GiB` overhead against the `14.56 GiB` [`14.563 GiB`] usable ceiling without subtracting the `447.3 MiB` driver reserve, leaving `~1 B/kv` margin above `84 B/kv` `K2V3`). Both budgets accommodate `84 B/kv` — and crucially, `84 B/kv` does **not** uniquely force Keys to 2 bits: **`K3V2` (`50 B` K + `34 B` V) also costs exactly `84 B/kv`** and achieved lower KL and `16/16` MMSE window wins vs. `K2V3` on `Qwen2.5-1.5B` (§4.2). Implementing a symmetric `2+1`-bitplane `K3V2` Turing kernel is therefore a high-priority follow-up.

**Critical Disclosure — Llama-3-8B `embed_tokens` & `lm_head` (`2,004.0 MiB` FP16):** Untied Llama-3-8B `embed_tokens` and `lm_head` matrices (`128,256 × 4,096 × 2 B` each) require **`1,002.0 MiB` each (`2,004.0 MiB` total)** in FP16, or **`258.3 MiB` each (`516.7 MiB` total)** in W4 (`g=128`). Because `e41_k2v3_pack`'s live 32L `512K` allocation leaves **`573.8 MiB` NVML headroom**, **untied FP16 `embed_tokens` + `lm_head` (`2,004.0 MiB`) do NOT fit alongside `512K` `K2V3` on one T4**. End-to-end Llama-3-8B serving at `512K` therefore maps to three distinct regimes:
1. **Recommended for `84 B/kv` (`K2V3`/`K3V2`) — CPU-Offloaded `embed_tokens` + On-GPU W4 `lm_head` (`258.3 MiB`):** Embedding lookup is a single row gather per decode step with zero GPU compute cost; placing W4 `lm_head` (`258.3 MiB`) on-GPU leaves **`315.5 MiB`** of NVML headroom (`573.8 - 258.3 = 315.5 MiB`).
2. **Marginal / Untested Live — On-GPU W4 `embed_tokens` + W4 `lm_head` (`516.7 MiB`):** Arithmetically fits inside `573.8 MiB` NVML free with only **`57.1 MiB`** remaining (`573.8 - 516.7 = 57.1 MiB`) — a razor-thin margin vulnerable to PyTorch caching-allocator fragmentation (and infeasible if `cudaMemGetInfo` overhead did not overlap NVML's driver reserve). We explicitly classify this option as marginal and unverified live.
3. **Full On-GPU FP16 Embeddings (`68 B/kv` `e41_k2v2_pack`):** Using `12,746.2 MiB` NVML (`2,613.8 MiB` NVML free), `K2V2` accommodates **both untied FP16 `embed_tokens` + `lm_head` (`2,004.0 MiB`)** on-GPU with **`609.8 MiB`** remaining (`2,613.8 - 2,004.0 = 609.8 MiB`).

### 7.2 Contiguous `2+1` `lop3.b32` Microarchitecture

Odd-symmetric quantization removes both zero-point arrays (`kz`, `vz`) and three per-thread accumulators (`qsum`, `z0`, `z1`):
- **`e41_k2v3_pack` (`84 B/kv` = `2.625 b/elem`, `6.10x` vs. FP16):** 2-bit unbiased-IP K (`32 B` payload + `2 B` FP16 $s_K$ = `34 B`) + 3-bit MMSE V in a contiguous 32-token tiled **`2+1` bitplane layout** (`64` `uint4` lo2 + `32` `uint4` hi1 = `48 B` payload + `2 B` FP16 $s_V$ = `50 B`). `unpack_v3x8_shifted_lop3` executes pure ALU `lop3.b32 (0xEA)` + `lop3.b32 (0xF8)` + `hsub2`/`hfma2` with **zero `__byte_perm`** and 1 shift per 8 elements, dropping register usage to **`158` regs** (`<1,4>`, `16,640 B` SMEM, `3` CTAs/SM, `0` spills — fewer registers than `E36` INT8's `160` and `E40` K4V6's `167`).
- **`e41_k2v2_pack` (`68 B/kv` = `2.125 b/elem`, `7.53x` vs. FP16):** 2-bit unbiased-IP K (`34 B`) + 2-bit MMSE V (`34 B`), **`161` regs** (`<1,4>`, `3` CTAs/SM, `0` spills across all `65/65` kernels).

### 7.3 Controlled Single-Draw Kernel Stress Baseline (`E41` — Demoted from Headline Evidence)

Unlike `E43` and `E43b` (§4), `E41`'s 4-distribution `32K` stress suite is a **single-draw, head-0 (`16` query rows) synthetic kernel sanity check** — NOT proof of LLM quality. Crucially, `E41`'s `ablation_mmse_k2v3` used a **fixed-RMS scale** (`0.5 * Delta_2 * rms`, `fmt=5/6`) and simultaneously altered V scaling (confounding cosine), rather than true per-row MMSE $\langle k, u\rangle / \|u\|_2^2$ with fixed V (which we properly evaluated across 20 seeds in §4.4). We retain Table 11 transparently — including the `gaussian_uniform` softmax $L_1$ and max logit error columns that directly exhibit unbiased scaling's isotropic noise penalty inside `E41`'s own data.

| Variant (`E41` 1-Draw Synthetic Kernel Check, `32K`, $M=4$) | B/kv | Gauss. Cos | Gauss. $L_1$ | Gauss. Max Logit | Sharp Cos | Sharp $L_1$ | Llama 16x Cos | Llama 16x $L_1$ | Hard 30x Cos | Hard Max Logit | Hard $L_1$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `e40_k4v6_pack` (4b/6b) | 168 | 0.999680 | 0.008041 | 0.0577 | 0.999690 | 0.013027 | 0.999709 | 0.011274 | 0.998372 | 0.6544 | 0.044761 |
| `e39_k4v4_g128` (4b/4b) | 136 | 0.995024 | 0.008041 | 0.0577 | 0.995381 | 0.013027 | 0.995565 | 0.011274 | 0.993967 | 0.6544 | 0.044761 |
| `e41_k2v3_pack` (Unb K2 / MMSE V3) | 84 | 0.982065 | `0.029407` | `0.2067` | 0.982858 | 0.003770 | 0.983325 | 0.006137 | 0.981792 | `2.0461` | 0.042112 |
| `e41_k2v2_pack` (Unb K2 / MMSE V2) | 68 | 0.941057 | `0.029407` | `0.2067` | 0.943176 | 0.003770 | 0.944844 | 0.006137 | 0.943548 | `2.0461` | 0.042112 |
| `ablation_mmse_k2v3` (**fixed-RMS K2/V3**) | 84 | 0.982051 | **`0.027706`** | **`0.1882`** | 0.974807 | 0.338527 | 0.976319 | 0.275625 | 0.978910 | 3.3956 | 0.095809 |
| `ablation_minmax_k2v3` (MinMax) | 84 | 0.972563 | 0.044246 | 0.3183 | 0.973726 | 0.079674 | 0.974940 | 0.056577 | 0.969459 | 2.6489 | 0.061248 |
| `ablation_norot_k2v3` (No SignFWHT) | 84 | 0.980239 | 0.029400 | 0.1857 | 0.982667 | 0.003804 | 0.983370 | 0.015702 | 0.981174 | 7.7240 | 0.065187 |

*Table 11 (`E41` receipt): Single-draw synthetic kernel sanity check (demoted from headline quality evidence). On `gaussian_uniform`, `e41_k2v3_pack` is `1.0614x` worse than `ablation_mmse_k2v3` (fixed-RMS) in softmax $L_1$ (`0.029407` vs. `0.027706`) and max logit error (`0.2067` vs. `0.1882`), consistent with §3.3's $1/\rho = 1.0653$ isotropic crossover law. On perfectly aligned `k = c*q` needles, single-draw ratios vs. fixed-RMS are `89.80x` (`needle_sharp`) and `44.91x` (`llama_outlier_needle`), while `SignFWHT128` cuts hard-needle max logit error by `3.78x` (`7.7240 -> 2.0461`). Note that `e41_k2v3_pack`'s single-draw `0.042112` vs. `e39_k4v4`'s `0.044761` comes with `3.13x` worse max logit error (`2.0461` vs. `0.6544`) and lower cosine (`0.9818` vs. `0.9940`), and `k4_asym_uip` strictly beats `k2_uip` across all 20-seed alignments (§4.4).*

### 7.4 `120/120` Latency Sweep, Honest Energy Ties (`42/120`), & Physical 32-Layer `512K` Proof

Across `3` horizons (`128K`, `256K`, `512K`), `2` suites (`attn`, `layer`), `5` query counts ($M \in \{1..16\}$), `2` candidates (`e41_k2v3_pack`, `e41_k2v2_pack`), and `2` rivals (`e40_k4v6_pack`, `e39_k4v4_g128`), both `E41` kernels win all **`120/120` distinct candidate-vs-rival latency conditions** — verified on both host `wall_ms` and device `event_ms` timers (`240/240` timer checks, `0` ties, `0` losses; `e41_k2v2_pack` also beats `e41_k2v3_pack` on `30/30` conditions = `60/60` timer checks):
- `e41_k2v3_pack` vs. `e40_k4v6_pack`: `1.2168x` attn gm, `1.1687x` layer gm; vs. `e39_k4v4_g128`: `1.0862x` attn gm, `1.0701x` layer gm.
- `e41_k2v2_pack` vs. `e40_k4v6_pack`: `1.3596x` attn gm, `1.2632x` layer gm; vs. `e39_k4v4_g128`: `1.2136x` attn gm, `1.1566x` layer gm.

**Honest NVML Board Energy Disclosure:** Across those same `120` candidate-vs-rival conditions, raw NVML board energy (`mj_per_tok_32L`, `0.0 W` idle subtraction) records **`42/120` WIN, `78/120` TIE, `0` LOSS** (`e41_k2v3_pack` vs. `e40_k4v6_pack`: `7/30` WIN; **`e41_k2v3_pack` vs. `e39_k4v4_g128`: `2/30` WIN, `28/30` TIE**; `e41_k2v2_pack` vs. `e40_k4v6_pack`: `23/30` WIN; `e41_k2v2_pack` vs. `e39_k4v4_g128`: `10/30` WIN) due to NVML counter quantization over short `~0.32–0.36 s` blocks.

Table 12 reports complete `512K` (`L = 524,288`) sustained (`32 × 1L`) and physical 32-layer live-residency measurements, leading with **single-stream $M=1$** first (timed top-8 softmax mass `40.78%–57.26%` at `512K`). The live 32-layer proof fills all 32 distinct KV slabs with a uniform balanced pattern (`0x55AA55AA`) and distinct Xavier-scaled zero-mean W4 weights (`peak_vram_benchmark_gib = 13.731 GiB` during 1L benchmarking); it proves **physical allocation, VRAM residency, and numerical finiteness (`all_finite = True`)**, not end-to-end semantic generation at `512K`.

| `512K` (`L=524,288`) Arm | B/kv | 32L Total VRAM (Projected / NVML Used) | NVML Free (MiB) | Single-Stream $M=1$ 1L (ms) | Single-Stream $M=1$ 32×1L (tok/s) | Shared-KV $M=16$ 1L (ms) | Shared-KV $M=16$ 32×1L (tok/s) | Live 32L $M=1$ (ms / tok/s) | Live 32L $M=16$ (ms / tok/s) | Live `all_finite` |
|---|---:|---|---:|---:|---:|---:|---:|---|---|---|
| `e40_k4v6_pack` | 168 | `24.352 GiB` (OOM `+9.35 GiB`) | — | 4.4526 | 7.02* | 8.5843 | 58.25* | OOM | OOM | — |
| `e39_k4v4_g128` | 136 | `20.352 GiB` (OOM `+5.35 GiB`) | — | 3.9383 | 7.94* | 8.2871 | 60.33* | OOM | OOM | — |
| **`e41_k2v3_pack`** | **84** | **`13.852 GiB` / `14,786.2 MiB`** | **573.8** | **3.6471** | **8.57** | **7.6219** | **65.60** | **`106.97 ms` / `9.35 tok/s`** | **`220.72 ms` / `72.49 tok/s`** | **`True`** |
| **`e41_k2v2_pack`** | **68** | **`11.852 GiB` / `12,746.2 MiB`** | **2,613.8** | **3.2854** | **9.51** | **7.3307** | **68.21** | **`98.07 ms` / `10.20 tok/s`** | **`200.41 ms` / `79.84 tok/s`** | **`True`** |

*Table 12 (`E41` receipt): Complete `512K` (`L = 524,288`) full-layer sustained (`32 x 1L`) and physical 32-layer live-residency proof on ONE Tesla T4 (`15,360.0 MiB` NVML total; `output_rms = 0.4339 / 0.4336` K2V3; `0.3415 / 0.3414` K2V2). \*OOM arms timed on 1 layer only. Embed/LM-head (`2,004.0 MiB` FP16) excluded from 32L total; see §7.1 for full NVML and `cudaMemGetInfo` reconciliation.*

---

## 8. Single-T4 `32K -> 512K` Operating Envelope

Table 13 synthesizes the complete single-T4 **operating envelope** across `32K -> 512K` — explicitly labeled an operating envelope (not a Pareto frontier, and **not a single unified codepath**) because: (i) throughput rows originate from distinct physical T4 boards across `E37`–`E41` (§5.1), (ii) synthetic stress cosines are measured at `32K`, and (iii) **the real-LLM quality column comes from `E43b`'s PyTorch simulation (`<= 8K`, using `K - \mu_k` key centering and `s4r64` FP16 sink+recent windows for sub-3-bit arms), whereas the `E39`–`E41` CUDA kernels do NOT yet implement `K - \mu_k` or `s4r64`** (§9).

| Operating Point (Receipt) | Context $L$ | KV Format | Asymp. B/kv (b/el) | Comp. vs. FP16 | 32L Weights+KV GiB (% of `15.00 GiB`) | 32K Min Synth Cos | Real-LLM PPL / 100-NIAH (`<= 8K`, PyTorch sim§) | Single-Stream $M=1$ (proj. 32L: 1L×32 tok/s / mJ) | Shared-KV $M=16$ (proj. 32L: 1L×32 tok/s / mJ) | Physical 32L Live Proof (live 32L synthetic-residency) |
|---|---:|---|---:|---:|---:|---:|---|---|---|---|
| 1. `E37` Fused (`32K`, no RMSN) | 32,768 | INT8 (`g=128`) | 260 (8.125) | 1.97x | `5.383 GiB` (`35.89%`) | 0.999945† | — | `34.15` / `1966.9` | `344.66` / `192.1` | Projected (fits) |
| 2. `E38` Fused (`64K`, +2×RMSN) | 65,536 | INT8 (`g=128`) | 260 (8.125) | 1.97x | `7.415 GiB` (`49.43%`) | 0.999945† | — | `23.49` / `2836.7` | `231.59` / `287.8` | Projected (fits) |
| 3. `E39` K4V4 (`128K`, +2×RMSN) | 131,072 | Asym 4b/4b | 136 (4.250) | 3.76x | `7.602 GiB` (`50.68%`) | 0.993967 | `7.3875` / `100/100` (`K-\mu_k`, `s0r0`) | `23.12` / `2934.2` | `200.45` / `326.7` | Projected (fits) |
| 4. `E40` K4V6 (`256K`, +2×RMSN) | 262,144 | Asym 4b/6b (`4+2`) | 168 (5.250) | 3.05x | `13.852 GiB` (`92.35%`) | 0.998372 | `7.4178` / —‡ (`K-\mu_k`, `s0r0`) | `11.70` / `5984.1` | `104.85` / `675.4` | `14,788.2 MiB` (`14.71` / `124.91 tok/s`) |
| 5a. `E41` K2V3 (`512K`, +2×RMSN) | 524,288 | UIP 2b / MMSE 3b (`2+1`) | 84 (2.625) | 6.10x | `13.852 GiB` (`92.35%`) | 0.981792 | `7.5887` / `100/100` (`K-\mu_k`, `s4r64`) | `8.57` / `8331.2` | `65.60` / `1094.9` | `14,786.2 MiB` (`9.35` / `72.49 tok/s`, `True`) |
| 5b. `E41` K2V2 (`512K`, +2×RMSN) | 524,288 | UIP 2b / MMSE 2b | 68 (2.125) | 7.53x | `11.852 GiB` (`79.01%`) | 0.941057 | `7.6849` / `100/100` (`K-\mu_k`, `s4r64`) | `9.51` / `7621.2` | `68.21` / `991.1` | `12,746.2 MiB` (`10.20` / `79.84 tok/s`, `True`) |

*Table 13: Single-T4 (`15,360.0 MiB` NVML total, `70.0 W`) operating envelope (`32K`–`512K`). **§Critical Kernel-vs-Simulation Gap:** Throughput/VRAM columns benchmark our compiled `E37`–`E41` CUDA kernels (`s0r0`, uncentered keys), which do **NOT** yet implement per-head key centering (`K - \mu_k`) or the `s4r64` FP16 sink+recent window; the Real-LLM column reports `E43b` 16-window WikiText-2 PPL (FP16 `7.3322`) and 100-trial NIAH from PyTorch simulation WITH `K - \mu_k` (all rows) and `s4r64` (rows 5a–5b). Both features materially affect quality: in `E43` at `4K`, removing `s4r64` degrades `K2V3_uip` PPL from `15.28` to `20.01` (FP16 `14.42`; `K2V2_uip`: `15.20 -> 22.69`), and removing `K - \mu_k` collapses `K2V3_uip` `s4r64` to `2,570.98` PPL (`0/20` NIAH). †INT8 synthetic stress cosine (`0.999945`) from `E39`/`E40`. ‡`E40` K4V6 passed `20/20` NIAH in `E43` (`E43b` prioritized sub-3-bit/K3V2 arms for 100-trial NIAH). Note byte-iso `K3V2_uip` achieves `7.5049` PPL / `0.01808` KL / `100/100` NIAH in `E43b` and awaits a fused `sm_75` kernel.*

---

## 9. Threats to Validity, Limitations & Future Work

We enumerate every methodological boundary and unresolved limitation explicitly:

1. **Single Real-LLM Family & `<= 8K` Real-Accuracy Horizon:** Real-model evaluation (`E43`, `E43b`) currently covers a single 1.5B model family (`Qwen2.5-1.5B-Instruct`) up to `8K` context (WikiText-2 `1,792+256` and single-needle `4K`/`8K` passkey retrieval). Cross-family validation (e.g., Llama-3.2-3B without Qwen's Layer-0 `k_proj.bias`) and harder multi-needle / RULER tasks are in progress and NOT yet claimed.
2. **Kernel-vs-Simulation Feature Gap (`K - \mu_k` & `s4r64` Absent from `E39`–`E41` CUDA Kernels):** `E43` and `E43b` execute bit-exact PyTorch simulate-pack/unpack after FP16 prefill (`max_int_err = 0`, dual-KV vs. sequential `cos = 0.999998`, `KL = 1.45e-5`), NOT the compiled `E39`–`E41` PTX kernels directly. **Crucially, the `E39`–`E41` CUDA kernels do NOT yet implement either per-head key mean centering (`K - \mu_k`) or the `s4r64` FP16 sink+recent attention window.** These two features are essential to the quality numbers reported in Table 13: in `E43` at `4K`, omitting `s4r64` degrades `K2V3_uip` WikiText-2 PPL from `15.28` to `20.01` (FP16 `14.42`; `K2V2_uip`: `15.20 -> 22.69`), and omitting `K - \mu_k` collapses `K2V3_uip` `s4r64` on Qwen2.5 to `2,570.98` PPL (`0/20` NIAH). While adding a 68-token FP16 sink+recent pass (`0.013%` of `512K` tokens) and subtracting a `14–64 KiB` $\mu_k$ vector during key append has negligible asymptotic VRAM/bandwidth cost at `512K`, neither feature is yet benchmarked inside our `sm_75` kernels. Integrating `K - \mu_k` + `s4r64` into the CUDA kernels, verifying direct CUDA-vs-PyTorch parity on real KV caches, and building a fused `sm_75` **`K3V2`** kernel remain essential next steps.
3. **Synthetic 32-Layer Llama-3-8B Weights & Decode-Loop Omissions in `E36`–`E41`:** The `E36`–`E41` latency harness uses synthetic Llama-3-8B-shaped weights, omits **prefill**, **RoPE**, **KV cache append**, and **sampling**, and excludes untied **`embed_tokens` + `lm_head` (`2,004.0 MiB` FP16)** from the timed 32L memory allocation (requiring CPU `embed_tokens` + `258.3 MiB` W4 `lm_head` with `K2V3` at `512K`, or `K2V2` for full on-GPU FP16 embeddings, §7.1). `E36`–`E37` also omitted RMSNorm (`E38`–`E41` include both RMSNorms).
4. **Missing Head-to-Head External Baselines on T4:** Our kernel benchmarks compare against PyTorch SDPA and prior internal Turing stages (`E35`–`E40`), not yet against **FlashInfer** (which explicitly supports `sm_75`/T4), **FlashDecoding**, **llama.cpp**, **KIVI**, **KVQuant**, **TurboQuant**, or **RaBitQCache** at matched total bytes including scales and FP16 windows.
5. **Live 32-Layer Proof Constant/Zero KV Patterns & Unexplained `6.7%–20.6%` Timing Delta:** `E40`'s live `256K` proof used zero-initialized KV slabs and chained `8 × 32 = 256` layers without resetting `x_in` (causing FP16 overflow at $M=1$ for `e39_k4v4_g128` and `e40_lm4_g32`, while `e40_k4v6_pack` stayed finite). `E41` fixed both bugs (`all_finite = True`), but still filled all 32 `512K` KV slabs with a constant balanced bit pattern (`0x55AA55AA`). In both `E40` and `E41`, live 32L bursts ran **`6.7%–20.6%` faster** than `32 ×` sustained single-layer wall time; because NVML clocks and power were not logged inside `run_live_*_proof`, this delta is unattributed and all headline comparisons rely strictly on sustained `32 × 1L` timings.
6. **Short Timed Blocks, Within-Session Bootstrap, & Rule Evolution:** Sustained blocks lasted `~0.32–0.36 s` (`6` paired blocks from `3` seeds on `1` T4 board per run), capturing within-session drift rather than inter-board T4 variance (`~20%`) or multi-minute thermal steady state. The statistical gate tightened between `E36` (Student-$t$) and `E37`–`E41` (10k bootstrap). While `1,455/1,455` paired trials passed `<= 2.0%` wall-vs-event gap, `9/2,910` individual sub-blocks (`6` `E39`, `1` `E40`, `2` `E41`) briefly exceeded `2.0%` (up to `3.64%`) due to cloud VM host scheduling jitter.
7. **Inferred Microarchitectural Causes:** Turing `SHFL.IDX` MIO-pipe contention in `E40` is inferred from documented `sm_75` pipe structure and observed `0.9833x` slowdown rather than measured via Nsight Compute (`ncu`) stall counters, and `E38` RMSNorm parity at $M=16$, `32K` occurred despite a clock rise (`587.2 -> 594.2 MHz`).
8. **Fixed Sign Pattern, Energy Quantization, Single-GPU PCIe Gen3, & Self-Seal Scope:** `SignFWHT128` uses one fixed Rademacher mask rather than per-vector fresh random rotations (EDEN/RaBitQ), and our `top_middle_logit_ratio_mean` check inspects only top middle keys (`|logit| > 1`), not background keys (§3.2). NVML `total_energy_counter` quantization over `~0.32 s` blocks turned `78/120` `E41` energy cells into `TIE`s (`0.0 W` idle subtraction, no wall-plug meter). All experiments ran on single cloud-hosted PCIe Gen3 Tesla T4 GPUs. Finally, each receipt's canonical `receipt_sha256` proves post-hoc file integrity and exact source binding, not hardware TPM/TEE execution attestation.

---

## 10. Cryptographic Artifact Registry, Availability & Automated Fact-Checking

Quantitative tables and selected headline prose assertions in this manuscript are bound to eight frozen primary live-Tesla-T4 JSON receipts (`E36`–`E41`, `E43`, `E43b`) plus the companion `E42` `cudaMemGetInfo` receipt, all shipped unmodified in `receipts/` and audited offline by our stdlib-only verifier `scripts/verify_paper_claims_v4.py`.

### 10.1 Frozen 8-Receipt Audit Registry

| Exp | Frozen Receipt Filename | UTC Timestamp / Window (2026-12-25) | Outcome Summary | `ptxas` Kernels (Spills) | Neg. Ctrls | Scope (Blocks / Eval) | Max Trial Gap (%) | Idle Sub. (W) |
|---|---|---|---|---:|---|---|---:|---:|
| `E36` | `e36_validated_vs_e35_and_fp16_32k_receipt.json` | `13:49:47Z..13:55:03Z` | `60/60` WIN (`32K` attn/layer) | `13` (`0`) | `45/45` rej. | `240` timed blocks | `0.3122%` | `0.0` |
| `E37` | `e37_fused_swiglu_qkv_vs_e36_32k_receipt.json` | `15:40:05Z..15:45:02Z` | `90/90` WIN (`32K` W4A16) | `26` (`0`) | `60/60` rej. | `240` timed blocks | `0.3547%` | `0.0` |
| `E38` | `e38_fused_rmsnorm_e37_and_64k_receipt.json` | `16:55:01Z..17:00:06Z` | `30/30` TIE vs. E37 (`64K`) | `39` (`0`) | `75/75` rej. | `270` timed blocks | `0.5740%` | `0.0` |
| `E39` | `e39_fwht_int4_kv_and_128k_t4_receipt.json` | `17:20:18Z..17:27:18Z` | `58/60` lat WIN vs. INT8 (`128K`) | `46` (`0`) | `90/90` rej. | `720` timed blocks | `1.8401%` | `0.0` |
| `E40` | `e40_optimal_kv_and_256k_t4_receipt.json` | `18:01:16Z..18:09:08Z` | `58/60` lat WIN (`256K` live) | `61` (`0`) | `90/90` rej. | `720` timed blocks | `1.0882%` | `0.0` |
| `E41` | `e41_sub3bit_kv_and_512k_t4_receipt.json` | `18:44:36Z..18:52:45Z` | `120/120` lat WIN (`512K` live) | `65` (`0`) | `90/90` rej. | `720` timed blocks | `1.6642%` | `0.0` |
| `E43` | `e43_real_llm_kv_validation_t4_receipt.json` | `19:54:36Z` (`482.2 s`) | `25`-arm Qwen2.5 + L0 bias fix | PyTorch (`0` PTX) | `2/2` expl., `0/20` | `28L` diag, `2K`/`4K`, `20` NIAH | `—` | `0.0` |
| `E43b` | `e43b_real_llm_ablation_ci_t4_receipt.json` | `20:16:20Z` (`586.0 s`) | `18`-arm CIs, `100` NIAH, `20`-seed | PyTorch (`0` PTX) | `1/1` expl., `0/100` | `4,096` tok PPL, `100` NIAH, `20`s | `—` | `0.0` |

*Table 14: Execution and audit metadata across all eight frozen live-T4 receipts (`2,910` kernel timed blocks, `450/450` kernel negative controls rejected, `0` PTX register spills, `0.0 W` idle-power subtraction, all real-LLM negative controls exploded / `0%` NIAH).*

### 10.2 Exact SHA-256 Provenance Hashes (22 Historical Capture Digests)

| Exp | `receipt_sha256` (Canonical Compact Sorted Self-Seal) | `script_sha256` | `cuda_source_sha256` |
|---|---|---|---|
| `E36` | `79d648061361d4a3f9891f9606065961a8fedf7f94a4aa541c99b36c46df258a` | `ae8772bac77cddaddad244ed0a80555df37cff6ca34a0ea6c6a769153c415068` | `ec5288c42f25fa4ff56eebb00fed6a1c9e506328ae6618cbce64c3c24413f264` |
| `E37` | `ea5d48e21ad84dbc15c16468c49bc2981bb927416897be4456546d4fddf2ac1f` | `90324c85561122aea5ecc0c8cb4d1d991f8a299c88871a0c190f58ee659c15c9` | `0248c5fdc2561573ceeb86b5098730f51a19b106a38d637adf467f63af0c86e7` |
| `E38` | `af9b8ab0533fa2403c7e84491df0254939d22a5c95dee5683fb8d56e22a52856` | `cde3a09b1100c45978eeb48de1c7809060fbf5d620004f1b706795b0fc270d41` | `069948c2fd47d6c6a0e2e5de1a24cf397df33113b887ac12bf57b79bcf94ff8a` |
| `E39` | `7de4ddff99f030c10e3f2437c6145578c8d796b713d925555449c466832b7b6d` | `f6f73b1a1861d5630d29a7a3063fcb0c2c49556804edf1781a140d467c0510d4` | `7401224cb790b7c2a3ccf24d8c9e21eec81ec18a1826f9a24b391a3d897674b5` |
| `E40` | `7978057630fc16973a46d4a056ae74d14ef49ce6115e4064184d7d100474d464` | `0464b280dc4e1e43c3a4f23be449cb719c8e02a9ec99f41d68dc7f17c706aa51` | `c5245df9fc7c2c935dd647ac8ad6c8530ed6a84774d543cd52d148957abaadbd` |
| `E41` | `a24b63e6d0f3813c8b230c251c70385a8989f5afe4be79829de84f583f5b4906` | `a193d0bcaf1427f0fa77a38af33a941dffbf8e835a040de293e1518980c3a38c` | `1bb99856d47366932f99893f99d8fd9dc3c81caa916a2403faf89f3ff8d35db6` |
| `E43` | `c6ee7824975be9135f47d41434f2475684741260adffc0311f97a8a4696b555d` | `5ecbb8abd68c369c8fec0886cffefbe52e6a37300215939da629a3ca3b3a72fb` | `—` |
| `E43b` | `0016c4554c24cc83eee3297eaa8b5d04a11dc4aa75f8aefbe918583aaa003a36` | `4ac6b73da3e13bae6873eff236ad75b9d8f85e6f58be58136df7f98a11dc1893` | `—` |

*Table 15: Exact SHA-256 digests of the original frozen live-capture receipts and scripts (`22` cryptographic hashes total), independently recomputed and verified offline by `scripts/verify_paper_claims_v4.py` against the unmodified receipts shipped in `receipts/` (see §10.3).*

### 10.3 Automated Fact-Checking Scope & Public Artifact Availability

- **Public Archival Bundle & Offline Receipt Verification:** All eight primary frozen live-Tesla-T4 JSON receipts (`E36`–`E41`, `E43`, `E43b`) plus the companion `E42` `cudaMemGetInfo` receipt (`e42_1bit_unbiased_1m_t4_receipt.json`, confirming `6/6` identical `14,912.7 MiB` readings on driver `580.82.07`) ship unmodified in [`receipts/`](receipts/) (indexed in [`receipts/MANIFEST.json`](receipts/MANIFEST.json) and sealed in [`SHA256SUMS`](SHA256SUMS)) with their original canonical SHA-256 self-seals (the eight primary seals match Table 15 bit-for-bit; the companion `E42` seal is recorded in `receipts/MANIFEST.json`). Anyone can run `python3 -B scripts/verify_paper_claims_v4.py` (or `python3 -B -O scripts/verify_paper_claims_v4.py`) 100% offline directly against `receipts/` (if any required receipt is missing, the verifier fails closed with exit code `2`). The standalone verifier `verify_paper_claims_v4.py` contains only generic PII/IP/path/secret hygiene patterns by default and also accepts an optional external `--denylist-file` flag for custom pre-release scans. Raw CUDA kernel and capture harness source files are not bundled in this archival package; their historical capture digests are recorded in Table 15.
- **Exact Scope of `verify_paper_claims_v4.py` (Honest Coverage Statement):** Running `python3 -B -O scripts/verify_paper_claims_v4.py` against `receipts/` verifies:
  1. **Receipt Self-Seals & Invariants:** All `8/8` primary canonical `receipt_sha256` digests (`E36`–`E41`, `E43`, `E43b`) plus the companion `E42` canonical `receipt_sha256` and `6/6` `14,912.7 MiB` `cudaMemGetInfo` readings (`9/9` receipts total), `0` PTX register spills across `65/65` kernels, `450/450` kernel negative controls, `<= 2.0%` paired trial timing gaps, and `E43`/`E43b` pack/unpack exactness (`max_int_err == 0`).
  2. **All 15 Markdown Tables (Numeric Data & Checked Verdict/Flag Columns):** Structured verification of **numeric data cells and checked verdict/flag columns across Tables 1–15** — including Table 1's exact $1/\rho$ / $1/\rho^2$ / $1/\rho^4$ analytical & measured ratios, Tables 2–5's real-LLM metrics and CIs, **Table 6's hardware parameters** (`40` SMs, `16,640–16,896 B/CTA`, `15,360.0 MiB` NVML / `14,912.7 MiB` separate-session driver `580.82.07` `cudaMemGetInfo` reading, `70.0 W`, per-seed SM clock range `301.8–1,588.9 MHz`), Tables 7–13's kernel latencies, OOM deltas, live-proof values, real-LLM columns, and Table 10's `YES`/`NO` fit verdicts, **Table 14's audit/outcome counts and `WIN`/`TIE` verdict labels** (`60/60`, `90/90`, `30/30`, `58/60`, `120/120`, kernel/spill/control/block/gap counts), and Table 15's `22` SHA-256 digests. Table labels, column headers, row descriptions, and date strings are **not** value-checked.
  3. **Selected Headline Prose Assertions:** Targeted section-level verification of **selected headline prose assertions in the Abstract and Sections 1, 3, 4, 6, and 7–9 (enumerated in `verify_paper_claims_v4.py`)** — including selected `E43b` paired p-values, window/token bootstrap CIs, window win counts, KL CIs, constant-capture percentages, `1/\rho` isotropic crossover ratios, `E43` Layer-0 bias/kurtosis/invariance figures, §7.1 NVML & CUDA-usable VRAM accounting equations (`14,912.7 MiB`, `447.3 MiB`, `146.7 MiB`, `14,338.9 MiB`, `573.8 MiB`, `315.5 MiB`, `57.1 MiB`, `609.8 MiB`, `88.5`/`85.0 B/kv`), `E43` `4K` `s4r64` impact (`15.28 -> 20.01`, `15.20 -> 22.69`), and `E36`–`E41` aggregate speedups and latency/energy win/tie counts — plus automated in-memory negative mutation self-tests confirming fail-closed detection.
  4. **Explicit Non-Coverage Boundary:** Unenumerated restated values (including restatements in §2.4) and general narrative prose outside the enumerated assertions in `verify_paper_claims_v4.py`, as well as table labels/headers/dates, bibliographic metadata, and qualitative prose descriptions, are **not** automatically verified.

---

## References

- Ashkboos, S., Mohtashami, A., Croci, M. L., Li, B., Cameron, P., Jaggi, M., Alistarh, D., Hoefler, T., & Hensman, J. (2024). *QuaRot: Outlier-Free 4-Bit Inference in Rotated LLMs*. NeurIPS 2024 (`arXiv:2404.00456`).
- Dao, T. (2024). *FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning*. ICLR 2024 (`arXiv:2307.08691`).
- Dao, T., Haziza, D., Massa, F., & Sizov, G. (2023). *Flash-Decoding for Long-Context Inference*. Stanford CRFM / PyTorch Technical Blog.
- Gao, J., & Long, C. (2024). *RaBitQ: Quantizing High-Dimensional Vectors with a Theoretical Error Bound for Approximate Nearest Neighbor Search*. ACM SIGMOD 2024 (`arXiv:2405.12497`).
- Gerganov, G., et al. (2023–2025). *llama.cpp: Inference of LLaMA and Transformer Models in Pure C/C++*. Open-source software.
- Grattafiori, A., et al. (2024). *The Llama 3 Herd of Models*. `arXiv:2407.21783`.
- Hooper, C., Kim, S., Mohammadzadeh, H., Mahoney, M. W., Shao, Y. S., Keutzer, K., & Gholami, A. (2024). *KVQuant: Towards 10 Million Context Length LLM Inference with KV Cache Quantization*. NeurIPS 2024 (`arXiv:2401.18079`).
- Li, W., Dong, J., Zhang, H., Shi, W., Lu, W., & Du, X. (2026). *RaBitQCache: Rotated Binary Quantization for KVCache in Long Context LLM Inference*. ICML 2026 (`arXiv:2606.31519`).
- Liu, Z., Yuan, J., Jin, H., Zhong, S., Xu, Z., Braverman, V., Chen, B., & Hu, X. (2024). *KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache*. ICML 2024 (`arXiv:2402.02750`).
- Liu, Z., Zhao, C., Fedorov, I., Soran, B., Choudhary, D., Krishnamoorthi, R., Chandra, V., Tian, Y., & Blankevoort, T. (2025). *SpinQuant: LLM Quantization with Learned Rotations*. ICLR 2025 (`arXiv:2405.16406`).
- Qwen Team. (2024). *Qwen2.5 Technical Report*. `arXiv:2412.15115`.
- Vargaftik, S., Ben Basat, R., Portnoy, A., Mendelson, G., Ben-Itzhak, Y., & Mitzenmacher, M. (2021). *DRIVE: One-Bit Distributed Mean Estimation*. NeurIPS 2021 (`arXiv:2105.08339`).
- Vargaftik, S., Ben Basat, R., Portnoy, A., Mendelson, G., Ben-Itzhak, Y., & Mitzenmacher, M. (2022). *EDEN: Communication-Efficient and Robust Distributed Mean Estimation for Federated Learning*. ICML 2022 (`arXiv:2108.08842`).
- Xiao, G., Tian, Y., Chen, B., Han, S., & Lewis, M. (2024). *Efficient Streaming Language Models with Attention Sinks*. ICLR 2024 (`arXiv:2309.17453`).
- Ye, Z., Chen, L., Lai, R., Lin, W., Zhang, Y., Wang, S., Chen, T., Kasikci, B., Grover, V., Krishnamurthy, A., & Ceze, L. (2025). *FlashInfer: Efficient and Customizable Attention Engine for LLM Inference Serving*. MLSys 2025 (`arXiv:2501.01005`).
- Zandieh, A., Daliri, M., & Han, I. (2025). *QJL: 1-Bit Quantized JL Transform for KV Cache Quantization with Zero Overhead*. AAAI 2025 (`arXiv:2406.03482`).
- Zandieh, A., Daliri, M., Hadian, M., & Mirrokni, V. (2025). *TurboQuant: Online Vector Quantization with Near-Optimal Distortion Rate*. `arXiv:2504.19874`.
