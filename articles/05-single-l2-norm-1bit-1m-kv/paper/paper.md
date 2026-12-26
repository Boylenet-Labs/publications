# Single-L2-Norm 1-Bit and Asymmetric Sub-3-Bit KV-Cache Compression on Turing SM75: Eliminating the Division Singularity Across 1M-Token Residency and Real LLMs

**Author:** Matthew Boyle, Boylenet Labs  
**Date:** December 25, 2026 · **Version:** `1.0.0` · **License:** Apache-2.0  
**Hardware:** Single 70 W NVIDIA Tesla T4 (`sm_75`, 40 SMs, `15,360.0 MiB` / `15.0 GiB` NVML GDDR6, `320.0 GB/s` peak bandwidth; `14,912.7 MiB` / `14.56 GiB` `cudaMemGetInfo` usable pool on driver `580.82.07`, `nvcc` 13.0)  
**Provenance:** `11` verbatim self-sealed live-Tesla-T4 JSON receipts (`E42`, `E43`, `E43b`, `E44`, `E45`, `E46`, `E47`, `E48`, `E49`, `E49b`, `E50`) indexed in [`../MANIFEST.json`](../MANIFEST.json) and verified offline by [`../scripts/verify_paper_claims_v1.py`](../scripts/verify_paper_claims_v1.py). LaTeX source: [`main.tex`](main.tex) + [`references.bib`](references.bib).

---

## Abstract

Long-context autoregressive decoding on legacy 16 GiB NVIDIA Turing (`sm_75`, 70 W Tesla T4; `15,360.0 MiB` NVML / `14,912.7 MiB` `cudaMemGetInfo` usable GDDR6 on driver `580.82.07`) requires compressing a `64.0 GiB` (`512K`) to `128.0 GiB` (`1M`) FP16 key-value (KV) cache into `< 11 GiB` while preserving attention fidelity and zero register spills. Extending our prior Turing `512K` study (Boylenet Labs Publication #4), we synthesize an 11-receipt live-Tesla-T4 experimental campaign (`E42`–`E50`) across four real large language models (`Qwen2.5-1.5B-Instruct`, `Qwen2.5-3B-Instruct`, `Llama-3.2-3B-Instruct`, and `Llama-3.2-1B-Instruct`) and compiled zero-spill `sm_75` CUDA kernels.

1. **2×2 Architectural Factorial (`E43`–`E46`):** Key mean-centering (`K - \mu_k`) eliminates Layer-0 `k_proj.bias` catastrophe (`Qwen2.5-1.5B` norm `821.164`, `41.72x` inflation; 4K logit KL cut `85.46x`–`377.10x`; `Qwen2.5-3B` `87.84x`–`137.69x`), asymmetric 3-bit-key / 2-bit-value (`K3V2`) strictly outperforms byte-isomorphic `K2V3` across all four models (`1.54x`–`3.14x` lower UIP logit KL, `2.34x`–`3.29x` lower MMSE KL), and naive 1-bit unbiased inner-product scaling ($s_{\mathrm{uip\_raw}} = \|x\|_2^2 / \|x\|_1$) suffers a severe collapse on $D=64$ `Llama-3.2-1B` (WikiText-2 PPL `115.965` in `E46` / `115.754` in `E48` vs. MMSE `19.579` / `19.583`).
2. **Compiled `sm_75` `K3V2` (`84 B/kv`) `512K` Double Victory (`E47`):** Compiling `K3V2` into `sm_75` PTX achieves `50/50` PTXAS and `40/40` runtime zero-spill kernels, `+1.55%`–`+5.45%` faster latency across `16/16` paired ABBA conditions (`32K`–`512K`; post-`62 C` burn-in, `63–81 C` matched within `<= 1 C` per pair), `3.72x` (`s0r0`) and `4.37x` (`s4r64`) lower Softmax KL across `40/40` real `Qwen2.5-1.5B` 4K layer-window states (exact K3/V2 integer packing with `0` bit errors; aggregate kernel-vs-dequantized FP32 `cos = 1.0000000`, `max_abs_err` `7.83e-5` to `1.27e-3`), and live 32-layer `512K` **full-layer transformer decode** (attention + W4 projections) over synthetic residency in `14,784.2 / 15,360.0 MiB` NVML (`7.80 tok/s` $M=1$, `69.33 tok/s` shared-prefix / speculative-tree $M=16$ reading one single shared `10.5 GiB` KV cache, not `16` independent sequences; projected 32L (1 layer × 32): `8.11` / `69.57 tok/s`; untied `2,004.0 MiB` FP16 embeddings excluded).
3. **Closed-Form $\sigma_\perp$ Phase-Transition Law, AM-GM Shrinkage, and Single-L2-Norm `s_cn` (`E48`–`E49b`):** We derive and validate $\sigma_\perp = \sqrt{\pi/2 - 1} \cdot q_{\mathrm{rms}} \cdot k_{\mathrm{mc,rms}}$ (`97.50%`–`99.37%` empirical match across three models in `E48`), falsify naive deterministic-constant scaling ($s_{\mathrm{uip\_det}} = (\pi/2) s_{\mathrm{l2}}$, which worsens `Llama-3.2-1B` PPL to `120.145`), and prove that Single-L2-Norm scaling $s_{\mathrm{cn}}(\gamma) = \gamma\sqrt{\pi/2}\,\|k_{\mathrm{mc}}\|_2 / \sqrt{D}$ is second-order equivalent to AM-GM empirical-Bayes scaling $s_{\mathrm{eb50}}$ via exact first-order derivative cancellation at $\hat{\rho} = \rho$. Across `E49` and `E49b`, `s_cn` exhibits `0/252` discordant NIAH trials versus `s_eb50` across three $D=128$ models, follows a monotonic $\gamma^*(\sigma_\perp)$ law, and on `Qwen2.5-3B` lifts 1-bit NIAH `1.71x` with `eb50_g95` (`14/52 = 26.92% -> 24/52 = 46.15%`, exact McNemar `p = 0.00635`) and `1.57x` with measured `s_cn` (`cn_g90`: `22/52 = 42.31%`, exact McNemar `p = 0.0386`; `cn_g95` was not evaluated on `Qwen2.5-3B` NIAH/PPL in `E49`, only `E49` geometry), while on `Llama-3.2-3B` full $N=60$ NIAH is preserved within noise at $\gamma=0.95$ (`48/60` vs. `50/60`, `p = 0.6875`) alongside a `-0.431` PPL improvement.
4. **Compiled `sm_75` `1M`-Token `s_cn` CUDA Kernel & Real-LLM Rescue (`E50`):** Realizing `s_cn` on `E42`'s exact `36 B/kv` byte-iso layout (`19/19` zero-spill kernels) removes `104` SASS instructions (`-21.7%` K+V, `-31.0%` K-only) and eliminates both FP32 `RCP` divisions (`2 -> 0`), wins `29/30` K+V and `30/30` K-only paired ABBA pack blocks, suppresses adversarial 1-sparse scale blowup by `10.03x`, achieves `3.92x` faster like-for-like 32-layer `1M`-token **KV-attention decode** (32L W4 weights resident) than `E42` under shared-prefix / speculative-tree $M=16$ decoding reading one single shared `9.6637 GB` KV cache (`37.72 tok/s` live 32L synthetic residency in `13,880.2 / 15,360.0 MiB` NVML; projected 32L (1 layer × 32): `37.75 tok/s`; $M=1$: `4.74` live / `4.86 tok/s` projected; untied FP16 embeddings excluded vs. `E42`'s `532.31 MiB` W4 embeddings in `14,420.2 MiB` NVML), verifies minimum CUDA-vs-Python cosine `0.99999803` across all `64` real layers of `Qwen2.5-1.5B` and `Qwen2.5-3B`, and rescues end-to-end compiled-kernel 4K WikiText-2 PPL via $\gamma=0.90$ damping (`cn_g90`) by `-9.11` (`Qwen2.5-1.5B`: `23.4578 -> 14.3453`) and `-3.61` (`Qwen2.5-3B`: `15.3740 -> 11.7608`) across `8/8` windows each (`p < 0.0002`; undamped `cn_g100`: `-1.01` and `-0.22`, `5/8` wins each).

---

## 1. Introduction

Serving million-token contexts on widely deployed 16 GiB legacy GPUs such as the 70 W NVIDIA Tesla T4 (`sm_75`) is strictly memory-capacity and bandwidth bound. For a 32-layer Llama-3-8B grouped-query attention (GQA) geometry ($H_q = 32$, $H_{\mathrm{kv}} = 8$, $D = 128$), an uncompressed FP16 KV cache requires `512 B/kv`, consuming `64.0 GiB` at $L = 524,288$ (`512K`) and `128.0 GiB` at $L = 1,048,576$ (`1M`) — exceeding a single T4's `15,360.0 MiB` (`15.00 GiB`) NVML total by `4.3x`–`8.5x` (`4.4x`–`8.8x` relative to its `14,912.7 MiB` / `14.56 GiB` `cudaMemGetInfo` usable pool). Prior KV compression approaches combine outlier-aware quantization (KIVI, KVQuant), attention-sink preservation (StreamingLLM), fast fused attention tiling (FlashAttention-2), and random orthogonal or Walsh-Hadamard rotations paired with unbiased inner-product (UIP) estimators (EDEN, RaBitQ, QJL, TurboQuant, RaBitQCache).

In our companion Publication #4 (`E36`–`E41`, `E43`, `E43b`), we established zero-spill `sm_75` kernels up to `512K` (`K2V3` at `84 B/kv` and `K2V2` at `68 B/kv`), identified the Layer-0 `k_proj.bias` catastrophe on `Qwen2.5-1.5B-Instruct` and its exact softmax-invariant `K - \mu_k` cure, and exposed two open anomalies: (i) at `84 B/kv`, asymmetric `K3V2` nearly halved logit KL relative to `K2V3` in simulation, yet lacked a compiled zero-spill Turing kernel; and (ii) at 1-bit (`K1V1`, `36 B/kv`), standard $L_2$-optimal MMSE scaling collapsed needle-in-a-haystack (NIAH) retrieval to `0%`, whereas naive UIP scaling ($s_{\mathrm{uip\_raw}} = \|x\|_2^2 / \|x\|_1$) suffered severe perplexity degradation on `Qwen2.5-1.5B` (`14.095` vs. MMSE `12.497`).

This paper resolves both open problems mathematically and in compiled Turing silicon across an 11-receipt live-T4 campaign (`E42`–`E50`).

---

## 2. Background, Hardware Envelope, and Epistemic Protocol

All 11 receipts were executed live on a single NVIDIA Tesla T4 (`sm_75`, 40 SMs, `70 W` enforced power cap, `320.0 GB/s` peak GDDR6 bandwidth, CUDA driver `580.82.07`, `nvcc` 13.0). Across `6/6` `cudaMemGetInfo` readings in `E42` and re-confirmed in `E47` and `E50`, NVML reports `15,360.0 MiB` physical GDDR6 while CUDA exposes `14,912.7 MiB` usable memory after driver/ECC reservation (`447.3 MiB`). Every JSON receipt carries a canonical SHA-256 self-seal computed over sorted compact JSON excluding `receipt_sha256` via Python `json.dumps(..., sort_keys=True, separators=(",", ":"))` (default ASCII escaping, required to reproduce `E43`'s seal containing non-ASCII characters). Receipts `E42`–`E49b` record exact Python driver `script_sha256` digests (plus `cuda_source_sha256` for `E42` and `E47`), whereas `E50` recorded `script_sha256_source = "cuda_src_fallback"` (falling back to the embedded CUDA source digest `cuda_src_sha256` rather than hashing a separate Python driver script).

**Strict Reporting Discipline.** Throughout this archive we enforce four mandatory reporting separations:
- **Projected 32L (1 layer × 32) vs. Live 32L synthetic-residency:** Projected 32L throughput extrapolates from paired ABBA single-layer timings, whereas live 32L synthetic-residency throughput physically allocates all 32 distinct KV layers in GDDR6 and executes all 32 layers sequentially. Both are reported side-by-side and never conflated.
- **Shared-prefix / speculative-tree $M$ semantics:** $M$ denotes concurrent query tokens decoded per step ($M=1$ single-token decode; $M \in \{4, 8, 16\}$ in `E42` and $M=16$ in `E47`/`E50`) under **shared-prefix / speculative-tree decoding reading one single shared resident KV cache** — NOT $M$ independent sequences with separate KV caches (confirmed by identical `9.6637 GB` 32L cold-KV reads across `M=1,4,8,16` in `E42` and `M=1,16` in `E50`, and one single `10.5 GiB` 32L KV cache in `E47`).
- **KV-attention-only `1M` decode (`E42`, `E50`) vs. full-layer `512K` decode (`E47`):** `E42` (`2.82 / 9.62 tok/s`) and `E50` (`4.74 / 37.72 tok/s`) live 32L `1M` figures measure **32-layer KV-attention decode** (with 32L W4 weights resident in GDDR6; `E42` also records `2.38 tok/s` at $M=1$ when adding measured 32L W4-g128 GEMV projections), whereas `E47` live 32L `512K` (`7.80 / 69.33 tok/s`) measures **full 32-layer transformer decode** (attention + W4 projections). The `3.92x` `E50`-vs-`E42` speedup is like-for-like 32-layer KV-attention decode.
- **Embedding VRAM accounting:** Untied Llama-3-8B FP16 `embed_tokens` (`1,002.0 MiB`) + `lm_head` (`1,002.0 MiB`) = `2,004.0 MiB` would push `512K` and `1M` residency past the `14,912.7 MiB` usable ceiling. `E42` physically allocates W4-g128 embeddings (`532.31 MiB`) live in GDDR6, while `E47` and `E50` exclude embeddings from GPU residency (requiring W4 embeddings or CPU `embed_tokens` lookup at `8 KiB/step`). Real-LLM quality evaluations span `<= 8K` context; `512K` and `1M` residency runs execute compiled CUDA kernels over synthetic 32-layer KV tensors.

### Table 1: Hardware Envelope and 2×2 Real-LLM Factorial Models

| Model | Receipt(s) | Params | Layers | $H_q$ | $H_{\mathrm{kv}}$ | $D$ | Max `\|b_k\|_2` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Qwen2.5-1.5B-Instruct` | E42, E43/b, E47–E50 | 1,543,714,304 | 28 | 12 | 2 | 128 | 821.164 |
| `Qwen2.5-3B-Instruct` | E45, E49, E50 | 3,085,938,688 | 36 | 16 | 2 | 128 | 245.448 |
| `Llama-3.2-3B-Instruct` | E44, E48, E49/b | 3,212,749,824 | 28 | 24 | 8 | 128 | 0.000 |
| `Llama-3.2-1B-Instruct` | E46, E48 | 1,235,814,400 | 16 | 32 | 8 | 64 | 0.000 |

---

## 3. 1M-Token 1-Bit Residency Baseline (`E42`) and Multi-Model Real-LLM Factorial (`E43`–`E46`)

### 3.1 Live 32-Layer 1M-Token `K1V1` Residency and Noise Floor (`E42`)

`E42` demonstrates physical 32-layer `1,048,576`-token residency for Llama-3-8B GQA geometry (`32L × 8 H_kv × 1M`) on a single 16 GiB Tesla T4 using a zero-padding `36 B/kv` structure-of-arrays layout (`16 B` K sign bits `uint4` + `2 B` K FP16 scale + `16 B` V sign bits `uint4` + `2 B` V FP16 scale; `14.22x` compression vs. `512 B/kv` FP16). Across `20/20` PTXAS-audited kernels, `E42` achieves `0 B` register spills. Physically allocating all 32 cold 1M layers (`9,216.0 MiB` = `9.000 GiB` = `9.6637 GB`), a 32-layer 4K FP16 hot window (`512.0 MiB`), 32-layer W4-g128 linear weights (`3,536.51 MiB`), and W4-g128 `embed_tokens` + `lm_head` (`532.31 MiB`) occupies `14,420.2 / 15,360.0 MiB` NVML post-allocation (`939.8 MiB` free; `14,650.2 MiB` peak during decode, `709.8 MiB` free; zero host swap verified).

However, `E42`'s WMMA continuous-$Q$ **32-layer KV-attention decode** kernel achieves only `2.82 tok/s` at $M=1$ (`355.15 ms`; `2.38 tok/s` or `420.78 ms` when adding measured 32L W4-g128 GEMV projections of `65.63 ms`) and `9.62 tok/s` at shared-prefix / speculative-tree $M=16$ (`1,662.56 ms`; $M \in \{4, 8, 16\}$ read the exact same single shared `9.6637 GB` 32L KV cache, not $M$ independent sequences), and its real-LLM hybrid audit on `Qwen2.5-1.5B` (`8` WikiText-2 windows, `s4r256` hot window; `20`-trial 4K cold-tier NIAH with `s4r512`) exposes the 1-bit quality dilemma: MMSE `k1v1_l2` yields `10.3296` PPL (vs. FP16 `8.3287`) but `0/20` (`0.0%`) NIAH, whereas naive `k1v1_uip` lifts NIAH to `6/20` (`30.0%`) while degrading PPL to `12.0710` (`k1v1_const`: `7/20 = 35.0%`, PPL `12.3207`).

### Table 2: Live 32-Layer 1M-Token (`36 B/kv`) Synthetic Residency & 32-Layer KV-Attention Decode — `E42` vs. `E50`

*(Both `E42` and `E50` measure **32-layer KV-attention decode** with 32L W4 weights resident in GDDR6; $M=16$ denotes **shared-prefix / speculative-tree decoding reading one single shared resident `9.6637 GB` KV cache**, not `16` independent sequences; `E42` also records `2.38 tok/s` at $M=1$ when adding 32L W4 GEMV projections.)*

| Campaign / Kernel | PTXAS (Spills) | Emb. in VRAM | Post-Alloc NVML (MiB) | Peak NVML (MiB) | $M=1$ Live ms (tok/s) | $M=16$ Live ms (tok/s) | $M=16$ Proj 32L (tok/s) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| `E42` pure WMMA ($Q_{\text{FP16}}$) | 20 (0) | W4 (532.3 MiB) | 14,420.2 | 14,650.2 | 355.15 (2.82) | 1,662.56 (9.62) | — |
| `E42` pure POPC ($Q_{\text{1-bit}}$) | 20 (0) | W4 (532.3 MiB) | 14,420.2 | 14,650.2 | 247.64 (4.04) | 1,196.97 (13.37) | — |
| `E42` hybrid (+4K FP16) | 20 (0) | W4 (532.3 MiB) | 14,420.2 | 14,650.2 | 384.11 (2.60) | 1,910.13 (8.38) | — |
| `E50` `s_cn` MMA ($Q_{\text{FP16}}$) | 19 (0) | Excluded | 13,880.2 | 13,882.2 | 210.90 (4.74) | 424.23 (37.72) | 37.75 |

### 3.2 Key Mean-Centering, Sink+Recent Rescue, and `K3V2` Asymmetry (`E43`, `E43b`)

`E43` audits all 28 layers of `Qwen2.5-1.5B-Instruct` and uncovers a massive Layer-0 `k_proj.bias` ($L_2$ norm `821.164`, `99.959%` concentrated in low-frequency RoPE pairs `48`–`63`), inflating raw key norms `41.72x`. Subtracting per-head mean key vector $\mu_k$ (`14.0 KiB`/sequence) is softmax-invariant and collapses uncentered 4K catastrophe from PPL `4,402.41` (KL `5.8106`) to PPL `14.6149` (KL `0.0154`, `377.10x` KL reduction) on `e39_fwht_k4v4`, from PPL `4,190.33` (KL `5.7594`) to `14.7396` (KL `0.0166`, `346.61x` KL reduction) on `e40_fwht_k4v6`, and from PPL `2,570.98` (KL `5.2140`) to `15.2825` (KL `0.0458`, `113.86x` KL reduction) on `e41_fwht_k2v3_uip__s4r64`, while cutting single-step Suite A Softmax $L_1$ error `1.66x`–`1.81x`. Preserving 4 attention sinks and 64 recent FP16 tokens (`s4r64`) further cuts 4K `K2V3` UIP PPL from `20.0087` to `15.2825`.

In `E43b` (`16` non-overlapping WikiText-2 windows = `4,096` eval tokens, `10,000`-resample paired bootstrap CIs, plus `100` paired 4K/8K passkey NIAH trials/arm), shifting one bit from values to keys at the exact same `84 B/kv` budget (`K3V2` vs. `K2V3`) cuts logit KL `1.91x` under UIP (`0.03461 -> 0.01808`) and `2.34x` under MMSE (`0.06139 -> 0.02629`), winning `16/16` MMSE windows (`p < 0.0002`) while maintaining `100/100` NIAH.

### Table 3: `E43` and `E43b` `Qwen2.5-1.5B-Instruct` Real-LLM Audit

| Suite | Method | B/kv | PPL | $\Delta$NLL | Logit KL | NIAH |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| E43 4K | `fp16_ref` | 512 | 14.4199 | 0.00000 | 0.00000 | — |
| E43 4K | `raw_e39_fwht_k4v4__s0r0` (no $\mu_k$) | 136 | 4,402.4100 | — | 5.81057 | — |
| E43 4K | `e39_fwht_k4v4` (with $\mu_k$) | 136 | 14.6149 | — | 0.01541 | — |
| E43 4K | `raw_e41_fwht_k2v3_uip__s4r64` (no $\mu_k$) | 84 | 2,570.9800 | — | 5.21404 | — |
| E43 4K | `e41_fwht_k2v3_uip__s0r0` (with $\mu_k$) | 84 | 20.0087 | — | 0.32796 | — |
| E43 4K | `e41_fwht_k2v3_uip__s4r64` ($\mu_k$ + `s4r64`) | 84 | 15.2825 | — | 0.04579 | — |
| E43b 16w | `fp16_ref` | 512 | 7.3322 | 0.00000 | 0.00000 | 100/100 |
| E43b 16w | `e41_fwht_k3v2_l2__s4r64` | 84 | 7.5847 | 0.03386 | 0.02629 | 100/100 |
| E43b 16w | `e41_fwht_k3v2_uip__s4r64` | 84 | 7.5049 | 0.02327 | 0.01808 | 100/100 |
| E43b 16w | `e41_fwht_k2v3_l2__s4r64` | 84 | 7.8776 | 0.07174 | 0.06139 | 100/100 |
| E43b 16w | `e41_fwht_k2v3_uip__s4r64` | 84 | 7.5887 | 0.03437 | 0.03461 | 100/100 |
| E43b 16w | `e42_fwht_k1v1_l2__s4r64` | 36 | 12.4966 | 0.53317 | 0.51383 | 0/100 |
| E43b 16w | `e42_fwht_k1v1_uip__s4r64` | 36 | 14.0948 | 0.65353 | 0.63908 | 15/100 |

### 3.3 2×2 Architectural Factorial Across Four Real LLMs (`E44`–`E46`)

`E44` (`Llama-3.2-3B`, bias-free, $D=128$, $H_{\mathrm{kv}}=8$), `E45` (`Qwen2.5-3B`, biased Layer-0 norm `245.448`, $D=128$, $H_{\mathrm{kv}}=2$), and `E46` (`Llama-3.2-1B`, bias-free, $D=64$, $H_{\mathrm{kv}}=8$) run the identical 16-window WikiText-2 PPL and 60-trial 4K/8K passkey NIAH protocol:
1. **`K3V2` beats byte-iso `K2V3` across all four models:** Under `s4r64`, `K3V2` UIP cuts logit KL `1.91x` (`Qwen2.5-1.5B`), `1.54x` (`Llama-3.2-3B`), `1.63x` (`Qwen2.5-3B`), and `3.14x` (`Llama-3.2-1B`), and MMSE KL `2.34x`–`3.29x` (`s0r0` UIP KL cut `1.68x`–`4.94x`).
2. **Mean-centering generalizes beyond biased models:** On `Qwen2.5-3B` (`E45`), omitting `K - \mu_k` explodes 4-bit `s0r0` PPL from `6.5835` to `17.3986` (`87.84x` KL; `137.69x` under `s4r64`). Even on bias-free Llama models, RoPE keys exhibit non-zero mean norms (`14.4`–`14.8`), yielding `1.09x`–`1.53x` KL reductions.
3. **$D=128$ succeeds while $D=64$ collapses under 1-bit `uip_raw`:** On $D=128$ `Llama-3.2-3B` (`E44`), 1-bit `uip_raw` reaches `53/60` (`88.3%`) NIAH (vs. `0/60` MMSE) and improves PPL (`13.7281 -> 10.6148`, `15/16` windows). On $D=64$ `Llama-3.2-1B` (`E46`), `uip_raw` collapses WikiText-2 PPL to `115.9650` (vs. MMSE `19.5786`, `0/16` wins) with only `3/60` (`5.0%`) NIAH — and naive Gaussian constant `k1v1_l2_c` (`(\pi/2) s_l2`) collapses even worse to `120.3410`.

### Table 4: Complete 2×2 Architectural Factorial Across Four Real LLMs (`s4r64`, `E43b`/`E44`/`E45`/`E46`)

| Model ($D$, $H_{\mathrm{kv}}$) | FP16 PPL | K3V2 UIP PPL (KL) | K2V3 UIP PPL (KL) | K3V2/K2V3 KL Ratio | K1V1 L2 PPL (NIAH) | K1V1 UIP PPL (KL) | K1V1 UIP NIAH |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Qwen2.5-1.5B` (128, 2) | 7.3322 | 7.5049 (0.0181) | 7.5887 (0.0346) | 1.91x | 12.4966 (0/100) | 14.0948 (0.6391) | 15/100 (15.0%) |
| `Qwen2.5-3B` (128, 2) | 6.5397 | 6.6691 (0.0176) | 6.7057 (0.0287) | 1.63x | 11.5762 (0/60) | 10.0942 (0.4580) | 12/60 (20.0%) |
| `Llama-3.2-3B` (128, 8) | 8.7191 | 8.6728 (0.0156) | 8.8727 (0.0240) | 1.54x | 13.7281 (0/60) | 10.6148 (0.2509) | 53/60 (88.3%) |
| `Llama-3.2-1B` (64, 8) | 10.4436 | 10.6430 (0.0258) | 11.3325 (0.0811) | 3.14x | 19.5786 (0/60) | 115.9650 (2.3930) | 3/60 (5.0%) |

---

## 4. Compiled `sm_75` `K3V2` (`84 B/kv`) `512K` Double Victory (`E47`)

`E47` compiles `K3V2` (`48 B` K bits + `2 B` K scale + `32 B` V bits + `2 B` V scale = `84 B/kv`, `10.500 GiB` for 32 layers at `512K`) into Turing `sm_75` PTX with bit-planar `2+1` `lop3.b32` 3-bit key unpacking and 2-bit value unpacking inside our single-pass `mma.sync.aligned.m16n8k8` split-K attention kernel. All `50/50` PTXAS kernels report `0 B` stack and `0 B` spills, all `40/40` runtime-audited kernels report `local_bytes == 0`, and all `20/20` negative controls degrade as expected.

Because unpacking 3-bit keys hides cleanly inside QK tensor-core latency while unpacking 2-bit values relieves register pressure on the PV accumulator path, following an `18.83 s` burn-in to `62 C`, `K3V2` beats byte-iso `K2V3` across `16/16` paired ABBA conditions (`+1.55%` to `+5.45%` faster): across the 16 conditions, `temp_c_max` spanned `63–81 C` with each `K3V2`/`K2V3` pair matched within `<= 1 C` (`63/63 C` up to `81/80 C`), and we note transparently that `K3V2` ran at higher mean `sm_clock_mhz` than `K2V3` in `14/16` pairs under the `70 W` power cap. On live 32-layer `512K` **full-layer transformer decode** (attention + W4 projections) over synthetic residency (`3,440.25 MiB` 32L W4 weights + one single shared `10.5 GiB` KV cache; untied `2,004.0 MiB` FP16 embeddings excluded), `K3V2` occupies `14,784.19 / 15,360.0 MiB` NVML (`575.81 MiB` free) and runs at `7.80 tok/s` ($M=1$, `128.20 ms`) and `69.33 tok/s` at shared-prefix / speculative-tree $M=16$ (`230.77 ms`, reading one single shared `10.5 GiB` KV cache, not `16` independent sequences; projected 32L (1 layer × 32): `8.11` and `69.57 tok/s`). Because the sequential live-32L `K2V3` arm encountered `85 C` thermal throttling (`616.8 MHz`), our speed comparison rests strictly on the pair-matched `16/16` ABBA sweep.

### Table 5: `E47` Compiled `sm_75` `K3V2` vs. `K2V3` (`84 B/kv`) Paired ABBA Sweep (`63–81 C`) & Live 512K Full-Layer Residency

*(Post-`62 C` burn-in, `temp_c_max` `63–81 C` matched within `<= 1 C` per pair; `K3V2` higher mean `sm_clock_mhz` in `14/16` pairs under `70 W` cap. Live 32L `512K` measures **full 32-layer transformer decode**; $M=16$ denotes **shared-prefix / speculative-tree decoding reading one single shared `10.5 GiB` KV cache**, not `16` independent sequences.)*

| Regime | Context, $M$ | K3V2 med (ms) | K2V3 med (ms) | Speedup (95% CI) | K3V2 Proj 32L | Live 32L |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Attn | 32K, $M=1$ | 0.1746 | 0.1785 | 1.0227x [1.0222, 1.0233] | 179.02 tok/s | — |
| Attn | 32K, $M=16$ | 0.3788 | 0.3932 | 1.0379x [1.0376, 1.0384] | 1,319.79 tok/s | — |
| Attn | 128K, $M=1$ | 0.7167 | 0.7488 | 1.0448x [1.0429, 1.0560] | 43.60 tok/s | — |
| Attn | 128K, $M=16$ | 1.5153 | 1.5647 | 1.0326x [1.0314, 1.0642] | 329.96 tok/s | — |
| Attn | 256K, $M=1$ | 1.4769 | 1.5462 | 1.0470x [1.0461, 1.0472] | 21.16 tok/s | — |
| Attn | 256K, $M=16$ | 3.0747 | 3.1942 | 1.0389x [1.0359, 1.0632] | 162.62 tok/s | — |
| Attn | 512K, $M=1$ | 3.1292 | 3.2998 | 1.0545x [1.0543, 1.0553] | 9.99 tok/s | — |
| Attn | 512K, $M=16$ | 6.3121 | 6.5637 | 1.0399x [1.0385, 1.0652] | 79.21 tok/s | — |
| Layer | 32K, $M=1$ | 0.6817 | 0.6929 | 1.0165x [1.0153, 1.0181] | 45.84 tok/s | — |
| Layer | 32K, $M=16$ | 1.0662 | 1.1045 | 1.0359x [1.0324, 1.0371] | 468.94 tok/s | — |
| Layer | 128K, $M=1$ | 1.2574 | 1.2877 | 1.0241x [1.0231, 1.0255] | 24.85 tok/s | — |
| Layer | 128K, $M=16$ | 2.1690 | 2.2385 | 1.0320x [1.0177, 1.0336] | 230.52 tok/s | — |
| Layer | 256K, $M=1$ | 2.0898 | 2.1222 | 1.0155x [1.0148, 1.0171] | 14.95 tok/s | — |
| Layer | 256K, $M=16$ | 3.7663 | 3.8926 | 1.0335x [1.0252, 1.0347] | 132.76 tok/s | — |
| Layer | 512K, $M=1$ | 3.8523 | 3.9944 | 1.0369x [1.0250, 1.0377] | 8.11 tok/s | 7.80 tok/s |
| Layer | 512K, $M=16$ | 7.1869 | 7.4218 | 1.0327x [1.0306, 1.0622] | 69.57 tok/s | 69.33 tok/s |

### Table 6: `E47` Suite 3 Compiled-Kernel Quality on 40 Real `Qwen2.5-1.5B` 4K Layer-Window States

| Regime | Kernel | Logit RMSE | Softmax KL | Softmax $L_1$ | Out Cos | Out MSE | Kern-vs-Deq Cos |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `s0r0` | `e47_k3v2_pack` | 0.80935 | 0.12406 | 0.27755 | 0.95463 | 0.01942 | 1.0000000 |
| `s0r0` | `e41_k2v3_pack` | 1.52875 | 0.46129 | 0.52932 | 0.94329 | 0.02957 | 1.0000000 |
| `s0r0` | `e41_k2v2_pack` | 1.52875 | 0.46129 | 0.52932 | 0.92142 | 0.03716 | 1.0000000 |
| `s4r64` | `e47_k3v2_pack` | 0.65905 | 0.04169 | 0.14800 | 0.98894 | 0.01052 | 1.0000000 |
| `s4r64` | `e41_k2v3_pack` | 1.24805 | 0.18220 | 0.30773 | 0.98142 | 0.01333 | 1.0000000 |
| `s4r64` | `e41_k2v2_pack` | 1.24805 | 0.18220 | 0.30773 | 0.97757 | 0.01824 | 1.0000000 |

On real `Qwen2.5-1.5B` 4K states (`5` layers × `8` windows = `40` pairs), `e47_k3v2_pack` confirms exact K3/V2 integer packing (`0` bit errors, `max_abs_err = 0.0` in Suite 1 pack/unpack controls) and fused-attention parity (aggregate kernel-vs-dequantized FP32 `cos = 1.0000000`, `max_abs_err` `7.83e-5` to `1.27e-3` across all `10` layer-regime combinations), winning `40/40` pairs on both Softmax KL and logit RMSE while cutting KL `3.72x` (`s0r0`) and `4.37x` (`s4r64`).

---

## 5. Theory of 1-Bit Key Scaling: $\sigma_\perp$ Phase Transition, AM-GM Shrinkage, and Single-L2-Norm Equivalence (`E48`–`E49b`)

### 5.1 Closed-Form Orthogonal Logit-Noise Law and Falsification of Naive `uip_det` (`E48`)

For a rotated mean-centered key $x = R(k - \mu_k) \in \mathbb{R}^D$, 1-bit sign code $u = \mathrm{sign}(x) \in \{-1, +1\}^D$, empirical squared cosine $\hat{\rho}^2 = \|x\|_1^2 / (D \|x\|_2^2)$ (Gaussian expectation $\rho^2 = 2/\pi \approx 0.636620$), and an independent rotated query $\tilde{q}$ with coordinate RMS $q_{\mathrm{rms}}$, the orthogonal logit-noise standard deviation at effective gain $\gamma \in (0, 1]$ obeys the closed-form law:

$$\sigma_\perp(\gamma) = \gamma \sqrt{\frac{1}{\rho^2} - 1}\, q_{\mathrm{rms}}\, k_{\mathrm{mc,rms}} = \gamma \sqrt{\frac{\pi}{2} - 1}\, q_{\mathrm{rms}}\, k_{\mathrm{mc,rms}} \approx 0.75551\,\gamma\, q_{\mathrm{rms}}\, k_{\mathrm{mc,rms}}.$$

Across all three models audited in `E48` (`Llama-3.2-1B`, `Qwen2.5-1.5B`, `Llama-3.2-3B`), this formula predicts empirical per-layer logit-error standard deviation to `97.50%`–`99.37%` accuracy! `Llama-3.2-1B` ($D=64$, $\sigma_\perp = 2.2983$) and `Qwen2.5-1.5B` ($\sigma_\perp = 2.1953$) cross the softmax REM noise cliff, whereas `Llama-3.2-3B` ($\sigma_\perp = 1.4778$) stays safely below it.

Comparing the five 1-bit key scales reveals the division singularity and why naive `uip_det` fails:
- **MMSE:** $s_{\mathrm{l2}} = \|x\|_1 / D = \hat{\rho}\|x\|_2/\sqrt{D}$ (attenuates logits by $\sim 0.637\times$, causing `0%` NIAH).
- **Naive UIP (`uip_raw`):** $s_{\mathrm{uip\_raw}} = \|x\|_2^2 / \|x\|_1 = (1/\hat{\rho})\|x\|_2/\sqrt{D}$ (division singularity as $\|x\|_1 \to 0$; inflates a 1-sparse key by $\sqrt{D} = 11.31\times$ at $D=128$).
- **Naive deterministic-constant (`uip_det`):** $s_{\mathrm{uip\_det}} = (\pi/2) s_{\mathrm{l2}} = (\hat{\rho}/\rho^2)\|x\|_2/\sqrt{D}$. **Falsified in `E48`**: because $s_{\mathrm{l2}} \propto \hat{\rho}$, it worsens PPL on all three models (`Llama-3.2-1B`: `120.145` vs. `115.754`; `Qwen2.5-1.5B`: `14.464` vs. `14.107`; `Llama-3.2-3B`: `10.637` vs. `10.611`).
- **AM-GM Empirical-Bayes (`uip_eb50`):** $s_{\mathrm{eb50}}(\gamma) = \gamma\, s_{\mathrm{l2}} / (\frac{1}{2}\hat{\rho}^2 + \frac{1}{2}\rho^2) = \gamma \frac{2\hat{\rho}}{\hat{\rho}^2 + \rho^2}\frac{\|x\|_2}{\sqrt{D}}$.
- **Single-L2-Norm (`s_cn`):** $s_{\mathrm{cn}}(\gamma) = \gamma\sqrt{\pi/2}\,\|x\|_2/\sqrt{D}$.

### Table 7: `E48` Validation of the $\sigma_\perp$ Law and Falsification of Naive `uip_det`

| Model | $q_{\mathrm{rms}}$ | $k_{\mathrm{mc,rms}}$ | Pred $\sigma_\perp$ | Emp $\sigma_\perp$ | Match (%) | `uip_raw` PPL (NIAH) | `uip_det` PPL (NIAH) | `eb50` / $\alpha_{75}$ PPL (NIAH) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Llama-3.2-1B` ($D=64$) | 1.7568 | 1.7345 | 2.2983 | 2.2409 | 97.50% | 115.754 (1/60) | 120.145 (0/60) | 98.002 (3/60) / 25.187 (3/60) |
| `Qwen2.5-1.5B` ($D=128$) | 2.1067 | 1.3658 | 2.1953 | 2.2100 | 99.33% | 14.107 (8/60) | 14.464 (7/60) | 13.700 (12/60) / 10.560 (21/60) |
| `Llama-3.2-3B` ($D=128$) | 1.4598 | 1.3414 | 1.4778 | 1.4684 | 99.37% | 10.611 (18/20) | 10.637 (19/20) | 10.558 (19/20) / 10.167 (—) |

### 5.2 AM-GM First-Order Cancellation Theorem and `0/252` Zero-Discordance Proof (`E49`, `E49b`)

By the AM-GM inequality, $f(\hat{\rho}) = \frac{2\hat{\rho}}{\hat{\rho}^2 + \rho^2} \le \frac{1}{\rho} = \sqrt{\pi/2}$ globally, with equality iff $\hat{\rho} = \rho$. Differentiating yields $f'(\rho) = \frac{2(\rho^2 - \hat{\rho}^2)}{(\hat{\rho}^2 + \rho^2)^2}\big|_{\hat{\rho}=\rho} = 0$, so writing $\hat{\rho} = \rho + \delta$:

$$\frac{s_{\mathrm{eb50}}(\gamma)}{s_{\mathrm{cn}}(\gamma)} = 1 - \frac{\delta^2}{2\rho^2} + O(\delta^3).$$

For rotated $D=128$ Gaussian keys (empirical $\mathrm{SD}(\hat{\rho}) \approx 0.0184$ from `E49`/`E49b` `bit_exact_verification` at $D=128$; `0.0191`–`0.0193` on real rotated LLM keys), the expected second-order discrepancy is $\mathbb{E}[\delta^2 / (2\rho^2)] = (\pi/4)\,\mathrm{Var}(\hat{\rho}) \approx 0.785 \times 0.0184^2 \approx 2.7 \times 10^{-4}$ ($\approx 2.9 \times 10^{-4}$ on real keys) — genuinely smaller than half an FP16 ULP ($2^{-11} = 4.88 \times 10^{-4} \le 4.9 \times 10^{-4}$ relative). Single-L2-Norm `s_cn` therefore eliminates the $L_1$ reduction, `fabsf`, and all FP32 divisions while remaining second-order identical to `s_eb50`! Across `E49` and `E49b` (where `g90` denotes $\gamma_{90} = \alpha_{75}/(\pi/2) = 0.909155$ to match `E48`'s $\alpha_{75}$ mean scale exactly), `s_cn` vs. `s_eb50` achieves **`0/252` discordant NIAH trials** across all five paired contrasts (`0/60` on `Qwen2.5-1.5B`, `0/52` on `Qwen2.5-3B`, `0/20` on `Llama-3.2-3B` `E49`, and `0/60` + `0/60` on `Llama-3.2-3B` `E49b`; $|\Delta\text{NLL}| \le 0.00132$).

### Table 8: `E49` & `E49b` Single-L2-Norm `s_cn` vs. AM-GM `s_eb50` Pareto Frontier (`0/252` Discordance)

| Model ($\sigma_\perp$, $\gamma_{\mathrm{KL}}$) | Arm | PPL | $\Delta$NLL | KL | NIAH | $p$ vs. Raw | Disc. vs. `eb50` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Qwen2.5-1.5B` (2.1953, 0.8037) | `uip_raw` | 14.0523 | 0.65047 | 0.63661 | 12/60 (20.00%) | — | — |
| `Qwen2.5-1.5B` (2.1953, 0.8037) | `eb50_g95` | 11.2485 | 0.42792 | 0.41222 | 15/60 (25.00%) | 0.4531 | — |
| `Qwen2.5-1.5B` (2.1953, 0.8037) | `eb50_g90` | 10.4441 | 0.35372 | 0.33973 | 19/60 (31.67%) | 0.0391 | — |
| `Qwen2.5-1.5B` (2.1953, 0.8037) | `cn_g90` | 10.4564 | 0.35490 | 0.34052 | 19/60 (31.67%) | 0.0391 | 0/60 |
| `Qwen2.5-1.5B` (2.1953, 0.8037) | `cn_g85` | 10.2329 | 0.33330 | 0.31479 | — | — | — |
| `Qwen2.5-3B` (1.9484, 0.8397) | `uip_raw` | 10.0942 | 0.43417 | 0.45799 | 14/52 (26.92%) | — | — |
| `Qwen2.5-3B` (1.9484, 0.8397) | `eb50_g95` | 8.9982 | 0.31923 | 0.33463 | 24/52 (46.15%) | 0.00635 | — |
| `Qwen2.5-3B` (1.9484, 0.8397) | `eb50_g90` | 8.8394 | 0.30144 | 0.31097 | 22/52 (42.31%) | 0.0386 | — |
| `Qwen2.5-3B` (1.9484, 0.8397) | `cn_g90` | 8.8277 | 0.30011 | 0.31078 | 22/52 (42.31%) | 0.0386 | 0/52 |
| `Llama-3.2-3B` (1.4778, 0.8506) | `uip_raw` (E49, $N=20$) | 10.6107 | 0.19642 | 0.25092 | 18/20 (90.00%) | — | — |
| `Llama-3.2-3B` (1.4778, 0.8506) | `eb50_g95` (E49, $N=20$) | 10.1825 | 0.15523 | 0.20948 | 18/20 (90.00%) | 1.0000 | — |
| `Llama-3.2-3B` (1.4778, 0.8506) | `cn_g90` (E49, $N=20$) | 10.1753 | 0.15451 | 0.20814 | 16/20 (80.00%) | 0.5000 | 0/20 |
| `Llama-3.2-3B` (1.4778, 0.8506) | `uip_raw` (E49b, $N=60$) | 10.6187 | 0.19717 | 0.25128 | 50/60 (83.33%) | — | — |
| `Llama-3.2-3B` (1.4778, 0.8506) | `eb50_g95` (E49b, $N=60$) | 10.1893 | 0.15589 | 0.20983 | 48/60 (80.00%) | 0.6875 | — |
| `Llama-3.2-3B` (1.4778, 0.8506) | `cn_g95` (E49b, $N=60$) | 10.1877 | 0.15574 | 0.20966 | 48/60 (80.00%) | 0.6875 | 0/60 |
| `Llama-3.2-3B` (1.4778, 0.8506) | `cn_g90` (E49b, $N=60$) | 10.1734 | 0.15433 | 0.20815 | 44/60 (73.33%) | 0.0703 | 0/60 |

Optimal damping $\gamma^*$ shifts monotonically with $\sigma_\perp$: high-noise `Qwen2.5-1.5B` ($\sigma_\perp = 2.1953$, $\gamma_{\mathrm{KL}} = 0.8037$) peaks at `0.85`–`0.909`; mid-noise `Qwen2.5-3B` ($\sigma_\perp = 1.9484$, $\gamma_{\mathrm{KL}} = 0.8397$) achieves a `1.71x` NIAH rescue under `eb50_g95` (`24/52 = 46.15%` vs. `14/52 = 26.92%`, exact McNemar `p = 0.00635`) and a `1.57x` NIAH rescue under measured `s_cn` (`cn_g90`: `22/52 = 42.31%`, exact McNemar `p = 0.0386`; `cn_g95` was not evaluated on `Qwen2.5-3B` NIAH/PPL in `E49`, only `E49` geometry); and low-noise `Llama-3.2-3B` ($\sigma_\perp = 1.4778$, $\gamma_{\mathrm{KL}} = 0.8506$) cuts PPL by `-0.431` with a mild, statistically non-significant NIAH trade-off at `0.95` (`48/60` vs. `50/60`, `p = 0.6875`) and a larger NIAH drop at `0.909` (`44/60`, `p = 0.0703`). Across all four tested models in `E48`–`E49b`, $\gamma \in [0.90, 0.95]$ consistently improves WikiText-2 PPL and logit KL over `uip_raw` while trading off `Llama-3.2-3B` NIAH (`50/60 -> 48/60` and `44/60`).

---

## 6. Compiled `sm_75` 1M-Token `s_cn` CUDA Kernel & Real-LLM Rescue (`E50`)

`E50` compiles $s_{\mathrm{cn}}(\gamma) = \gamma (\sqrt{\pi}/16) \sqrt{\sum_{j=1}^{128} x_j^2}$ into `sm_75` CUDA on `E42`'s exact `36 B/kv` byte-iso layout (`0` extra bytes, `0` extra bits, `0` extra decode FLOPs), fusing `K - \mu_k`, 128-point signed FWHT, single-warp $L_2$ reduction, and sign packing, paired with a zero-spill `mma.sync.aligned.m16n8k8` `lop3.b32` 1-bit decode kernel. All `19/19` kernels report `0 B` PTXAS spills and `0 B` runtime `localSizeBytes`.

### Table 9: `E50` `cuobjdump --dump-sass`, Adversarial Stability, and Paired ABBA Pack / KV-Attention Decode Audit

*(Paired decode rows compare 36 B/kv **KV-attention decode** across `0.9994x`–`1.0237x`; $M=16$ denotes **shared-prefix / speculative-tree decoding reading one single shared resident KV cache**, not `16` independent sequences.)*

| Kernel / Benchmark | Metric A (`uip_raw`) | Metric B (`s_cn`) | Delta / Ratio | Wins | 95% CI / Note |
| --- | ---: | ---: | ---: | ---: | --- |
| SASS: K+V pack (`36 B/kv`) | 480 insns (2 RCP) | 376 insns (0 RCP) | -104 (-21.7%) | — | SHFL 69->64, MUFU 3->1 |
| SASS: K-only pack (`18 B`) | 336 insns (2 RCP) | 232 insns (0 RCP) | -104 (-31.0%) | — | SHFL 37->32, MUFU 3->1 |
| Adversarial 1-sparse norm | 113.137 (11.315x) | 11.281 (1.128x) | 10.03x less | — | $\gamma=0.90$, true norm 9.999 |
| Pack K+V 4K / 32K / 128K | 0.1792 / 1.4586 / 6.0318 ms | 0.1700 / 1.4255 / 5.7894 ms | 1.0536 / 1.0232 / 1.0419x | 17/18 | 5/6, 6/6, 6/6 |
| Pack K+V 512K / 1M | 24.5711 / 50.1228 ms | 23.5847 / 49.0737 ms | 1.0418 / 1.0211x | 12/12 | Total 29/30 wins |
| Pack K-only 4K / 128K / 1M | 0.1000 / 3.4284 / 29.0530 ms | 0.0882 / 3.0802 / 26.3685 ms | 1.1339 / 1.1131 / 1.1024x | 18/18 | Total 30/30 wins |
| Decode 128K $M=1$ / $M=16$ | 0.8089 / 1.6578 ms | 0.8087 / 1.6568 ms | 1.0002 / 1.0005x | — | Proj 38.64 / 301.78 tok/s |
| Decode 512K $M=1$ / $M=16$ | 3.2113 / 6.4819 ms | 3.2133 / 6.4756 ms | 0.9994 / 1.0012x | — | Proj 9.73 / 77.21 tok/s |
| Decode 1M $M=1$ / $M=16$ | 6.5770 / 13.2585 ms | 6.4245 / 13.2437 ms | 1.0237 / 1.0012x | — | Proj 4.86 / 37.75 tok/s |

Across `1M` live 32-layer synthetic residency (`13,880.2 / 15,360.0 MiB` NVML post-alloc, `13,882.2 MiB` peak, `1,477.8 MiB` free; 32L W4 weights resident; untied `2,004.0 MiB` FP16 embeddings excluded), `E50` delivers `37.72 tok/s` of **32-layer KV-attention decode** at shared-prefix / speculative-tree $M=16$ (`424.23 ms`, reading one single shared resident `9.6637 GB` KV cache, not `16` independent sequences; `3.92x` faster like-for-like than `E42`'s `9.62 tok/s`; projected 32L (1 layer × 32): `37.75 tok/s`) and `4.74 tok/s` at $M=1$ (`210.90 ms`, `1.68x` faster than `E42`; projected 32L (1 layer × 32): `4.86 tok/s`). Across all `64` real layers (`28` layers of `Qwen2.5-1.5B` + `36` layers of `Qwen2.5-3B`), global minimum CUDA-vs-Python cosine is `0.99999803` (arm means `>= 0.99999987`; lowest arm mean `0.9999998758` on `Qwen2.5-3B` `s4r64` `cn_g080`), and end-to-end compiled-kernel 4K WikiText-2 PPL improves via $\gamma = 0.90$ damping (`cn_g90`) by `-9.11` (`Qwen2.5-1.5B`) and `-3.61` (`Qwen2.5-3B`) across `8/8` windows each (`p < 0.0002`). Including the undamped `e50_k1v1_cn_g100` ($\gamma = 1.0$) ablation control in Table 10 transparently separates the two effects: undamped `cn_g100` yields smaller 4K gains (`ΔPPL = -1.01`, `5/8` wins, `p = 0.0032` on `Qwen2.5-1.5B`; `ΔPPL = -0.22`, `5/8` wins, `p = 0.46`, CI crossing zero on `Qwen2.5-3B`), showing that most of the 4K PPL rescue comes from $\gamma = 0.90$ damping while `s_cn` eliminates the FP32 division/SASS overhead (`-104` insns, `2 -> 0` `RCP`) and provides `10.03x` adversarial 1-sparse protection.

### Table 10: `E50` Suite 3 Compiled-Kernel Real-LLM 64-Layer Parity & 4K / 2K WikiText-2 PPL Rescue (`s4r64`, Including Undamped `cn_g100` Control)

| Model / Context | Arm | PPL | $\Delta$PPL vs. Raw | $\Delta$NLL | KL | Top-1 (%) | Wins vs. Raw |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Qwen2.5-1.5B` 4K | `fp16_ref` | 10.3579 | — | 0.00000 | 0.00000 | 100.00 | — |
| `Qwen2.5-1.5B` 4K | `neg_ctrl_zero_cold` | 18.6256 | — | 0.58679 | 0.58294 | 72.46 | — |
| `Qwen2.5-1.5B` 4K | `e50_k1v1_uip_raw` | 23.4578 | 0.0000 | 0.81745 | 0.80746 | 60.69 | — |
| `Qwen2.5-1.5B` 4K | `e50_k1v1_cn_g100` | 22.4510 | -1.0068 | 0.77358 | 0.76697 | 62.11 | 5/8 ($p=0.0032$) |
| `Qwen2.5-1.5B` 4K | `e50_k1v1_cn_g95` | 16.1226 | -7.3352 | 0.44247 | 0.43659 | 69.92 | 8/8 ($p<0.0002$) |
| `Qwen2.5-1.5B` 4K | `e50_k1v1_cn_g90` | 14.3453 | -9.1125 | 0.32567 | 0.32048 | 75.00 | 8/8 ($p<0.0002$) |
| `Qwen2.5-1.5B` 2K | `fp16_ref` | 8.4892 | — | 0.00000 | 0.00000 | 100.00 | — |
| `Qwen2.5-1.5B` 2K | `e50_k1v1_uip_raw` | 17.1432 | 0.0000 | 0.70281 | 0.69219 | 63.48 | — |
| `Qwen2.5-1.5B` 2K | `e50_k1v1_cn_g90` | 11.5249 | -5.6183 | 0.30572 | 0.30273 | 75.83 | 8/8 ($p<0.0002$) |
| `Qwen2.5-3B` 4K | `fp16_ref` | 8.7302 | — | 0.00000 | 0.00000 | 100.00 | — |
| `Qwen2.5-3B` 4K | `neg_ctrl_zero_cold` | 16.3487 | — | 0.62735 | 0.65461 | 70.65 | — |
| `Qwen2.5-3B` 4K | `e50_k1v1_uip_raw` | 15.3740 | 0.0000 | 0.56589 | 0.55927 | 66.89 | — |
| `Qwen2.5-3B` 4K | `e50_k1v1_cn_g100` | 15.1533 | -0.2208 | 0.55142 | 0.54005 | 68.60 | 5/8 ($p=0.46$, CI crosses 0) |
| `Qwen2.5-3B` 4K | `e50_k1v1_cn_g95` | 12.6152 | -2.7588 | 0.36811 | 0.35782 | 74.02 | 8/8 ($p<0.0002$) |
| `Qwen2.5-3B` 4K | `e50_k1v1_cn_g90` | 11.7608 | -3.6132 | 0.29798 | 0.29798 | 76.51 | 8/8 ($p<0.0002$) |
| `Qwen2.5-3B` 2K | `fp16_ref` | 7.7160 | — | 0.00000 | 0.00000 | 100.00 | — |
| `Qwen2.5-3B` 2K | `e50_k1v1_uip_raw` | 11.5965 | 0.0000 | 0.40741 | 0.44206 | 71.24 | — |
| `Qwen2.5-3B` 2K | `e50_k1v1_cn_g90` | 10.3946 | -1.2019 | 0.29799 | 0.30955 | 76.86 | 8/8 ($p<0.0002$) |

---

## 7. Related Work and Threats to Validity

**Related Work.** KIVI and KVQuant pioneer asymmetric sub-4-bit KV quantization without orthogonal rotations; StreamingLLM introduces attention sinks; FlashAttention-2 provides the tiled online-softmax foundation adapted in our `sm_75` split-K kernels. Unbiased rotated inner-product quantization builds on EDEN and RaBitQ, extended to KV caches by QJL, TurboQuant, and RaBitQCache. Our work closes the $D=64$/high-$\sigma_\perp$ gap via the closed-form $\sigma_\perp$ law, proves AM-GM first-order cancellation so Single-L2-Norm `s_cn` eliminates all $L_1$ reductions and FP32 divisions, and ships compiled zero-spill `sm_75` `K3V2` (`512K`) and `s_cn` `K1V1` (`1M`) kernels.

**Threats to Validity & Honest Limitations.**
1. **Real-LLM quality bounded to `<= 8K`:** Real checkpoints are evaluated up to `8K` context; `512K` (`E47`) and `1M` (`E42`, `E50`) residency benchmarks execute compiled CUDA kernels over synthetic 32-layer KV tensors under shared-prefix / speculative-tree decoding ($M=16$ reading one single shared resident KV cache, not `16` independent sequences; `E42`/`E50` measure 32L KV-attention decode while `E47` measures full 32L transformer decode).
2. **1-bit NIAH ceiling on $D=64$ and $H_{\mathrm{kv}}=2$:** Even with optimal damping, 1-bit `K1V1` does not rescue NIAH on $D=64$ `Llama-3.2-1B` (`<= 3/60 = 5.0%` in `E48`) and remains below FP16 on $H_{\mathrm{kv}}=2$ `Qwen2.5` (`31.67%` on 1.5B with `cn_g90`; `46.15%` on 3B with `eb50_g95` and `42.31%` with `cn_g90` in `E49`). Whenever `84 B/kv` fits VRAM, `K3V2` (`100%` NIAH across all four models in `E43b`–`E46` PyTorch simulations: `100/100`, `60/60`, `60/60`, `60/60`; compiled `sm_75` kernel/attention/layer execution, exact K3/V2 integer packing (`0` bit errors), and fused-attention parity (`cos = 1.0000000`, `max_abs_err` `7.83e-5` to `1.27e-3` vs. dequantized FP32 across all `10` layer-regime combinations) validated on `Qwen2.5-1.5B` in `E47` with `40/40` wins) is strictly preferable.
3. **Excluded FP16 untied embeddings:** Keeping both Llama-3-8B FP16 `embed_tokens` (`1,002.0 MiB`) + `lm_head` (`1,002.0 MiB`) = `2,004.0 MiB` exceeds free T4 VRAM at `512K` `K3V2` (`575.8 MiB` free) and `1M` `K1V1` (`1,477.8 MiB` free), requiring W4 embeddings (`532.31 MiB`, proven live in `E42`) or CPU-resident `embed_tokens` lookup.
4. **Sequential live-32L thermal drift and ABBA telemetry in `E47`:** `E47`'s sequential live-32L `K2V3` arm reached `85 C` (`616.8 MHz`), so speed comparisons rely strictly on the `16/16` paired ABBA sweep (post-`62 C` burn-in, `temp_c_max` `63–81 C` matched within `<= 1 C` per pair, while noting transparently that `K3V2` ran at higher mean `sm_clock_mhz` in `14/16` pairs under the `70 W` cap).

---

## 8. Frozen 11-Receipt Audit and Cryptographic Provenance Registry

*(Note: `E42`–`E49b` record exact Python driver `script_sha256` digests, whereas `E50` recorded `script_sha256_source = "cuda_src_fallback"`, falling back to its embedded CUDA source digest rather than a separate Python driver hash.)*

### Table 11: Frozen 11-Receipt Live Tesla T4 Audit Registry (`E42`–`E50`)

| Exp | Receipt Filename | UTC Timestamp | PTXAS / Runtime Spills | Wall (s) | Status |
| --- | --- | --- | --- | ---: | --- |
| E42 | `e42_1bit_unbiased_1m_t4_receipt.json` | 2026-12-25T20:57:03Z | 20 (0 spills) | 251.33 | OK |
| E43 | `e43_real_llm_kv_validation_t4_receipt.json` | 2026-12-25T19:54:36Z | PyTorch (0 PTX) | 482.18 | OK |
| E43b | `e43b_real_llm_ablation_ci_t4_receipt.json` | 2026-12-25T20:16:20Z | PyTorch (0 PTX) | 586.01 | OK |
| E44 | `e44_llama32_3b_kv_t4_receipt.json` | 2026-12-25T20:55:05Z | PyTorch (0 PTX) | 696.41 | OK |
| E45 | `e45_qwen25_3b_kv_t4_receipt.json` | 2026-12-25T21:12:35Z | PyTorch (0 PTX) | 581.69 | OK |
| E46 | `e46_llama32_1b_d64_kv_t4_receipt.json` | 2026-12-25T21:25:22Z | PyTorch (0 PTX) | 328.66 | OK |
| E47 | `e47_k3v2_512k_sm75_t4_receipt.json` | 2026-12-25T22:08:30Z..22:14:26Z | 50 PTX / 40 RT (0 spills) | 356.33 | COMPLETE |
| E48 | `e48_uip_det_eb_rescue_t4_receipt.json` | 2026-12-25T22:04:48Z | PyTorch (0 PTX) | 766.92 | OK |
| E49 | `e49_damped_amgm_1bit_pareto_t4_receipt.json` | 2026-12-25T22:30:27Z | PyTorch (0 PTX) | 790.11 | OK |
| E49b | `e49_llama32_3b_n60_supplement_t4_receipt.json` | 2026-12-25T22:50:47Z | PyTorch (0 PTX) | 443.70 | OK |
| E50 | `e50_k1v1_cn_1m_sm75_t4_receipt.json` | 2026-12-25T23:33:47Z | 19 PTX / 19 RT (0 spills) | 241.24 | OK |

### Table 12: Exact Cryptographic Provenance Registry (`24` Unique SHA-256 Digests)

| Exp | Canonical `receipt_sha256` | `script_sha256` | `cuda_source_sha256` |
| --- | --- | --- | --- |
| E42 | `1a14b3ad7ed6e2a469b0ebf59c30475c8ee0ec33cf33d8d62fd2b738cb32e79b` | `972424b02447bfa60166d41395769eb0db4806caece62c3aba882fde3b273692` | `a16b53f3ee5d68d8d189f1b96e3be2e954e20484c3ce8af0ac19d0a029dfcfa6` |
| E43 | `c6ee7824975be9135f47d41434f2475684741260adffc0311f97a8a4696b555d` | `5ecbb8abd68c369c8fec0886cffefbe52e6a37300215939da629a3ca3b3a72fb` | — |
| E43b | `0016c4554c24cc83eee3297eaa8b5d04a11dc4aa75f8aefbe918583aaa003a36` | `4ac6b73da3e13bae6873eff236ad75b9d8f85e6f58be58136df7f98a11dc1893` | — |
| E44 | `7673536cf7a75e0ef7d0e85f1b4d15b1728a70a05d6d5c272298cf8f773c2f49` | `95e3c82c1178116227e2f17a29c58e9d58757579bd629c874bf13abfb7098331` | — |
| E45 | `8d2362c07e50917b9ba48c1701f41673db61f89a3ad4fa55bbed6d016ca9a1fe` | `90d84ae27dbe6555e22f864c671fce15dbf58f4d47f3c4809a45a8f54e071213` | — |
| E46 | `a7bacde5beb71159a066cf215e6a9d85fa80f755bd897a2c7fc723d34ebaff39` | `ed6f11c8a0497aa2c40e99a83f615124f787b901317639909d188994e0fba6d9` | — |
| E47 | `b9f57e0fc1b6f805f8b1c589664962854458602b7044a602bd5c4e9a9d6bf976` | `9911de34598074ea83456fa1a3b25d47864712b33a766e42e3f026fc2dc41018` | `6a5dd3d01ab4d4ce7b3d3664f9e8533a81d0c5eccb897fae35ad9c395948a865` |
| E48 | `8cd2d0c8e1a1af2367d4dc5f473d86f0de4d9cb80ff50ed39cbd0409ef95f2c1` | `1b115378175b631c4423a6d35f69993e12cc81dd607606bab9449472fb596e3f` | — |
| E49 | `ac3cc1133c2ec569cc456f3499fc35f67ba8a51078e0d165209082ab39a8b8d0` | `090715f96d35b1003b0b66a01877033d119622889580c2ffe118a0a58b4c5458` | — |
| E49b | `52a51b26e7a6389d9d3d7ec81fb5776f8abdd6c429cab9df6f28aceee82f34b7` | `e79a0af53ff8a715349b93955a46611d8b7c848b9049e0e72492166c6053bf98` | — |
| E50 | `83c2d45561087371eb3c10ebfec15e3f40df8bdd11593d7f66d236b9d9e461fa` | `9b96f0772ca20e28afde1b7956aa9bb167689df6ca59e6be8385b3b9d5992e57` | `9b96f0772ca20e28afde1b7956aa9bb167689df6ca59e6be8385b3b9d5992e57` |

---

## References

- Boyle, M. (2026). *Zero-Spill Sub-3-Bit KV Attention Kernels for Turing GPUs: 512K Residency, Real-LLM Evaluation, and the Limits of Unbiased Inner-Product Key Scaling*. Boylenet Labs Technical Report, v1.0.0. <https://github.com/Boylenet-Labs/publications/tree/main/articles/04-turing-512k-unbiased-kv>
- Dao, T. (2024). *FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning*. ICLR 2024. arXiv:2307.08691.
- Gao, J., & Long, C. (2024). *RaBitQ: Quantizing High-Dimensional Vectors with a Theoretical Error Bound for Approximate Nearest Neighbor Search*. Proceedings of the ACM on Management of Data (SIGMOD 2024). arXiv:2405.12497.
- Grattafiori, A., et al. (2024). *The Llama 3 Herd of Models*. arXiv:2407.21783.
- Hooper, C., Kim, S., Mohammadzadeh, H., Mahoney, M. W., Shao, Y. S., Keutzer, K., & Gholami, A. (2024). *KVQuant: Towards 10 Million Context Length LLM Inference with KV Cache Quantization*. NeurIPS 2024. arXiv:2401.18079.
- Li, W., Dong, J., Zhang, H., Shi, W., Lu, W., & Du, X. (2026). *RaBitQCache: Rotated Binary Quantization for KVCache in Long Context LLM Inference*. ICML 2026. arXiv:2606.31519.
- Liu, Z., Yuan, J., Jin, H., Zhong, S., Xu, Z., Braverman, V., Chen, B., & Hu, X. (2024). *KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache*. ICML 2024. arXiv:2402.02750.
- Qwen Team (2024). *Qwen2.5 Technical Report*. arXiv:2412.15115.
- Vargaftik, S., Ben Basat, R., Portnoy, A., Mendelson, G., Ben-Itzhak, Y., & Mitzenmacher, M. (2022). *EDEN: Communication-Efficient and Robust Distributed Mean Estimation for Federated Learning*. ICML 2022. arXiv:2108.08842.
- Xiao, G., Tian, Y., Chen, B., Han, S., & Lewis, M. (2024). *Efficient Streaming Language Models with Attention Sinks*. ICLR 2024. arXiv:2309.17453.
- Zandieh, A., Daliri, M., & Han, I. (2025). *QJL: 1-Bit Quantized JL Transform for KV Cache Quantization with Zero Overhead*. AAAI 2025. arXiv:2406.03482.
- Zandieh, A., Daliri, M., Hadian, M., & Mirrokni, V. (2025). *TurboQuant: Online Vector Quantization with Near-Optimal Distortion Rate*. arXiv:2504.19874.
