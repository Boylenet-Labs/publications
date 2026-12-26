# Boylenet Labs Publication #5 — Single-L2-Norm 1-Bit and Asymmetric Sub-3-Bit KV-Cache Compression on Turing (`sm_75`)

Reproducible archival bundle for **[`paper/paper.md`](paper/paper.md)** and **[`paper/main.tex`](paper/main.tex)** (*Single-L2-Norm 1-Bit and Asymmetric Sub-3-Bit KV-Cache Compression on Turing SM75: Eliminating the Division Singularity Across 1M-Token Residency and Real LLMs*), bundling all `11` verbatim self-sealed live-Tesla-T4 JSON receipts (`E42`, `E43`, `E43b`, `E44`, `E45`, `E46`, `E47`, `E48`, `E49`, `E49b`, `E50`), [`MANIFEST.json`](MANIFEST.json), the zero-dependency stdlib claim verifier [`scripts/verify_paper_claims_v1.py`](scripts/verify_paper_claims_v1.py), citation metadata, immutable checksums, and automated `pytest` consistency tests.

**Author:** Matthew Boyle (`132790785+mcboyle@users.noreply.github.com`), Boylenet Labs  
**Version:** `1.0.0`  
**License:** Apache-2.0 (see [`LICENSE`](LICENSE))  
**Hardware:** Single `70 W` NVIDIA Tesla T4 (`sm_75`, `15,360.0 MiB` NVML / `14,912.7 MiB` `cudaMemGetInfo` usable pool on driver `580.82.07`, `nvcc` 13.0)

## Executive Summary

Across `11` live-Tesla-T4 experiments (`E42`–`E50`) spanning four real LLMs (`Qwen2.5-1.5B-Instruct`, `Qwen2.5-3B-Instruct`, `Llama-3.2-3B-Instruct`, `Llama-3.2-1B-Instruct`) and compiled zero-spill Turing `sm_75` CUDA kernels, this study establishes four core results:

1. **2×2 Real-LLM Architectural Factorial (`E43`–`E46`):** Per-head key mean-centering (`K - \mu_k`) eliminates Layer-0 `k_proj.bias` catastrophe (`Qwen2.5-1.5B` norm `821.164`, `85.46x`–`377.10x` 4K logit KL cut; `Qwen2.5-3B` norm `245.448`, `87.84x`–`137.69x` KL cut) and still lowers 4-bit KL `1.09x`–`1.53x` on bias-free Llama models. Asymmetric `K3V2` beats byte-isomorphic `K2V3` across all four models (`1.54x`–`3.14x` UIP KL, `2.34x`–`3.29x` MMSE KL; `100%` NIAH in `E43b`–`E46` PyTorch simulations), while naive 1-bit `uip_raw` collapses $D=64$ `Llama-3.2-1B` to PPL `115.965` (`E46`) / `115.754` (`E48`) vs. MMSE `19.579` / `19.583`.
2. **Compiled `sm_75` `K3V2` (`84 B/kv`) `512K` Double Victory (`E47`):** `50/50` PTXAS and `40/40` runtime zero-spill kernels; `+1.55%`–`+5.45%` faster across `16/16` paired ABBA speed conditions (`32K`–`512K`; post-`62 C` burn-in, `temp_c_max` `63–81 C` matched within `<= 1 C` per pair, with `K3V2` running at higher mean `sm_clock_mhz` in `14/16` pairs under the `70 W` power cap); `3.72x` (`s0r0`) and `4.37x` (`s4r64`) lower Softmax KL across `40/40` real `Qwen2.5-1.5B` 4K layer-window states (exact K3/V2 integer packing with `0` bit errors; fused-attention `cos = 1.0000000`, `max_abs_err` `7.83e-5` to `1.27e-3` across all `10` layer-regime combinations); and physical 32-layer `512K` full-layer transformer decode over synthetic residency in `14,784.2 / 15,360.0 MiB` NVML (`575.8 MiB` free).
3. **Closed-Form $\sigma_\perp$ Phase-Transition Law & Single-L2-Norm `s_cn` (`E48`–`E49b`):** Proves $\sigma_\perp = \sqrt{\pi/2 - 1} \cdot q_{\mathrm{rms}} \cdot k_{\mathrm{mc,rms}}$ (`97.50%`–`99.37%` empirical match across 3 models), falsifies naive deterministic-constant `uip_det` (`Llama-3.2-1B` PPL `120.145`), and proves Single-L2-Norm `s_cn = gamma * sqrt(pi/2) * ||k_mc||_2 / sqrt(D)` is second-order equivalent to AM-GM empirical-Bayes `s_eb50` (`0/252` discordant NIAH trials across 3 models): on `Qwen2.5-3B`, `eb50_g95` rescues 1-bit NIAH `1.71x` (`14/52 = 26.92% -> 24/52 = 46.15%`, `p = 0.00635`) and measured `s_cn` (`cn_g90`) achieves `1.57x` (`22/52 = 42.31%`, `p = 0.0386`; `cn_g95` was not evaluated on `Qwen2.5-3B` NIAH/PPL in `E49`, only `E49` geometry), while on `Llama-3.2-3B` full $N=60$ NIAH stays within noise at $\gamma=0.95$ (`48/60` vs. `50/60`, `p = 0.6875`, `-0.431` PPL; `44/60` at $\gamma=0.909$).
4. **Compiled `sm_75` `1M`-Token `s_cn` CUDA Kernel & Real-LLM Rescue (`E50`):** Exact `36 B/kv` `E42` byte-iso (`19/19` zero-spill kernels); `-104` SASS instructions (`-21.7%` K+V, `-31.0%` K-only) and `2 -> 0` FP32 `RCP` divisions (`cuobjdump --dump-sass`); `29/30` K+V and `30/30` K-only paired ABBA pack wins; `10.03x` adversarial 1-sparse blowup suppression; `3.92x` faster like-for-like 32-layer `1M` KV-attention decode at shared-prefix / speculative-tree $M=16$ than `E42`; global min CUDA-vs-Python cosine `0.99999803` across all `64` real layers; and end-to-end compiled-kernel 4K WikiText-2 PPL rescue via $\gamma = 0.90$ damping (`cn_g90`) of `-9.11` (`Qwen2.5-1.5B`: `23.4578 -> 14.3453`) and `-3.61` (`Qwen2.5-3B`: `15.3740 -> 11.7608`) across `8/8` windows each (`p < 0.0002`), whereas the undamped `cn_g100` control yields smaller 4K gains (`-1.01`, `5/8` wins on `1.5B`; `-0.22`, `5/8` wins, `p = 0.46`, CI crossing zero on `3B`), attributing most of the 4K PPL rescue to $\gamma = 0.90$ damping while `s_cn` eliminates the FP32 division/SASS overhead and provides `10.03x` adversarial 1-sparse protection.

## Mandatory Throughput & Embedding Disclosures

- **Shared-Prefix / Speculative-Tree $M$ Semantics:** Across `E42` ($M \in \{1, 4, 8, 16\}$), `E47`, and `E50` ($M \in \{1, 16\}$), $M$ denotes concurrent query tokens decoded per step under **shared-prefix / speculative-tree decoding reading one single shared resident KV cache** — NOT $M$ independent sequences with separate KV caches (identical `9.6637 GB` 32L cold-KV read across `M=1,4,8,16` in `E42` and `M=1,16` in `E50`; one single `10.5 GiB` 32L KV cache in `E47`).
- **Projected 32L (1 layer × 32) vs. Live 32L Synthetic-Residency & Decode Scope Separation:**
  - **`E47` `K3V2` (`84 B/kv`, `512K`, full 32-layer transformer decode — attention + W4 projections):** Projected 32L (1 layer × 32): `8.11 tok/s` ($M=1$) / `69.57 tok/s` (shared-prefix $M=16$). Live 32L synthetic-residency: `7.80 tok/s` ($M=1$) / `69.33 tok/s` (shared-prefix $M=16$) in `14,784.2 / 15,360.0 MiB` NVML (`575.8 MiB` free). Sequential live-32L `K2V3` experienced `85 C` thermal throttling, so speed comparisons rely strictly on the `16/16` paired ABBA sweep (post-`62 C` burn-in, `temp_c_max` `63–81 C` matched within `<= 1 C` per pair, with `K3V2` running at higher mean `sm_clock_mhz` in `14/16` pairs under the `70 W` power cap).
  - **`E50` `s_cn` `K1V1` (`36 B/kv`, `1M`, 32-layer KV-attention decode with 32L W4 weights resident):** Projected 32L (1 layer × 32): `4.86 tok/s` ($M=1$) / `37.75 tok/s` (shared-prefix $M=16$). Live 32L synthetic-residency: `4.74 tok/s` ($M=1$) / `37.72 tok/s` (shared-prefix $M=16$) in `13,880.2 / 15,360.0 MiB` NVML post-alloc (`13,882.2 MiB` peak, `1,477.8 MiB` free), `3.92x` faster like-for-like than `E42`'s live 32L `1M` shared-prefix $M=16$ continuous-$Q$ KV-attention decode (`9.62 tok/s`, `1,662.56 ms`; $M=1$: `2.82 tok/s` KV-attention or `2.38 tok/s` when adding measured 32L W4 GEMV projections, in `14,420.2 MiB` NVML post-alloc / `14,650.2 MiB` peak).
- **Untied FP16 Embeddings Disclosure:** Keeping both untied Llama-3-8B FP16 `embed_tokens` (`1,002.0 MiB`) + `lm_head` (`1,002.0 MiB`) = `2,004.0 MiB` exceeds the T4's `14,912.7 MiB` usable pool alongside 32L `512K` `K3V2` or 32L `1M` `K1V1`. `E42` physically allocates `532.31 MiB` W4-g128 embeddings live in GDDR6; `E47` and `E50` exclude embeddings from GPU residency (requiring W4 embeddings or CPU-resident `embed_tokens` lookup).
- **Context Scope:** Real-LLM perplexity and NIAH evaluations span `<= 8K` context; `512K` and `1M` residency runs execute compiled CUDA kernels over synthetic 32-layer KV tensors.

## Bundle Contents

- [`paper/main.tex`](paper/main.tex) and [`paper/references.bib`](paper/references.bib) — Publication-grade LaTeX manuscript and verified 12-entry BibTeX bibliography (zero unused entries, zero unconfirmed PMLR volumes).
- [`paper/paper.md`](paper/paper.md) — Clean GitHub-Flavored Markdown version mirroring all 12 tables and equations.
- [`receipts/`](receipts/) — All `11` verbatim self-sealed live-Tesla-T4 JSON receipts (`E42`–`E50`), indexed with byte counts, file SHA-256 digests, and canonical self-seals in [`MANIFEST.json`](MANIFEST.json).
- [`scripts/verify_paper_claims_v1.py`](scripts/verify_paper_claims_v1.py) — Zero-dependency stdlib verifier (`0` bare `assert`s) auditing all `11/11` receipt seals, `MANIFEST.json`, `.zenodo.json`, `README.md`, `paper/paper.md`, `paper/main.tex`, `paper/references.bib`, and fail-closed negative mutation self-tests.
- [`tests/test_pub05_consistency.py`](tests/test_pub05_consistency.py) — Hermetic `pytest` suite covering `SHA256SUMS`, `MANIFEST.json`, CFF 1.2.0 schema, strict RFC 8259 `.zenodo.json`, BibTeX bijection, normal & `-O` verifier execution, missing-receipt exit-2 negative control, zero symlinks, zero hype, and OPSEC positive controls.
- [`CITATION.cff`](CITATION.cff), [`.zenodo.json`](.zenodo.json), [`LICENSE`](LICENSE), [`pyproject.toml`](pyproject.toml), [`SHA256SUMS`](SHA256SUMS).

## Quick Verification

```bash
# 1. Verify immutable SHA-256 checksums for every file in the bundle
(cd articles/05-single-l2-norm-1bit-1m-kv && sha256sum -c SHA256SUMS)

# 2. Run the standalone stdlib verifier under both normal and -O modes
python3 -B articles/05-single-l2-norm-1bit-1m-kv/scripts/verify_paper_claims_v1.py
python3 -B -O articles/05-single-l2-norm-1bit-1m-kv/scripts/verify_paper_claims_v1.py

# 3. Run the hermetic pytest consistency, schema, and OPSEC suite
(cd articles/05-single-l2-norm-1bit-1m-kv && TMPDIR=/tmp PYTHONDONTWRITEBYTECODE=1 pytest -p no:cacheprovider --capture=sys -v)

# 4. Lint all Python verification scripts and tests
ruff check --no-cache .
```
