# Boylenet Labs Publications

Reproducible systems research articles, SHA-256-verified receipt bundles, citation metadata, and automated consistency test suites from **[Boylenet Labs](https://boylenet-labs.github.io/)** — *"How much useful computation can we extract from hardware people already own?"*

**Release:** `v1.0.0` · **Portal:** <https://boylenet-labs.github.io/> · **Repository:** <https://github.com/Boylenet-Labs/publications>

## Published Articles

All five published articles include immutable `SHA256SUMS` manifests (`11 + 23 + 20 + 20 + 23 = 97` verified files), machine-readable receipt manifests, BibTeX/CFF 1.2.0/Zenodo metadata, and standalone `pytest` verification suites.

| # | Article | Bundle Path | License | Pinned Source Provenance | Checksums & Tests |
| --- | --- | --- | --- | --- | --- |
| **01** | **Three Compute Engines, One Package: Concurrent CPU + Arc Vulkan + NPU 3720 Execution and Cross-Platform OpenVINO Numerical Bugs on Arrow Lake-S** | [`articles/01-arrow-lake-triad/`](articles/01-arrow-lake-triad/ARTICLE.md) | `Apache-2.0` | [`Boylenet-Labs/triad`](https://github.com/Boylenet-Labs/triad) @ `31c281e490c632c8ba0216be8ab9b6e07a77e59f` | `11/11` `SHA256SUMS`, `5` tests (`tests/test_article_01_consistency.py`) |
| **02** | **4.4 Gbps Bidirectional Over a Debug Port: In-Kernel USB-C `xhci_dbc` Networking, Heterogeneous MPTCP Scheduling (4.322 Gbps Combined), and a `0.002 Gbps` Stall Investigation** | [`articles/02-usbc-multipath/`](articles/02-usbc-multipath/ARTICLE.md) | `GPL-2.0-only` | [`Boylenet-Labs/usbc-net`](https://github.com/Boylenet-Labs/usbc-net) @ `b12ab0f7d6eb9852b3695fa8c1e6555a23572c42` · [`Boylenet-Labs/multipath`](https://github.com/Boylenet-Labs/multipath) @ `9191eb05ee91747ef1234a475f3efaf2a2afd009` | `23/23` `SHA256SUMS`, `9` tests (`articles/02-usbc-multipath/tests/`) |
| **03** | **Extracting Useful Computation from Legacy Turing (`sm_75`) Silicon: Three-Way Kernel Attribution, Evidence-Based Dispatch Boundaries, Quantization Ceilings, and Synthetic 25GbE RoCEv2 Transport** | [`articles/03-turing-sm75/`](articles/03-turing-sm75/ARTICLE.md) | `Apache-2.0` | [`Boylenet-Labs/turing`](https://github.com/Boylenet-Labs/turing) @ `da38d6222c5765f6c509d1daa2ede67fd46c9c7e` | `20/20` `SHA256SUMS`, `8` tests (`articles/03-turing-sm75/tests/`) |
| **04** | **Zero-Spill Sub-3-Bit KV Attention Kernels for Turing GPUs: 512K Residency, Real-LLM Evaluation, and the Limits of Unbiased Inner-Product Key Scaling** | [`articles/04-turing-512k-unbiased-kv/`](articles/04-turing-512k-unbiased-kv/ARTICLE.md) | `Apache-2.0` | `9` self-sealed live-Tesla-T4 JSON receipts bundled verbatim in [`receipts/`](articles/04-turing-512k-unbiased-kv/receipts/MANIFEST.json) (`E36`–`E41`, `E42`, `E43`, `E43b`) | `20/20` `SHA256SUMS`, `2,540` claim-verifier checks (`24/24` mutations) + `7` tests (`articles/04-turing-512k-unbiased-kv/tests/`) |
| **05** | **Single-L2-Norm 1-Bit and Asymmetric Sub-3-Bit KV-Cache Compression on Turing SM75: Eliminating the Division Singularity Across 1M-Token Residency and Real LLMs** | [`articles/05-single-l2-norm-1bit-1m-kv/`](articles/05-single-l2-norm-1bit-1m-kv/paper/paper.md) | `Apache-2.0` | `11` self-sealed live-Tesla-T4 JSON receipts bundled verbatim in [`MANIFEST.json`](articles/05-single-l2-norm-1bit-1m-kv/MANIFEST.json) (`E42`, `E43`, `E43b`, `E44`–`E49`, `E49b`, `E50`) | `23/23` `SHA256SUMS`, `1,952` claim-verifier checks (`34/34` mutations) + `7` tests (`articles/05-single-l2-norm-1bit-1m-kv/tests/`) |

### Article Summaries

- **Article 01 ([`articles/01-arrow-lake-triad/`](articles/01-arrow-lake-triad/ARTICLE.md))** — Single-node CPU vs NPU 3720 vs Arc Vulkan 1.4, full-Triad power additivity using on-package Intel RAPL `pkg`/`psys` MSRs (not external wall-meter watts), 3-node NTP-aligned counterbalanced scaling, Linux reproduction of `openvinotoolkit/openvino#40411`, and a 58-line zero-download standalone reproducer for a distinct `MatMulInteger` (`int32 -> f16`) overflow bug.
- **Article 02 ([`articles/02-usbc-multipath/`](articles/02-usbc-multipath/ARTICLE.md))** — In-kernel Linux `xhci_dbc` L3 networking (`4.379 Gbps` bidirectional debug-port aggregate, `65 µs` min RTT, Bugzilla `#222348`) paired with `1000Mb/s` `MTU 9000` Ethernet under the `usbc_blest` MPTCP scheduler (`4.322 Gbps` combined active-active). Preserves the immutable `0.002 Gbps` `CLOSE-WAIT` stall negative control (`SHA-256 852c5283...`), documents `SO_RCVBUF=4 MiB` stall elimination across all `24/24` v2 physical runs, and separates physical hardware receipts from synthetic `netns` evaluations. Distributed under `GPL-2.0-only` per [`articles/02-usbc-multipath/LICENSE`](articles/02-usbc-multipath/LICENSE).
- **Article 03 ([`articles/03-turing-sm75/`](articles/03-turing-sm75/ARTICLE.md))** — Empirical study of Tesla T4 (`70 W`) and GeForce RTX 2080 Ti (`250 W`) `sm_75` silicon covering three-way FlashAttention-Turing attribution, 72-shape ExLlamaV3 `hgemm_f16acc` crossover boundaries, Humming precision ladder and cubin-patch regression, static Amdahl roofline `NO-GO` proof for SageAttention INT8, inline-PTX `qsa_sm75_tc`, synthetic 25GbE RoCEv2 KV-slab transport (separated from end-to-end serving), KV-codec `ΔPPL` trade-offs, and companion Arrow Lake RAPL edge measurements. Note: raw source receipts (`52` JSON + `1` TXT) reside in the pinned `boylenet-turing` repository; standalone verification checks manifests, figures, checksums, citation schemas, and article consistency, and verifies raw receipts whenever `BOYLENET_TURING_REPO` is provided.
- **Article 04 ([`articles/04-turing-512k-unbiased-kv/`](articles/04-turing-512k-unbiased-kv/ARTICLE.md))** — Pairs real-LLM PyTorch evaluation on `Qwen2.5-1.5B-Instruct` (`<= 8K`, `16` WikiText-2 windows / `4,096` eval tokens, `100` paired NIAH trials/arm, `20`-seed fixed-FP16-V alignment sweep) with `65/65` zero-register-spill Turing `sm_75` PTX kernels (`E36`–`E41`) scaling to physical 32-layer `512K` residency on a single `70 W` Tesla T4 (`K2V3`: `8.57 tok/s` $M=1$ / `65.60 tok/s` $M=16$ projected 32L (1 layer × 32) and `9.35` / `72.49 tok/s` live 32L synthetic-residency in `14,786.2 MiB` NVML; `K2V2`: `9.51` / `68.21 tok/s` projected 32L (1 layer × 32) and `10.20` / `79.84 tok/s` live 32L synthetic-residency in `12,746.2 MiB` NVML). Establishes five empirical boundaries for rotated unbiased inner-product (UIP) key scaling (Layer-0 `k_proj.bias` catastrophe + `14.0 KiB`/seq `K - \mu_k` fix, `4.50x` format-matched 4-bit rotation $\Delta\mathrm{NLL}$ gain, `MMSE × 1.1348` capturing `97.1%–100.2%` of 2-bit WikiText-2 PPL gain + exact `1/\rho` isotropic crossover law, byte-iso `84 B/kv` `K3V2` vs. `K2V3` KL/PPL tradeoff, and the 1-bit `K1V1` noise floor), retains two negative silicon results (`30/30` RMSNorm parity; `0.9833x` warp-shuffle LUT slowdown), bundles all `9` frozen self-sealed JSON receipts (`E36`–`E41`, companion `E42` confirming `6/6` `14,912.7 MiB` `cudaMemGetInfo` readings, `E43`, `E43b`), and ships the offline stdlib verifier [`scripts/verify_paper_claims_v4.py`](articles/04-turing-512k-unbiased-kv/scripts/verify_paper_claims_v4.py).
- **Article 05 ([`articles/05-single-l2-norm-1bit-1m-kv/`](articles/05-single-l2-norm-1bit-1m-kv/paper/paper.md))** — Synthesizes the `11`-receipt live-Tesla-T4 campaign (`E42`–`E50`) spanning four real LLMs (`Qwen2.5-1.5B`, `Qwen2.5-3B`, `Llama-3.2-3B`, `Llama-3.2-1B` $D=64$) and zero-spill `sm_75` CUDA kernels (`K3V2` `512K` and Single-L2-Norm `s_cn` `K1V1` `1M`). Throughout `E42`/`E47`/`E50`, $M=16$ (and `E42` $M=4/8/16$) denotes **shared-prefix / speculative-tree decoding reading one single shared resident KV cache** (not $M$ independent sequences: one single `10.5 GiB` 32L KV cache in `E47`, identical `9.6637 GB` read in `E42`/`E50`). Establishes compiled `84 B/kv` `K3V2` (`E47`: `50/50` PTXAS + `40/40` runtime zero spills, `+1.55%`–`+5.45%` across `16/16` paired ABBA wins spanning `63–81 C` within `<= 1 C` per pair, `3.72x`/`4.37x` lower Softmax KL on `40/40` real `Qwen2.5-1.5B` 4K states (exact K3/V2 integer packing with `0` bit errors; fused-attention `cos = 1.0000000`, `max_abs_err` `7.83e-5` to `1.27e-3`), live 32L `512K` **full-layer transformer decode** over synthetic residency `7.80`/`69.33 tok/s` vs. projected 32L (1 layer × 32) `8.11`/`69.57 tok/s` in `14,784.2 MiB` NVML), proves the closed-form $\sigma_\perp = \sqrt{\pi/2 - 1}\,q_{\mathrm{rms}}\,k_{\mathrm{mc,rms}}$ law (`97.50%`–`99.37%` match, falsifying naive `uip_det` at PPL `120.145`), proves Single-L2-Norm `s_cn` is second-order equivalent to AM-GM `s_eb50` (`0/252` discordant NIAH trials across 3 models; `Qwen2.5-3B` `eb50_g95` `1.71x` NIAH rescue `24/52`, `p = 0.00635` and measured `cn_g90` `1.57x`, `22/52`, `p = 0.0386`, with `cn_g95` not evaluated on `Qwen2.5-3B` NIAH/PPL in `E49` (only `E49` geometry)), and ships compiled `36 B/kv` `E50` `s_cn` kernels (`19/19` zero spills, `-104` SASS instructions, `2 -> 0` FP32 `RCP`, `29/30` K+V & `30/30` K-only pack wins, `10.03x` 1-sparse suppression, `3.92x` faster like-for-like 32-layer `1M` **KV-attention decode** at shared-prefix $M=16$ than `E42` at `37.72 tok/s` live / `37.75 tok/s` projected 32L (1 layer × 32) in `13,880.2 MiB` NVML with 32L W4 weights resident and excluding `2,004.0 MiB` FP16 embeddings — `E42` also records `2.38 tok/s` at $M=1$ adding W4 GEMV — min CUDA-vs-Python cosine `0.99999803` across `64` real layers, and `-9.11` / `-3.61` compiled-kernel 4K PPL rescue via $\gamma=0.90$ damping `cn_g90` across `8/8` windows each vs. undamped `cn_g100` `-1.01`/`-0.22` at `5/8` wins each). Ships [`paper/main.tex`](articles/05-single-l2-norm-1bit-1m-kv/paper/main.tex), [`paper/references.bib`](articles/05-single-l2-norm-1bit-1m-kv/paper/references.bib), [`paper/paper.md`](articles/05-single-l2-norm-1bit-1m-kv/paper/paper.md), `11` verbatim receipts in [`MANIFEST.json`](articles/05-single-l2-norm-1bit-1m-kv/MANIFEST.json), and stdlib verifier [`scripts/verify_paper_claims_v1.py`](articles/05-single-l2-norm-1bit-1m-kv/scripts/verify_paper_claims_v1.py).

## Technical Notes & Addenda

| Addendum | Bundle Path | License | Scope & Epistemic Status | Checksums & Tests |
| --- | --- | --- | --- | --- |
| **Article 03 Addendum (`E35` / `E36`)** | [`articles/03-turing-sm75-addendum-e35-e36/`](articles/03-turing-sm75-addendum-e35-e36/ADDENDUM.md) | `Apache-2.0` | **Part I (Live T4 Silicon):** `E35` vs corrected `E34` at `32K` (`1.185×–1.211×` raw wall attn, `1.055×–1.137×` raw wall layer, `16.7%–19.3%` / `5.8%–13.4%` board energy saved, `24/24` `M >= 2` wins, full `70 W` `0x4` power-cap & `M = 16` shared-FP16 loss qualifications). **Part II (`UNBENCHMARKED / DESIGN ONLY`):** `E36-INT8` single-pass PTX `mma.sync.m16n8k8` + `ldmatrix` theoretical roofline design. | `6/6` `SHA256SUMS`, `4` tests (`tests/test_turing_sm75_e35_e36_addendum.py`) |

## Upcoming & Held Drafts

- **Fabric V2.1 paper** — **Pending live run completion.** Companion source repository: [`Boylenet-Labs/fabric`](https://github.com/Boylenet-Labs/fabric).
- **llama.cpp RPC serialization outline** — [`articles/02-llamacpp-rpc-serialization/OUTLINE.md`](articles/02-llamacpp-rpc-serialization/OUTLINE.md) is **held pending external maintainer review** of open upstream PR `ggml-org/llama.cpp#35331` (Refs `#35157`; local CPU loopback only).

## Related Boylenet Labs Repositories

| Repository | Status at `v1.0.0` | Role |
| --- | --- | --- |
| [`Boylenet-Labs/triad`](https://github.com/Boylenet-Labs/triad) | Live in `Boylenet-Labs` | Arrow Lake CPU + Arc Vulkan + NPU 3720 orchestrator & RAPL telemetry (Article 01 source) |
| [`Boylenet-Labs/fabric`](https://github.com/Boylenet-Labs/fabric) | Live in `Boylenet-Labs` | Disaggregated KV-cache serving runtime (upcoming Fabric V2.1 paper pending live run) |
| [`Boylenet-Labs/turing`](https://github.com/Boylenet-Labs/turing) | Live in `Boylenet-Labs` | Turing `sm_75` kernels, receipts, and charts (Article 03 source) |
| [`Boylenet-Labs/usbc-net`](https://github.com/Boylenet-Labs/usbc-net) | Live in `Boylenet-Labs` | Linux kernel USB-C `xhci_dbc` L3 networking drivers (Article 02 source) |
| [`Boylenet-Labs/multipath`](https://github.com/Boylenet-Labs/multipath) | Live in `Boylenet-Labs` | `usbc_blest` MPTCP scheduler and verification harness (Article 02 source) |
| [`Boylenet-Labs/security-showcase`](https://github.com/Boylenet-Labs/security-showcase) | Live in `Boylenet-Labs` | Security controls, supply-chain provenance gates, and `xhci_dbc` root-cause notes |
| [`Boylenet-Labs/atlas`](https://github.com/Boylenet-Labs/atlas) | Live in `Boylenet-Labs` | Hardware capability, topology, and virtualization-masking profiler (5-tier SHA-256 silicon fingerprinting) |
| [`Boylenet-Labs/grid`](https://github.com/Boylenet-Labs/grid) | Live in `Boylenet-Labs` | Power-aware compute admission solver enforcing NEC 80% branch-circuit limits with fail-closed telemetry gates |
| [`Boylenet-Labs/bench`](https://github.com/Boylenet-Labs/bench) | Live in `Boylenet-Labs` | Deterministic benchmark receipt validation, paired non-parametric statistics, OPSEC scanning, and Replay regression gating |

## Automated & Local Reproducibility Verification

[`.github/workflows/ci.yml`](.github/workflows/ci.yml) runs SHA-pinned GitHub Actions verification for Articles 01–04 (`74/74` bundle checksums, root citation schemas, Articles 01–04 `pytest` suites, and repo-wide `ruff check --no-cache .`). To run full local/reproducibility verification across all five published article bundles (including Article 05) plus the Article 03 addendum:

```bash
# 1. Verify all 97 SHA-256 checksums across the 5 immutable article bundles + 6 addendum checksums
(cd articles/01-arrow-lake-triad && sha256sum -c SHA256SUMS)              # 11/11 OK
(cd articles/02-usbc-multipath && sha256sum -c SHA256SUMS)                 # 23/23 OK
(cd articles/03-turing-sm75 && sha256sum -c SHA256SUMS)                    # 20/20 OK
(cd articles/03-turing-sm75-addendum-e35-e36 && sha256sum -c SHA256SUMS)   # 6/6 OK
(cd articles/04-turing-512k-unbiased-kv && sha256sum -c SHA256SUMS)        # 20/20 OK
(cd articles/05-single-l2-norm-1bit-1m-kv && sha256sum -c SHA256SUMS)      # 23/23 OK

# 2. Run all 5 consistency, citation-schema, checksum, claim-verifier, and OPSEC suites
pytest -v
(cd articles/02-usbc-multipath && pytest -v)
(cd articles/03-turing-sm75 && pytest -v)
(cd articles/04-turing-512k-unbiased-kv && pytest -v)
(cd articles/05-single-l2-norm-1bit-1m-kv && pytest -v)

# 3. Run the Article 04 and Article 05 standalone stdlib claim verifiers directly
python3 -B articles/04-turing-512k-unbiased-kv/scripts/verify_paper_claims_v4.py
python3 -B articles/05-single-l2-norm-1bit-1m-kv/scripts/verify_paper_claims_v1.py
python3 -B -O articles/05-single-l2-norm-1bit-1m-kv/scripts/verify_paper_claims_v1.py

# 4. Lint Python verification scripts and tests
ruff check --no-cache .
```

In standalone CI checkouts without sibling `boylenet-turing` or `boylenet-bench` repositories, the external receipt and `boylenet-bench` checks skip explicitly while all standalone manifest, checksum, CFF 1.2.0 schema, arithmetic, hype-free, symlink, and embedded OPSEC checks run unconditionally.

## Citation, Author & License

- **Citation:** See [`CITATION.cff`](CITATION.cff) (CFF 1.2.0) and [`.zenodo.json`](.zenodo.json) at repository root, plus per-article citation files inside each bundle directory.
- **Author:** Matthew Boyle (`132790785+mcboyle@users.noreply.github.com`), Boylenet Labs.
- **License:** Repository compilation, root metadata, Article 01 (`articles/01-arrow-lake-triad/`), Article 03 (`articles/03-turing-sm75/`), Article 04 (`articles/04-turing-512k-unbiased-kv/`), and Article 05 (`articles/05-single-l2-norm-1bit-1m-kv/`) are licensed under **Apache License 2.0** — see [`LICENSE`](LICENSE). Article 02 (`articles/02-usbc-multipath/`) is licensed under **`GPL-2.0-only`** — see [`articles/02-usbc-multipath/LICENSE`](articles/02-usbc-multipath/LICENSE).
