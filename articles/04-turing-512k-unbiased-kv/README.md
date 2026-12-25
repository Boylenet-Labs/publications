# Boylenet Labs Publication #4 — Zero-Spill Sub-3-Bit KV Attention Kernels for Turing (`sm_75`) GPUs

Reproducible archival bundle for **[`ARTICLE.md`](ARTICLE.md)** (*Zero-Spill Sub-3-Bit KV Attention Kernels for Turing GPUs: 512K Residency, Real-LLM Evaluation, and the Limits of Unbiased Inner-Product Key Scaling*), bundling all `9` frozen self-sealed live-Tesla-T4 JSON receipts (`8` primary `E36`–`E41`/`E43`/`E43b` receipts + `1` companion `E42` receipt verifying the `6` `cudaMemGetInfo` `14,912.7 MiB` readings on driver `580.82.07`), the offline claim verifier, citation metadata, checksums, and automated consistency tests.

**Author:** Matthew Boyle (`132790785+mcboyle@users.noreply.github.com`), Boylenet Labs  
**Version:** `1.0.0`  
**License:** Apache-2.0 (see [`LICENSE`](LICENSE))

## Archival Note on Public Bundle & Manuscript Fidelity

[`ARTICLE.md`](ARTICLE.md) presents the public archival `v4` manuscript with all `15` tables, equations, statistical caveats, threats to validity, and `22` primary SHA-256 provenance digests intact, alongside updated public-bundle artifact availability disclosures in §10.3. All `8` primary frozen self-sealed live-Tesla-T4 JSON receipts (`E36`–`E41`, `E43`, `E43b`) plus the companion `E42` `cudaMemGetInfo` receipt ship unmodified under [`receipts/`](receipts/) with their original canonical SHA-256 self-seals (the eight primary seals match Table 15 bit-for-bit; the companion `E42` seal is recorded in [`receipts/MANIFEST.json`](receipts/MANIFEST.json)), so [`scripts/verify_paper_claims_v4.py`](scripts/verify_paper_claims_v4.py) executes 100% offline directly against the immutable receipts.

## Bundle Contents

- [`ARTICLE.md`](ARTICLE.md) — Full research paper pairing real-LLM PyTorch evaluation on `Qwen2.5-1.5B-Instruct` (`<= 8K`, `16` WikiText-2 windows, `100` paired NIAH trials/arm, `20`-seed fixed-V alignment sweep) with `65/65` zero-spill `sm_75` PTX kernels (`E36`–`E41`) scaling to physical 32-layer `512K` residency on a single `70 W` Tesla T4 (`K2V3`: `8.57 tok/s` $M=1$ / `65.60 tok/s` $M=16$ projected 32L (1 layer × 32) and `9.35` / `72.49 tok/s` live 32L synthetic-residency in `14,786.2 MiB` NVML; `K2V2`: `9.51` / `68.21 tok/s` projected 32L (1 layer × 32) and `10.20` / `79.84 tok/s` live 32L synthetic-residency in `12,746.2 MiB` NVML). Explicitly retains two negative silicon results (`30/30` RMSNorm parity; `0.9833x` warp-shuffle Lloyd-Max LUT slowdown), the 1-bit `K1V1` noise floor, `42/120` NVML energy wins (`78/120` ties), full `embed_tokens` + `lm_head` (`2,004.0 MiB` FP16) accounting, and the remaining kernel-vs-simulation gap (`K - \mu_k` and `s4r64` not yet integrated into the CUDA kernels).
- [`receipts/`](receipts/) — All `9` frozen, self-sealed live-Tesla-T4 JSON receipts (`E36`–`E41`, `E42`, `E43`, `E43b`), indexed with exact byte counts, file SHA-256 digests, and canonical self-seal digests in [`receipts/MANIFEST.json`](receipts/MANIFEST.json).
- [`scripts/verify_paper_claims_v4.py`](scripts/verify_paper_claims_v4.py) — Stdlib-only automated fact-checker verifying all `9/9` receipt self-seals, all `6` `E42` `14,912.7 MiB` `cudaMemGetInfo` readings and active-load NVML/CUDA free-memory parity (`939.8` & `709.8 MiB`), numeric data cells and checked verdict/flag columns across Tables 1–15, scoped headline prose assertions, generic PII/OPSEC hygiene regexes, and `24/24` fail-closed negative mutation self-tests (`2,540` total checks).
- [`tests/test_pub04_consistency.py`](tests/test_pub04_consistency.py) — Automated `pytest` suite checking `SHA256SUMS`, `receipts/MANIFEST.json` + strict RFC 8259 JSON, `CITATION.cff` CFF 1.2.0 `jsonschema` validation (with Rule 7 positive control), `.zenodo.json` strict RFC 8259 & no-`"doi"` invariant, `references.bib` key and citation integrity, direct execution of `scripts/verify_paper_claims_v4.py` (including its `24/24` negative mutation suite and fail-closed `E42` mutation check), and a full-bundle OPSEC scan with Rule 7 positive controls.
- [`CITATION.cff`](CITATION.cff), [`references.bib`](references.bib), [`.zenodo.json`](.zenodo.json) — CFF 1.2.0-validated citation, BibTeX, and Zenodo archival metadata.
- [`SHA256SUMS`](SHA256SUMS) — Immutable SHA-256 checksums covering every tracked deliverable in this bundle.

## Verification

```bash
# 1. Verify SHA-256 checksums for every tracked bundle deliverable
sha256sum -c SHA256SUMS

# 2. Run the standalone stdlib claim verifier directly (9/9 receipts + 24/24 negative mutations)
python3 -B scripts/verify_paper_claims_v4.py

# 3. Run the full pytest consistency, CFF 1.2.0 schema, E42, BibTeX, and OPSEC suite
pytest -v

# 4. Lint Python verification scripts and tests
ruff check --no-cache .
```
