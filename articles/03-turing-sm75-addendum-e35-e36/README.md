# Publication #3 Technical Addendum — Turing (`sm_75`) 32K Decode (`E35` Validated vs `E34`) & `E36-INT8` Design

Companion technical addendum to **[Article 03 — Extracting Useful Computation from Legacy Turing (`sm_75`) Silicon](../03-turing-sm75/ARTICLE.md)**, preserving the immutable `v1.0.0` Article 03 bundle untouched while publishing:

1. **Part I (Verified Live Measured Silicon Results):** Same-process Tesla T4 (`sm_75`, `70 W` TDP, `32,768` context, `3` paired seeds) evaluation of `E35` vs corrected `E34` and shared-KV FP16 (`fp16_gqa_shared`), leading with raw wall-time and NVML board energy and explicitly retaining every independent audit qualification.
2. **Part II (Explicitly Labeled Theoretical Architecture Design — UNBENCHMARKED / DESIGN ONLY):** Forensic root-cause diagnosis of `E35`'s `M = 8..16` KV re-read and SMEM scratchpad bottleneck plus the pre-measurement `E36-INT8` single-pass PTX `mma.sync.aligned.m16n8k8` + `ldmatrix` blueprint.

**Author:** Matthew Boyle (`132790785+mcboyle@users.noreply.github.com`)  
**Version:** `1.0.0`  
**License:** Apache-2.0 (see repository [`LICENSE`](../../LICENSE))

## Bundle Contents

- [`ADDENDUM.md`](ADDENDUM.md) — Publication-grade technical addendum separating Part I live Tesla T4 measurements from Part II unbenchmarked theoretical design.
- [`receipts/e35_validated_vs_e34_32k_receipt.json`](receipts/e35_validated_vs_e34_32k_receipt.json) — Immutable strict RFC 8259 live Tesla T4 receipt (`309,746` bytes; file SHA-256 `b7bb766a37bf85c65d8c0512dac82f0d4236b251e51044e6c4326501c22bd337`; canonical internal `receipt_sha256` `3d41828b60db034ccb68e39bbbe4526a8d6afc47f3d7d2f5cf38f0fb4386b01f`).
- [`receipts/MANIFEST.json`](receipts/MANIFEST.json) — Provenance manifest indexing receipt, harness script, and embedded CUDA source SHA-256 hashes.
- [`CITATION.cff`](CITATION.cff) and [`.zenodo.json`](.zenodo.json) — CFF 1.2.0-validated citation and archival metadata.
- [`SHA256SUMS`](SHA256SUMS) — Checksums covering all `6` tracked deliverables in this addendum bundle.

## Verification

From repository root:

```bash
# 1. Verify all 6 addendum bundle SHA-256 checksums
(cd articles/03-turing-sm75-addendum-e35-e36 && sha256sum -c SHA256SUMS)

# 2. Run automated receipt-recomputation, epistemic-separation, CFF/Zenodo, and OPSEC tests
pytest -v tests/test_turing_sm75_e35_e36_addendum.py

# 3. Lint verification suite
ruff check --no-cache .
```
