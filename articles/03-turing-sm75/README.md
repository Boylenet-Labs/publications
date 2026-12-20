# Boylenet Labs Publication #3 — Legacy Turing (`sm_75`) Silicon Acceleration

Local staged companion bundle for **[`ARTICLE.md`](ARTICLE.md)**, pinned to [`mcboyle/boylenet-turing`](https://github.com/mcboyle/boylenet-turing) commit `da38d6222c5765f6c509d1daa2ede67fd46c9c7e` (`52` strict RFC 8259 JSON receipts + `1` PCIe offload text receipt = `53` receipt files, `9` verified PNG figures).

**Author:** Matthew Boyle (`132790785+mcboyle@users.noreply.github.com`)  
**Version:** `1.0.0`  
**License:** Apache-2.0 (see [`LICENSE`](LICENSE))

## Bundle Contents

- [`ARTICLE.md`](ARTICLE.md) — Full systems engineering paper covering Turing `sm_75` ceilings, three-way `FlashAttention-Turing` attribution, `72`-shape `ExLlamaV3` `hgemm_f16acc` crossover, `Humming` precision ladder & cubin-patch regression, static `SageAttention` `NO-GO` roofline, `4`-engine real serving matrix, `qsa_sm75_tc` (`M1`), synthetic `25GbE` `RoCEv2` KV-slab transport, `ΔPPL` codec trade-offs, and companion Arrow Lake RAPL edge economics.
- [`figures/`](figures/) — All `9` PNG charts copied verbatim from `mcboyle/boylenet-turing/charts/`, indexed in [`figures/MANIFEST.json`](figures/MANIFEST.json).
- [`receipts/MANIFEST.json`](receipts/MANIFEST.json) — SHA-256 provenance manifest for all `52` JSON receipts + `1` text receipt in `mcboyle/boylenet-turing` (`da38d6222c5765f6c509d1daa2ede67fd46c9c7e`).
- [`SHA256SUMS`](SHA256SUMS) — Checksums covering all tracked bundle deliverables (`ARTICLE.md`, `README.md`, `LICENSE`, `pyproject.toml`, `.gitignore`, citation metadata, manifests, all `9` PNGs, and `tests/test_pub03_consistency.py`).
- [`CITATION.cff`](CITATION.cff), [`references.bib`](references.bib), [`.zenodo.json`](.zenodo.json) — CFF 1.2.0-validated citation and archival metadata.
- [`tests/test_pub03_consistency.py`](tests/test_pub03_consistency.py) — Automated receipt-consistency (when source checkout is supplied), CFF 1.2.0 `jsonschema` validation, binary-GiB, hype-hygiene, figure-integrity, symlink, embedded regex OPSEC scan (always runs standalone with Rule 7 positive controls), and optional external `boylenet-bench opsec-check` suite.

## Verification

```bash
# Verify checksums for every tracked bundle deliverable
sha256sum -c SHA256SUMS

# Verify headline metrics and table cells in ARTICLE.md against source receipts
# (receipt checks skip explicitly if no local boylenet-turing checkout is found;
#  bundle checksum, CFF schema, hype, MiB/GiB, symlink, and embedded OPSEC tests always run)
BOYLENET_TURING_REPO=/path/to/boylenet-turing pytest -v

# Lint and format-check Python test suite
ruff check --no-cache .
ruff format --check .

# Run external OPSEC hygiene scan (when boylenet-bench is installed or in sibling checkout)
boylenet-bench opsec-check --self-test && boylenet-bench opsec-check .
```
