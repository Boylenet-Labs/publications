# Boylenet Labs Publication #2: `boylenet-usbc-net` + `boylenet-multipath`

Reproducible companion bundle for **"4.4 Gbps Bidirectional Over a Debug Port: In-Kernel USB-C `xhci_dbc` Networking, Heterogeneous MPTCP Scheduling (4.322 Gbps Combined), and a 0.002 Gbps Stall Investigation"** (version `1.0.0`).

- **Main paper:** [`ARTICLE.md`](ARTICLE.md)
- **Pinned sources:**
  - `mcboyle/boylenet-usbc-net` @ `b12ab0f7d6eb9852b3695fa8c1e6555a23572c42` (`GPL-2.0-only`, `crc32c_ring_bench.c` is `MIT`)
  - `mcboyle/boylenet-multipath` @ `9191eb05ee91747ef1234a475f3efaf2a2afd009` (`GPL-2.0-only`)
- **Immutable negative control:** [`receipts/physical_usbc_blest_active_active.json`](receipts/physical_usbc_blest_active_active.json) (`SHA-256: 852c52839d1f616f8c6cd1414202ab1f18abb305e093a71621229e2314c4a388`)
- **Figures:** [`figures/`](figures/) (SVG + PNG + `MANIFEST.json`, regenerated via `scripts/generate_figures.py`)
- **Citation metadata:** [`CITATION.cff`](CITATION.cff), [`references.bib`](references.bib), [`.zenodo.json`](.zenodo.json)
- **Checksums:** [`SHA256SUMS`](SHA256SUMS)

## Verify Locally

```bash
sha256sum -c SHA256SUMS
pytest -v
ruff check .
```

Licensed under **`GPL-2.0-only`** (see [`LICENSE`](LICENSE)).
