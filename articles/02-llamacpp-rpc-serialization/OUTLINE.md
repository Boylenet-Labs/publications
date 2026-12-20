# Publication #2 — Companion Outline: Diagnosing the Staggered-Decode Collapse in `ggml-org/llama.cpp#35157`

> **STATUS: `DRAFT — HELD PENDING EXTERNAL MAINTAINER REVIEW`**
>
> Upstream PR **`ggml-org/llama.cpp#35331`** (referencing issue `#35157`) is **OPEN** and awaiting external maintainer review. Do **not** publish, announce, or finalize this article until external maintainer review completes. All figures below come from **local CPU loopback RPC (`127.0.0.1`) verification only** — zero GPU execution.

**Target Repository / Base Commit:** `ggml-org/llama.cpp` `18e1bd7e513971330432b4d0f5b217cf5237dbc1` (tag `b13548`; issue `#35157` filed against `630552ef9`)  
**Open Upstream PR:** `ggml-org/llama.cpp#35331` (Refs `#35157`, awaiting maintainer review)  
**Draft Patch Artifact:** `b1b_35157_draft.patch` (`v3 R2`, `808` lines, `5` files changed, `+416/-113`, `PATCH-SHA256: 766cf2196e75d8ac55f756bae84d2117271cec07da0db62cb301a7ff7e48556b`)  
**Internal Review Status:** Independent internal cross-family code review passed (`0` blockers, `3` non-blocking advisories)  
**Working Title:** *How a Non-Adjacent Slot Gap Triggered an Estimated 87–141× RPC Graph-Serialization Blowup on Hybrid `tiny-qwen35` (and 17.7× on `tiny-llama`) in `llama.cpp`*

---

## 1. Proposed Narrative Arc & Section Outline

1. **Hook — The Paradox in `#35157`:**
   - Why 16 synchronous requests running `-sm tensor -np 16` over RPC hit ~100% graph reuse, while **2 staggered requests** collapsed ~20× slower on the reporter's GB300 setup (and **`4.69–4.92×`** slower on CPU loopback alone: `205.76 ms → 965.41–1,011.46 ms` `itl_p50`).
2. **Stage 1 (Trigger) — Non-Unified KV + `sequential = true` Batch Splitting:**
   - Without `-kvu` (`--kv-unified`), `tools/server/server.cpp:159` leaves `kv_unified = false` for fixed `-np 16`.
   - `llama_memory_hybrid::init_batch()` and `llama_kv_cache::init_batch()` pass `sequential = true` to `llama_batch_allocr::split_equal()`.
   - Staggered requests land on non-adjacent slots (e.g., `[slot 4, slot 0]`), splitting every decode step into alternating 1-token ubatches and collapsing graph reuse from **`93.8%` → `2.1%` (`+1/48` overlap tokens)**; adding `-kvu` restores **`93.8%` (`+45/48`)** on the identical `[4, 0]` slots.
3. **Stage 2 (Amplifier) — Unbounded `serialize_graph()` Recursion & `GRAPH_CACHE_MAX` Full Wipe:**
   - Every rebuilt subgraph gets a fresh `uid` (`~129` subgraphs/device on a 64-layer hybrid Qwen3.5 topology).
   - `add_tensor()` / `serialize_graph()` in `ggml-rpc.cpp` lacks a subgraph boundary cut and walks `tensor->src[]` all the way back to Layer 0 (`1,869.4` avg / `3,725` max tensors per subgraph on `tiny-qwen35.gguf`; `523.0` avg / `1,003` max on `tiny-llama.gguf` even with `uid=0` = `0`).
   - At `GRAPH_CACHE_MAX = 1024`, `stored_graphs[device].clear()` wipes the entire map instead of evicting FIFO.
4. **Surgical Fix (`v3 R2`, `RPC v12 → v13` Fail-Closed Bump):**
   - **Boundary cut** inside `serialize_graph()` (`view_src`/`view_offs` preserved, external inputs normalized to `op = GGML_OP_NONE` with cleared `src[]`).
   - **Backend fusion aliasing guards** (`ggml-metal-fusion.cpp`, `ggml-cuda/fusion.cu`, `ggml-sycl/topk-moe.cpp`): remove overly broad `same_memory()` exemption while preserving nested-view `CPY src[1]` (GDN state caches) and non-boundary exact in-place elementwise fusions (`NORM_MUL`, `NORM_MUL_ADD`, `SNAKE`, `ADD_CHAIN`, `MUL_MAT_ADD`).
   - **Lockstep `rpc_fifo_graph_cache<Value>` + async `retired_graphs` lifetime queue:** drain evicted/replaced/`uid=0` graphs only after `ggml_backend_synchronize()`, with allocation-free rollback on serialization/enqueue failure and `#pragma pack(pop)` alignment placement verified under UBSan.
   - **Protocol safety (`RPC_PROTO_MAJOR_VERSION 12 → 13`):** reject mixed-version clients/servers cleanly at `HELLO` instead of silently desyncing at entry `1,025`.
5. **Estimated Wire Reduction & Measured CPU-Loopback Latency Results:**
   - Exact headline comparison and honest decomposition separating **patch-only** speedup (`3.90–4.76×` `itl_p50` on CPU loopback `tiny-qwen35.gguf`) from **patch + `-kvu`** combined speedup (`19.65–20.06×` `req_id`-matched, `19.15–20.59×` cross-paired vs unpatched non-`-kvu` baseline on `staggered_2req` `itl_p50`). Note `tiny-llama.gguf` wire reduction is `17.7×` (all wire MiB figures are **estimated** at `296 B/tensor`, not NIC packet captures).
6. **Honest Limitations & Follow-Up Scope (`#35158` Cross-Reference):**
   - Brief closing note linking `llama.cpp#35158` (knapsack attention-layer replication) and explaining why fixing `#35157` (or passing `-kvu`) must come before benchmarking replication.

---

## 2. Evidence Checklist (Source JSONs Not Bundled in This Repo Yet)

| Metric | Baseline (`v12`) | Patched `v2` / `v3 R2` (`v13.0.0`) | Delta |
| --- | ---: | ---: | ---: |
| `qwen35_default` est. wire MiB (`296 B/tensor`) | `19,108.29 MiB` (`1,869.4` avg, `3,725` max) | **`219.89 MiB`** (`20.68` avg, `80` max) | **`86.9×` est. reduction** |
| `qwen35_kvu` est. wire MiB (`296 B/tensor`) | `11,166.60 MiB` (`1,853.6` avg, `3,724` max) | **`79.37 MiB`** (`12.33` avg, `80` max) | **`140.7×` est. reduction** |
| `llama_default` (`uid0=0`) est. wire MiB | `902.14 MiB` (`523.0` avg, `1,003` max) | **`51.00 MiB`** (`25.74` avg, `39` max) | **`17.7×` est. reduction** |
| `cache_clears` across all 3 suites | `14` / `3` / `5` | **`0` / `0` / `0`** | Full wipes eliminated |
| `qwen35_default` `single_1req` `itl_p50` | `205.76 ms` (`itl_max 3,896.34 ms`) | **`43.25 ms`** (`itl_max 123.89 ms`) | **`4.76×` p50 / `31.4×` max** |
| `qwen35_default` `staggered_2req` `itl_p50` | `965.41–1,011.46 ms` | **`247.68–255.28 ms`** | **`3.90–3.96×` p50** |
| `qwen35_kvu` `staggered_2req` `itl_p50` | `197.38–198.34 ms` | **`49.13–50.41 ms`** | **`3.92–4.04×` vs base-kvu; `19.65–20.06×` (`19.15–20.59×` cross) vs base-default** |
| `qwen35_default` `staggered_4req` `itl_p50` | `197.92 ms` | **`48.00–48.84 ms`** | **`4.05–4.12×` p50** |
| Greedy 24-token parity vs local CPU | reference | **`True`** (`tiny-qwen35.gguf` & `tiny-llama.gguf`) | **Token-identical (24/24 greedy tokens)** |
| ASan/UBSan async FIFO + rollback + overlap tests | RED: heap-use-after-free & alias bypass | GREEN (`6,427` dev0 + `3` dev1 jobs, `16` OOM-injection sites, B1/B2 controls) | Clean (`0` leaks / `0` UB) |
| `test-backend-ops` (`CPU`, 7 ops) | — | **`2,105 / 2,105`** passed (`34,642` group check OK) | Clean |
| Bidirectional `HELLO` mismatch (`v12 ↔ v13`) | silent desync risk | **`rc=1`, `RPC server version mismatch: 12.0.0`** | Fail-closed |

*Ratio provenance note:* An earlier planning note cited `4.2–19.9×` (where `19.9×` approximates mean/mean `988.44 / 49.77 = 19.86×` and `4.2×` mixes suites); use the exact per-scenario ratios above once raw JSON receipts are bundled in this repo.

---

## 3. Pre-Publication Gates (Mandatory Before Drafting Full Article)

- [ ] **External maintainer review on open PR `ggml-org/llama.cpp#35331`** (Refs `#35157`) — wait for maintainer feedback before drafting or publishing prose.
- [ ] **Bundle SHA-256-verified raw JSON receipts** (`b1b_35157_repro_baseline.json`, `b1b_35157_repro_patched_v2.json`, and any post-review re-run receipt) under `articles/02-llamacpp-rpc-serialization/receipts/`.
- [ ] **GPU backend compilation & execution evidence** (currently `COULD NOT LOOK` — no `nvcc`, Metal SDK, or `icpx` on CPU loopback test host).
- [ ] **Clean test scratch artifact** (`test_d2_overlap`) and keep pre-existing upstream UBSan note (`rpc_server::deserialize_tensors` `wire.id` binding) strictly separated.
- [ ] **Full automated parity test** (`tests/test_article_02_consistency.py`) + 12-class OPSEC `0` check + explicit human release approval.
