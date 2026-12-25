"""Automated consistency, receipt-parity, epistemic-separation, and OPSEC tests
for Publication #3 Technical Addendum (E35 validated vs E34 + E36-INT8 design).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sys
from pathlib import Path
from typing import Any

import jsonschema
import yaml

ROOT = Path(__file__).resolve().parent.parent
ADDENDUM_DIR = ROOT / "articles" / "03-turing-sm75-addendum-e35-e36"
ADDENDUM_MD = ADDENDUM_DIR / "ADDENDUM.md"
ADDENDUM_README = ADDENDUM_DIR / "README.md"
ADDENDUM_CFF = ADDENDUM_DIR / "CITATION.cff"
ADDENDUM_ZENODO = ADDENDUM_DIR / ".zenodo.json"
ADDENDUM_SHA256SUMS = ADDENDUM_DIR / "SHA256SUMS"
RECEIPT_MANIFEST = ADDENDUM_DIR / "receipts" / "MANIFEST.json"
RECEIPT_PATH = ADDENDUM_DIR / "receipts" / "e35_validated_vs_e34_32k_receipt.json"

EXPECTED_RECEIPT_FILE_SHA256 = "b7bb766a37bf85c65d8c0512dac82f0d4236b251e51044e6c4326501c22bd337"
EXPECTED_CANONICAL_SHA256 = "3d41828b60db034ccb68e39bbbe4526a8d6afc47f3d7d2f5cf38f0fb4386b01f"
EXPECTED_SCRIPT_SHA256 = "f3556d06f5b82463fd8653e7acfb8185d12b8aaa48bbab616c4b98e35c24e379"
EXPECTED_CUDA_SHA256 = "b2e266f5da4a82a09fd052c3d89ab5c20c42e0b8db76b3b58ae617fcfc1dc1db"
EXPECTED_ARCHIVED_E34_SHA256 = "a6736e0906af32026588650fe49d936a2ffa569b37aa9d243bf5378f14ec6083"
EXPECTED_BUNDLE_FILES = {
    ".zenodo.json",
    "ADDENDUM.md",
    "CITATION.cff",
    "README.md",
    "receipts/MANIFEST.json",
    "receipts/e35_validated_vs_e34_32k_receipt.json",
}

PROHIBITED_HYPE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bworld[- ]record\b", re.IGNORECASE),
    re.compile(r"\bunbeatable\b", re.IGNORECASE),
    re.compile(r"\bstate[- ]of[- ]the[- ]art\b", re.IGNORECASE),
    re.compile(r"\bsota\b", re.IGNORECASE),
    re.compile(r"\brevolutionary\b", re.IGNORECASE),
    re.compile(r"\bgroundbreaking\b", re.IGNORECASE),
    re.compile(r"\bunprecedented\b", re.IGNORECASE),
    re.compile(r"\bflawless\b", re.IGNORECASE),
    re.compile(r"\bmiraculous\b", re.IGNORECASE),
    re.compile(r"\bblazingly\b", re.IGNORECASE),
    re.compile(r"\bunmatched\b", re.IGNORECASE),
    re.compile(r"\bbest[- ]in[- ]class\b", re.IGNORECASE),
    re.compile(r"\bbreakthrough\b", re.IGNORECASE),
)

# Synthetic OPSEC regexes built via concatenation so self-scans stay clean.
OPSEC_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "private_ipv4",
        re.compile(
            r"(?<![\d.])(?:"
            r"10\.(?:\d{1,3}\.){2}\d{1,3}"
            r"|172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3}"
            r"|192\.168\.\d{1,3}\.\d{1,3}"
            r"|100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d{1,3}\.\d{1,3}"
            r"|169\.254\.\d{1,3}\.\d{1,3}"
            r")(?![\d.])"
        ),
    ),
    (
        "internal_hostname",
        re.compile(
            r"\b(?:"
            + r"no"
            + r"de\d+|b"
            + r"m-[a-z0-9-]+|hu"
            + r"b-[a-z0-9-]+|es"
            + r"xi\d+|ws"
            + r"01|battle"
            + r"station)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "local_abs_path",
        re.compile(r"/" + r"(?:ho" + r"me|Us" + r"ers|ro" + r"ot|var/" + r"tmp)/[A-Za-z0-9._-]+"),
    ),
    (
        "secret_token",
        re.compile(
            r"\bgh"
            + r"[pousr]_[A-Za-z0-9]{20,}"
            + r"|\bgithub_"
            + r"pat_[A-Za-z0-9_]{22,}"
            + r"|\bs"
            + r"k-[A-Za-z0-9_-]{20,}"
            + r"|\bAK"
            + r"IA[0-9A-Z]{16}\b"
            + r"|\bBe"
            + r"arer\s+[A-Za-z0-9._-]{20,}"
            + r"|BEG"
            + r"IN [A-Z0-9 ]*PRIV"
            + r"ATE KEY"
        ),
    ),
    (
        "non_noreply_email",
        re.compile(
            r"(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]+@"
            r"(?!users\.noreply\.github\.com\b|users\.noreply\.gitlab\.com\b)"
            r"[A-Za-z0-9.-]+\.[A-Za-z]{2,}"
        ),
    ),
    (
        "pending_marker",
        re.compile(
            r"\b(?:"
            + "TO"
            + "DO|"
            + "TB"
            + "D|"
            + "FIX"
            + "ME|"
            + "PLACE"
            + "HOLDER|"
            + "W"
            + "IP|"
            + "X"
            + r"XX)\b"
        ),
    ),
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_strict_json(path: Path) -> dict[str, Any]:
    def _reject_const(token: str) -> None:
        raise ValueError(f"Non-RFC-8259 token {token!r} in {path}")

    def _reject_dupes(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for key, value in pairs:
            if key in out:
                raise ValueError(f"Duplicate JSON key {key!r} in {path}")
            out[key] = value
        return out

    data = json.loads(
        path.read_text(encoding="utf-8"),
        parse_constant=_reject_const,
        object_pairs_hook=_reject_dupes,
    )
    if not isinstance(data, dict):
        raise TypeError(f"Expected JSON object in {path}, got {type(data).__name__}")
    return data


def _amean(values: list[float]) -> float:
    return sum(values) / len(values)


def _gmean(values: list[float]) -> float:
    return math.prod(values) ** (1.0 / len(values))


def _parse_markdown_table(section_text: str) -> list[list[str]]:
    table_lines = [line for line in section_text.splitlines() if line.startswith("|")]
    if len(table_lines) < 3:
        raise ValueError("Markdown table not found or missing data rows")
    data_rows: list[list[str]] = []
    for line in table_lines[2:]:
        data_rows.append([cell.strip() for cell in line.strip().strip("|").split("|")])
    return data_rows


def _scan_opsec(text: str) -> list[str]:
    hits: list[str] = []
    for lineno, line in enumerate(text.splitlines(), start=1):
        for name, pat in OPSEC_RULES:
            if pat.search(line):
                hits.append(f"L{lineno}:{name}")
    return hits


def test_addendum_sha256sums_manifest_and_canonical_receipt_hash() -> None:
    entries: dict[str, str] = {}
    for line in ADDENDUM_SHA256SUMS.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        digest, rel = line.split("  ", 1)
        entries[rel] = digest

    assert set(entries) == EXPECTED_BUNDLE_FILES
    for rel, expected_digest in entries.items():
        target = ADDENDUM_DIR / rel
        assert target.is_file(), f"Missing SHA256SUMS target: {rel}"
        assert _sha256(target) == expected_digest, f"SHA-256 mismatch for {rel}"

    manifest = _load_strict_json(RECEIPT_MANIFEST)
    assert manifest["schema"] == "boylenet.labs.receipt_manifest.v1"
    assert len(manifest["files"]) == 1
    rec_meta = manifest["files"][0]
    assert rec_meta["local_path"] == "receipts/e35_validated_vs_e34_32k_receipt.json"
    assert rec_meta["bytes"] == RECEIPT_PATH.stat().st_size == 309746
    assert rec_meta["sha256"] == _sha256(RECEIPT_PATH) == EXPECTED_RECEIPT_FILE_SHA256
    assert rec_meta["canonical_receipt_sha256"] == EXPECTED_CANONICAL_SHA256
    assert rec_meta["script_sha256"] == EXPECTED_SCRIPT_SHA256
    assert rec_meta["cuda_source_sha256"] == EXPECTED_CUDA_SHA256
    assert rec_meta["archived_e34_receipt_sha256"] == EXPECTED_ARCHIVED_E34_SHA256

    receipt = _load_strict_json(RECEIPT_PATH)
    assert receipt["simulation_only"] is False
    assert receipt["status"] == "COMPLETE"
    assert receipt["verdict"] == "E35_BEATS_E34"
    assert receipt["script_sha256"] == EXPECTED_SCRIPT_SHA256
    assert receipt["cuda_source_sha256"] == EXPECTED_CUDA_SHA256
    assert receipt["receipt_sha256"] == EXPECTED_CANONICAL_SHA256
    assert receipt["archived_e34_context"]["receipt_sha256"] == EXPECTED_ARCHIVED_E34_SHA256

    payload_without_hash = {k: v for k, v in receipt.items() if k != "receipt_sha256"}
    canonical = json.dumps(payload_without_hash, sort_keys=True, separators=(",", ":")).encode()
    assert hashlib.sha256(canonical).hexdigest() == EXPECTED_CANONICAL_SHA256


def test_addendum_tables_recompute_verbatim_from_raw_trials() -> None:
    receipt = _load_strict_json(RECEIPT_PATH)
    text = ADDENDUM_MD.read_text(encoding="utf-8")

    # 1. Audit all raw arm-trials: counts, throttle bits, clock scaling, timing & controls
    arm_trials = 0
    total_blocks = 0
    total_iters = 0
    min_iters_block = 10**9
    throttle_0x4 = 0
    hybrid_trials = 0
    hybrid_0x4 = 0
    max_disc_wall = 0.0
    max_disc_cuda = 0.0
    neg_cos: list[float] = []
    min_e35_cos = {"attention": 2.0, "layer": 2.0}
    max_e35_abs = {"attention": 0.0, "layer": 0.0}
    max_e35_rel_l2 = {"attention": 0.0, "layer": 0.0}
    max_e35_e34_diff = {"attention": 0.0, "layer": 0.0}
    min_layer_no_res = 2.0
    ref_clk = float(receipt["protocol"]["reference_clock_mhz"])

    for regime in ("attention", "layer"):
        for m_str, trials in receipt["trials"][regime].items():
            for tr in trials:
                diag = tr.get("diagnostics", {})
                if "negative_control_unrotated_output" in diag:
                    nc = diag["negative_control_unrotated_output"]
                    assert nc["rejected"] is True
                    neg_cos.append(float(nc["cosine"]))
                if "e35_vs_e34_direct" in diag:
                    max_e35_e34_diff[regime] = max(
                        max_e35_e34_diff[regime], float(diag["e35_vs_e34_direct"]["max_abs_err"])
                    )
                for arm_name, arm in tr["arms"].items():
                    arm_trials += 1
                    blks = arm["timed_iters_per_block"]
                    total_blocks += len(blks)
                    total_iters += sum(blks)
                    min_iters_block = min(min_iters_block, min(blks))

                    ms = float(arm["ms"])
                    wall_ms = float(arm["wall_ms"])
                    sm_clk = float(arm["sm_clock_mhz"])
                    ms_1335 = float(arm["ms_at_1335mhz"])
                    expected_1335 = ms * sm_clk / ref_clk
                    assert abs(ms_1335 - expected_1335) / expected_1335 < 2e-5
                    max_disc_wall = max(max_disc_wall, abs(wall_ms - ms) / wall_ms)
                    max_disc_cuda = max(max_disc_cuda, abs(wall_ms - ms) / ms)

                    bits = arm["throttle_reason_bits"]
                    if isinstance(bits, list):
                        has_0x4 = any(int(str(b), 0) & 0x4 for b in bits)
                    else:
                        has_0x4 = bool(int(str(bits), 0) & 0x4)
                    if has_0x4:
                        throttle_0x4 += 1
                    if arm_name in {"e34_hybrid", "e35_hybrid"}:
                        hybrid_trials += 1
                        if has_0x4:
                            hybrid_0x4 += 1
                    corr = arm["correctness"]
                    assert corr["pass"] is True
                    if arm_name == "e35_hybrid":
                        min_e35_cos[regime] = min(min_e35_cos[regime], float(corr["cosine"]))
                        max_e35_abs[regime] = max(max_e35_abs[regime], float(corr["max_abs_err"]))
                        max_e35_rel_l2[regime] = max(
                            max_e35_rel_l2[regime], float(corr["rel_l2_err"])
                        )
                    if regime == "layer" and arm_name in {"e34_hybrid", "e35_hybrid"}:
                        min_layer_no_res = min(
                            min_layer_no_res, float(corr["cosine_without_residual_input"])
                        )
            m_val = int(m_str)
            if m_val >= 2:
                # Raw unaligned NVML counter deltas preserve every M>=2 paired E35 win
                for tr in trials:
                    e34_raw_e = float(tr["arms"]["e34_hybrid"]["mj_per_tok_32L_raw_counter_delta"])
                    e35_raw_e = float(tr["arms"]["e35_hybrid"]["mj_per_tok_32L_raw_counter_delta"])
                    assert e35_raw_e < e34_raw_e

    assert arm_trials == 126
    assert total_blocks == 252
    assert total_iters == 103635
    assert min_iters_block == 78
    assert throttle_0x4 == 122
    assert hybrid_trials == 60
    assert hybrid_0x4 == 60
    assert len(neg_cos) == 15

    # Recompute A/A noise margins directly from raw M=1 trials and cross-check receipt
    recomputed_margins: dict[str, dict[str, float]] = {}
    for regime in ("attention", "layer"):
        m1_trials = receipt["trials"][regime]["1"]
        recomputed_margins[regime] = {
            "raw_ms": max(
                0.01,
                max(
                    abs(
                        float(t["arms"]["e34_hybrid"]["ms"]) / float(t["arms"]["e35_hybrid"]["ms"])
                        - 1.0
                    )
                    for t in m1_trials
                ),
            ),
            "clock_norm_ms": max(
                0.01,
                max(
                    abs(
                        (
                            float(t["arms"]["e34_hybrid"]["ms"])
                            * float(t["arms"]["e34_hybrid"]["sm_clock_mhz"])
                        )
                        / (
                            float(t["arms"]["e35_hybrid"]["ms"])
                            * float(t["arms"]["e35_hybrid"]["sm_clock_mhz"])
                        )
                        - 1.0
                    )
                    for t in m1_trials
                ),
            ),
            "mj_per_tok": max(
                0.01,
                max(
                    abs(
                        float(t["arms"]["e34_hybrid"]["mj_per_tok_32L"])
                        / float(t["arms"]["e35_hybrid"]["mj_per_tok_32L"])
                        - 1.0
                    )
                    for t in m1_trials
                ),
            ),
        }
        for metric, val in recomputed_margins[regime].items():
            assert abs(val - float(receipt["noise_margins"][regime][metric])) < 1e-4

    sec1_start = text.index("## 1. Experimental Setup & Provenance")
    sec2_start = text.index("## 2. Primary Measured Results")
    sec3_start = text.index("## 3. Shared-KV FP16 Comparator")
    sec4_start = text.index("## 4. Numerical Correctness")
    sec51_start = text.index("### 5.1 Telemetry & Wave-Quantization Analysis")
    sec52_start = text.index("### 5.2 Six Structural Bottlenecks")
    sec82_start = text.index("### 8.2 Pre-Measurement Latency & Energy Hypotheses")
    sec83_start = text.index("### 8.3 Mandatory Pre-Measurement Verification")

    sec1_text = text[sec1_start:sec2_start]
    sec2_text = text[sec2_start:sec3_start]
    sec3_text = text[sec3_start:sec4_start]
    sec4_text = text[sec4_start:sec51_start]
    sec51_text = text[sec51_start:sec52_start]
    sec82_text = text[sec82_start:sec83_start]

    # 2. Verify Section 1 setup & provenance table against receipt metadata & raw counts
    t1_rows = _parse_markdown_table(sec1_text)
    assert len(t1_rows) == 9
    hw = receipt["hardware"]
    mc = receipt["model_config"]
    proto = receipt["protocol"]
    eng = receipt["energy"]
    t1_map = {row[0]: row[1] for row in t1_rows}
    assert hw["gpu_name"] in t1_map["**GPU**"]
    assert hw["gpu_uuid_sha8"] in t1_map["**GPU**"]
    assert f"{hw['memory_total_mib']:,} MiB" in t1_map["**Memory & Power Cap**"]
    assert f"{hw['power_limit_w']:.1f} W" in t1_map["**Memory & Power Cap**"]
    assert f"{hw['temp_c']}°C" in t1_map["**Memory & Power Cap**"]
    for tok in (
        hw["driver_version"],
        hw["torch_version"],
        hw["cuda_version_torch"],
        hw["nvcc_version"],
        f"{receipt['nvcc_compile_s']:.3f} s",
        hw["triton_version"],
        hw["python_version"],
    ):
        assert tok in t1_map["**Software Stack**"]
    for tok in (
        f"D_MODEL = {mc['d_model']}",
        f"H_Q = {mc['h_q']}",
        f"H_KV = {mc['h_kv']}",
        f"head_dim = {mc['head_dim']}",
        f"D_FF = {mc['d_ff']}",
        f"seq_len = {mc['seq_len']}",
    ):
        assert tok in t1_map["**Workload Shape**"]
    for tok in (
        *(str(s) for s in proto["seeds"]),
        f"`{total_blocks}` total blocks",
        f"`{arm_trials}` arm-trials",
        f"`{total_iters:,}` total timed iterations",
        f"min `{min_iters_block}` iters/block",
        f"`{proto['block_window_s']:.1f} s` block window",
        f"`{proto['warmup_s_per_block']:.1f} s` per-block warm-up",
    ):
        assert tok in t1_map["**Paired Protocol**"]
    assert eng["source"] in t1_map["**Energy Telemetry**"]
    assert "is_fallback = false" in t1_map["**Energy Telemetry**"]
    assert "69,046 mJ" in t1_map["**Energy Telemetry**"]
    assert hw["sdpa_backend"] in t1_map["**SDPA Comparator Backend**"]
    assert (
        f"`{recomputed_margins['attention']['raw_ms'] * 100:.2f}%`"
        in t1_map["**Pre-Registered Verdict Rule**"]
    )
    assert (
        f"`{recomputed_margins['layer']['mj_per_tok'] * 100:.2f}%`"
        in t1_map["**Pre-Registered Verdict Rule**"]
    )

    # Verify wall-vs-CUDA max discrepancy and M=1 direct CUDA diagnostic in Section 2.1 prose
    assert f"`{max_disc_wall * 100:.3f}%`" in sec2_text
    assert f"`{max_disc_cuda * 100:.3f}%`" in sec2_text
    m1_att = receipt["trials"]["attention"]["1"]
    e35_dir_ms = _amean([float(t["arms"]["e35_cuda_direct"]["ms"]) for t in m1_att])
    e34_dir_ms = _amean([float(t["arms"]["e34_cuda_direct"]["ms"]) for t in m1_att])
    dir_ratios = [
        float(t["arms"]["e34_cuda_direct"]["ms"]) / float(t["arms"]["e35_cuda_direct"]["ms"])
        for t in m1_att
    ]
    assert (
        f"`e35_cuda_direct` `{e35_dir_ms:.3f} ms` vs `e34_cuda_direct` `{e34_dir_ms:.3f} ms`"
        in sec2_text
    )
    assert f"**`{_gmean(dir_ratios):.3f}×`**" in sec2_text
    assert f"`[{', '.join(f'{x:.3f}×' for x in dir_ratios)}]`" in sec2_text

    # 3. Verify EVERY cell (10 rows x 11 cols) of Table 2.1 strictly from raw trials
    t2_rows = _parse_markdown_table(sec2_text)
    assert len(t2_rows) == 10
    row_idx = 0
    for regime, label in (("attention", "Attention"), ("layer", "Layer")):
        for m_val in (1, 2, 4, 8, 16):
            row = t2_rows[row_idx]
            row_idx += 1
            assert len(row) == 11
            trials = receipt["trials"][regime][str(m_val)]

            e34_wall = _amean([float(t["arms"]["e34_hybrid"]["wall_ms"]) for t in trials])
            e35_wall = _amean([float(t["arms"]["e35_hybrid"]["wall_ms"]) for t in trials])
            wall_gm = _gmean(
                [
                    float(t["arms"]["e34_hybrid"]["wall_ms"])
                    / float(t["arms"]["e35_hybrid"]["wall_ms"])
                    for t in trials
                ]
            )
            cuda_ratios = [
                float(t["arms"]["e34_hybrid"]["ms"]) / float(t["arms"]["e35_hybrid"]["ms"])
                for t in trials
            ]
            cuda_gm = _gmean(cuda_ratios)
            clk_ratios = [
                (
                    float(t["arms"]["e34_hybrid"]["ms"])
                    * float(t["arms"]["e34_hybrid"]["sm_clock_mhz"])
                )
                / (
                    float(t["arms"]["e35_hybrid"]["ms"])
                    * float(t["arms"]["e35_hybrid"]["sm_clock_mhz"])
                )
                for t in trials
            ]
            clk_gm = _gmean(clk_ratios)
            e34_clk = _amean([float(t["arms"]["e34_hybrid"]["sm_clock_mhz"]) for t in trials])
            e35_clk = _amean([float(t["arms"]["e35_hybrid"]["sm_clock_mhz"]) for t in trials])
            clk_gap_pct = (e35_clk - e34_clk) / e34_clk * 100.0
            e34_mj = _amean([float(t["arms"]["e34_hybrid"]["mj_per_tok_32L"]) for t in trials])
            e35_mj = _amean([float(t["arms"]["e35_hybrid"]["mj_per_tok_32L"]) for t in trials])
            e_ratios = [
                float(t["arms"]["e34_hybrid"]["mj_per_tok_32L"])
                / float(t["arms"]["e35_hybrid"]["mj_per_tok_32L"])
                for t in trials
            ]
            e_gm = _gmean(e_ratios)
            e_saved = (1.0 - 1.0 / e_gm) * 100.0

            m_tag = f"`{m_val}` *(A/A)*" if m_val == 1 else f"`{m_val}`"
            wall_cell = f"`{wall_gm:.3f}×`" if m_val == 1 else f"**`{wall_gm:.3f}×`**"
            clk_sign = "+" if clk_gap_pct >= 0 else "−"
            e_sign = "+" if e_saved >= 0 else "−"
            e_cell = (
                f"`{e_sign}{abs(e_saved):.2f}%`"
                if m_val == 1
                else f"**`{e_sign}{abs(e_saved):.2f}%`**"
            )

            # Recompute scored outcome directly from raw trials & A/A noise margins
            if m_val == 1:
                expected_outcome = "`AA_CONTROL`"
            else:
                margins = recomputed_margins[regime]
                wins = (
                    all(r > 1.0 for r in cuda_ratios) and cuda_gm > 1.0 + margins["raw_ms"],
                    all(r > 1.0 for r in clk_ratios) and clk_gm > 1.0 + margins["clock_norm_ms"],
                    all(r > 1.0 for r in e_ratios) and e_gm > 1.0 + margins["mj_per_tok"],
                )
                assert all(wins), f"Raw-trial verdict check failed for {regime} M={m_val}"
                expected_outcome = "`3/3 E35_WIN`"
                s_row = next(r for r in receipt["summary"][regime] if r["M"] == m_val)
                assert s_row["e35_call"] == {
                    "raw_ms": "E35_WIN",
                    "clock_norm_ms": "E35_WIN",
                    "mj_per_tok": "E35_WIN",
                }

            assert row[0] == label
            assert row[1] == m_tag
            assert row[2] == f"`{e34_wall:.3f}`"
            assert row[3] == f"`{e35_wall:.3f}`"
            assert row[4] == wall_cell
            assert row[5] == f"`{cuda_gm:.3f}×`"
            assert row[6] == f"`{clk_gm:.3f}×`"
            assert (
                row[7] == f"`{e34_clk:.1f} → {e35_clk:.1f}` (`{clk_sign}{abs(clk_gap_pct):.2f}%`)"
            )
            assert row[8] == f"`{e34_mj:,.1f} → {e35_mj:,.1f}`"
            assert row[9] == e_cell
            assert row[10] == expected_outcome

    # 4. Verify EVERY cell (10 rows x 8 cols) of Table 3 strictly from raw trials
    t3_rows = _parse_markdown_table(sec3_text)
    assert len(t3_rows) == 10
    row_idx = 0
    for regime, label in (("attention", "Attention"), ("layer", "Layer")):
        for m_val in (1, 2, 4, 8, 16):
            row = t3_rows[row_idx]
            row_idx += 1
            assert len(row) == 8
            trials = receipt["trials"][regime][str(m_val)]

            e35_wall = _amean([float(t["arms"]["e35_hybrid"]["wall_ms"]) for t in trials])
            sh_wall = _amean([float(t["arms"]["fp16_gqa_shared"]["wall_ms"]) for t in trials])
            sh_cuda_gm = _gmean(
                [
                    float(t["arms"]["fp16_gqa_shared"]["ms"]) / float(t["arms"]["e35_hybrid"]["ms"])
                    for t in trials
                ]
            )
            sh_wall_gm = _gmean(
                [
                    float(t["arms"]["fp16_gqa_shared"]["wall_ms"])
                    / float(t["arms"]["e35_hybrid"]["wall_ms"])
                    for t in trials
                ]
            )
            sh_e_gm = _gmean(
                [
                    float(t["arms"]["fp16_gqa_shared"]["mj_per_tok_32L"])
                    / float(t["arms"]["e35_hybrid"]["mj_per_tok_32L"])
                    for t in trials
                ]
            )
            sh_e_saved = (1.0 - 1.0 / sh_e_gm) * 100.0
            leg_cuda_gm = _gmean(
                [
                    float(t["arms"]["fp16_baseline"]["ms"]) / float(t["arms"]["e35_hybrid"]["ms"])
                    for t in trials
                ]
            )

            e_sign = "+" if sh_e_saved >= 0 else "−"
            exp_sh_cuda = f"**`{sh_cuda_gm:.3f}×`**" if sh_cuda_gm < 1.0 else f"`{sh_cuda_gm:.3f}×`"
            exp_sh_wall = f"**`{sh_wall_gm:.3f}×`**" if sh_wall_gm < 1.0 else f"`{sh_wall_gm:.3f}×`"
            exp_sh_e = (
                f"**`{e_sign}{abs(sh_e_saved):.2f}%`** *(loss)*"
                if sh_e_saved < 0
                else f"`{e_sign}{abs(sh_e_saved):.2f}%`"
            )
            exp_leg_cuda = (
                f"**`{leg_cuda_gm:.3f}×`** *(loss)*"
                if leg_cuda_gm < 1.0
                else f"`{leg_cuda_gm:.3f}×`"
            )

            assert row[0] == label
            assert row[1] == f"`{m_val}`"
            assert row[2] == f"`{e35_wall:.3f}`"
            assert row[3] == f"`{sh_wall:.3f}`"
            assert row[4] == exp_sh_cuda
            assert row[5] == exp_sh_wall
            assert row[6] == exp_sh_e
            assert row[7] == exp_leg_cuda

    # Verify Section 3 M=16 prose energy numbers from raw trials
    e35_a16_mj = _amean(
        [
            float(t["arms"]["e35_hybrid"]["mj_per_tok_32L"])
            for t in receipt["trials"]["attention"]["16"]
        ]
    )
    sh_a16_mj = _amean(
        [
            float(t["arms"]["fp16_gqa_shared"]["mj_per_tok_32L"])
            for t in receipt["trials"]["attention"]["16"]
        ]
    )
    e35_l16_mj = _amean(
        [float(t["arms"]["e35_hybrid"]["mj_per_tok_32L"]) for t in receipt["trials"]["layer"]["16"]]
    )
    sh_l16_mj = _amean(
        [
            float(t["arms"]["fp16_gqa_shared"]["mj_per_tok_32L"])
            for t in receipt["trials"]["layer"]["16"]
        ]
    )
    assert f"`{e35_a16_mj:.1f}` vs `{sh_a16_mj:.1f} mJ/tok`" in sec3_text
    assert f"`{e35_l16_mj:.1f}` vs `{sh_l16_mj:.1f} mJ/tok`" in sec3_text

    # 5. Verify EVERY cell (5 rows x 3 cols) of Table 4.1 + controls from raw trials
    t4_rows = _parse_markdown_table(sec4_text)
    assert len(t4_rows) == 5
    assert t4_rows[0][1] == f"`{min_e35_cos['attention']:.6f}`"
    assert (
        t4_rows[0][2] == f"`{min_e35_cos['layer']:.6f}` *(rounds to `{min_e35_cos['layer']:.4f}`)*"
    )
    assert t4_rows[1][1] == f"`{max_e35_abs['attention']:.8f}`"
    assert t4_rows[1][2] == f"`{max_e35_abs['layer']:.7f}`"
    assert t4_rows[2][1] == f"`{max_e35_rel_l2['attention'] * 100:.4f}%`"
    assert t4_rows[2][2] == f"`{max_e35_rel_l2['layer'] * 100:.4f}%`"
    assert t4_rows[3][1] == f"`{max_e35_e34_diff['attention']:.8f}`"
    assert t4_rows[3][2] == f"`{max_e35_e34_diff['layer']:.9f}`"
    assert t4_rows[4][1] == "—"
    assert t4_rows[4][2] == f"**`{min_layer_no_res:.6f}`**"

    pc = receipt["positive_controls"]
    assert pc["pass"] is True
    assert f"{pc['fwht_kernel_vs_hadamard_max_abs_err'] * 1e6:.5f} × 10⁻⁶" in sec4_text
    kv_rt = pc["int8_kv_roundtrip"]
    assert kv_rt["pass"] is True
    assert f"`{kv_rt['cosine']:.6f}`" in sec4_text
    assert f"`max_abs_err = {kv_rt['max_abs_err']:.8f}`" in sec4_text
    assert f"`rel_l2_err = {kv_rt['rel_l2_err']:.8f}`" in sec4_text
    assert f"{min(neg_cos):.6f}".replace("-", "−") in sec4_text
    assert f"{max(neg_cos):.6f}" in sec4_text

    # 6. Verify EVERY cell (5 rows x 10 cols) of Table 5.1 strictly from raw trials & launch grid
    t51_rows = _parse_markdown_table(sec51_text)
    assert len(t51_rows) == 5
    e35_1335_by_m: dict[int, float] = {}
    for idx, m_val in enumerate((1, 2, 4, 8, 16)):
        row = t51_rows[idx]
        assert len(row) == 10
        arm_key = "e35_cuda_direct" if m_val == 1 else "e35_hybrid"
        att_tr = receipt["trials"]["attention"][str(m_val)]
        e35_att_ms = _amean([float(t["arms"][arm_key]["ms"]) for t in att_tr])
        e35_att_1335 = _amean([float(t["arms"][arm_key]["ms_at_1335mhz"]) for t in att_tr])
        e35_att_bw = _amean([float(t["arms"][arm_key]["effective_hbm_gb_s"]) for t in att_tr])
        sh_att_ms = _amean([float(t["arms"]["fp16_gqa_shared"]["ms"]) for t in att_tr])
        e35_1335_by_m[m_val] = e35_att_1335

        n_mg_tiles = math.ceil(4 * m_val / 16)
        num_splits = 32 if m_val <= 4 else 16
        ctas = 8 * n_mg_tiles * num_splits
        waves_exact = ctas / 80.0
        waves_ceil = math.ceil(waves_exact)

        assert row[0] == ("`1` *(direct)*" if m_val == 1 else f"`{m_val}`")
        assert row[1] == f"`{4 * m_val}`"
        assert row[2] == (f"**`{n_mg_tiles}`**" if n_mg_tiles > 1 else f"`{n_mg_tiles}`")
        assert row[3] == f"`{num_splits}`"
        assert row[4] == f"`{ctas}` (`{waves_exact:.1f} → {waves_ceil}`)"
        assert row[5] == f"`{e35_att_ms:.3f} / {e35_att_1335:.3f}`"
        assert row[6] == f"`{e35_att_bw:.1f}`"
        assert row[7] == f"`{sh_att_ms:.3f}`"
        if m_val == 1:
            assert row[8] == "—"
            assert row[9] == "—"
        else:
            lay_tr = receipt["trials"]["layer"][str(m_val)]
            e35_lay_ms = _amean([float(t["arms"]["e35_hybrid"]["ms"]) for t in lay_tr])
            sh_lay_ms = _amean([float(t["arms"]["fp16_gqa_shared"]["ms"]) for t in lay_tr])
            e35_non = e35_lay_ms - e35_att_ms
            sh_non = sh_lay_ms - sh_att_ms
            assert row[8] == (f"**`{e35_non:.3f}`**" if m_val == 16 else f"`{e35_non:.3f}`")
            assert row[9] == (f"**`{sh_non:.3f}`**" if m_val == 16 else f"`{sh_non:.3f}`")

    # Verify Section 5.1 prose wave-quantization ratios and M=16 layer CUDA means from raw trials
    r_8_4 = e35_1335_by_m[8] / e35_1335_by_m[4]
    r_16_8 = e35_1335_by_m[16] / e35_1335_by_m[8]
    r_16_4 = e35_1335_by_m[16] / e35_1335_by_m[4]
    wave_err_pct = abs(r_16_4 - 3.5) / 3.5 * 100.0
    assert f"`2.161 / 1.111 = {r_8_4:.3f}×`" in sec51_text
    assert f"`3.879 / 2.161 = {r_16_8:.3f}×`" in sec51_text
    assert f"**`{e35_1335_by_m[16]:.4f} / {e35_1335_by_m[4]:.4f} = {r_16_4:.4f}×`**" in sec51_text
    assert f"`{wave_err_pct:.2f}%` discrepancy" in sec51_text
    e35_l16_ms = _amean(
        [float(t["arms"]["e35_hybrid"]["ms"]) for t in receipt["trials"]["layer"]["16"]]
    )
    sh_l16_ms = _amean(
        [float(t["arms"]["fp16_gqa_shared"]["ms"]) for t in receipt["trials"]["layer"]["16"]]
    )
    assert f"`{e35_l16_ms:.3f}` vs `{sh_l16_ms:.3f} ms`" in sec51_text

    # 7. Verify measured baseline columns (cols 3, 4, 6) of Table 8.2 strictly from raw trials
    t82_rows = _parse_markdown_table(sec82_text)
    assert len(t82_rows) == 5
    for idx, m_val in enumerate((1, 2, 4, 8, 16)):
        row = t82_rows[idx]
        assert len(row) == 7
        att_tr = receipt["trials"]["attention"][str(m_val)]
        lay_tr = receipt["trials"]["layer"][str(m_val)]
        e35_att_ms = _amean([float(t["arms"]["e35_hybrid"]["ms"]) for t in att_tr])
        sh_att_ms = _amean([float(t["arms"]["fp16_gqa_shared"]["ms"]) for t in att_tr])
        sh_lay_ms = _amean([float(t["arms"]["fp16_gqa_shared"]["ms"]) for t in lay_tr])
        assert row[3] == (f"`{e35_att_ms:.3f}` *(E17)*" if m_val == 1 else f"`{e35_att_ms:.3f}`")
        assert row[4] == f"`{sh_att_ms:.3f}`"
        assert row[6] == f"`{sh_lay_ms:.3f}`"


def test_required_qualifications_and_e36_epistemic_separation() -> None:
    text = ADDENDUM_MD.read_text(encoding="utf-8")

    # Lead with raw wall-time before clock-adjusted ratios in Section 2
    idx_raw = text.index("1.185×–1.211×")
    idx_clk = text.index("1.309×–1.368×")
    assert idx_raw < idx_clk, "Must lead with raw wall-time before clock-adjusted ratios"

    # Required independent reviewer qualifications must all be explicitly stated
    required_snippets = [
        "122/126",
        "60/60",
        "SwPowerCap",
        "0x4",
        "secondary estimates",
        "0.505×",
        "0.773×",
        "0.879×",
        "universal FP16 superiority",
        "performance-only evidence",
        "W_o(I ⊗ H)",
        "0.989863",
        "decide()",
        "COULD NOT LOOK",
        "15,360 MiB",
        "15.00 GiB",
        "UNBENCHMARKED / DESIGN ONLY",
        "mma.sync.aligned.m16n8k8",
        "ldmatrix.sync.aligned.m8n8.{x2, x4, x4.trans}",
        "has NOT been compiled, profiled, unit-tested, or executed on live silicon",
        "HYPOTHESIS ONLY",
        "unverified analytical assumption",
        (
            "rather than a formal mathematical impossibility proof "
            "on post-softmax attention output cosine"
        ),
    ]
    for snippet in required_snippets:
        assert snippet in text, f"Missing required disclosure/separation snippet: {snippet!r}"
    assert "cannot mathematically satisfy" not in text

    # Verify E36 analytical XOR swizzle bijection and 0-bank-conflict proof
    def swizzle_col16(r: int, col16: int) -> int:
        return col16 ^ (r & 7) ^ (col16 >> 3)

    for r in range(32):
        assert sorted(swizzle_col16(r, c) for c in range(16)) == list(range(16))
        assert sorted(swizzle_col16(r, 2 * dc) % 8 for dc in range(8)) == list(range(8))
        assert sorted(swizzle_col16(r, 2 * dc + 1) % 8 for dc in range(8)) == list(range(8))
    for col16 in range(16):
        for r0 in (0, 8, 16, 24):
            assert sorted(swizzle_col16(r0 + i, col16) % 8 for i in range(8)) == list(range(8))


def test_addendum_cff_zenodo_links_hype_and_opsec() -> None:
    # Validate CFF 1.2.0 schema with positive control rejecting root type: report
    sys.path.insert(0, str(ROOT / "articles" / "03-turing-sm75" / "tests"))
    from test_pub03_consistency import CFF_1_2_0_SCHEMA

    cff = yaml.safe_load(ADDENDUM_CFF.read_text(encoding="utf-8"))
    jsonschema.validate(instance=cff, schema=CFF_1_2_0_SCHEMA)
    assert cff["type"] == "dataset"
    assert cff["version"] == "1.0.0"
    assert cff["license"] == "Apache-2.0"
    assert cff["authors"][0]["email"] == "132790785+mcboyle@users.noreply.github.com"

    bad_cff = dict(cff, type="report")
    try:
        jsonschema.validate(instance=bad_cff, schema=CFF_1_2_0_SCHEMA)
        raise AssertionError("Positive control failed: root type=report must be rejected")
    except jsonschema.ValidationError:
        pass

    zenodo = _load_strict_json(ADDENDUM_ZENODO)
    assert zenodo["version"] == "1.0.0"
    assert zenodo["upload_type"] == "publication"
    assert zenodo["license"] == "apache-2.0"
    assert "doi" not in zenodo
    assert "orcid" not in json.dumps(zenodo).lower()

    # Check relative Markdown links inside addendum docs
    link_re = re.compile(r"\[[^\]]+\]\(([^)]+)\)")
    for md_path in (ADDENDUM_MD, ADDENDUM_README):
        for target in link_re.findall(md_path.read_text(encoding="utf-8")):
            if target.startswith(("http://", "https://", "#")):
                continue
            resolved = (md_path.parent / target.split("#", 1)[0]).resolve()
            assert resolved.exists(), f"Broken relative link {target!r} in {md_path.name}"

    # Hype hygiene with positive control
    assert any(p.search("a world-record breakthrough speedup") for p in PROHIBITED_HYPE_PATTERNS)
    for path in (ADDENDUM_MD, ADDENDUM_README, ADDENDUM_CFF, ADDENDUM_ZENODO):
        content = path.read_text(encoding="utf-8")
        for pat in PROHIBITED_HYPE_PATTERNS:
            assert not pat.search(content), f"Prohibited hype {pat.pattern!r} in {path.name}"

    # OPSEC check with positive controls
    synthetic_bad = "\n".join(
        [
            "10." + "20.30.40",
            "192." + "168.1.50",
            "b" + "m-testbox",
            "no" + "de01",
            "/" + "ho" + "me/exampleuser/file",
            "gh" + "p_" + "A" * 24,
            "alice" + "@example.org",
            "TO" + "DO: fill later",
        ]
    )
    hits = _scan_opsec(synthetic_bad)
    assert {h.split(":")[1] for h in hits} == {name for name, _ in OPSEC_RULES}

    for dirpath, dirnames, filenames in os.walk(ADDENDUM_DIR, followlinks=False):
        dp = Path(dirpath)
        for entry in dirnames + filenames:
            p = dp / entry
            assert not p.is_symlink(), f"Symlink prohibited: {p}"
            if p.is_file():
                findings = _scan_opsec(p.read_text(encoding="utf-8"))
                assert findings == [], f"OPSEC findings in {p.relative_to(ROOT)}: {findings}"
