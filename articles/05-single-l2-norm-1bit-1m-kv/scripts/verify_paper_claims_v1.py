#!/usr/bin/env python3
"""Stdlib-only offline fact-checker, cross-document parity auditor (main.tex,
paper.md, README.md, .zenodo.json, MANIFEST.json, references.bib), OPSEC/hype
gate, and 34-case fail-closed negative mutation self-test suite for
Boylenet Labs Publication #5 (E42-E50).

Zero external dependencies; zero bare `assert` statements (identical behavior
under `python3 -B` and `python3 -B -O`).
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

RECEIPT_FILES: dict[str, str] = {
    "E42": "e42_1bit_unbiased_1m_t4_receipt.json",
    "E43": "e43_real_llm_kv_validation_t4_receipt.json",
    "E43b": "e43b_real_llm_ablation_ci_t4_receipt.json",
    "E44": "e44_llama32_3b_kv_t4_receipt.json",
    "E45": "e45_qwen25_3b_kv_t4_receipt.json",
    "E46": "e46_llama32_1b_d64_kv_t4_receipt.json",
    "E47": "e47_k3v2_512k_sm75_t4_receipt.json",
    "E48": "e48_uip_det_eb_rescue_t4_receipt.json",
    "E49": "e49_damped_amgm_1bit_pareto_t4_receipt.json",
    "E49b": "e49_llama32_3b_n60_supplement_t4_receipt.json",
    "E50": "e50_k1v1_cn_1m_sm75_t4_receipt.json",
}

MEASURED_T4_NVML_MIB = 15360.0
MEASURED_T4_CUDA_USABLE_MIB = 14912.7
MEASURED_T4_DRIVER = "580.82.07"
FP16_UNTIED_EMBED_MIB = 2004.0

REQUIRED_BIB_KEYS: tuple[str, ...] = (
    "boyle_pub04_turing_512k_2026",
    "dao2024flashattention2",
    "gao2024rabitq",
    "grattafiori2024llama3",
    "hooper2024kvquant",
    "li2026rabitqcache",
    "liu2024kivi",
    "qwen2024qwen25",
    "vargaftik2022eden",
    "xiao2024streamingllm",
    "zandieh2025qjl",
    "zandieh2025turboquant",
)

RABITQCACHE_EXACT_AUTHORS = (
    "Li, Wenhao and Dong, Jinhao and Zhang, Hailin and Shi, Wenhang and Lu, Wei and Du, Xiaoyong"
)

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
    re.compile(r"\blossless\b", re.IGNORECASE),
    re.compile(r"\bsustained\b", re.IGNORECASE),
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
        "mac_address",
        re.compile(r"\b[0-9a-fA-F]{2}(?::[0-9a-fA-F]{2}){5}\b"),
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
            + r"|\bxo"
            + r"x[baprs]-[A-Za-z0-9-]{10,}"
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

DOUBLE_BLIND_MARKERS: tuple[str, ...] = (
    "Anonymous Submission",
    "Anonymous Author",
    "double-blind",
    "under anonymous review",
)


class Verifier:
    def __init__(self) -> None:
        self.passed = 0
        self.failures: list[str] = []

    def check(self, cond: bool, msg: str) -> None:
        if cond:
            self.passed += 1
        else:
            self.failures.append(msg)

    def check_close(self, observed: float, expected: float, tol: float, label: str) -> None:
        diff = abs(observed - expected)
        self.check(
            diff <= tol,
            f"MISMATCH {label}: observed={observed} vs expected={expected} (|diff|={diff:.6g} > tol={tol})",
        )

    def check_eq(self, observed: Any, expected: Any, label: str) -> None:
        self.check(
            observed == expected,
            f"MISMATCH {label}: observed={observed!r} vs expected={expected!r}",
        )


def _check_finite(val: Any, label: str, v: Verifier) -> None:
    bad: list[str] = []

    def _walk(node: Any, path: str) -> None:
        if isinstance(node, float):
            if not math.isfinite(node):
                bad.append(f"{path}={node!r}")
        elif isinstance(node, dict):
            for k, sub in node.items():
                _walk(sub, f"{path}.{k}")
        elif isinstance(node, list):
            for i, item in enumerate(node):
                _walk(item, f"{path}[{i}]")

    _walk(val, label)
    v.check(not bad, f"Non-finite float(s) in {label}: {bad[:5]}")


def load_strict_json_text(text: str, label: str) -> dict[str, Any]:
    def _reject_const(tok: str) -> None:
        raise ValueError(f"Non-RFC-8259 token {tok!r} in {label}")

    def _reject_dupes(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k, val in pairs:
            if k in out:
                raise ValueError(f"Duplicate JSON key {k!r} in {label}")
            out[k] = val
        return out

    parsed = json.loads(text, parse_constant=_reject_const, object_pairs_hook=_reject_dupes)
    if not isinstance(parsed, dict) or not parsed:
        raise ValueError(f"Expected non-empty JSON object in {label}")
    return parsed


def canonical_receipt_sha256(data: dict[str, Any]) -> str:
    payload = {k: val for k, val in data.items() if k != "receipt_sha256"}
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def extract_cuda_source_sha256(data: dict[str, Any]) -> str | None:
    return (
        data.get("cuda_source_sha256")
        or data.get("cuda_build", {}).get("cuda_src_sha256")
        or data.get("cuda_build_and_spill_proof", {}).get("cuda_src_sha256")
    )


def clean_cell(s: str) -> str:
    s = s.strip()
    s = re.sub(r"\\texttt\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\textbf\{([^}]*)\}", r"\1", s)
    s = s.replace(r"\_", "_").replace(r"\%", "%").replace(r"\,", "").replace(r"\times", "x")
    s = s.replace("$", "").replace("`", "").replace("**", "").replace("---", "—")
    return s.strip()


def extract_floats(cell: str) -> list[float]:
    txt = clean_cell(cell).replace("−", "-")
    raw_nums = re.findall(r"(?<![A-Za-z0-9_])-?\d[\d,]*(?:\.\d+)?", txt)
    return [float(x.replace(",", "")) for x in raw_nums]


def parse_markdown_tables(md_text: str) -> list[tuple[list[str], list[list[str]]]]:
    """Parse GFM tables while respecting escaped `\\|` inside cells."""
    tables: list[tuple[list[str], list[list[str]]]] = []
    lines = md_text.splitlines()

    def _split_row(row_line: str) -> list[str]:
        inner = row_line.strip()
        if inner.startswith("|"):
            inner = inner[1:]
        if inner.endswith("|") and not inner.endswith(r"\|"):
            inner = inner[:-1]
        parts = re.split(r"(?<!\\)\|", inner)
        return [p.strip() for p in parts]

    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if line.startswith("|") and line.endswith("|") and i + 1 < len(lines):
            sep = lines[i + 1].strip()
            if sep.startswith("|") and re.fullmatch(r"[\|\s:\-]+", sep):
                headers = _split_row(line)
                rows: list[list[str]] = []
                j = i + 2
                while j < len(lines):
                    rl = lines[j].strip()
                    if not (rl.startswith("|") and rl.endswith("|")):
                        break
                    rows.append(_split_row(rl))
                    j += 1
                tables.append((headers, rows))
                i = j
                continue
        i += 1
    return tables


def parse_latex_tables(tex_text: str) -> list[tuple[str, list[list[str]]]]:
    """Extract (label, data_rows) from every LaTeX table environment."""
    tables: list[tuple[str, list[list[str]]]] = []
    for m in re.finditer(r"\\begin\{table\}.*?\\end\{table\}", tex_text, flags=re.DOTALL):
        blk = m.group(0)
        lm = re.search(r"\\label\{([^}]+)\}", blk)
        label = lm.group(1) if lm else f"table_{len(tables) + 1}"
        tm = re.search(r"\\begin\{tabular\}\{[^}]*\}(.*?)\\end\{tabular\}", blk, flags=re.DOTALL)
        if not tm:
            continue
        body = tm.group(1)
        # Keep only rows after the first \midrule and before \bottomrule
        if r"\midrule" not in body or r"\bottomrule" not in body:
            continue
        after_mid = body.split(r"\midrule", 1)[1].rsplit(r"\bottomrule", 1)[0]
        rows: list[list[str]] = []
        for raw_line in after_mid.splitlines():
            ln = raw_line.strip()
            if not ln or ln.startswith("%") or ln in (r"\midrule", r"\hline"):
                continue
            if ln.endswith(r"\\"):
                ln = ln[:-2].strip()
            cells = [c.strip() for c in re.split(r"(?<!\\)&", ln)]
            rows.append(cells)
        tables.append((label, rows))
    return tables


def verify_receipts_and_manifest(
    receipts: dict[str, dict[str, Any]],
    receipt_raw_bytes: dict[str, bytes],
    manifest: dict[str, Any],
    v: Verifier,
) -> dict[str, Any]:
    v.check_eq(manifest.get("schema"), "boylenet.labs.receipt_manifest.v1", "manifest.schema")
    v.check_eq(manifest.get("bundle"), "articles/05-single-l2-norm-1bit-1m-kv", "manifest.bundle")
    v.check_eq(manifest.get("primary_receipt_count"), 11, "manifest.primary_count")
    v.check_eq(manifest.get("total_receipt_files"), 11, "manifest.total_count")
    files = manifest.get("files", [])
    v.check_eq(len(files), 11, "manifest.files_len")

    seen_exps: list[str] = []
    unique_hashes: set[str] = set()
    for entry in files:
        exp = entry["experiment"]
        seen_exps.append(exp)
        v.check(exp in receipts, f"manifest.known_exp.{exp}")
        if exp not in receipts:
            continue
        data = receipts[exp]
        raw = receipt_raw_bytes[exp]
        _check_finite(data, exp, v)
        calc_seal = canonical_receipt_sha256(data)
        v.check_eq(data.get("receipt_sha256"), calc_seal, f"seal.{exp}")
        v.check_eq(entry["canonical_receipt_sha256"], calc_seal, f"manifest.seal.{exp}")
        v.check_eq(entry["bytes"], len(raw), f"manifest.bytes.{exp}")
        v.check_eq(entry["sha256"], hashlib.sha256(raw).hexdigest(), f"manifest.file_sha.{exp}")
        v.check_eq(entry["script_sha256"], data.get("script_sha256"), f"manifest.script_sha.{exp}")
        cuda_sha = extract_cuda_source_sha256(data)
        v.check_eq(entry["cuda_source_sha256"], cuda_sha, f"manifest.cuda_sha.{exp}")
        v.check_eq(entry["status"], data.get("status"), f"manifest.status.{exp}")
        v.check_eq(entry["local_path"], f"receipts/{RECEIPT_FILES[exp]}", f"manifest.local_path.{exp}")
        unique_hashes.add(calc_seal)
        unique_hashes.add(data["script_sha256"])
        if cuda_sha:
            unique_hashes.add(cuda_sha)

    v.check_eq(set(seen_exps), set(RECEIPT_FILES), "manifest.exact_11_experiments")
    v.check_eq(len(unique_hashes), 24, "provenance.exact_24_unique_sha256")

    # E42 invariants: 20/20 zero spills + 6/6 cudaMemGetInfo 14,912.7 MiB + NVML/CUDA parity
    e42 = receipts["E42"]
    cb42 = e42["cuda_build"]["ptxas_kernels"]
    v.check_eq(len(cb42), 20, "E42.ptxas_20_kernels")
    sp42 = sum(k.get("spill_stores_b", 0) + k.get("spill_loads_b", 0) for k in cb42.values())
    v.check_eq(sp42, 0, "E42.zero_spills")
    pa42 = e42["pillar_a_live_1m_32layer_llama3"]
    cmgi_readings = [
        e42["hardware_start"]["nvml"]["cuda_mem_get_info_total_mib"],
        pa42["telemetry_pre_alloc"]["nvml"]["cuda_mem_get_info_total_mib"],
        pa42["telemetry_post_alloc"]["nvml"]["cuda_mem_get_info_total_mib"],
        pa42["telemetry_mid_1m_decode"]["cuda_mem_get_info_total_mib"],
        pa42["telemetry_peak_end"]["nvml"]["cuda_mem_get_info_total_mib"],
        e42["hardware_end"]["nvml"]["cuda_mem_get_info_total_mib"],
    ]
    for idx, rd in enumerate(cmgi_readings, start=1):
        v.check_close(rd, MEASURED_T4_CUDA_USABLE_MIB, 0.05, f"E42.cmgi_reading_{idx}")
    v.check_close(pa42["telemetry_post_alloc"]["nvml"]["nvml_vram_free_mib"], 939.8, 0.1, "E42.free_post_alloc")
    v.check_close(pa42["telemetry_peak_end"]["nvml"]["nvml_vram_free_mib"], 709.8, 0.1, "E42.free_peak")
    v.check_eq(pa42["vram_accounting"]["kv_cold_bytes_per_kv"], 36, "E42.36b_kv")
    for m_lbl in ("M=1", "M=4", "M=8", "M=16"):
        v.check_close(
            pa42["decode_benchmarks_32layer"]["pure_1m_fused_wmma_qfp16"][m_lbl]["bytes_read_32l_gb"],
            9.6637,
            1e-4,
            f"E42.shared_kv_read_{m_lbl}",
        )
    v.check_close(
        pa42["resident_w4_g128_gemv_32layer"]["combined_m1_pure_1m_wmma_plus_w4_tok_s"],
        2.38,
        0.01,
        "E42.m1_plus_w4_gemv_2_38",
    )

    # E47 invariants: 50/50 PTXAS + 40/40 runtime zero spills + 20/20 neg controls + 16/16 ABBA telemetry
    e47 = receipts["E47"]
    s0_47 = e47["suite0_ptxas_and_runtime_spill_proof"]
    v.check_eq(s0_47["nvcc_build"]["num_ptxas_kernels"], 50, "E47.ptxas_50")
    v.check_eq(s0_47["nvcc_build"]["total_spill_bytes"], 0, "E47.ptxas_0_spills")
    v.check_eq(s0_47["runtime_attributes"]["num_runtime_kernels_audited"], 40, "E47.rt_40")
    v.check(s0_47["runtime_attributes"]["all_kernels_local_bytes_zero"] is True, "E47.rt_0_local")
    ncs47 = e47["suite1_exactness_and_negative_controls"]["negative_controls"]
    v.check_eq(len(ncs47), 20, "E47.20_neg_controls")
    v.check(all(x["failed_accuracy_check_as_expected"] for x in ncs47), "E47.all_20_nc_passed")
    hp47 = e47["suite1_exactness_and_negative_controls"]["hardware_probes"]
    v.check_eq(hp47["i2_lop3_unpack_exact"], 64, "E47.hp_i2_lop3_exact_64")
    v.check_eq(hp47["i3_lop3_unpack_exact"], 128, "E47.hp_i3_lop3_exact_128")
    v.check_eq(hp47["i2_tile_4096_exact"], 4096, "E47.hp_i2_tile_exact_4096")
    v.check_eq(hp47["i3_tile_4096_exact"], 4096, "E47.hp_i3_tile_exact_4096")
    for probe_key in (
        "k3_uip_cuda_vs_pytorch_ref",
        "v2_mmse_cuda_vs_pytorch_ref",
        "sign_fwht_1warp_k3_uip_vs_py",
        "sign_fwht_1warp_v2_l2_vs_py",
    ):
        v.check_eq(hp47[probe_key]["max_abs_err"], 0.0, f"E47.hp_{probe_key}_zero_err")
    s3_47_regs = e47["suite3_real_llm_compiled_kernel_quality"]["regimes"]
    e47_s3_errs = [
        ldata["e47_k3v2_pack"]["kernel_vs_deq_fp32_max_abs_err"]
        for reg_key in ("s0r0_pure_kernel", "s4r64_hybrid_kernel")
        for ldata in s3_47_regs[reg_key]["per_layer"].values()
    ]
    v.check_eq(len(e47_s3_errs), 10, "E47.s3_10_layer_regime_combos")
    v.check(all(err > 0.0 for err in e47_s3_errs), "E47.s3_all_10_max_abs_err_nonzero")
    v.check_close(min(e47_s3_errs), 7.825345e-5, 1e-9, "E47.s3_min_max_abs_err_7_83e_5")
    v.check_close(max(e47_s3_errs), 0.001266946, 1e-9, "E47.s3_max_max_abs_err_1_27e_3")
    sw47_blk = e47["suite2_speed_and_live_512k_residency"]["single_layer_sweep"]
    v.check_eq(sw47_blk["burn_in"]["temp_c_end"], 62, "E47.burn_in_62c")
    e47_temps: list[int] = []
    e47_max_pair_tdiff = 0
    e47_k3_hi_clk = 0
    for cat in ("attn", "layer"):
        for ctx in ("32k", "128k", "256k", "512k"):
            for m_lbl in ("M1", "M16"):
                arms47 = sw47_blk["sweep"][cat][ctx][m_lbl]["arms"]
                k3_a, k2_a = arms47["e47_k3v2_pack"], arms47["e41_k2v3_pack"]
                e47_temps.extend([k3_a["temp_c_max"], k2_a["temp_c_max"]])
                e47_max_pair_tdiff = max(e47_max_pair_tdiff, abs(k3_a["temp_c_max"] - k2_a["temp_c_max"]))
                if k3_a["sm_clock_mhz"] > k2_a["sm_clock_mhz"]:
                    e47_k3_hi_clk += 1
    v.check_eq(min(e47_temps), 63, "E47.abba_temp_min_63")
    v.check_eq(max(e47_temps), 81, "E47.abba_temp_max_81")
    v.check(e47_max_pair_tdiff <= 1, f"E47.abba_pair_temp_diff_le_1(got={e47_max_pair_tdiff})")
    v.check_eq(e47_k3_hi_clk, 14, "E47.abba_k3v2_higher_clock_14_of_16")
    v.check_close(
        e47["suite2_speed_and_live_512k_residency"]["live_32layer_512k_residency"]["arms"]["e47_k3v2_pack"]["kv_cache_32L_exact_gib"],
        10.5,
        1e-4,
        "E47.single_shared_kv_10_5_gib",
    )

    # E49 + E49b zero-discordance sum == 0/252, Qwen2.5-3B cn_g95 suite scope, and Gaussian SD(rho_hat) == 0.0184
    e49 = receipts["E49"]
    e49b = receipts["E49b"]
    q3_e49 = e49["models"]["qwen25_3b_hkv2"]
    v.check(
        "i1_cn_g95" in q3_e49["suite_0_geometry_kl_and_gamma_pred"]["softmax_tail_audit_1bit"],
        "E49.qwen3b.cn_g95_present_in_suite0_geometry",
    )
    v.check(
        "k1v1_cn_g95" not in q3_e49["suite_1_multiwindow_ppl_ci"]["methods"],
        "E49.qwen3b.cn_g95_absent_in_suite1_ppl",
    )
    v.check(
        "k1v1_cn_g95" not in q3_e49["suite_2_passkey_niah"]["combined_all_trials"],
        "E49.qwen3b.cn_g95_absent_in_suite2_niah",
    )
    sd_rho_hat = e49b["bit_exact_verification"]["gaussian_estimator_checks"]["i1_l2"]["norm_ratio_std"]
    v.check_close(sd_rho_hat, 0.018409, 1e-4, "E49b.sd_rho_hat_0_0184")
    second_order_term = (math.pi / 4.0) * (sd_rho_hat**2)
    v.check(second_order_term < 2.0**-11, f"E49b.second_order_lt_half_fp16_ulp({second_order_term:.3e})")
    disc_pairs = [
        ("E49.qwen15b", e49["models"]["qwen25_1p5b_hkv2"]["suite_2_passkey_niah"]["paired_mcnemar_tests"]["cn_g90_vs_eb50_g90"]["combined"], 60),
        ("E49.qwen3b", e49["models"]["qwen25_3b_hkv2"]["suite_2_passkey_niah"]["paired_mcnemar_tests"]["cn_g90_vs_eb50_g90"]["combined"], 52),
        ("E49.llama3b", e49["models"]["llama32_3b_d128_hkv8"]["suite_2_passkey_niah"]["paired_mcnemar_tests"]["cn_g90_vs_eb50_g90"]["combined"], 20),
        ("E49b.llama3b.g95", e49b["models"]["llama32_3b_d128_hkv8"]["suite_2_passkey_niah"]["paired_mcnemar_tests"]["cn_g95_vs_eb50_g95"]["combined"], 60),
        ("E49b.llama3b.g90", e49b["models"]["llama32_3b_d128_hkv8"]["suite_2_passkey_niah"]["paired_mcnemar_tests"]["cn_g90_vs_eb50_g90"]["combined"], 60),
    ]
    total_disc = 0
    total_trials = 0
    for lbl, mc, exp_n in disc_pairs:
        n_obs = mc["a_only_wins"] + mc["b_only_wins"] + mc["both_pass"] + mc["both_fail"]
        v.check_eq(n_obs, exp_n, f"discordance.n.{lbl}")
        v.check_eq(mc["discordant_total"], 0, f"discordance.zero.{lbl}")
        total_disc += mc["discordant_total"]
        total_trials += n_obs
    v.check_eq(total_disc, 0, "discordance.total_0")
    v.check_eq(total_trials, 252, "discordance.total_252")

    # E50 invariants: 19/19 PTXAS + 19/19 runtime zero spills + 36 B/kv byte-iso + SASS + 29/30 & 30/30 wins
    e50 = receipts["E50"]
    cb50 = e50["cuda_build_and_spill_proof"]
    v.check_eq(e50.get("script_sha256_source"), "cuda_src_fallback", "E50.script_sha256_source_fallback")
    v.check_eq(cb50["ptxas_total_kernels"], 19, "E50.ptxas_19")
    v.check(cb50["ptxas_all_zero_spill"] is True, "E50.ptxas_0_spills")
    v.check_eq(cb50["runtime_total_kernels"], 19, "E50.rt_19")
    v.check(cb50["runtime_all_zero_local_mem"] is True, "E50.rt_0_local")
    v.check_eq(e50["suite1_kernels_and_paired_abba"]["e42_byte_iso_verified"]["e42_actual_bytes_per_kv"], 36, "E50.36b_iso")
    v.check_eq(e50["suite1_kernels_and_paired_abba"]["e42_byte_iso_verified"]["extra_bytes_vs_e42"], 0, "E50.0_extra_b")
    kv_wins = sum(x["cn_block_wins"] for x in e50["suite1_kernels_and_paired_abba"]["paired_abba_pack_kv_36b"].values())
    ko_wins = sum(x["cn_block_wins"] for x in e50["suite1_kernels_and_paired_abba"]["paired_abba_pack_k_only_18b"].values())
    v.check_eq(kv_wins, 29, "E50.pack_kv_29_of_30")
    v.check_eq(ko_wins, 30, "E50.pack_konly_30_of_30")
    v.check(e50["suite1_kernels_and_paired_abba"]["negative_controls"]["all_negative_controls_degraded"] is True, "E50.nc_ok")
    for m_lbl in ("M1", "M16"):
        v.check_close(
            e50["suite2_live_32l_1m_residency"]["live_32l_decode"][m_lbl]["bytes_read_32l_gb"],
            9.6637,
            1e-4,
            f"E50.shared_kv_read_{m_lbl}",
        )
    dec50_ratios = [
        mv["s_cn_vs_uip_raw_ratio"]["ratio_median"]
        for ctx_v in e50["suite1_kernels_and_paired_abba"]["paired_abba_decode_36b"].values()
        for mv in ctx_v.values()
    ]
    v.check_close(min(dec50_ratios), 0.999363, 1e-4, "E50.decode_ratio_min_0_9994")
    v.check_close(max(dec50_ratios), 1.023709, 1e-4, "E50.decode_ratio_max_1_0237")
    s3a_means = [
        av["cuda_vs_py_parity_cos_mean"]
        for mk in ("qwen25_1p5b", "qwen25_3b")
        for reg in ("s0r0_pure_compiled_kernel", "s4r64_hybrid_compiled_kernel")
        for av in e50["suite3_real_llm_compiled_kernel_rescue"]["models"][mk]["suite3a_all_layers_4k_qkv"][reg].values()
    ]
    v.check(min(s3a_means) >= 0.99999987, f"E50.s3a_cos_mean_ge_0_99999987(got={min(s3a_means):.10f})")
    v.check(min(s3a_means) < 0.99999988, f"E50.s3a_cos_mean_lt_0_99999988(got={min(s3a_means):.10f})")

    return {"unique_hashes": unique_hashes, "total_disc": total_disc, "total_trials": total_trials}


def verify_tables_common(
    tables_rows: list[list[list[str]]],
    receipts: dict[str, dict[str, Any]],
    unique_hashes: set[str],
    doc_tag: str,
    v: Verifier,
) -> None:
    """Verify every numeric cell and provenance digest across all 12 tables
    in either paper.md or main.tex."""
    v.check_eq(len(tables_rows), 12, f"{doc_tag}.exact_12_tables")
    if len(tables_rows) != 12:
        return

    e42, e43, e43b, e44, e45, e46, e47, e48, e49, e49b, e50 = (
        receipts[k] for k in ("E42", "E43", "E43b", "E44", "E45", "E46", "E47", "E48", "E49", "E49b", "E50")
    )

    # --- Table 1: 4 Real LLM Models ---
    t1 = tables_rows[0]
    v.check_eq(len(t1), 4, f"{doc_tag}.T1.rows")
    t1_specs = [
        ("E43", e43["model"], e43["suite_a_activation_and_attention"]["kurtosis_summary"]["top_k_proj_bias_layers"][0]["max_head_l2_norm"]),
        ("E45", e45["model"], e45["suite_0_geometry_audit"]["k_proj_bias_max_norm"]),
        ("E44", e44["model"], e44["suite_0_geometry_audit"]["k_proj_bias_max_norm"]),
        ("E46", e46["model"], e46["suite_0_geometry_audit"]["k_proj_bias_max_norm"]),
    ]
    for idx, (row, (tag, m, bmax)) in enumerate(zip(t1, t1_specs, strict=True), start=1):
        v.check_eq(int(extract_floats(row[2])[0]), m["num_parameters"], f"{doc_tag}.T1.r{idx}.params")
        v.check_eq(int(extract_floats(row[3])[0]), m["num_hidden_layers"], f"{doc_tag}.T1.r{idx}.layers")
        v.check_eq(int(extract_floats(row[4])[0]), m["num_attention_heads"], f"{doc_tag}.T1.r{idx}.hq")
        v.check_eq(int(extract_floats(row[5])[0]), m["num_key_value_heads"], f"{doc_tag}.T1.r{idx}.hkv")
        v.check_eq(int(extract_floats(row[6])[0]), m["head_dim"], f"{doc_tag}.T1.r{idx}.D")
        v.check_close(extract_floats(row[7])[0], bmax, 1e-3, f"{doc_tag}.T1.r{idx}.kbias_{tag}")

    # --- Table 2: E42 vs E50 1M Residency & Decode ---
    t2 = tables_rows[1]
    v.check_eq(len(t2), 4, f"{doc_tag}.T2.rows")
    pa42 = e42["pillar_a_live_1m_32layer_llama3"]
    d42 = pa42["decode_benchmarks_32layer"]
    s50_2 = e50["suite2_live_32l_1m_residency"]
    t2_specs = [
        (20, 0, pa42["telemetry_post_alloc"]["nvml"]["nvml_vram_used_mib"], pa42["telemetry_peak_end"]["nvml"]["nvml_vram_used_mib"],
         d42["pure_1m_fused_wmma_qfp16"]["M=1"]["total_32l_median_ms"], d42["pure_1m_fused_wmma_qfp16"]["M=1"]["kv_attn_tok_per_s"],
         d42["pure_1m_fused_wmma_qfp16"]["M=16"]["total_32l_median_ms"], d42["pure_1m_fused_wmma_qfp16"]["M=16"]["kv_attn_tok_per_s"], None),
        (20, 0, pa42["telemetry_post_alloc"]["nvml"]["nvml_vram_used_mib"], pa42["telemetry_peak_end"]["nvml"]["nvml_vram_used_mib"],
         d42["pure_1m_fused_popc_wmma_q1"]["M=1"]["total_32l_median_ms"], d42["pure_1m_fused_popc_wmma_q1"]["M=1"]["kv_attn_tok_per_s"],
         d42["pure_1m_fused_popc_wmma_q1"]["M=16"]["total_32l_median_ms"], d42["pure_1m_fused_popc_wmma_q1"]["M=16"]["kv_attn_tok_per_s"], None),
        (20, 0, pa42["telemetry_post_alloc"]["nvml"]["nvml_vram_used_mib"], pa42["telemetry_peak_end"]["nvml"]["nvml_vram_used_mib"],
         d42["hybrid_1m_cold1bit_hot4kfp16"]["M=1"]["total_32l_median_ms"], d42["hybrid_1m_cold1bit_hot4kfp16"]["M=1"]["kv_attn_tok_per_s"],
         d42["hybrid_1m_cold1bit_hot4kfp16"]["M=16"]["total_32l_median_ms"], d42["hybrid_1m_cold1bit_hot4kfp16"]["M=16"]["kv_attn_tok_per_s"], None),
        (19, 0, s50_2["memory_stages"]["post_alloc_nvml_cuda"]["nvml_vram_used_mib"], s50_2["live_32l_decode"]["M16"]["telemetry_peak"]["nvml_vram_used_mib"],
         s50_2["live_32l_decode"]["M1"]["median_ms"], s50_2["live_32l_decode"]["M1"]["live_32l_synthetic_residency_tok_s"],
         s50_2["live_32l_decode"]["M16"]["median_ms"], s50_2["live_32l_decode"]["M16"]["live_32l_synthetic_residency_tok_s"],
         s50_2["live_32l_decode"]["M16"]["projected_32l_1layer_x32_tok_s"]),
    ]
    for idx, (row, sp) in enumerate(zip(t2, t2_specs, strict=True), start=1):
        nk, nsp, post_nvml, pk_nvml, m1_ms, m1_tok, m16_ms, m16_tok, proj_m16 = sp
        f1 = extract_floats(row[1])
        v.check_eq(int(f1[0]), nk, f"{doc_tag}.T2.r{idx}.ptxas_n")
        v.check_eq(int(f1[1]), nsp, f"{doc_tag}.T2.r{idx}.spills")
        v.check_close(extract_floats(row[3])[0], post_nvml, 0.1, f"{doc_tag}.T2.r{idx}.post_nvml")
        v.check_close(extract_floats(row[4])[0], pk_nvml, 0.1, f"{doc_tag}.T2.r{idx}.peak_nvml")
        fm1 = extract_floats(row[5])
        v.check_close(fm1[0], m1_ms, 0.02, f"{doc_tag}.T2.r{idx}.m1_ms")
        v.check_close(fm1[1], m1_tok, 0.02, f"{doc_tag}.T2.r{idx}.m1_tok")
        fm16 = extract_floats(row[6])
        v.check_close(fm16[0], m16_ms, 0.02, f"{doc_tag}.T2.r{idx}.m16_ms")
        v.check_close(fm16[1], m16_tok, 0.02, f"{doc_tag}.T2.r{idx}.m16_tok")
        if proj_m16 is not None:
            v.check_close(extract_floats(row[7])[0], proj_m16, 0.02, f"{doc_tag}.T2.r{idx}.proj_m16")

    # --- Table 3: E43 + E43b Qwen2.5-1.5B Audit ---
    t3 = tables_rows[2]
    v.check_eq(len(t3), 13, f"{doc_tag}.T3.rows")
    b43 = e43["suite_b_ppl_kl_top1"]["contexts"]["4096"]["methods"]
    s1_43b = e43b["suite_1_multiwindow_ppl_ci"]["methods"]
    n_43b = e43b["suite_2_high_n_passkey_niah"]["combined_100_trials"]
    t3_specs = [
        (512, b43["fp16_ref"]["ppl"], 0.0, b43["fp16_ref"]["kl_div_mean"], None),
        (136, b43["raw_e39_fwht_k4v4__s0r0"]["ppl"], None, b43["raw_e39_fwht_k4v4__s0r0"]["kl_div_mean"], None),
        (136, b43["e39_fwht_k4v4"]["ppl"], None, b43["e39_fwht_k4v4"]["kl_div_mean"], None),
        (84, b43["raw_e41_fwht_k2v3_uip__s4r64"]["ppl"], None, b43["raw_e41_fwht_k2v3_uip__s4r64"]["kl_div_mean"], None),
        (84, b43["e41_fwht_k2v3_uip__s0r0"]["ppl"], None, b43["e41_fwht_k2v3_uip__s0r0"]["kl_div_mean"], None),
        (84, b43["e41_fwht_k2v3_uip__s4r64"]["ppl"], None, b43["e41_fwht_k2v3_uip__s4r64"]["kl_div_mean"], None),
        (512, s1_43b["fp16_ref"]["ppl"], s1_43b["fp16_ref"]["delta_nll_vs_fp16"], s1_43b["fp16_ref"]["kl_div_mean"], n_43b["fp16_ref"]["exact_matches_100"]),
        (84, s1_43b["e41_fwht_k3v2_l2__s4r64"]["ppl"], s1_43b["e41_fwht_k3v2_l2__s4r64"]["delta_nll_vs_fp16"], s1_43b["e41_fwht_k3v2_l2__s4r64"]["kl_div_mean"], n_43b["e41_fwht_k3v2_l2__s4r64"]["exact_matches_100"]),
        (84, s1_43b["e41_fwht_k3v2_uip__s4r64"]["ppl"], s1_43b["e41_fwht_k3v2_uip__s4r64"]["delta_nll_vs_fp16"], s1_43b["e41_fwht_k3v2_uip__s4r64"]["kl_div_mean"], n_43b["e41_fwht_k3v2_uip__s4r64"]["exact_matches_100"]),
        (84, s1_43b["e41_fwht_k2v3_l2__s4r64"]["ppl"], s1_43b["e41_fwht_k2v3_l2__s4r64"]["delta_nll_vs_fp16"], s1_43b["e41_fwht_k2v3_l2__s4r64"]["kl_div_mean"], n_43b["e41_fwht_k2v3_l2__s4r64"]["exact_matches_100"]),
        (84, s1_43b["e41_fwht_k2v3_uip__s4r64"]["ppl"], s1_43b["e41_fwht_k2v3_uip__s4r64"]["delta_nll_vs_fp16"], s1_43b["e41_fwht_k2v3_uip__s4r64"]["kl_div_mean"], n_43b["e41_fwht_k2v3_uip__s4r64"]["exact_matches_100"]),
        (36, s1_43b["e42_fwht_k1v1_l2__s4r64"]["ppl"], s1_43b["e42_fwht_k1v1_l2__s4r64"]["delta_nll_vs_fp16"], s1_43b["e42_fwht_k1v1_l2__s4r64"]["kl_div_mean"], n_43b["e42_fwht_k1v1_l2__s4r64"]["exact_matches_100"]),
        (36, s1_43b["e42_fwht_k1v1_uip__s4r64"]["ppl"], s1_43b["e42_fwht_k1v1_uip__s4r64"]["delta_nll_vs_fp16"], s1_43b["e42_fwht_k1v1_uip__s4r64"]["kl_div_mean"], n_43b["e42_fwht_k1v1_uip__s4r64"]["exact_matches_100"]),
    ]
    for idx, (row, (bkv, ppl, dnll, kl, niah)) in enumerate(zip(t3, t3_specs, strict=True), start=1):
        v.check_eq(int(extract_floats(row[2])[0]), bkv, f"{doc_tag}.T3.r{idx}.bkv")
        v.check_close(extract_floats(row[3])[0], ppl, 2e-2 if ppl > 100 else 1e-4, f"{doc_tag}.T3.r{idx}.ppl")
        if dnll is not None:
            v.check_close(extract_floats(row[4])[0], dnll, 2e-5, f"{doc_tag}.T3.r{idx}.dnll")
        v.check_close(extract_floats(row[5])[0], kl, 2e-5, f"{doc_tag}.T3.r{idx}.kl")
        if niah is not None:
            fn = extract_floats(row[6])
            v.check_eq(int(fn[0]), niah, f"{doc_tag}.T3.r{idx}.niah")

    # --- Table 4: 2x2 Architectural Factorial ---
    t4 = tables_rows[3]
    v.check_eq(len(t4), 4, f"{doc_tag}.T4.rows")
    t4_specs = [
        (s1_43b["fp16_ref"]["ppl"], s1_43b["e41_fwht_k3v2_uip__s4r64"], s1_43b["e41_fwht_k2v3_uip__s4r64"],
         s1_43b["e42_fwht_k1v1_l2__s4r64"]["ppl"], n_43b["e42_fwht_k1v1_l2__s4r64"]["exact_matches_100"], 100,
         s1_43b["e42_fwht_k1v1_uip__s4r64"], n_43b["e42_fwht_k1v1_uip__s4r64"]["exact_matches_100"]),
        (e45["suite_1_multiwindow_ppl_ci"]["methods"]["fp16_ref"]["ppl"],
         e45["suite_1_multiwindow_ppl_ci"]["methods"]["e41_k3v2_uip"],
         e45["suite_1_multiwindow_ppl_ci"]["methods"]["e41_k2v3_uip"],
         e45["suite_1_multiwindow_ppl_ci"]["methods"]["e42_k1v1_l2"]["ppl"],
         e45["suite_2_passkey_niah"]["combined_all_trials"]["e42_k1v1_l2"]["exact_matches"], 60,
         e45["suite_1_multiwindow_ppl_ci"]["methods"]["e42_k1v1_uip"],
         e45["suite_2_passkey_niah"]["combined_all_trials"]["e42_k1v1_uip"]["exact_matches"]),
        (e44["suite_1_multiwindow_ppl_ci"]["methods"]["fp16_ref"]["ppl"],
         e44["suite_1_multiwindow_ppl_ci"]["methods"]["e41_k3v2_uip"],
         e44["suite_1_multiwindow_ppl_ci"]["methods"]["e41_k2v3_uip"],
         e44["suite_1_multiwindow_ppl_ci"]["methods"]["e42_k1v1_l2"]["ppl"],
         e44["suite_2_passkey_niah"]["combined_all_trials"]["e42_k1v1_l2"]["exact_matches"], 60,
         e44["suite_1_multiwindow_ppl_ci"]["methods"]["e42_k1v1_uip"],
         e44["suite_2_passkey_niah"]["combined_all_trials"]["e42_k1v1_uip"]["exact_matches"]),
        (e46["suite_1_multiwindow_ppl_ci"]["methods"]["fp16_ref"]["ppl"],
         e46["suite_1_multiwindow_ppl_ci"]["methods"]["e41_k3v2_uip"],
         e46["suite_1_multiwindow_ppl_ci"]["methods"]["e41_k2v3_uip"],
         e46["suite_1_multiwindow_ppl_ci"]["methods"]["e42_k1v1_l2"]["ppl"],
         e46["suite_2_passkey_niah"]["combined_all_trials"]["e42_k1v1_l2"]["exact_matches"], 60,
         e46["suite_1_multiwindow_ppl_ci"]["methods"]["e42_k1v1_uip"],
         e46["suite_2_passkey_niah"]["combined_all_trials"]["e42_k1v1_uip"]["exact_matches"]),
    ]
    for idx, (row, sp) in enumerate(zip(t4, t4_specs, strict=True), start=1):
        fp16_p, k32, k23, k1l2_p, k1l2_n, ntot, k1u, k1u_n = sp
        v.check_close(extract_floats(row[1])[0], fp16_p, 2e-4, f"{doc_tag}.T4.r{idx}.fp16")
        fk32 = extract_floats(row[2])
        v.check_close(fk32[0], k32["ppl"], 2e-4, f"{doc_tag}.T4.r{idx}.k3v2_ppl")
        v.check_close(fk32[1], k32["kl_div_mean"], 2e-4, f"{doc_tag}.T4.r{idx}.k3v2_kl")
        fk23 = extract_floats(row[3])
        v.check_close(fk23[0], k23["ppl"], 2e-4, f"{doc_tag}.T4.r{idx}.k2v3_ppl")
        v.check_close(fk23[1], k23["kl_div_mean"], 2e-4, f"{doc_tag}.T4.r{idx}.k2v3_kl")
        v.check_close(extract_floats(row[4])[0], k23["kl_div_mean"] / k32["kl_div_mean"], 1e-2, f"{doc_tag}.T4.r{idx}.kl_ratio")
        fl2 = extract_floats(row[5])
        v.check_close(fl2[0], k1l2_p, 2e-4, f"{doc_tag}.T4.r{idx}.k1l2_ppl")
        v.check_eq(int(fl2[1]), k1l2_n, f"{doc_tag}.T4.r{idx}.k1l2_niah")
        fu = extract_floats(row[6])
        v.check_close(fu[0], k1u["ppl"], 2e-3 if k1u["ppl"] > 50 else 2e-4, f"{doc_tag}.T4.r{idx}.k1u_ppl")
        v.check_close(fu[1], k1u["kl_div_mean"], 2e-4, f"{doc_tag}.T4.r{idx}.k1u_kl")
        fn = extract_floats(row[7])
        v.check_eq(int(fn[0]), k1u_n, f"{doc_tag}.T4.r{idx}.k1u_niah")
        v.check_eq(int(fn[1]), ntot, f"{doc_tag}.T4.r{idx}.k1u_ntot")
        v.check_close(fn[2], 100.0 * k1u_n / ntot, 0.1, f"{doc_tag}.T4.r{idx}.k1u_pct")

    # --- Table 5: E47 16/16 Paired ABBA Sweep + Live 512K ---
    t5 = tables_rows[4]
    v.check_eq(len(t5), 16, f"{doc_tag}.T5.rows")
    sw47 = e47["suite2_speed_and_live_512k_residency"]["single_layer_sweep"]["sweep"]
    live47 = e47["suite2_speed_and_live_512k_residency"]["live_32layer_512k_residency"]["arms"]["e47_k3v2_pack"]["live_32L_decode_512k"]
    t5_order = [
        (cat, ctx, m)
        for cat in ("attn", "layer")
        for ctx in ("32k", "128k", "256k", "512k")
        for m in ("M1", "M16")
    ]
    for idx, (row, (cat, ctx, m)) in enumerate(zip(t5, t5_order, strict=True), start=1):
        dm = sw47[cat][ctx][m]
        k3 = dm["arms"]["e47_k3v2_pack"]
        k2 = dm["arms"]["e41_k2v3_pack"]
        cmp = dm["comparisons"]["k3v2_vs_k2v3_speedup"]
        v.check_close(extract_floats(row[2])[0], k3["median_ms"], 1e-4, f"{doc_tag}.T5.r{idx}.k3_ms")
        v.check_close(extract_floats(row[3])[0], k2["median_ms"], 1e-4, f"{doc_tag}.T5.r{idx}.k2_ms")
        fc = extract_floats(row[4])
        v.check_close(fc[0], cmp["ratio_median"], 1e-4, f"{doc_tag}.T5.r{idx}.ratio")
        v.check_close(fc[1], cmp["ci95"][0], 1e-4, f"{doc_tag}.T5.r{idx}.ci_lo")
        v.check_close(fc[2], cmp["ci95"][1], 1e-4, f"{doc_tag}.T5.r{idx}.ci_hi")
        v.check_close(extract_floats(row[5])[0], k3["tok_s_1L_x32_projected_median"], 0.02, f"{doc_tag}.T5.r{idx}.proj")
        if cat == "layer" and ctx == "512k":
            v.check_close(extract_floats(row[6])[0], live47[m]["tok_s_32L_live_median"], 0.02, f"{doc_tag}.T5.r{idx}.live")

    # --- Table 6: E47 Suite 3 Compiled-Kernel Real-LLM Quality ---
    t6 = tables_rows[5]
    v.check_eq(len(t6), 6, f"{doc_tag}.T6.rows")
    s3_47 = e47["suite3_real_llm_compiled_kernel_quality"]["regimes"]
    t6_order = [
        ("s0r0_pure_kernel", "e47_k3v2_pack"),
        ("s0r0_pure_kernel", "e41_k2v3_pack"),
        ("s0r0_pure_kernel", "e41_k2v2_pack"),
        ("s4r64_hybrid_kernel", "e47_k3v2_pack"),
        ("s4r64_hybrid_kernel", "e41_k2v3_pack"),
        ("s4r64_hybrid_kernel", "e41_k2v2_pack"),
    ]
    for idx, (row, (reg, arm)) in enumerate(zip(t6, t6_order, strict=True), start=1):
        ag = s3_47[reg]["aggregate"][arm]
        v.check_close(extract_floats(row[2])[0], ag["logit_rmse"], 2e-5, f"{doc_tag}.T6.r{idx}.rmse")
        v.check_close(extract_floats(row[3])[0], ag["softmax_kl"], 2e-5, f"{doc_tag}.T6.r{idx}.kl")
        v.check_close(extract_floats(row[4])[0], ag["softmax_l1"], 2e-5, f"{doc_tag}.T6.r{idx}.l1")
        v.check_close(extract_floats(row[5])[0], ag["attn_out_cosine"], 2e-5, f"{doc_tag}.T6.r{idx}.cos")
        v.check_close(extract_floats(row[6])[0], ag["attn_out_mse"], 2e-5, f"{doc_tag}.T6.r{idx}.mse")
        v.check_close(extract_floats(row[7])[0], ag["kernel_vs_deq_fp32_cosine"], 1e-6, f"{doc_tag}.T6.r{idx}.kd_cos")

    # --- Table 7: E48 sigma_perp Law & Falsification of uip_det ---
    t7 = tables_rows[6]
    v.check_eq(len(t7), 3, f"{doc_tag}.T7.rows")
    for idx, (row, mkey) in enumerate(zip(t7, ("llama32_1b_d64", "qwen25_1p5b_hkv2", "llama32_3b_d128_hkv8"), strict=True), start=1):
        md = e48["models"][mkey]
        s0 = md["suite_0_tail_and_softmax_audit"]
        pred = s0["pred_uip_orthogonal_logit_noise_std_mean"]
        emp = s0["softmax_tail_audit_1bit"]["i1_uip_raw"]["logit_err_std_mean_across_layers"]
        match_pct = 100.0 * min(pred, emp) / max(pred, emp)
        v.check_close(extract_floats(row[1])[0], s0["q_rms_mean_across_layers"], 2e-4, f"{doc_tag}.T7.r{idx}.qrms")
        v.check_close(extract_floats(row[2])[0], s0["k_mc_rms_mean_across_layers"], 2e-4, f"{doc_tag}.T7.r{idx}.krms")
        v.check_close(extract_floats(row[3])[0], pred, 2e-4, f"{doc_tag}.T7.r{idx}.pred")
        v.check_close(extract_floats(row[4])[0], emp, 2e-4, f"{doc_tag}.T7.r{idx}.emp")
        v.check_close(extract_floats(row[5])[0], match_pct, 0.05, f"{doc_tag}.T7.r{idx}.match")
        m1 = md["suite_1_multiwindow_ppl_ci"]["methods"]
        n2 = md["suite_2_passkey_niah"]["combined_all_trials"]
        fr = extract_floats(row[6])
        v.check_close(fr[0], m1["k1v1_uip_raw"]["ppl"], 2e-3, f"{doc_tag}.T7.r{idx}.raw_ppl")
        v.check_eq(int(fr[1]), n2["k1v1_uip_raw"]["exact_matches"], f"{doc_tag}.T7.r{idx}.raw_niah")
        fd = extract_floats(row[7])
        v.check_close(fd[0], m1["k1v1_uip_det"]["ppl"], 2e-3, f"{doc_tag}.T7.r{idx}.det_ppl")
        v.check_eq(int(fd[1]), n2["k1v1_uip_det"]["exact_matches"], f"{doc_tag}.T7.r{idx}.det_niah")
        fe = extract_floats(row[8])
        v.check_close(fe[0], m1["k1v1_uip_eb50"]["ppl"], 2e-3, f"{doc_tag}.T7.r{idx}.eb50_ppl")
        v.check_eq(int(fe[1]), n2["k1v1_uip_eb50"]["exact_matches"], f"{doc_tag}.T7.r{idx}.eb50_niah")
        v.check_close(fe[3], m1["k1v1_uip_alpha75"]["ppl"], 2e-3, f"{doc_tag}.T7.r{idx}.a75_ppl")

    # --- Table 8: E49 + E49b Single-L2-Norm Pareto Frontier ---
    t8 = tables_rows[7]
    v.check_eq(len(t8), 16, f"{doc_tag}.T8.rows")
    m49_q15 = e49["models"]["qwen25_1p5b_hkv2"]
    m49_q3 = e49["models"]["qwen25_3b_hkv2"]
    m49_l3 = e49["models"]["llama32_3b_d128_hkv8"]
    m49b_l3 = e49b["models"]["llama32_3b_d128_hkv8"]
    t8_specs = [
        (m49_q15, "k1v1_uip_raw", None, None),
        (m49_q15, "k1v1_eb50_g95", "eb50_g95_vs_uip_raw", None),
        (m49_q15, "k1v1_eb50_g90", "eb50_g90_vs_uip_raw", None),
        (m49_q15, "k1v1_cn_g90", "cn_g90_vs_uip_raw", "cn_g90_vs_eb50_g90"),
        (m49_q15, "k1v1_cn_g85", None, None),
        (m49_q3, "k1v1_uip_raw", None, None),
        (m49_q3, "k1v1_eb50_g95", "eb50_g95_vs_uip_raw", None),
        (m49_q3, "k1v1_eb50_g90", "eb50_g90_vs_uip_raw", None),
        (m49_q3, "k1v1_cn_g90", "cn_g90_vs_uip_raw", "cn_g90_vs_eb50_g90"),
        (m49_l3, "k1v1_uip_raw", None, None),
        (m49_l3, "k1v1_eb50_g95", "eb50_g95_vs_uip_raw", None),
        (m49_l3, "k1v1_cn_g90", "cn_g90_vs_uip_raw", "cn_g90_vs_eb50_g90"),
        (m49b_l3, "k1v1_uip_raw", None, None),
        (m49b_l3, "k1v1_eb50_g95", "eb50_g95_vs_uip_raw", None),
        (m49b_l3, "k1v1_cn_g95", "cn_g95_vs_uip_raw", "cn_g95_vs_eb50_g95"),
        (m49b_l3, "k1v1_cn_g90", "cn_g90_vs_uip_raw", "cn_g90_vs_eb50_g90"),
    ]
    for idx, (row, (md, arm, p_key, disc_key)) in enumerate(zip(t8, t8_specs, strict=True), start=1):
        mv = md["suite_1_multiwindow_ppl_ci"]["methods"][arm]
        v.check_close(extract_floats(row[2])[0], mv["ppl"], 2e-4, f"{doc_tag}.T8.r{idx}.ppl")
        v.check_close(extract_floats(row[3])[0], mv["delta_nll_vs_fp16"], 2e-5, f"{doc_tag}.T8.r{idx}.dnll")
        v.check_close(extract_floats(row[4])[0], mv["kl_div_mean"], 2e-5, f"{doc_tag}.T8.r{idx}.kl")
        n2 = md["suite_2_passkey_niah"]["combined_all_trials"]
        if arm in n2:
            fn = extract_floats(row[5])
            v.check_eq(int(fn[0]), n2[arm]["exact_matches"], f"{doc_tag}.T8.r{idx}.niah_h")
            v.check_eq(int(fn[1]), n2[arm]["total"], f"{doc_tag}.T8.r{idx}.niah_t")
            v.check_close(fn[2], 100.0 * n2[arm]["exact_match_rate"], 0.02, f"{doc_tag}.T8.r{idx}.niah_pct")
        if p_key is not None:
            mc_p = md["suite_2_passkey_niah"]["paired_mcnemar_tests"][p_key]["combined"]["p_mcnemar_exact_two_sided"]
            v.check_close(extract_floats(row[6])[0], mc_p, 2e-4, f"{doc_tag}.T8.r{idx}.p")
        if disc_key is not None:
            mc_d = md["suite_2_passkey_niah"]["paired_mcnemar_tests"][disc_key]["combined"]
            fd = extract_floats(row[7])
            v.check_eq(int(fd[0]), mc_d["discordant_total"], f"{doc_tag}.T8.r{idx}.disc")
            v.check_eq(int(fd[1]), n2[arm]["total"], f"{doc_tag}.T8.r{idx}.disc_tot")

    # --- Table 9: E50 SASS, Adversarial 1-Sparse, & Paired ABBA Pack/Decode ---
    t9 = tables_rows[8]
    v.check_eq(len(t9), 9, f"{doc_tag}.T9.rows")
    sa = e50["cuda_build_and_spill_proof"]["sass_audit"]
    adv = e50["suite1_kernels_and_paired_abba"]["uip_raw_blowup_vs_cn_stability"]
    pkv = e50["suite1_kernels_and_paired_abba"]["paired_abba_pack_kv_36b"]
    pko = e50["suite1_kernels_and_paired_abba"]["paired_abba_pack_k_only_18b"]
    dec = e50["suite1_kernels_and_paired_abba"]["paired_abba_decode_36b"]
    # Row 1: SASS K+V
    v.check_eq(int(extract_floats(t9[0][1])[0]), sa["e50_k1v1_uip_raw_pack"]["total_sass_insns"], f"{doc_tag}.T9.r1.raw_insns")
    v.check_eq(int(extract_floats(t9[0][2])[0]), sa["e50_k1v1_cn_pack"]["total_sass_insns"], f"{doc_tag}.T9.r1.cn_insns")
    v.check_eq(int(extract_floats(t9[0][3])[0]), -104, f"{doc_tag}.T9.r1.delta")
    # Row 2: SASS K-only
    v.check_eq(int(extract_floats(t9[1][1])[0]), sa["e50_k1_uip_raw_pack"]["total_sass_insns"], f"{doc_tag}.T9.r2.raw_insns")
    v.check_eq(int(extract_floats(t9[1][2])[0]), sa["e50_k1_cn_pack"]["total_sass_insns"], f"{doc_tag}.T9.r2.cn_insns")
    v.check_eq(int(extract_floats(t9[1][3])[0]), -104, f"{doc_tag}.T9.r2.delta")
    # Row 3: Adversarial 1-sparse
    v.check_close(extract_floats(t9[2][1])[0], adv["uip_raw_reconstructed_norm"], 2e-3, f"{doc_tag}.T9.r3.raw_norm")
    v.check_close(extract_floats(t9[2][2])[0], adv["cn_g90_reconstructed_norm"], 2e-3, f"{doc_tag}.T9.r3.cn_norm")
    v.check_close(extract_floats(t9[2][3])[0], adv["blowup_reduction_factor"], 1e-2, f"{doc_tag}.T9.r3.suppression")
    # Rows 4-6: Pack ABBA
    f_r4_a, f_r4_b, f_r4_r = extract_floats(t9[3][1]), extract_floats(t9[3][2]), extract_floats(t9[3][3])
    for j, ctx in enumerate(("4096", "32768", "131072")):
        v.check_close(f_r4_a[j], pkv[ctx]["uip_raw_pack"]["median_ms"], 1e-4, f"{doc_tag}.T9.r4.raw_{ctx}")
        v.check_close(f_r4_b[j], pkv[ctx]["cn_pack"]["median_ms"], 1e-4, f"{doc_tag}.T9.r4.cn_{ctx}")
        v.check_close(f_r4_r[j], pkv[ctx]["speedup_cn_over_uip_raw"]["ratio_median"], 1e-4, f"{doc_tag}.T9.r4.sp_{ctx}")
    f_r5_a, f_r5_b, f_r5_r = extract_floats(t9[4][1]), extract_floats(t9[4][2]), extract_floats(t9[4][3])
    for j, ctx in enumerate(("524288", "1048576")):
        v.check_close(f_r5_a[j], pkv[ctx]["uip_raw_pack"]["median_ms"], 1e-4, f"{doc_tag}.T9.r5.raw_{ctx}")
        v.check_close(f_r5_b[j], pkv[ctx]["cn_pack"]["median_ms"], 1e-4, f"{doc_tag}.T9.r5.cn_{ctx}")
        v.check_close(f_r5_r[j], pkv[ctx]["speedup_cn_over_uip_raw"]["ratio_median"], 1e-4, f"{doc_tag}.T9.r5.sp_{ctx}")
    f_r6_a, f_r6_b, f_r6_r = extract_floats(t9[5][1]), extract_floats(t9[5][2]), extract_floats(t9[5][3])
    for j, ctx in enumerate(("4096", "131072", "1048576")):
        v.check_close(f_r6_a[j], pko[ctx]["uip_raw_pack"]["median_ms"], 1e-4, f"{doc_tag}.T9.r6.raw_{ctx}")
        v.check_close(f_r6_b[j], pko[ctx]["cn_pack"]["median_ms"], 1e-4, f"{doc_tag}.T9.r6.cn_{ctx}")
        v.check_close(f_r6_r[j], pko[ctx]["speedup_cn_over_uip_raw"]["ratio_median"], 1e-4, f"{doc_tag}.T9.r6.sp_{ctx}")
    # Rows 7-9: Decode 128K / 512K / 1M
    for ridx, ctx in ((6, "131072"), (7, "524288"), (8, "1048576")):
        fa, fb, fr, fp = (extract_floats(t9[ridx][c]) for c in (1, 2, 3, 5))
        for j, m in enumerate(("M1", "M16")):
            v.check_close(fa[j], dec[ctx][m]["uip_raw_mma"]["median_ms"], 1e-4, f"{doc_tag}.T9.r{ridx+1}.raw_{ctx}_{m}")
            v.check_close(fb[j], dec[ctx][m]["s_cn_mma"]["median_ms"], 1e-4, f"{doc_tag}.T9.r{ridx+1}.cn_{ctx}_{m}")
            v.check_close(fr[j], dec[ctx][m]["s_cn_vs_uip_raw_ratio"]["ratio_median"], 1e-4, f"{doc_tag}.T9.r{ridx+1}.sp_{ctx}_{m}")
            v.check_close(fp[j], dec[ctx][m]["s_cn_mma"]["projected_32l_1layer_x32_tok_s"], 0.02, f"{doc_tag}.T9.r{ridx+1}.proj_{ctx}_{m}")

    # --- Table 10: E50 Suite 3 Real-LLM Compiled-Kernel 4K / 2K Rescue (incl. undamped cn_g100) ---
    t10 = tables_rows[9]
    v.check_eq(len(t10), 18, f"{doc_tag}.T10.rows")
    s3_50 = e50["suite3_real_llm_compiled_kernel_rescue"]["models"]
    t10_specs = [
        ("qwen25_1p5b", "suite3b_compiled_kernel_ppl_4k", "fp16_ref", None),
        ("qwen25_1p5b", "suite3b_compiled_kernel_ppl_4k", "neg_ctrl_zero_cold", None),
        ("qwen25_1p5b", "suite3b_compiled_kernel_ppl_4k", "e50_k1v1_uip_raw", None),
        ("qwen25_1p5b", "suite3b_compiled_kernel_ppl_4k", "e50_k1v1_cn_g100", "cn_g100_vs_uip_raw"),
        ("qwen25_1p5b", "suite3b_compiled_kernel_ppl_4k", "e50_k1v1_cn_g95", "cn_g95_vs_uip_raw"),
        ("qwen25_1p5b", "suite3b_compiled_kernel_ppl_4k", "e50_k1v1_cn_g90", "cn_g90_vs_uip_raw"),
        ("qwen25_1p5b", "suite3b_compiled_kernel_ppl_2k_e49_aligned", "fp16_ref", None),
        ("qwen25_1p5b", "suite3b_compiled_kernel_ppl_2k_e49_aligned", "e50_k1v1_uip_raw", None),
        ("qwen25_1p5b", "suite3b_compiled_kernel_ppl_2k_e49_aligned", "e50_k1v1_cn_g90", "cn_g90_vs_uip_raw"),
        ("qwen25_3b", "suite3b_compiled_kernel_ppl_4k", "fp16_ref", None),
        ("qwen25_3b", "suite3b_compiled_kernel_ppl_4k", "neg_ctrl_zero_cold", None),
        ("qwen25_3b", "suite3b_compiled_kernel_ppl_4k", "e50_k1v1_uip_raw", None),
        ("qwen25_3b", "suite3b_compiled_kernel_ppl_4k", "e50_k1v1_cn_g100", "cn_g100_vs_uip_raw"),
        ("qwen25_3b", "suite3b_compiled_kernel_ppl_4k", "e50_k1v1_cn_g95", "cn_g95_vs_uip_raw"),
        ("qwen25_3b", "suite3b_compiled_kernel_ppl_4k", "e50_k1v1_cn_g90", "cn_g90_vs_uip_raw"),
        ("qwen25_3b", "suite3b_compiled_kernel_ppl_2k_e49_aligned", "fp16_ref", None),
        ("qwen25_3b", "suite3b_compiled_kernel_ppl_2k_e49_aligned", "e50_k1v1_uip_raw", None),
        ("qwen25_3b", "suite3b_compiled_kernel_ppl_2k_e49_aligned", "e50_k1v1_cn_g90", "cn_g90_vs_uip_raw"),
    ]
    for idx, (row, (mk, sk, arm, ck)) in enumerate(zip(t10, t10_specs, strict=True), start=1):
        sec = s3_50[mk][sk]
        av = sec["methods"][arm]
        raw_ppl = sec["methods"]["e50_k1v1_uip_raw"]["ppl"]
        v.check_close(extract_floats(row[2])[0], av["ppl"], 2e-4, f"{doc_tag}.T10.r{idx}.ppl")
        if arm.startswith("e50_"):
            v.check_close(extract_floats(row[3])[0], av["ppl"] - raw_ppl, 2e-4, f"{doc_tag}.T10.r{idx}.dppl")
        v.check_close(extract_floats(row[4])[0], av["delta_nll_vs_fp16"], 2e-5, f"{doc_tag}.T10.r{idx}.dnll")
        v.check_close(extract_floats(row[5])[0], av["kl_div_mean"], 2e-5, f"{doc_tag}.T10.r{idx}.kl")
        v.check_close(extract_floats(row[6])[0], av["top1_agree_pct"], 0.02, f"{doc_tag}.T10.r{idx}.top1")
        if ck is not None:
            cv = sec["paired_contrasts"][ck]
            fw = extract_floats(row[7])
            v.check_eq(int(fw[0]), cv["window_wins_a"], f"{doc_tag}.T10.r{idx}.wins")
            v.check_eq(int(fw[1]), cv["num_windows"], f"{doc_tag}.T10.r{idx}.nwin")

    # --- Table 11: Frozen 11-Receipt Audit Registry ---
    t11 = tables_rows[10]
    v.check_eq(len(t11), 11, f"{doc_tag}.T11.rows")
    for idx, (row, exp) in enumerate(zip(t11, RECEIPT_FILES.keys(), strict=True), start=1):
        d = receipts[exp]
        v.check_eq(clean_cell(row[0]), exp, f"{doc_tag}.T11.r{idx}.exp")
        v.check_eq(clean_cell(row[1]), RECEIPT_FILES[exp], f"{doc_tag}.T11.r{idx}.filename")
        v.check_close(extract_floats(row[4])[0], d["total_wall_s"], 0.02, f"{doc_tag}.T11.r{idx}.wall")
        v.check_eq(clean_cell(row[5]), d["status"], f"{doc_tag}.T11.r{idx}.status")

    # --- Table 12: Exact Cryptographic Provenance Registry (24 Unique SHA-256 Digests) ---
    t12 = tables_rows[11]
    v.check_eq(len(t12), 11, f"{doc_tag}.T12.rows")
    t12_hashes: set[str] = set()
    for idx, (row, exp) in enumerate(zip(t12, RECEIPT_FILES.keys(), strict=True), start=1):
        d = receipts[exp]
        c_seal = d["receipt_sha256"]
        s_sha = d["script_sha256"]
        cu_sha = extract_cuda_source_sha256(d)
        v.check_eq(clean_cell(row[0]), exp, f"{doc_tag}.T12.r{idx}.exp")
        v.check_eq(clean_cell(row[1]), c_seal, f"{doc_tag}.T12.r{idx}.receipt_sha")
        v.check_eq(clean_cell(row[2]), s_sha, f"{doc_tag}.T12.r{idx}.script_sha")
        t12_hashes.add(c_seal)
        t12_hashes.add(s_sha)
        if cu_sha is not None:
            v.check_eq(clean_cell(row[3]), cu_sha, f"{doc_tag}.T12.r{idx}.cuda_sha")
            t12_hashes.add(cu_sha)
        else:
            v.check_eq(clean_cell(row[3]), "—", f"{doc_tag}.T12.r{idx}.no_cuda")
    v.check_eq(t12_hashes, unique_hashes, f"{doc_tag}.T12.exact_24_hashes")


def verify_bibtex_and_latex_structure(
    tex_text: str, md_text: str, bib_text: str, v: Verifier
) -> None:
    # Balanced braces in bib
    depth = 0
    for ch in bib_text:
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth < 0:
                break
    v.check(depth == 0, "bib.balanced_braces")
    v.check("@software{" not in bib_text, "bib.no_at_software")

    bib_keys = re.findall(r"^@\w+\{([^,\s]+),", bib_text, flags=re.MULTILINE)
    v.check_eq(len(bib_keys), len(set(bib_keys)), "bib.no_duplicate_keys")
    v.check_eq(set(bib_keys), set(REQUIRED_BIB_KEYS), "bib.exact_12_keys")
    v.check(RABITQCACHE_EXACT_AUTHORS in bib_text, "bib.rabitqcache_exact_6_authors")
    v.check(
        "Proceedings of Machine Learning Research" not in bib_text
        and not re.search(r"\b(?:PMLR|v306)\b", bib_text),
        "bib.no_unconfirmed_pmlr",
    )

    # Bijective \cite{...} coverage in main.tex: ZERO unused bib entries, ZERO undefined cites
    cited_keys: set[str] = set()
    for m in re.finditer(r"\\cite\{([^}]+)\}", tex_text):
        for k in m.group(1).split(","):
            cited_keys.add(k.strip())
    v.check_eq(cited_keys, set(bib_keys), "tex.bijective_cite_coverage")

    # Balanced braces in main.tex (excluding escaped \{ and \})
    tex_no_esc = re.sub(r"\\[{}]", "", tex_text)
    tdepth = 0
    for ch in tex_no_esc:
        if ch == "{":
            tdepth += 1
        elif ch == "}":
            tdepth -= 1
            if tdepth < 0:
                break
    v.check(tdepth == 0, "tex.balanced_braces")
    v.check("`" not in tex_text, "tex.no_stray_markdown_backticks")
    for marker in DOUBLE_BLIND_MARKERS:
        v.check(marker.lower() not in tex_text.lower(), f"tex.no_double_blind.{marker}")
        v.check(marker.lower() not in md_text.lower(), f"md.no_double_blind.{marker}")

    # References bullet count and arXiv coverage in paper.md
    v.check("## References" in md_text, "md.has_references_section")
    if "## References" in md_text:
        refs = md_text.split("## References", 1)[1]
        bullets = [ln.strip() for ln in refs.splitlines() if ln.strip().startswith("- ")]
        v.check_eq(len(bullets), len(REQUIRED_BIB_KEYS), "md.exact_12_reference_bullets")
        v.check(not re.search(r"\b(?:PMLR|v306)\b", refs), "md.no_unconfirmed_pmlr")
        arxiv_ids = sorted(set(re.findall(r"arXiv:(\d{4}\.\d{5})", refs)))
        v.check(len(arxiv_ids) == 11, f"md.11_arxiv_ids_got_{len(arxiv_ids)}")
        for aid in arxiv_ids:
            v.check(aid in bib_text, f"bib.has_arxiv_{aid}")

    # GFM table escaping check: verify no unescaped pipe breaks any table row column count
    md_tables = parse_markdown_tables(md_text)
    for t_idx, (hdrs, rows) in enumerate(md_tables, start=1):
        for r_idx, row in enumerate(rows, start=1):
            v.check_eq(len(row), len(hdrs), f"md.T{t_idx}.r{r_idx}.col_count")


def verify_cross_doc_claims_and_disclosures(
    md_text: str,
    tex_text: str,
    readme_text: str,
    zenodo: dict[str, Any],
    manifest: dict[str, Any],
    receipts: dict[str, dict[str, Any]],
    unique_hashes: set[str],
    v: Verifier,
) -> None:
    # Every 64-hex SHA-256 string in paper.md and main.tex must belong to the exact 24 verified hashes
    v.check_eq(set(re.findall(r"\b[0-9a-f]{64}\b", md_text)), unique_hashes, "md.all_64hex_exact_24")
    v.check_eq(set(re.findall(r"\b[0-9a-f]{64}\b", tex_text)), unique_hashes, "tex.all_64hex_exact_24")

    # Strict .zenodo.json invariants
    v.check("doi" not in zenodo, "zenodo.no_pre_minted_doi")
    v.check_eq(zenodo.get("version"), "1.0.0", "zenodo.version_1_0_0")
    v.check_eq(zenodo.get("upload_type"), "publication", "zenodo.upload_type_publication")
    v.check_eq(zenodo.get("publication_type"), "report", "zenodo.publication_type_report")
    v.check_eq(zenodo.get("license"), "apache-2.0", "zenodo.license_apache2")
    zen_blob = json.dumps(zenodo)

    # Derived ground-truth headline tokens checked across ALL 4 documents (paper.md, main.tex, README.md, .zenodo.json)
    e50 = receipts["E50"]
    e50_min_cos = f"{e50['verdict_summary']['min_real_llm_cuda_vs_python_parity_cos']:.8f}"
    q15_dppl = f"{e50['verdict_summary']['qwen25_1p5b_4k_ppl_cn_g90'] - e50['verdict_summary']['qwen25_1p5b_4k_ppl_uip_raw']:.2f}"
    q3_dppl = f"{e50['verdict_summary']['qwen25_3b_4k_ppl_cn_g90'] - e50['verdict_summary']['qwen25_3b_4k_ppl_uip_raw']:.2f}"
    e42_m16_ms = receipts["E42"]["pillar_a_live_1m_32layer_llama3"]["decode_benchmarks_32layer"]["pure_1m_fused_wmma_qfp16"]["M=16"]["total_32l_median_ms"]
    e50_m16_ms = e50["suite2_live_32l_1m_residency"]["live_32l_decode"]["M16"]["median_ms"]
    e50_vs_e42_sp = f"{e42_m16_ms / e50_m16_ms:.2f}"
    adv_sup = f"{e50['suite1_kernels_and_paired_abba']['uip_raw_blowup_vs_cn_stability']['blowup_reduction_factor']:.2f}"
    k32_kl_s0 = f"{receipts['E47']['suite3_real_llm_compiled_kernel_quality']['regimes']['s0r0_pure_kernel']['k3v2_vs_k2v3_head_to_head']['kl_reduction_ratio_k2v3_over_k3v2']:.2f}"
    k32_kl_s4 = f"{receipts['E47']['suite3_real_llm_compiled_kernel_quality']['regimes']['s4r64_hybrid_kernel']['k3v2_vs_k2v3_head_to_head']['kl_reduction_ratio_k2v3_over_k3v2']:.2f}"

    # Verify analytical constants directly
    v.check_close(math.sqrt(math.pi / 2.0), 1.253314, 1e-5, "math.sqrt_pi_over_2")
    v.check_close(math.sqrt(math.pi / 2.0 - 1.0), 0.755511, 1e-5, "math.sqrt_pi_over_2_minus_1")

    shared_tokens: list[tuple[str, str]] = [
        ("nvml_15360", "15,360.0"),
        ("cmgi_14912", "14,912.7"),
        ("fp16_embed_2004", "2,004.0"),
        ("e42_nvml_14420", "14,420.2"),
        ("e47_nvml_14784", "14,784.2"),
        ("e50_nvml_13880", "13,880.2"),
        ("e47_live_m16_69_33", "69.33"),
        ("e47_proj_m16_69_57", "69.57"),
        ("e50_live_m16_37_72", "37.72"),
        ("e50_proj_m16_37_75", "37.75"),
        ("e50_speedup_3_92", e50_vs_e42_sp),
        ("e50_min_cos", e50_min_cos),
        ("e50_q15_dppl", q15_dppl.lstrip("-")),
        ("e50_q3_dppl", q3_dppl.lstrip("-")),
        ("e50_adv_10_03", adv_sup),
        ("e50_sass_104", "104"),
        ("e50_pack_kv_29_30", "29/30"),
        ("e50_pack_ko_30_30", "30/30"),
        ("e49_disc_0_252", "0/252"),
        ("e49_q3_p_00635", "0.00635"),
        ("e49b_l3_48_60", "48/60"),
        ("e49b_l3_p_6875", "0.6875"),
        ("e47_kl_s0_372", k32_kl_s0),
        ("e47_kl_s4_437", k32_kl_s4),
        ("e47_16_16_wins", "16/16"),
        ("e47_40_40_wins", "40/40"),
        ("e48_det_120_145", "120.145"),
        ("e48_raw_115_754", "115.754"),
        ("e43_kbias_821", "821.164"),
        ("e50_q15_4k_ppl_cn90", "14.3453"),
        ("e50_q3_4k_ppl_cn90", "11.7608"),
    ]
    for doc_name, txt in (("paper.md", md_text), ("main.tex", tex_text), ("README.md", readme_text), (".zenodo.json", zen_blob)):
        for tok_lbl, tok in shared_tokens:
            v.check(tok in txt, f"{doc_name}.claim.{tok_lbl}({tok})")
        # Mandatory epistemic disclosures in every public-facing doc
        low = txt.lower()
        norm = low.replace(r"\_", "_")
        v.check("projected 32l" in low and "live 32l" in low, f"{doc_name}.disclosure.proj_vs_live_32l")
        v.check(
            "synthetic" in low and ("embed_tokens" in norm or "fp16 embeddings" in low),
            f"{doc_name}.disclosure.synthetic_and_embeddings",
        )
        # R2 Scientific Precision & Disclosure gates (shared-prefix, KV-attention, E47 63-81 C, eb50_g95 vs cn_g90, cn_g100)
        v.check("shared-prefix" in low, f"{doc_name}.disclosure.shared_prefix")
        v.check("kv-attention" in low, f"{doc_name}.disclosure.kv_attention_scope")
        v.check(
            "eb50_g95" in norm and "24/52" in txt and "cn_g90" in norm and "22/52" in txt and "0.0386" in txt and "1.57" in txt,
            f"{doc_name}.disclosure.eb50_g95_24_52_vs_cn_g90_22_52",
        )
        v.check("cn_g100" in norm, f"{doc_name}.disclosure.cn_g100_ablation")
        v.check(
            bool(re.search(r"63\$?(?:–|--|-)\$?81", txt)),
            f"{doc_name}.disclosure.e47_temp_63_81",
        )
        v.check(
            not re.search(r"\(\s*\$?63(?:\^\\circ\\text\{C\}|\s*C)\$?\s*\)", txt)
            and "balanced 63 C" not in txt
            and r"balanced $63^\circ\text{C}$" not in txt,
            f"{doc_name}.no_stale_constant_63c",
        )

    for doc_name, txt in (("paper.md", md_text), ("main.tex", tex_text), ("README.md", readme_text)):
        v.check("14/16" in txt, f"{doc_name}.disclosure.e47_clock_14_of_16")

    for doc_name, txt in (("paper.md", md_text), ("main.tex", tex_text)):
        norm = txt.lower().replace(r"\_", "_")
        v.check("cuda_src_fallback" in norm, f"{doc_name}.disclosure.e50_cuda_src_fallback")
        v.check("0.0184" in txt and "2.7" in txt, f"{doc_name}.disclosure.sd_rho_hat_0_0184")
        v.check(
            r"\mathrm{SD}(\hat{\rho}) \approx 0.04" not in txt
            and r"1.3\times 10^{-3}" not in txt
            and r"1.3 \times 10^{-3}" not in txt,
            f"{doc_name}.no_stale_sd_rho_0_04",
        )
        v.check("0.9994" in txt, f"{doc_name}.disclosure.e50_decode_min_0_9994")
        v.check(r"1.0002\times$--$1.0237" not in txt, f"{doc_name}.no_stale_decode_min_1_0002")
        v.check("0.99999987" in txt and "0.99999988" not in txt, f"{doc_name}.disclosure.e50_cos_mean_0_99999987")
        v.check(
            "4.3" in txt
            and "8.5" in txt
            and "8.8" in txt
            and not re.search(r"(?<![\d.])8\.6(?:x|\\times)", txt),
            f"{doc_name}.disclosure.pool_ratio_8_5_and_8_8",
        )

    # R3 Micro-Precision Gates: exact E47 max_abs_err range, ban false "bit-exact" fused-attention claims,
    # and narrow Qwen2.5-3B cn_g95 absence strictly to E49 NIAH/PPL (evaluated in E49 geometry).
    e47_regs = receipts["E47"]["suite3_real_llm_compiled_kernel_quality"]["regimes"]
    e47_errs = [
        ldata["e47_k3v2_pack"]["kernel_vs_deq_fp32_max_abs_err"]
        for reg_key in ("s0r0_pure_kernel", "s4r64_hybrid_kernel")
        for ldata in e47_regs[reg_key]["per_layer"].values()
    ]
    e47_min_mant, e47_min_exp_s = f"{min(e47_errs):.2e}".split("e")
    e47_max_mant, e47_max_exp_s = f"{max(e47_errs):.2e}".split("e")
    e47_min_sci = f"{e47_min_mant}e{int(e47_min_exp_s)}"
    e47_max_sci = f"{e47_max_mant}e{int(e47_max_exp_s)}"
    e47_min_tex = f"{e47_min_mant}\\times 10^{{{int(e47_min_exp_s)}}}"
    e47_max_tex = f"{e47_max_mant}\\times 10^{{{int(e47_max_exp_s)}}}"
    manifest_blob = json.dumps(manifest)
    for doc_name, txt in (
        ("paper.md", md_text),
        ("main.tex", tex_text),
        ("README.md", readme_text),
        (".zenodo.json", zen_blob),
        ("MANIFEST.json", manifest_blob),
    ):
        plain = txt.lower().replace(r"\_", "_").replace("`", "").replace(r"\texttt{", "").replace("}", "")
        v.check(
            not re.search(r"\bbit[- ]exact\b", txt, flags=re.IGNORECASE),
            f"{doc_name}.r3.no_false_bit_exact_fused_attention",
        )
        v.check(
            not re.search(r"cn_g95.{0,25}not\s+run\s+on.{0,15}qwen2\.5-3b", plain),
            f"{doc_name}.r3.no_broad_cn_g95_not_run_qwen3b",
        )
        v.check(
            bool(re.search(r"cn_g95.{0,30}not\s+evaluated\s+on\s+qwen2\.5-3b\s+niah/ppl", plain))
            and "only e49 geometry" in plain,
            f"{doc_name}.r3.narrowed_cn_g95_qwen3b_niah_ppl_only_e49_geometry",
        )
        if doc_name == "main.tex":
            v.check(
                e47_min_tex in txt
                and e47_max_tex in txt
                and "0$ bit errors" in txt
                and "fused-attention parity" in txt,
                f"{doc_name}.r3.e47_exact_pack_and_fused_max_abs_err({e47_min_tex}..{e47_max_tex})",
            )
        elif doc_name == "paper.md":
            v.check(
                e47_min_sci in txt
                and e47_max_sci in txt
                and "0 bit errors" in plain
                and "fused-attention parity" in plain,
                f"{doc_name}.r3.e47_exact_pack_and_fused_max_abs_err({e47_min_sci}..{e47_max_sci})",
            )
        else:
            v.check(
                e47_min_sci in txt and e47_max_sci in txt and "0 bit errors" in plain,
                f"{doc_name}.r3.e47_exact_pack_and_fused_max_abs_err({e47_min_sci}..{e47_max_sci})",
            )


def scan_opsec_and_hype(docs: dict[str, str], v: Verifier) -> int:
    hits = 0
    for name, txt in docs.items():
        for lineno, line in enumerate(txt.splitlines(), start=1):
            for rule_name, pat in OPSEC_RULES:
                if pat.search(line):
                    hits += 1
                    v.check(False, f"OPSEC {name}:L{lineno}:{rule_name}")
            if name.endswith((".md", ".tex")):
                for hpat in PROHIBITED_HYPE_PATTERNS:
                    m = hpat.search(line)
                    if m:
                        hits += 1
                        v.check(False, f"HYPE {name}:L{lineno}:{m.group(0)!r}")
    if hits == 0:
        v.check(True, "hygiene.zero_opsec_and_hype_hits")
    return hits


def run_verification(
    md_text: str,
    tex_text: str,
    bib_text: str,
    readme_text: str,
    zenodo: dict[str, Any],
    manifest: dict[str, Any],
    receipts: dict[str, dict[str, Any]],
    receipt_raw_bytes: dict[str, bytes],
    *,
    scan_receipts: bool = True,
) -> tuple[Verifier, int]:
    v = Verifier()
    info = verify_receipts_and_manifest(receipts, receipt_raw_bytes, manifest, v)
    unique_hashes = info["unique_hashes"]

    md_tables = [rows for _, rows in parse_markdown_tables(md_text)]
    tex_tables = [rows for _, rows in parse_latex_tables(tex_text)]
    verify_tables_common(md_tables, receipts, unique_hashes, "paper.md", v)
    verify_tables_common(tex_tables, receipts, unique_hashes, "main.tex", v)
    verify_bibtex_and_latex_structure(tex_text, md_text, bib_text, v)
    verify_cross_doc_claims_and_disclosures(
        md_text, tex_text, readme_text, zenodo, manifest, receipts, unique_hashes, v
    )

    docs_for_hygiene = {
        "paper/paper.md": md_text,
        "paper/main.tex": tex_text,
        "paper/references.bib": bib_text,
        "README.md": readme_text,
        ".zenodo.json": json.dumps(zenodo),
        "MANIFEST.json": json.dumps(manifest),
    }
    if scan_receipts:
        for exp, raw in receipt_raw_bytes.items():
            docs_for_hygiene[f"receipts/{RECEIPT_FILES[exp]}"] = raw.decode("utf-8")
    hygiene_hits = scan_opsec_and_hype(docs_for_hygiene, v)
    return v, hygiene_hits


def run_negative_mutation_tests(
    md_text: str,
    tex_text: str,
    bib_text: str,
    readme_text: str,
    zenodo: dict[str, Any],
    manifest: dict[str, Any],
    receipts: dict[str, dict[str, Any]],
    receipt_raw_bytes: dict[str, bytes],
) -> tuple[int, int, list[str]]:
    """34 fail-closed in-memory negative mutation tests across all deliverables."""
    cases: list[tuple[str, Any]] = [
        ("01_md_t1_kbias", lambda m, t, b, r, z, mn, rc, rb: (m.replace("| 821.164 |", "| 820.000 |", 1), t, b, r, z, mn, rc, rb)),
        ("02_md_t2_e50_toks", lambda m, t, b, r, z, mn, rc, rb: (m.replace("424.23 (37.72)", "424.23 (39.99)", 1), t, b, r, z, mn, rc, rb)),
        ("03_md_t3_e43_kl", lambda m, t, b, r, z, mn, rc, rb: (m.replace("0.01541", "0.02541", 1), t, b, r, z, mn, rc, rb)),
        ("04_md_t4_d64_ppl", lambda m, t, b, r, z, mn, rc, rb: (m.replace("| 115.9650 (2.3930) |", "| 15.9650 (2.3930) |", 1), t, b, r, z, mn, rc, rb)),
        ("05_md_t5_e47_speedup", lambda m, t, b, r, z, mn, rc, rb: (m.replace("1.0545x", "1.1545x", 1), t, b, r, z, mn, rc, rb)),
        ("06_md_t6_e47_kl", lambda m, t, b, r, z, mn, rc, rb: (m.replace("0.04169", "0.09169", 1), t, b, r, z, mn, rc, rb)),
        ("07_md_t7_e48_det_ppl", lambda m, t, b, r, z, mn, rc, rb: (m.replace("120.145 (0/60)", "100.145 (0/60)", 1), t, b, r, z, mn, rc, rb)),
        ("08_md_t8_e49_disc", lambda m, t, b, r, z, mn, rc, rb: (m.replace("| 0/52 |", "| 1/52 |", 1), t, b, r, z, mn, rc, rb)),
        ("09_md_t9_e50_sass", lambda m, t, b, r, z, mn, rc, rb: (m.replace("376 insns", "399 insns", 1), t, b, r, z, mn, rc, rb)),
        ("10_md_t10_e50_ppl", lambda m, t, b, r, z, mn, rc, rb: (m.replace("| `e50_k1v1_cn_g90` | 14.3453 |", "| `e50_k1v1_cn_g90` | 13.3453 |", 1), t, b, r, z, mn, rc, rb)),
        ("11_md_t12_sha256", lambda m, t, b, r, z, mn, rc, rb: (m.replace("83c2d45561087371eb3c10ebfec15e3f40df8bdd11593d7f66d236b9d9e461fa", "0000000061087371eb3c10ebfec15e3f40df8bdd11593d7f66d236b9d9e461fa"), t, b, r, z, mn, rc, rb)),
        ("12_tex_t5_live_69_33", lambda m, t, b, r, z, mn, rc, rb: (m, t.replace("69.33 tok/s", "75.33 tok/s", 1), b, r, z, mn, rc, rb)),
        ("13_tex_t9_adv_norm", lambda m, t, b, r, z, mn, rc, rb: (m, t.replace(r"11.281 ($1.128\times$)", r"12.281 ($1.128\times$)", 1), b, r, z, mn, rc, rb)),
        ("14_tex_t10_q3_ppl", lambda m, t, b, r, z, mn, rc, rb: (m, t.replace(r"\texttt{e50\_k1v1\_cn\_g90} & 11.7608", r"\texttt{e50\_k1v1\_cn\_g90} & 10.7608", 1), b, r, z, mn, rc, rb)),
        ("15_tex_double_blind", lambda m, t, b, r, z, mn, rc, rb: (m, t.replace("Matthew Boyle", "Anonymous Submission", 1), b, r, z, mn, rc, rb)),
        ("16_bib_unused_entry", lambda m, t, b, r, z, mn, rc, rb: (m, t, b + "\n@misc{unused2026,\n  author={Test},\n  title={Unused},\n  year={2026}\n}\n", r, z, mn, rc, rb)),
        ("17_bib_pmlr_v306", lambda m, t, b, r, z, mn, rc, rb: (m, t, b.replace("ICML", "PMLR v306", 1), r, z, mn, rc, rb)),
        ("18_bib_rabitqcache_authors", lambda m, t, b, r, z, mn, rc, rb: (m, t, b.replace("Du, Xiaoyong", "Doe, Jane", 1), r, z, mn, rc, rb)),
        ("19_readme_missing_0_252", lambda m, t, b, r, z, mn, rc, rb: (m, t, b, r.replace("0/252", "1/252"), z, mn, rc, rb)),
        ("20_zenodo_preminted_doi", lambda m, t, b, r, z, mn, rc, rb: (m, t, b, r, {**z, "doi": "10.5281/zenodo.0000000"}, mn, rc, rb)),
        ("21_receipt_e50_tamper", lambda m, t, b, r, z, mn, rc, rb: (m, t, b, r, z, mn, {**rc, "E50": {**rc["E50"], "total_wall_s": 999.99}}, rb)),
        ("22_manifest_tamper_bytes", lambda m, t, b, r, z, mn, rc, rb: (m, t, b, r, z, {**mn, "files": [{**mn["files"][0], "bytes": 1}] + mn["files"][1:]}, rc, rb)),
        ("23_opsec_private_ip", lambda m, t, b, r, z, mn, rc, rb: (m + "\nHost 192." + "168.1.99\n", t, b, r, z, mn, rc, rb)),
        ("24_hype_world_record", lambda m, t, b, r, z, mn, rc, rb: (m + "\nAchieves a world-" + "record result.\n", t, b, r, z, mn, rc, rb)),
        ("25_md_missing_shared_prefix", lambda m, t, b, r, z, mn, rc, rb: (re.sub(r"shared-prefix", "batched", m, flags=re.IGNORECASE), t, b, r, z, mn, rc, rb)),
        ("26_tex_stale_63c", lambda m, t, b, r, z, mn, rc, rb: (m, t + "\nThermally balanced ($63^\\circ\\text{C}$) note.\n", b, r, z, mn, rc, rb)),
        ("27_md_missing_kv_attention", lambda m, t, b, r, z, mn, rc, rb: (re.sub(r"kv-attention", "generic", m, flags=re.IGNORECASE), t, b, r, z, mn, rc, rb)),
        ("28_tex_missing_cuda_fallback", lambda m, t, b, r, z, mn, rc, rb: (m, t.replace(r"cuda\_src\_fallback", "python_script"), b, r, z, mn, rc, rb)),
        ("29_md_t10_cn_g100_ppl", lambda m, t, b, r, z, mn, rc, rb: (m.replace("| `e50_k1v1_cn_g100` | 22.4510 |", "| `e50_k1v1_cn_g100` | 20.4510 |", 1), t, b, r, z, mn, rc, rb)),
        ("30_tex_stale_sd_rho_004", lambda m, t, b, r, z, mn, rc, rb: (m, t.replace("0.0184", "0.04"), b, r, z, mn, rc, rb)),
        ("31_tex_false_bit_exact_parity", lambda m, t, b, r, z, mn, rc, rb: (m, t.replace("fused-attention parity", "bit-exact parity", 1), b, r, z, mn, rc, rb)),
        ("32_md_e47_wrong_max_abs_err", lambda m, t, b, r, z, mn, rc, rb: (m.replace("7.83e-5", "1.00e-5"), t, b, r, z, mn, rc, rb)),
        ("33_md_broad_cn_g95_not_run", lambda m, t, b, r, z, mn, rc, rb: (m.replace("`cn_g95` was not evaluated on `Qwen2.5-3B` NIAH/PPL in `E49`, only `E49` geometry", "`cn_g95` was not run on `Qwen2.5-3B`"), t, b, r, z, mn, rc, rb)),
        (
            "34_manifest_broad_cn_g95_not_run",
            lambda m, t, b, r, z, mn, rc, rb: (
                m,
                t,
                b,
                r,
                z,
                {
                    **mn,
                    "files": [
                        {
                            **f,
                            "description": f["description"].replace(
                                "cn_g95 was not evaluated on Qwen2.5-3B NIAH/PPL in E49, only E49 geometry",
                                "cn_g95 not run on Qwen2.5-3B",
                            ),
                        }
                        for f in mn["files"]
                    ],
                },
                rc,
                rb,
            ),
        ),
    ]

    caught = 0
    missed: list[str] = []
    for name, mutator in cases:
        rc_arg = copy.deepcopy(receipts) if name == "21_receipt_e50_tamper" else receipts
        mn_arg = (
            copy.deepcopy(manifest)
            if name in ("22_manifest_tamper_bytes", "34_manifest_broad_cn_g95_not_run")
            else manifest
        )
        z_arg = copy.deepcopy(zenodo) if name == "20_zenodo_preminted_doi" else zenodo
        m2, t2, b2, r2, z2, mn2, rc2, rb2 = mutator(
            md_text, tex_text, bib_text, readme_text,
            z_arg, mn_arg, rc_arg, receipt_raw_bytes,
        )
        vm, _ = run_verification(m2, t2, b2, r2, z2, mn2, rc2, rb2, scan_receipts=False)
        if vm.failures:
            caught += 1
        else:
            missed.append(name)
    return caught, len(cases), missed


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Offline claim verifier for Boylenet Labs Publication #5")
    parser.add_argument("--bundle-dir", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--receipts-dir", type=Path, default=None)
    parser.add_argument("--skip-self-tests", action="store_true")
    args = parser.parse_args(argv)

    bundle_dir: Path = args.bundle_dir.resolve()
    receipts_dir: Path = (args.receipts_dir or (bundle_dir / "receipts")).resolve()

    receipts: dict[str, dict[str, Any]] = {}
    receipt_raw_bytes: dict[str, bytes] = {}
    missing: list[str] = []
    for exp, fname in RECEIPT_FILES.items():
        p = receipts_dir / fname
        if not p.is_file():
            missing.append(str(p))
            continue
        raw = p.read_bytes()
        receipt_raw_bytes[exp] = raw
        receipts[exp] = load_strict_json_text(raw.decode("utf-8"), fname)

    if missing:
        print(f"ERROR: Missing {len(missing)} required receipt(s):\n  " + "\n  ".join(missing), file=sys.stderr)
        return 2

    md_text = (bundle_dir / "paper" / "paper.md").read_text(encoding="utf-8")
    tex_text = (bundle_dir / "paper" / "main.tex").read_text(encoding="utf-8")
    bib_text = (bundle_dir / "paper" / "references.bib").read_text(encoding="utf-8")
    readme_text = (bundle_dir / "README.md").read_text(encoding="utf-8")
    zenodo = load_strict_json_text((bundle_dir / ".zenodo.json").read_text(encoding="utf-8"), ".zenodo.json")
    manifest = load_strict_json_text((bundle_dir / "MANIFEST.json").read_text(encoding="utf-8"), "MANIFEST.json")

    v, hygiene_hits = run_verification(
        md_text, tex_text, bib_text, readme_text, zenodo, manifest, receipts, receipt_raw_bytes
    )

    mut_caught = 0
    mut_total = 0
    mut_missed: list[str] = []
    if not args.skip_self_tests:
        mut_caught, mut_total, mut_missed = run_negative_mutation_tests(
            md_text, tex_text, bib_text, readme_text, zenodo, manifest, receipts, receipt_raw_bytes
        )

    print("Boylenet Labs Publication #5 — Offline Claim Verifier v1")
    print("  Receipts:         11/11 self-seal SHA-256 verified")
    print("  Tables parsed:    12 (paper.md) + 12 (main.tex)")
    print(f"  Checks passed:    {v.passed}")
    print(f"  Mismatches:       {len(v.failures)}")
    print(f"  Hygiene hits:     {hygiene_hits}")
    if not args.skip_self_tests:
        print(f"  Mutation tests:   {mut_caught}/{mut_total} caught (fail-closed)")

    if v.failures:
        print("\nFAILURES:", file=sys.stderr)
        for f in v.failures:
            print(f"  - {f}", file=sys.stderr)
        return 1
    if mut_missed:
        print("\nMISSED MUTATIONS:", file=sys.stderr)
        for mname in mut_missed:
            print(f"  - {mname}", file=sys.stderr)
        return 1

    print("VERDICT: 100% PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
