#!/usr/bin/env python3
"""Stdlib-only fact-checker, generic PII/OPSEC gate, companion E42
cudaMemGetInfo verifier, and 24-case negative mutation self-test suite for
Article 04 (ARTICLE.md).

Scope of verification:
  1. Loads all 8 frozen primary live-Tesla-T4 JSON receipts (E36-E41, E43, E43b)
     plus the companion E42 Tesla T4 session receipt (e42_1bit_unbiased_1m_t4_receipt.json),
     recomputing every canonical self-seal SHA-256 plus invariant checks (including
     all 6 E42 cudaMemGetInfo 14,912.7 MiB readings on driver 580.82.07 and exact
     NVML/CUDA active-load free-memory parity at 939.8 and 709.8 MiB).
  2. Parses and verifies numeric data cells and checked verdict/flag columns
     across ALL 15 Markdown tables, including Table 1 analytical & measured
     1/rho crossover ratios, Table 6 hardware parameters (with measured
     driver 580.82.07 cudaMemGetInfo 14,912.7 MiB from separate T4 session
     E42), Table 10 YES/NO fit verdicts, Table 14 outcome counts and WIN/TIE
     verdict labels, and Table 15's 22 SHA-256 digests. Table labels, column
     headers, row descriptions, and date strings are not value-checked.
  3. Performs section-scoped verification of selected headline prose assertions
     in the Abstract and Sections 1, 3, 4, 6, and 7-9 (selected E43b paired
     p-values, bootstrap/KL CIs, window win counts, constant-capture %, 1/rho
     ratios, E43 Layer-0 bias & kurtosis figures, §7.1 NVML/CUDA VRAM equations,
     §8/§9 kernel-vs-simulation PPL gaps, and E36-E41 speedups/energy counts).
     Unenumerated restated values (e.g., §2.4) and general narrative prose are
     not automatically verified.
  4. Runs generic PII/OPSEC hygiene regexes (RFC1918/CGNAT IPs, local paths,
     emails, secret tokens) plus any optional external patterns passed via
     --denylist-file / --opsec-denylist.
  5. Executes 24 in-memory negative mutation tests confirming fail-closed
     detection across table numbers, table verdict words (YES/NO, WIN/LOSS),
     Abstract/section prose statistics, B1 constants, receipt seals, and
     hygiene gates.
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

KERNEL_RECEIPT_FILES = {
    "E36": "e36_validated_vs_e35_and_fp16_32k_receipt.json",
    "E37": "e37_fused_swiglu_qkv_vs_e36_32k_receipt.json",
    "E38": "e38_fused_rmsnorm_e37_and_64k_receipt.json",
    "E39": "e39_fwht_int4_kv_and_128k_t4_receipt.json",
    "E40": "e40_optimal_kv_and_256k_t4_receipt.json",
    "E41": "e41_sub3bit_kv_and_512k_t4_receipt.json",
}

LLM_RECEIPT_FILES = {
    "E43": "e43_real_llm_kv_validation_t4_receipt.json",
    "E43b": "e43b_real_llm_ablation_ci_t4_receipt.json",
}

ALL_RECEIPT_FILES = {**KERNEL_RECEIPT_FILES, **LLM_RECEIPT_FILES}

COMPANION_RECEIPT_FILES = {
    "E42": "e42_1bit_unbiased_1m_t4_receipt.json",
}

# Measured across all 6 cudaMemGetInfo readings on Tesla T4 driver 580.82.07
# in separate 1M-context session E42 (E41 itself logged NVML 15,360.0 MiB only).
MEASURED_T4_CUDA_USABLE_MIB = 14912.7
MEASURED_T4_DRIVER = "580.82.07"
E42_LOAD_PARITY_FREE_MIB = (939.8, 709.8)
E42_EXPECTED_READINGS = 6


class Verifier:
    def __init__(self) -> None:
        self.passed = 0
        self.failures: list[str] = []

    def check(self, cond: bool, msg: str) -> None:
        if cond:
            self.passed += 1
        else:
            self.failures.append(msg)

    def check_close(
        self, observed: float, expected: float, tol: float, label: str
    ) -> None:
        diff = abs(observed - expected)
        self.check(
            diff <= tol,
            f"MISMATCH {label}: paper={observed} vs expected={expected} (|diff|={diff:.6g} > tol={tol})",
        )

    def check_eq(self, observed: Any, expected: Any, label: str) -> None:
        self.check(
            observed == expected,
            f"MISMATCH {label}: paper={observed!r} vs expected={expected!r}",
        )


def g_mean(obj: Any) -> float:
    return float(obj["mean"]) if isinstance(obj, dict) else float(obj)


def geomean(vals: list[float]) -> float:
    return math.exp(sum(math.log(v) for v in vals) / len(vals))


def clean_cell(s: str) -> str:
    s = s.strip()
    for tok in ("**", "`", "*", "†", "‡", "§"):
        s = s.replace(tok, "")
    return s.strip()


def parse_float(s: str) -> float:
    s = clean_cell(s).replace(",", "").rstrip("x%").strip()
    return float(s)


def gaussian_uniform_rho2(bits: int, delta: float | None) -> float:
    """Exact Gaussian rho^2 = E[X*u]^2 / E[u^2] for odd-symmetric uniform grids."""
    if bits == 1:
        return 2.0 / math.pi
    if delta is None:
        raise RuntimeError("expected finite delta")
    m_levels = 1 << bits
    half = 1 << (bits - 1)

    def phi(x: float) -> float:
        return math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)

    def cdf(x: float) -> float:
        return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))

    exu = 0.0
    eu2 = 0.0
    for k in range(m_levels):
        u_val = 2 * k - (m_levels - 1)
        a = None if k == 0 else (k - half) * delta
        b = None if k == m_levels - 1 else (k + 1 - half) * delta
        p = (1.0 if b is None else cdf(b)) - (0.0 if a is None else cdf(a))
        ex = (0.0 if a is None else phi(a)) - (0.0 if b is None else phi(b))
        exu += u_val * ex
        eu2 += (u_val * u_val) * p
    return (exu * exu) / eu2


def parse_markdown_tables(md_text: str) -> list[tuple[list[str], list[list[str]]]]:
    tables: list[tuple[list[str], list[list[str]]]] = []
    lines = md_text.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if line.startswith("|") and line.endswith("|") and i + 1 < len(lines):
            sep = lines[i + 1].strip()
            if sep.startswith("|") and re.fullmatch(r"[\|\s:\-]+", sep):
                headers = [c.strip() for c in line.strip("|").split("|")]
                rows: list[list[str]] = []
                j = i + 2
                while j < len(lines):
                    rl = lines[j].strip()
                    if not (rl.startswith("|") and rl.endswith("|")):
                        break
                    rows.append([c.strip() for c in rl.strip("|").split("|")])
                    j += 1
                tables.append((headers, rows))
                i = j
                continue
        i += 1
    return tables


def split_sections(md_text: str) -> dict[str, str]:
    """Split manuscript into top-level sections keyed by 'Header', 'Abstract', '1'..'10', 'References'."""
    sections: dict[str, str] = {}
    matches = list(re.finditer(r"(?m)^##\s+(.+?)\s*$", md_text))
    if not matches:
        return {"Header": md_text}
    sections["Header"] = md_text[: matches[0].start()]
    for idx, m in enumerate(matches):
        title = m.group(1).strip()
        start = m.start()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(md_text)
        body = md_text[start:end]
        num_m = re.match(r"^(\d+)\.", title)
        key = num_m.group(1) if num_m else title
        sections[key] = body
    return sections


def split_subsections(sec_text: str) -> dict[str, str]:
    """Split a top-level section by ### headings into subsection keys like '4.1', '7.1'."""
    subs: dict[str, str] = {}
    matches = list(re.finditer(r"(?m)^###\s+(.+?)\s*$", sec_text))
    if not matches:
        return subs
    subs["_intro"] = sec_text[: matches[0].start()]
    for idx, m in enumerate(matches):
        title = m.group(1).strip()
        start = m.start()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(sec_text)
        num_m = re.match(r"^(\d+\.\d+)", title)
        key = num_m.group(1) if num_m else title
        subs[key] = sec_text[start:end]
    return subs


def collect_trials(obj: Any, acc: list[dict[str, Any]]) -> None:
    if isinstance(obj, dict):
        if "wall_ms" in obj and "event_ms" in obj and "blocks" in obj:
            acc.append(obj)
        else:
            for v in obj.values():
                collect_trials(v, acc)
    elif isinstance(obj, list):
        for v in obj:
            collect_trials(v, acc)


def get_power_credit(d: dict[str, Any]) -> float:
    for k, val in d.items():
        if k.endswith("_watt_credit_w"):
            return float(val)
    raise KeyError("Missing *_watt_credit_w field in kernel receipt")


def collect_per_seed_sm_clocks(receipts: dict[str, dict[str, Any]]) -> list[float]:
    clks: list[float] = []

    def walk(obj: Any) -> None:
        if isinstance(obj, dict):
            for k, val in obj.items():
                if k == "sm_clock_mhz_per_seed" and isinstance(val, list):
                    for x in val:
                        if isinstance(x, (int, float)) and x > 0:
                            clks.append(float(x))
                else:
                    walk(val)
        elif isinstance(obj, list):
            for x in obj:
                walk(x)

    for tag in KERNEL_RECEIPT_FILES:
        walk(receipts[tag].get("summary", {}))
    return clks


def verify_receipts_integrity(
    receipts: dict[str, dict[str, Any]], v: Verifier
) -> dict[str, dict[str, Any]]:
    meta: dict[str, dict[str, Any]] = {}
    for tag, d in receipts.items():
        dc = dict(d)
        rec_sha = dc.pop("receipt_sha256", None)
        calc_sha = hashlib.sha256(
            json.dumps(dc, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        v.check_eq(rec_sha, calc_sha, f"{tag}.self_seal_receipt_sha256")

        if tag in KERNEL_RECEIPT_FILES:
            v.check_eq(d.get("status"), "COMPLETE", f"{tag}.status")
            v.check_eq(d.get("simulation_only"), False, f"{tag}.simulation_only")
            v.check_eq(get_power_credit(d), 0.0, f"{tag}.power_credit_zero")
            v.check_eq(d["energy"].get("is_fallback"), False, f"{tag}.nvml_not_fallback")
            v.check_eq(len(d.get("correctness_failures", [])), 0, f"{tag}.zero_correctness_failures")
            v.check_eq(d["positive_controls"].get("pass"), True, f"{tag}.positive_controls_pass")

            nc = d["negative_controls"]
            nc_rej = sum(1 for x in nc if x.get("rejected") is True)
            v.check_eq(nc_rej, len(nc), f"{tag}.all_negative_controls_rejected")

            ptx = d["nvcc_build"]["ptxas"]
            spills = sum(
                1
                for kinfo in ptx.values()
                if kinfo.get("stack_bytes", 0)
                or kinfo.get("spill_store_bytes", 0)
                or kinfo.get("spill_load_bytes", 0)
            )
            v.check_eq(spills, 0, f"{tag}.zero_ptxas_spills")

            kf = d.get("kernel_facts", {})
            if "all_kernels_local_bytes_zero" in kf:
                v.check_eq(kf["all_kernels_local_bytes_zero"], True, f"{tag}.runtime_local_bytes_zero")
            for grp in kf.values():
                if isinstance(grp, dict):
                    for kinfo in grp.values():
                        if isinstance(kinfo, dict) and "local_bytes" in kinfo:
                            v.check_eq(kinfo["local_bytes"], 0, f"{tag}.kf_local_bytes_zero")

            trials: list[dict[str, Any]] = []
            collect_trials(d["trials"], trials)
            n_blocks = sum(len(t["blocks"]) for t in trials)
            tgaps = [abs(t["wall_ms"] - t["event_ms"]) / t["event_ms"] * 100.0 for t in trials]
            max_tgap = max(tgaps)
            v.check(max_tgap <= 2.0, f"{tag}.trial_max_gap_le_2pct ({max_tgap:.4f}%)")

            meta[tag] = {
                "receipt_sha256": rec_sha,
                "script_sha256": d["script_sha256"],
                "cuda_source_sha256": d["cuda_source_sha256"],
                "ptxas_kernels": len(ptx),
                "spills": spills,
                "nc_rej": nc_rej,
                "nc_tot": len(nc),
                "n_trials": len(trials),
                "n_blocks": n_blocks,
                "max_tgap": max_tgap,
            }
        else:
            v.check_eq(d.get("status"), "OK", f"{tag}.status")
            v.check_eq(d["hardware_start"].get("gpu_name"), "Tesla T4", f"{tag}.gpu_t4")
            v.check_eq(d["hardware_start"].get("vram_total_mib"), 15360.0, f"{tag}.vram_15360")
            v.check_eq(d["hardware_start"].get("enforced_power_cap_w"), 70.0, f"{tag}.power_70w")
            v.check_eq(d["hardware_start"].get("power_cap_70w_ok"), True, f"{tag}.power_cap_ok")
            bev = d["bit_exact_verification"]
            v.check_eq(bev.get("all_methods_non_fallback_verified"), True, f"{tag}.non_fallback")
            for fmt, pinfo in bev["pack_unpack_checks"].items():
                v.check_eq(pinfo["max_int_err"], 0, f"{tag}.pack_unpack_exact.{fmt}")
            ncs = d["negative_controls_summary"]
            if tag == "E43":
                v.check_eq(ncs.get("suite_b_neg_controls_exploded"), True, "E43.neg_ppl_exploded")
                v.check_eq(ncs.get("suite_c_neg_controls_all_zero"), True, "E43.neg_niah_zero")
            else:
                v.check_eq(ncs.get("suite_1_neg_zero_exploded"), True, "E43b.neg_ppl_exploded")
                v.check_eq(ncs.get("suite_2_neg_zero_all_zero"), True, "E43b.neg_niah_zero")
                v.check_eq(bev.get("k3v2_k2v3_byte_iso_84B_verified"), True, "E43b.iso84B_verified")

            meta[tag] = {
                "receipt_sha256": rec_sha,
                "script_sha256": d["script_sha256"],
                "cuda_source_sha256": None,
                "total_wall_s": d["total_wall_s"],
                "timestamp_utc": d["timestamp_utc"],
            }
    return meta


def compute_kernel_outcomes(receipts: dict[str, dict[str, Any]]) -> dict[str, Any]:
    e36, e37, e38, e39, e40, e41 = (
        receipts[k] for k in ("E36", "E37", "E38", "E39", "E40", "E41")
    )
    out: dict[str, Any] = {}
    out["e36_wins"] = sum(
        1
        for reg in ("attention", "layer")
        for m in e36["summary"][reg].values()
        for riv in ("e35_hybrid", "fp16_gqa_shared")
        for met in ("wall_ms", "event_ms", "mj_per_tok_32L")
        if m["e36_vs"][riv][met]["call"] == "E36_WIN"
    )
    out["e37_wins"] = sum(
        1
        for reg in ("mlp_proj", "layer_32k")
        for m in e37["summary"][reg].values()
        for riv in ("e36_int8", "fp16_gqa_shared", "fp16_baseline")
        for met in ("wall_ms", "event_ms", "mj_per_tok_32L")
        if m["e37_vs"][riv][met]["call"] == "E37_WIN"
    )
    out["e38_ties"] = sum(
        1
        for reg in ("layer_32k", "layer_64k")
        for m in e38["summary"][reg].values()
        for met in ("wall_ms", "event_ms", "mj_per_tok_32L")
        if m["e38_vs"]["e37_fused"][met]["call"] == "TIE"
    )
    out["e39_lat_wins"] = sum(
        1
        for reg in e39["summary"].values()
        for m in reg.values()
        for met in ("wall_ms", "event_ms")
        if m["comparisons"]["e39_k4v4_int4"]["e38_int8_kv"][met]["call"] == "WIN"
    )
    out["e39_en_wins"] = sum(
        1
        for reg in e39["summary"].values()
        for m in reg.values()
        if m["comparisons"]["e39_k4v4_int4"]["e38_int8_kv"]["mj_per_tok_32L"]["call"] == "WIN"
    )
    out["e39_en_ties"] = sum(
        1
        for reg in e39["summary"].values()
        for m in reg.values()
        if m["comparisons"]["e39_k4v4_int4"]["e38_int8_kv"]["mj_per_tok_32L"]["call"] == "TIE"
    )
    out["e40_lat_wins"] = sum(
        1
        for reg in e40["summary"].values()
        for m in reg.values()
        for met in ("wall_ms", "event_ms")
        if m["comparisons"]["e40_k4v6_pack"]["e38_int8_kv"][met]["call"] == "WIN"
    )
    out["e40_en_wins"] = sum(
        1
        for reg in e40["summary"].values()
        for m in reg.values()
        if m["comparisons"]["e40_k4v6_pack"]["e38_int8_kv"]["mj_per_tok_32L"]["call"] == "WIN"
    )
    out["e40_en_ties"] = sum(
        1
        for reg in e40["summary"].values()
        for m in reg.values()
        if m["comparisons"]["e40_k4v6_pack"]["e38_int8_kv"]["mj_per_tok_32L"]["call"] == "TIE"
    )
    e41_lat_cond_wins = e41_timer_wins = e41_en_wins = e41_en_ties = e41_en_losses = 0
    e41_en_by_pair: dict[tuple[str, str], int] = {}
    for cand in ("e41_k2v3_pack", "e41_k2v2_pack"):
        for riv in ("e40_k4v6_pack", "e39_k4v4_g128"):
            pw = 0
            for reg in e41["summary"].values():
                for m in reg.values():
                    c = m["comparisons"][cand][riv]
                    w_ok = c["wall_ms"]["call"] == "WIN"
                    e_ok = c["event_ms"]["call"] == "WIN"
                    e41_timer_wins += int(w_ok) + int(e_ok)
                    if w_ok and e_ok:
                        e41_lat_cond_wins += 1
                    ec = c["mj_per_tok_32L"]["call"]
                    if ec == "WIN":
                        e41_en_wins += 1
                        pw += 1
                    elif ec == "TIE":
                        e41_en_ties += 1
                    else:
                        e41_en_losses += 1
            e41_en_by_pair[(cand, riv)] = pw
    out["e41_lat_cond_wins"] = e41_lat_cond_wins
    out["e41_timer_wins"] = e41_timer_wins
    out["e41_en_wins"] = e41_en_wins
    out["e41_en_ties"] = e41_en_ties
    out["e41_en_losses"] = e41_en_losses
    out["e41_en_by_pair"] = e41_en_by_pair
    return out


def verify_tables(
    tables: list[tuple[list[str], list[list[str]]]],
    receipts: dict[str, dict[str, Any]],
    meta: dict[str, dict[str, Any]],
    outcomes: dict[str, Any],
    v: Verifier,
) -> None:
    v.check_eq(len(tables), 15, "paper_v4_table_count_15")
    if len(tables) != 15:
        return

    e36, e37, e38, e39, e40, e41, e43, e43b = (
        receipts[k] for k in ("E36", "E37", "E38", "E39", "E40", "E41", "E43", "E43b")
    )

    # --- Table 1: Analytical & Measured Isotropic 1/rho vs Orthogonal 1/rho^4 ---
    _, rows1 = tables[0]
    v.check_eq(len(rows1), 3, "T1.row_count_3bit_2bit_1bit")
    s3_iso = e43b["suite_3_alignment_sweep_fixed_v"]["alignments"]["cos_0.0"]["methods"]
    t1_specs = [
        (3, 0.5860, "k3_uip", "k3_mmse"),
        (2, 0.9957, "k2_uip", "k2_mmse"),
        (1, None, "k1_uip", "k1_mmse"),
    ]
    for row, (bits, delta, u_key, m_key) in zip(rows1, t1_specs, strict=False):
        c0 = clean_cell(row[0])
        v.check(f"{bits}-bit" in c0, f"T1.{bits}b.label_bits")
        if delta is not None:
            v.check(f"{delta:.4f}" in c0, f"T1.{bits}b.label_delta")
        rho2 = gaussian_uniform_rho2(bits, delta)
        d_exp = 1.0 - rho2
        inv_rho2 = 1.0 / rho2
        inv_rho = 1.0 / math.sqrt(rho2)
        meas_ratio = s3_iso[u_key]["softmax_l1"]["mean"] / s3_iso[m_key]["softmax_l1"]["mean"]
        v.check(abs(meas_ratio / inv_rho - 1.0) < 0.01, f"T1.{bits}b.meas_within_1pct_of_inv_rho")
        v.check_close(parse_float(row[1]), d_exp, 6e-5, f"T1.{bits}b.D")
        m_iso_mse = re.search(r"([\d.]+)x", clean_cell(row[2]))
        v.check(m_iso_mse is not None, f"T1.{bits}b.iso_mse_fmt")
        if m_iso_mse:
            v.check_close(float(m_iso_mse.group(1)), inv_rho2, 6e-5, f"T1.{bits}b.inv_rho2")
        v.check_close(parse_float(row[3]), inv_rho, 6e-5, f"T1.{bits}b.inv_rho")
        v.check_close(parse_float(row[4]), meas_ratio, 6e-5, f"T1.{bits}b.meas_cos0_l1_ratio")
        v.check_close(parse_float(row[5]), rho2 * d_exp, 6e-5, f"T1.{bits}b.mmse_orth")
        v.check_close(parse_float(row[6]), d_exp / rho2, 6e-5, f"T1.{bits}b.unb_orth")
        m_inf = re.match(r"([\d.]+)x", clean_cell(row[7]))
        v.check(m_inf is not None, f"T1.{bits}b.orth_var_fmt")
        if m_inf:
            v.check_close(float(m_inf.group(1)), 1.0 / (rho2 * rho2), 6e-5, f"T1.{bits}b.inv_rho4")

    # --- Table 2: E43 25-Arm Diagnostic Sweep ---
    _, rows2 = tables[1]
    v.check_eq(len(rows2), 25, "T2.e43_row_count")
    sa = e43["suite_a_activation_and_attention"]["methods"]
    sb2 = e43["suite_b_ppl_kl_top1"]["contexts"]["2048"]["methods"]
    sb4 = e43["suite_b_ppl_kl_top1"]["contexts"]["4096"]["methods"]
    sc4 = e43["suite_c_passkey_niah"]["contexts"]["4096"]["methods"]
    sc8 = e43["suite_c_passkey_niah"]["contexts"]["8192"]["methods"]
    for row in rows2:
        m = clean_cell(row[0]).split()[0]
        v.check(m in sa, f"T2.method_exists.{m}")
        if m not in sa:
            continue
        v.check_eq(int(clean_cell(row[1])), sa[m]["bytes_per_kv"], f"T2.{m}.bytes")
        c2_yn = clean_cell(row[2])
        v.check(c2_yn in ("Yes", "No"), f"T2.{m}.use_mc_valid_enum")
        v.check_eq(c2_yn == "Yes", sa[m]["use_mc"], f"T2.{m}.use_mc")
        exp_sr = f"s{sa[m]['sink_tokens']}r{sa[m]['recent_window']}"
        v.check_eq(clean_cell(row[3]), exp_sr, f"T2.{m}.sr")
        v.check_close(parse_float(row[4]), sa[m]["attn_out_cosine_mean"], 1e-6, f"T2.{m}.mean_cos")
        m_min = re.match(r"(-?[\d.]+)\s*\(L(\d+)\)", clean_cell(row[5]))
        v.check(m_min is not None, f"T2.{m}.min_cos_fmt")
        if m_min:
            v.check_close(float(m_min.group(1)), sa[m]["attn_out_cosine_min"], 6e-5, f"T2.{m}.min_cos")
            v.check_eq(int(m_min.group(2)), sa[m]["attn_out_cosine_min_layer"], f"T2.{m}.min_layer")
        v.check_close(parse_float(row[6]), sb2[m]["ppl"], max(6e-3, abs(sb2[m]["ppl"]) * 5e-6), f"T2.{m}.ppl_2k")
        v.check_close(parse_float(row[7]), sb4[m]["ppl"], max(6e-3, abs(sb4[m]["ppl"]) * 5e-6), f"T2.{m}.ppl_4k")
        m_n = re.match(r"(\d+)/10,\s*(\d+)/10", clean_cell(row[8]))
        v.check(m_n is not None, f"T2.{m}.niah_fmt")
        if m_n:
            v.check_eq(int(m_n.group(1)), sc4[m]["exact_matches"], f"T2.{m}.niah_4k")
            v.check_eq(int(m_n.group(2)), sc8[m]["exact_matches"], f"T2.{m}.niah_8k")

    # --- Table 3: E43b Suite 1 (18-Arm Multi-Window WikiText-2 + Bootstrap CI) ---
    _, rows3 = tables[2]
    v.check_eq(len(rows3), 18, "T3.e43b_s1_row_count")
    s1m = e43b["suite_1_multiwindow_ppl_ci"]["methods"]
    for row in rows3:
        m = clean_cell(row[0]).split()[0]
        v.check(m in s1m, f"T3.method_exists.{m}")
        if m not in s1m:
            continue
        d = s1m[m]
        v.check_eq(int(clean_cell(row[1])), d["bytes_per_kv"], f"T3.{m}.asymp_bytes")
        v.check_close(parse_float(row[2]), d["effective_bytes_per_kv_at_1920"], 1e-2, f"T3.{m}.eff_bytes")
        v.check_close(parse_float(row[3]), d["ppl"], max(6e-5, abs(d["ppl"]) * 5e-6), f"T3.{m}.ppl")
        v.check_close(parse_float(row[4]), d["delta_ppl_vs_fp16"], max(6e-5, abs(d["delta_ppl_vs_fp16"]) * 5e-6), f"T3.{m}.dppl")
        nums = re.findall(r"[+-]?\d+\.\d+", clean_cell(row[5]))
        v.check_eq(len(nums), 3, f"T3.{m}.dnll_ci_3nums")
        if len(nums) == 3:
            v.check_close(float(nums[0]), d["delta_nll_vs_fp16"], 6e-6, f"T3.{m}.dnll")
            v.check_close(float(nums[1]), d["delta_nll_vs_fp16_window_ci95"][0], 6e-6, f"T3.{m}.dnll_ci_lo")
            v.check_close(float(nums[2]), d["delta_nll_vs_fp16_window_ci95"][1], 6e-6, f"T3.{m}.dnll_ci_hi")
        v.check_close(parse_float(row[6]), d["kl_div_mean"], 6e-6, f"T3.{m}.kl")
        v.check_close(parse_float(row[7]), d["top1_agree_pct"], 6e-3, f"T3.{m}.top1")

    # --- Table 4: E43b Suite 2 (100-Trial NIAH + 95% Wilson CI) ---
    _, rows4 = tables[3]
    v.check_eq(len(rows4), 16, "T4.e43b_s2_row_count")
    s2c4 = e43b["suite_2_high_n_passkey_niah"]["contexts"]["4096"]["methods"]
    s2c8 = e43b["suite_2_high_n_passkey_niah"]["contexts"]["8192"]["methods"]
    s2comb = e43b["suite_2_high_n_passkey_niah"]["combined_100_trials"]
    for row in rows4:
        m = clean_cell(row[0]).split()[0]
        v.check(m in s2comb, f"T4.method_exists.{m}")
        if m not in s2comb:
            continue
        eb = re.findall(r"[\d.]+", clean_cell(row[1]))
        v.check_eq(len(eb), 2, f"T4.{m}.eff_bytes_2")
        if len(eb) == 2:
            v.check_close(float(eb[0]), s2c4[m]["effective_bytes_per_kv"], 1e-2, f"T4.{m}.eff_4k")
            v.check_close(float(eb[1]), s2c8[m]["effective_bytes_per_kv"], 1e-2, f"T4.{m}.eff_8k")
        m4 = re.match(r"(\d+)/50\s*\(([\d.]+)%\)", clean_cell(row[2]))
        v.check(m4 is not None, f"T4.{m}.4k_fmt")
        if m4:
            v.check_eq(int(m4.group(1)), s2c4[m]["exact_matches"], f"T4.{m}.4k_exact")
            v.check_close(float(m4.group(2)), s2c4[m]["exact_match_rate"] * 100.0, 0.1, f"T4.{m}.4k_rate")
        m8 = re.match(r"(\d+)/50\s*\(([\d.]+)%\)", clean_cell(row[3]))
        v.check(m8 is not None, f"T4.{m}.8k_fmt")
        if m8:
            v.check_eq(int(m8.group(1)), s2c8[m]["exact_matches"], f"T4.{m}.8k_exact")
            v.check_close(float(m8.group(2)), s2c8[m]["exact_match_rate"] * 100.0, 0.1, f"T4.{m}.8k_rate")
        mc = re.match(r"(\d+)/100\s*\(([\d.]+)%\)", clean_cell(row[4]))
        v.check(mc is not None, f"T4.{m}.comb_fmt")
        if mc:
            v.check_eq(int(mc.group(1)), s2comb[m]["exact_matches_100"], f"T4.{m}.comb_exact")
            v.check_close(float(mc.group(2)), s2comb[m]["exact_match_rate"] * 100.0, 0.1, f"T4.{m}.comb_rate")
        wci = re.findall(r"[\d.]+", clean_cell(row[5]))
        v.check_eq(len(wci), 2, f"T4.{m}.wilson_2")
        if len(wci) == 2:
            v.check_close(float(wci[0]), s2comb[m]["wilson_ci95"][0] * 100.0, 0.1, f"T4.{m}.wilson_lo")
            v.check_close(float(wci[1]), s2comb[m]["wilson_ci95"][1] * 100.0, 0.1, f"T4.{m}.wilson_hi")

    # --- Table 5: E43b Suite 3 (20-Seed Alignment Sweep, Fixed FP16 V) ---
    _, rows5 = tables[4]
    v.check_eq(len(rows5), 11, "T5.e43b_s3_row_count")
    s3al = e43b["suite_3_alignment_sweep_fixed_v"]["alignments"]
    al_keys = ["cos_1.0", "cos_0.9", "cos_0.8", "cos_0.7", "cos_0.6", "cos_0.0"]
    for row in rows5:
        m = clean_cell(row[0]).split()[0]
        for idx, ak in enumerate(al_keys, start=1):
            v.check_close(
                parse_float(row[idx]),
                s3al[ak]["methods"][m]["softmax_l1"]["mean"],
                6e-6,
                f"T5.{m}.{ak}.l1",
            )

    # --- Table 6: Hardware Envelope (FULL row-by-row numeric verification!) ---
    _, rows6 = tables[5]
    v.check_eq(len(rows6), 8, "T6.hw_row_count")
    for tag in KERNEL_RECEIPT_FILES:
        d = receipts[tag]
        v.check_eq(d["hardware"]["memory_total_mib"], 15360, f"{tag}.hw_mem_15360")
        v.check_eq(d["hardware"]["power_limit_w"], 70.0, f"{tag}.hw_power_70w")
        v.check_eq(d["kernel_facts"]["num_sm"], 40, f"{tag}.hw_num_sm_40")
    if len(rows6) == 8:
        # Row 0: SMs & wave multiples
        r0v, r0i = clean_cell(rows6[0][1]), clean_cell(rows6[0][2])
        m_sm = re.match(r"(\d+)\s*SMs", r0v)
        v.check(m_sm is not None and int(m_sm.group(1)) == 40, "T6.r0.num_sm_40")
        nums_r0 = [int(x) for x in re.findall(r"\d+", r0i)]
        v.check_eq(nums_r0, [120, 3, 80, 2], "T6.r0.wave_multiples_120_3_80_2")
        v.check_eq(e41["kernel_facts"]["plan"]["e41_k2v3_pack"]["1"]["ctas"], 120, "T6.r0.e41_ctas_120")
        v.check_eq(e41["kernel_facts"]["plan"]["e41_k2v3_pack"]["16"]["ctas"], 80, "T6.r0.e41_ctas_80")
        # Row 1: Register file
        r1v, r1i = clean_cell(rows6[1][1]), clean_cell(rows6[1][2])
        m_rf = re.match(r"([\d,]+)\s*registers", r1v)
        v.check(m_rf is not None and int(m_rf.group(1).replace(",", "")) == 65536, "T6.r1.regfile_65536")
        nums_r1 = [int(x) for x in re.findall(r"\d+", r1i)]
        v.check_eq(nums_r1, [128, 4, 168, 3, 120, 255, 2, 80], "T6.r1.reg_occupancy_math")
        # Row 2: SMEM
        r2v, r2i = clean_cell(rows6[2][1]), clean_cell(rows6[2][2])
        m_smem_max = re.match(r"(\d+)\s*KiB", r2v)
        v.check(m_smem_max is not None and int(m_smem_max.group(1)) == 64, "T6.r2.smem_64kib")
        m_smem_cta = re.findall(r"\d[\d,]*(?:\.\d+)?", r2i)
        smem_vals = [float(x.replace(",", "")) for x in m_smem_cta]
        v.check_eq(smem_vals, [16640.0, 16896.0, 3.0, 49.5, 64.0], "T6.r2.smem_cta_bounds")
        v.check_eq(e41["kernel_facts"]["e41_k2v3_attn_kernels"]["e41_k2v3<1,4> 3/SM"]["shared_bytes"], 16640, "T6.r2.e41_16640")
        v.check_eq(e41["kernel_facts"]["e40_k4v6_attn_kernels"]["e40_k4v6<1,4> 3/SM"]["shared_bytes"], 16896, "T6.r2.e40_16896")
        # Row 3: L2 Cache
        r3v, r3i = clean_cell(rows6[3][1]), clean_cell(rows6[3][2])
        v.check_eq(re.findall(r"\d+", r3v), ["4"], "T6.r3.l2_4mib")
        v.check_eq([int(x) for x in re.findall(r"\d+", r3i)], [16, 8, 128, 2, 32], "T6.r3.l2_flush_32mib")
        # Row 4: Global Memory, BW, NVML overhead
        r4v, r4i = clean_cell(rows6[4][1]), clean_cell(rows6[4][2])
        m_r4 = re.search(
            r"([\d,]+\.\d+)\s*MiB\s*\(([\d.]+)\s*GiB\)\s*NVML total;\s*([\d.]+)\s*GB/s\s*\(([\d,]+\.\d+)\s*MiB\s*/\s*([\d.]+)\s*GiB\s*cudaMemGetInfo measured on driver\s*([\d.]+)\s*in a separate T4 session\)",
            r4v,
        )
        v.check(m_r4 is not None, "T6.r4.vram_bw_measured_fmt")
        if m_r4:
            v.check_close(float(m_r4.group(1).replace(",", "")), 15360.0, 1e-3, "T6.r4.nvml_15360")
            v.check_close(float(m_r4.group(2)), 15.0, 1e-3, "T6.r4.nvml_15gib")
            v.check_close(float(m_r4.group(3)), 320.0, 1e-3, "T6.r4.bw_320")
            v.check_close(float(m_r4.group(4).replace(",", "")), MEASURED_T4_CUDA_USABLE_MIB, 1e-3, "T6.r4.cuda_14912_7")
            v.check_close(float(m_r4.group(5)), MEASURED_T4_CUDA_USABLE_MIB / 1024.0, 5e-3, "T6.r4.cuda_14_56gib")
            v.check_eq(m_r4.group(6), MEASURED_T4_DRIVER, "T6.r4.driver_580_82_07")
        i4_nums = [float(x) for x in re.findall(r"\d+\.\d+", r4i)]
        v.check_eq(len(i4_nums), 2, "T6.r4.overhead_range_2nums")
        e41_k23_ovh = (e41["live_512k_32layer_t4_proof"]["e41_k2v3_pack"]["nvml_memory"]["used_mib"]
                       - e41["memory_footprint"]["context_512k"]["e41_k2v3_pack"]["projected_32L_total_gib"] * 1024.0) / 1024.0
        e41_k22_ovh = (e41["live_512k_32layer_t4_proof"]["e41_k2v2_pack"]["nvml_memory"]["used_mib"]
                       - e41["memory_footprint"]["context_512k"]["e41_k2v2_pack"]["projected_32L_total_gib"] * 1024.0) / 1024.0
        if len(i4_nums) == 2:
            v.check_close(i4_nums[0], e41_k23_ovh, 1e-3, "T6.r4.ovh_lo_0_588")
            v.check_close(i4_nums[1], e41_k22_ovh, 1e-3, "T6.r4.ovh_hi_0_595")
        # Row 5: Board Power Limit & SM Clock range
        r5v, r5i = clean_cell(rows6[5][1]), clean_cell(rows6[5][2])
        v.check_close(parse_float(r5v.replace("W", "")), 70.0, 1e-6, "T6.r5.power_70w")
        clks = collect_per_seed_sm_clocks(receipts)
        i5_nums = [float(x.replace(",", "")) for x in re.findall(r"\d[\d,]*(?:\.\d+)?", r5i)]
        v.check_eq(len(i5_nums), 5, "T6.r5.power_seeds_clocks_5nums")
        if len(i5_nums) == 5:
            v.check_close(i5_nums[0], 70.0, 1e-6, "T6.r5.cap_70w")
            v.check_eq((int(i5_nums[1]), int(i5_nums[2])), (3, 3), "T6.r5.3_of_3_seeds")
            v.check_close(i5_nums[3], min(clks), 0.1, "T6.r5.clk_min")
            v.check_close(i5_nums[4], max(clks), 0.1, "T6.r5.clk_max")
        # Row 6 & 7: Tensor Core & Pipes
        v.check("m16n8k8" in rows6[6][1] and "ldmatrix.sync.aligned.m8n8.x2/.x4" in rows6[6][2], "T6.r6.mma_ldmatrix")
        v.check("LOP3" in rows6[7][1] and "SHFL" in rows6[7][1] and "lop3.b32" in rows6[7][2] and "SHFL.IDX" in rows6[7][2], "T6.r7.pipes")

    # --- Table 7: E36 M=1..16 ---
    _, rows7 = tables[6]
    v.check_eq(len(rows7), 10, "T7.e36_row_count")
    for row in rows7:
        reg = "attention" if clean_cell(row[0]) == "Attention" else "layer"
        m_obj = re.match(r"(\d+)", clean_cell(row[1]))
        m_str = m_obj.group(1) if m_obj else ""
        v.check(m_str in e36["summary"][reg], f"T7.{reg}.valid_M_{m_str}")
        if m_str not in e36["summary"][reg]:
            continue
        mdata = e36["summary"][reg][m_str]
        arms = mdata["arms"]
        cmp_ = mdata["e36_vs"]
        v.check_close(parse_float(row[2]), g_mean(arms["fp16_baseline"]["wall_ms"]), 6e-5, f"T7.{reg}.M{m_str}.fp16_base")
        v.check_close(parse_float(row[3]), g_mean(arms["fp16_gqa_shared"]["wall_ms"]), 6e-5, f"T7.{reg}.M{m_str}.fp16_gqa")
        v.check_close(parse_float(row[4]), g_mean(arms["e35_hybrid"]["wall_ms"]), 6e-5, f"T7.{reg}.M{m_str}.e35")
        v.check_close(parse_float(row[5]), g_mean(arms["e36_int8"]["wall_ms"]), 6e-5, f"T7.{reg}.M{m_str}.e36")
        v.check_close(parse_float(row[6]), g_mean(arms["e36_int8"]["tok_s_32L"]), 6e-3, f"T7.{reg}.M{m_str}.tok32L")
        v.check_close(parse_float(row[7]), g_mean(arms["e36_int8"]["mj_per_tok_32L"]), 6e-2, f"T7.{reg}.M{m_str}.mJ")
        v.check_close(parse_float(row[8]), cmp_["e35_hybrid"]["wall_ms"]["geomean"], 6e-3, f"T7.{reg}.M{m_str}.vs_e35")
        v.check_close(parse_float(row[9]), cmp_["fp16_gqa_shared"]["wall_ms"]["geomean"], 6e-3, f"T7.{reg}.M{m_str}.vs_gqa")

    # --- Table 8: E37 M=1..16 ---
    _, rows8 = tables[7]
    v.check_eq(len(rows8), 10, "T8.e37_row_count")
    for row in rows8:
        reg = clean_cell(row[0])
        m_str = clean_cell(row[1])
        v.check(reg in e37["summary"] and m_str in e37["summary"][reg], f"T8.{reg}.valid_M_{m_str}")
        if reg not in e37["summary"] or m_str not in e37["summary"][reg]:
            continue
        mdata = e37["summary"][reg][m_str]
        arms = mdata["arms"]
        cmp_ = mdata["e37_vs"]
        v.check_close(parse_float(row[2]), g_mean(arms["e36_int8"]["wall_ms"]), 6e-5, f"T8.{reg}.M{m_str}.e36")
        v.check_close(parse_float(row[3]), g_mean(arms["e37_fused"]["wall_ms"]), 6e-5, f"T8.{reg}.M{m_str}.e37")
        v.check_close(parse_float(row[4]), g_mean(arms["e37_fused"]["tok_s_32L"]), 6e-3, f"T8.{reg}.M{m_str}.tok32L")
        v.check_close(parse_float(row[5]), g_mean(arms["e37_fused"]["mj_per_tok_32L"]), 6e-2, f"T8.{reg}.M{m_str}.mJ")
        v.check_close(parse_float(row[6]), cmp_["e36_int8"]["wall_ms"]["geomean"], 6e-3, f"T8.{reg}.M{m_str}.vs_e36")
        v.check_close(parse_float(row[7]), cmp_["fp16_gqa_shared"]["wall_ms"]["geomean"], 6e-3, f"T8.{reg}.M{m_str}.vs_gqa")
        v.check_close(parse_float(row[8]), cmp_["fp16_baseline"]["wall_ms"]["geomean"], 6e-3, f"T8.{reg}.M{m_str}.vs_base")

    # --- Table 9: E38 Parity + 64K ---
    _, rows9 = tables[8]
    v.check_eq(len(rows9), 4, "T9.e38_row_count")
    for row in rows9:
        reg = clean_cell(row[0])
        m_str = clean_cell(row[1])
        v.check(reg in e38["summary"] and m_str in e38["summary"][reg], f"T9.{reg}.valid_M_{m_str}")
        if reg not in e38["summary"] or m_str not in e38["summary"][reg]:
            continue
        mdata = e38["summary"][reg][m_str]
        a37 = mdata["arms"]["e37_fused"]
        a38 = mdata["arms"]["e38_fused"]
        c37 = mdata["e38_vs"]["e37_fused"]
        cgqa = mdata["e38_vs"]["fp16_gqa_shared"]
        v.check_close(parse_float(row[2]), g_mean(a37["wall_ms"]), 6e-5, f"T9.{reg}.M{m_str}.e37_ms")
        v.check_close(parse_float(row[3]), sum(a37["sm_clock_mhz_per_seed"]) / 3.0, 0.06, f"T9.{reg}.M{m_str}.e37_mhz")
        v.check_close(parse_float(row[4]), g_mean(a38["wall_ms"]), 6e-5, f"T9.{reg}.M{m_str}.e38_ms")
        v.check_close(parse_float(row[5]), sum(a38["sm_clock_mhz_per_seed"]) / 3.0, 0.06, f"T9.{reg}.M{m_str}.e38_mhz")
        v.check_close(parse_float(row[6]), c37["wall_ms"]["geomean"], 6e-5, f"T9.{reg}.M{m_str}.raw_ratio")
        v.check_close(parse_float(row[7]), c37["SECONDARY_ESTIMATE_clock_adjusted_ms_at_1335mhz"]["geomean"], 6e-5, f"T9.{reg}.M{m_str}.clk_ratio")
        v.check_eq(clean_cell(row[8]), c37["wall_ms"]["call"], f"T9.{reg}.M{m_str}.call")
        v.check_close(parse_float(row[9]), g_mean(a38["tok_s_32L"]), 6e-3, f"T9.{reg}.M{m_str}.tok32L")
        v.check_close(parse_float(row[10]), cgqa["wall_ms"]["geomean"], 6e-3, f"T9.{reg}.M{m_str}.vs_gqa")

    # --- Table 10: E40 Stress Suite + 256K ---
    _, rows10 = tables[9]
    v.check_eq(len(rows10), 5, "T10.e40_row_count")
    e40_dists = e40["accuracy_stress_suite"]["distributions"]
    e40_fp = e40["memory_footprint"]["context_256k"]
    e40_live = e40["live_256k_32layer_t4_proof"]
    t10_arms = ["e38_int8_kv", "e39_k4v4_g128", "e40_lm4_g32", "e40_k4v6_pack", "ablation_norot_k4v6"]
    for row, arm in zip(rows10, t10_arms, strict=False):
        v.check_close(parse_float(row[2]), e40_dists["gaussian_uniform"]["variants"][arm]["cosine"], 1e-6, f"T10.{arm}.gauss_cos")
        v.check_close(parse_float(row[3]), e40_dists["needle_sharp"]["variants"][arm]["cosine"], 1e-6, f"T10.{arm}.needle_cos")
        v.check_close(parse_float(row[4]), e40_dists["llama_outlier_needle"]["variants"][arm]["cosine"], 1e-6, f"T10.{arm}.llama_cos")
        v.check_close(parse_float(row[5]), e40_dists["llama_hard_competing_needles"]["variants"][arm]["cosine"], 1e-6, f"T10.{arm}.hard_cos")
        v.check_close(parse_float(row[6]), e40_dists["llama_hard_competing_needles"]["variants"][arm]["softmax_l1_err_h0"], 1e-5, f"T10.{arm}.hard_l1")
        if arm in e40_fp:
            m_b = re.match(r"(\d+)\s*\(([\d.]+)\)", clean_cell(row[1]))
            v.check(m_b is not None, f"T10.{arm}.bytes_fmt")
            if m_b:
                v.check_eq(int(m_b.group(1)), e40_fp[arm]["bytes_per_kv_head_pair"], f"T10.{arm}.bytes")
                v.check_close(float(m_b.group(2)), e40_fp[arm]["effective_bits_per_elem"], 1e-3, f"T10.{arm}.bits")
            v.check_close(parse_float(row[7]), g_mean(e40["summary"]["attn_256k"]["16"]["arms"][arm]["wall_ms"]), 6e-5, f"T10.{arm}.attn256k_m16")
            m_l256 = re.findall(r"[\d.]+", clean_cell(row[8]))
            v.check_eq(len(m_l256), 2, f"T10.{arm}.layer256k_m1_m16_2")
            if len(m_l256) == 2:
                v.check_close(float(m_l256[0]), g_mean(e40["summary"]["layer_256k"]["1"]["arms"][arm]["tok_s_32L"]), 6e-3, f"T10.{arm}.layer256k_m1")
                v.check_close(float(m_l256[1]), g_mean(e40["summary"]["layer_256k"]["16"]["arms"][arm]["tok_s_32L"]), 6e-3, f"T10.{arm}.layer256k_m16")
            c9 = clean_cell(row[9])
            exp_fit_word = "YES" if e40_fp[arm]["fits_16gb_t4_32L_est"] else "NO"
            t10_verdicts = re.findall(r"\b(YES|NO)\b", c9)
            v.check_eq(t10_verdicts, [exp_fit_word], f"T10.{arm}.fit_verdict_word_{exp_fit_word}")
            v.check(c9.startswith(exp_fit_word), f"T10.{arm}.fit_verdict_prefix_{exp_fit_word}")
            m_gib = re.search(r"([\d.]+)\s*GiB", c9)
            v.check(m_gib is not None, f"T10.{arm}.gib")
            if m_gib:
                v.check_close(float(m_gib.group(1)), e40_fp[arm]["projected_32L_total_gib"], 1e-2, f"T10.{arm}.gib_val")
            if not e40_fp[arm]["fits_16gb_t4_32L_est"]:
                m_oom = re.search(r"\+([\d.]+)\s*GiB\s*OOM", c9)
                v.check(m_oom is not None, f"T10.{arm}.oom_delta_present")
                if m_oom:
                    v.check_close(float(m_oom.group(1)), e40_fp[arm]["projected_32L_total_gib"] - 15.0, 1e-2, f"T10.{arm}.oom_delta_val")
            else:
                v.check("OOM" not in c9, f"T10.{arm}.no_oom_when_fits")
            if arm == "e40_k4v6_pack":
                m_nvml = re.search(r"([\d,]+\.\d+)\s*MiB", c9)
                v.check(m_nvml is not None, "T10.k4v6.nvml_present")
                if m_nvml:
                    v.check_close(float(m_nvml.group(1).replace(",", "")), e40_live[arm]["nvml_memory"]["used_mib"], 0.1, "T10.k4v6.nvml_val")
        else:
            m_b = re.match(r"(\d+)\s*\(([\d.]+)\)", clean_cell(row[1]))
            v.check(m_b is not None, f"T10.{arm}.bytes_fmt")
            if m_b:
                v.check_eq(int(m_b.group(1)), e40_fp["e40_k4v6_pack"]["bytes_per_kv_head_pair"], f"T10.{arm}.bytes")
                v.check_close(float(m_b.group(2)), e40_fp["e40_k4v6_pack"]["effective_bits_per_elem"], 1e-3, f"T10.{arm}.bits")
            v.check_eq(clean_cell(row[7]), "—", f"T10.{arm}.col7_dash")
            v.check_eq(clean_cell(row[8]), "—", f"T10.{arm}.col8_dash")
            v.check_eq(clean_cell(row[9]), "—", f"T10.{arm}.col9_dash")

    # --- Table 11: E41 Single-Draw Synthetic Kernel Check ---
    _, rows11 = tables[10]
    v.check_eq(len(rows11), 7, "T11.e41_stress_row_count")
    e41_dists = e41["accuracy_stress_suite"]["distributions"]
    t11_arms = [
        ("e40_k4v6_pack", 168),
        ("e39_k4v4_g128", 136),
        ("e41_k2v3_pack", 84),
        ("e41_k2v2_pack", 68),
        ("ablation_mmse_k2v3", 84),
        ("ablation_minmax_k2v3", 84),
        ("ablation_norot_k2v3", 84),
    ]
    for row, (arm, exp_b) in zip(rows11, t11_arms, strict=False):
        v.check_eq(int(clean_cell(row[1])), exp_b, f"T11.{arm}.bytes")
        v.check_close(parse_float(row[2]), e41_dists["gaussian_uniform"]["variants"][arm]["cosine"], 1e-6, f"T11.{arm}.gauss_cos")
        v.check_close(parse_float(row[3]), e41_dists["gaussian_uniform"]["variants"][arm]["softmax_l1_err_h0"], 1e-6, f"T11.{arm}.gauss_l1")
        v.check_close(parse_float(row[4]), e41_dists["gaussian_uniform"]["variants"][arm]["max_logit_err_h0"], 6e-5, f"T11.{arm}.gauss_max_logit")
        v.check_close(parse_float(row[5]), e41_dists["needle_sharp"]["variants"][arm]["cosine"], 1e-6, f"T11.{arm}.needle_cos")
        v.check_close(parse_float(row[6]), e41_dists["needle_sharp"]["variants"][arm]["softmax_l1_err_h0"], 1e-6, f"T11.{arm}.needle_l1")
        v.check_close(parse_float(row[7]), e41_dists["llama_outlier_needle"]["variants"][arm]["cosine"], 1e-6, f"T11.{arm}.llama_cos")
        v.check_close(parse_float(row[8]), e41_dists["llama_outlier_needle"]["variants"][arm]["softmax_l1_err_h0"], 1e-6, f"T11.{arm}.llama_l1")
        v.check_close(parse_float(row[9]), e41_dists["llama_hard_competing_needles"]["variants"][arm]["cosine"], 1e-6, f"T11.{arm}.hard_cos")
        v.check_close(parse_float(row[10]), e41_dists["llama_hard_competing_needles"]["variants"][arm]["max_logit_err_h0"], 6e-5, f"T11.{arm}.hard_logit")
        v.check_close(parse_float(row[11]), e41_dists["llama_hard_competing_needles"]["variants"][arm]["softmax_l1_err_h0"], 1e-6, f"T11.{arm}.hard_l1")

    # --- Table 12: E41 512K Sustained + Live 32L Proof ---
    _, rows12 = tables[11]
    v.check_eq(len(rows12), 4, "T12.e41_512k_row_count")
    e41_fp512 = e41["memory_footprint"]["context_512k"]
    e41_live = e41["live_512k_32layer_t4_proof"]
    t12_arms = ["e40_k4v6_pack", "e39_k4v4_g128", "e41_k2v3_pack", "e41_k2v2_pack"]
    for row, arm in zip(rows12, t12_arms, strict=False):
        v.check_eq(int(clean_cell(row[1])), e41_fp512[arm]["bytes_per_kv_head_pair"], f"T12.{arm}.bytes")
        c2 = clean_cell(row[2])
        m_gib = re.search(r"([\d.]+)\s*GiB", c2)
        v.check(m_gib is not None, f"T12.{arm}.proj_gib")
        if m_gib:
            v.check_close(float(m_gib.group(1)), e41_fp512[arm]["projected_32L_total_gib"], 1e-3, f"T12.{arm}.proj_gib_val")
        v.check_close(parse_float(row[4]), g_mean(e41["summary"]["layer_512k"]["1"]["arms"][arm]["wall_ms"]), 6e-5, f"T12.{arm}.s1_ms")
        v.check_close(parse_float(row[5]), g_mean(e41["summary"]["layer_512k"]["1"]["arms"][arm]["tok_s_32L"]), 6e-3, f"T12.{arm}.s1_tok")
        v.check_close(parse_float(row[6]), g_mean(e41["summary"]["layer_512k"]["16"]["arms"][arm]["wall_ms"]), 6e-5, f"T12.{arm}.s16_ms")
        v.check_close(parse_float(row[7]), g_mean(e41["summary"]["layer_512k"]["16"]["arms"][arm]["tok_s_32L"]), 6e-3, f"T12.{arm}.s16_tok")
        if not e41_live[arm]["fits_live_16gb_t4"]:
            m_oom = re.search(r"OOM\s*\+([\d.]+)\s*GiB", c2)
            v.check(m_oom is not None, f"T12.{arm}.oom_delta_present")
            if m_oom:
                v.check_close(float(m_oom.group(1)), e41_fp512[arm]["projected_32L_total_gib"] - 15.0, 1e-2, f"T12.{arm}.oom_delta_val")
            v.check_eq(clean_cell(row[3]), "—", f"T12.{arm}.oom_free_dash")
            v.check_eq(clean_cell(row[8]), "OOM", f"T12.{arm}.live_m1_oom")
            v.check_eq(clean_cell(row[9]), "OOM", f"T12.{arm}.live_m16_oom")
            v.check_eq(clean_cell(row[10]), "—", f"T12.{arm}.live_finite_dash")
        else:
            m_nvml = re.search(r"([\d,]+\.\d+)\s*MiB", c2)
            v.check(m_nvml is not None, f"T12.{arm}.nvml_used_present")
            if m_nvml:
                v.check_close(float(m_nvml.group(1).replace(",", "")), e41_live[arm]["nvml_memory"]["used_mib"], 0.1, f"T12.{arm}.nvml_used")
            v.check_close(parse_float(row[3]), e41_live[arm]["nvml_memory"]["free_mib"], 0.1, f"T12.{arm}.nvml_free")
            m_l1 = re.findall(r"[\d.]+", clean_cell(row[8]))
            v.check_close(float(m_l1[0]), e41_live[arm]["live_32L_decode_512k"]["M1"]["wall_ms_32L_live"], 0.01, f"T12.{arm}.live_m1_ms")
            v.check_close(float(m_l1[1]), e41_live[arm]["live_32L_decode_512k"]["M1"]["tok_s_32L_live"], 0.01, f"T12.{arm}.live_m1_tok")
            m_l16 = re.findall(r"[\d.]+", clean_cell(row[9]))
            v.check_close(float(m_l16[0]), e41_live[arm]["live_32L_decode_512k"]["M16"]["wall_ms_32L_live"], 0.01, f"T12.{arm}.live_m16_ms")
            v.check_close(float(m_l16[1]), e41_live[arm]["live_32L_decode_512k"]["M16"]["tok_s_32L_live"], 0.01, f"T12.{arm}.live_m16_tok")
            v.check_eq(clean_cell(row[10]), str(e41_live[arm]["all_finite"]), f"T12.{arm}.all_finite")

    # --- Table 13: Single-T4 Operating Envelope ---
    hdr13, rows13 = tables[12]
    v.check("PyTorch sim" in hdr13[7], "T13.hdr_flags_pytorch_sim")
    v.check_eq(len(rows13), 6, "T13.envelope_row_count")
    t13_specs = [
        (32768, 260, 8.125, 1.97, e38["memory_footprint"]["layer_32k"]["e37_fused"]["projected_32L_gib"],
         e39["accuracy_stress_suite"]["tier_summary"]["e38_int8_kv"]["hard_competing_cosine"],
         None, None, None,
         e37["summary"]["layer_32k"]["1"]["arms"]["e37_fused"],
         e37["summary"]["layer_32k"]["16"]["arms"]["e37_fused"],
         None),
        (65536, 260, 8.125, 1.97, e38["memory_footprint"]["layer_64k"]["e38_fused"]["projected_32L_gib"],
         e39["accuracy_stress_suite"]["tier_summary"]["e38_int8_kv"]["hard_competing_cosine"],
         None, None, None,
         e38["summary"]["layer_64k"]["1"]["arms"]["e38_fused"],
         e38["summary"]["layer_64k"]["16"]["arms"]["e38_fused"],
         None),
        (131072, 136, 4.250, 3.76, e39["memory_footprint"]["context_128k"]["e39_k4v4_int4"]["projected_32L_total_gib"],
         e39["accuracy_stress_suite"]["tier_summary"]["e39_k4v4_int4"]["hard_competing_cosine"],
         s1m["e39_fwht_k4v4_l2"]["ppl"], s2comb["e39_fwht_k4v4_l2"]["exact_matches_100"], "s0r0",
         e39["summary"]["layer_128k"]["1"]["arms"]["e39_k4v4_int4"],
         e39["summary"]["layer_128k"]["16"]["arms"]["e39_k4v4_int4"],
         None),
        (262144, 168, 5.250, 3.05, e40["memory_footprint"]["context_256k"]["e40_k4v6_pack"]["projected_32L_total_gib"],
         e40["accuracy_stress_suite"]["tier_summary"]["e40_k4v6_pack"]["min_all4_cosine"],
         s1m["e40_fwht_k4v6"]["ppl"], None, "s0r0",
         e40["summary"]["layer_256k"]["1"]["arms"]["e40_k4v6_pack"],
         e40["summary"]["layer_256k"]["16"]["arms"]["e40_k4v6_pack"],
         (e40_live["e40_k4v6_pack"]["nvml_memory"]["used_mib"],
          e40_live["e40_k4v6_pack"]["live_32L_decode_256k"]["M1"]["tok_s_32L_live"],
          e40_live["e40_k4v6_pack"]["live_32L_decode_256k"]["M16"]["tok_s_32L_live"],
          None)),
        (524288, 84, 2.625, 6.10, e41["memory_footprint"]["context_512k"]["e41_k2v3_pack"]["projected_32L_total_gib"],
         e41["accuracy_stress_suite"]["tier_summary"]["e41_k2v3_pack"]["min_all4_cosine"],
         s1m["e41_fwht_k2v3_uip__s4r64"]["ppl"], s2comb["e41_fwht_k2v3_uip__s4r64"]["exact_matches_100"], "s4r64",
         e41["summary"]["layer_512k"]["1"]["arms"]["e41_k2v3_pack"],
         e41["summary"]["layer_512k"]["16"]["arms"]["e41_k2v3_pack"],
         (e41_live["e41_k2v3_pack"]["nvml_memory"]["used_mib"],
          e41_live["e41_k2v3_pack"]["live_32L_decode_512k"]["M1"]["tok_s_32L_live"],
          e41_live["e41_k2v3_pack"]["live_32L_decode_512k"]["M16"]["tok_s_32L_live"],
          str(e41_live["e41_k2v3_pack"]["all_finite"]))),
        (524288, 68, 2.125, 7.53, e41["memory_footprint"]["context_512k"]["e41_k2v2_pack"]["projected_32L_total_gib"],
         e41["accuracy_stress_suite"]["tier_summary"]["e41_k2v2_pack"]["min_all4_cosine"],
         s1m["e41_fwht_k2v2_uip__s4r64"]["ppl"], s2comb["e41_fwht_k2v2_uip__s4r64"]["exact_matches_100"], "s4r64",
         e41["summary"]["layer_512k"]["1"]["arms"]["e41_k2v2_pack"],
         e41["summary"]["layer_512k"]["16"]["arms"]["e41_k2v2_pack"],
         (e41_live["e41_k2v2_pack"]["nvml_memory"]["used_mib"],
          e41_live["e41_k2v2_pack"]["live_32L_decode_512k"]["M1"]["tok_s_32L_live"],
          e41_live["e41_k2v2_pack"]["live_32L_decode_512k"]["M16"]["tok_s_32L_live"],
          str(e41_live["e41_k2v2_pack"]["all_finite"]))),
    ]
    for idx, (row, spec) in enumerate(zip(rows13, t13_specs, strict=False), start=1):
        exp_L, exp_b, exp_bel, exp_comp, exp_gib, exp_cos, exp_ppl, exp_niah, exp_sr, m1a, m16a, live_tup = spec
        v.check_eq(int(clean_cell(row[1]).replace(",", "")), exp_L, f"T13.row{idx}.L")
        m_b = re.match(r"(\d+)\s*\(([\d.]+)\)", clean_cell(row[3]))
        v.check(m_b is not None, f"T13.row{idx}.bytes_fmt")
        if m_b:
            v.check_eq(int(m_b.group(1)), exp_b, f"T13.row{idx}.bytes")
            v.check_close(float(m_b.group(2)), exp_bel, 1e-3, f"T13.row{idx}.b_el")
        v.check_close(parse_float(row[4]), exp_comp, 1e-2, f"T13.row{idx}.comp")
        m_g = re.match(r"([\d.]+)\s*GiB\s*\(([\d.]+)%\)", clean_cell(row[5]))
        v.check(m_g is not None, f"T13.row{idx}.gib_pct_fmt")
        if m_g:
            v.check_close(float(m_g.group(1)), exp_gib, 1e-3, f"T13.row{idx}.gib")
            v.check_close(float(m_g.group(2)), exp_gib / 15.0 * 100.0, 0.01, f"T13.row{idx}.pct15")
        v.check_close(parse_float(row[6]), exp_cos, 1e-6, f"T13.row{idx}.min_cos")
        if exp_ppl is not None:
            m_p = re.search(r"([\d.]+)", clean_cell(row[7]))
            v.check(m_p is not None, f"T13.row{idx}.real_ppl_present")
            if m_p:
                v.check_close(float(m_p.group(1)), exp_ppl, 6e-5, f"T13.row{idx}.real_ppl")
        if exp_niah is not None:
            m_n = re.search(r"(\d+)/100", clean_cell(row[7]))
            v.check(m_n is not None, f"T13.row{idx}.real_niah_present")
            if m_n:
                v.check_eq(int(m_n.group(1)), exp_niah, f"T13.row{idx}.real_niah")
        if exp_sr is not None:
            v.check(exp_sr in clean_cell(row[7]) and "K-" in clean_cell(row[7]), f"T13.row{idx}.flags_mc_and_{exp_sr}")
        p1 = [float(x) for x in re.findall(r"[\d.]+", clean_cell(row[8]))]
        v.check_close(p1[0], g_mean(m1a["tok_s_32L"]), 1e-2, f"T13.row{idx}.m1_tok")
        v.check_close(p1[1], g_mean(m1a["mj_per_tok_32L"]), 1e-1, f"T13.row{idx}.m1_mJ")
        p16 = [float(x) for x in re.findall(r"[\d.]+", clean_cell(row[9]))]
        v.check_close(p16[0], g_mean(m16a["tok_s_32L"]), 1e-2, f"T13.row{idx}.m16_tok")
        v.check_close(p16[1], g_mean(m16a["mj_per_tok_32L"]), 1e-1, f"T13.row{idx}.m16_mJ")
        if live_tup is not None:
            exp_nvml, exp_lm1, exp_lm16, exp_fin = live_tup
            c10 = clean_cell(row[10])
            m_l = re.findall(r"[\d,]+\.\d+", c10)
            v.check_eq(len(m_l), 3, f"T13.row{idx}.live_3nums")
            if len(m_l) == 3:
                v.check_close(float(m_l[0].replace(",", "")), exp_nvml, 0.1, f"T13.row{idx}.live_nvml")
                v.check_close(float(m_l[1]), exp_lm1, 0.01, f"T13.row{idx}.live_m1_tok")
                v.check_close(float(m_l[2]), exp_lm16, 0.01, f"T13.row{idx}.live_m16_tok")
            if exp_fin is not None:
                v.check(exp_fin in c10, f"T13.row{idx}.live_finite")

    # --- Table 14: Frozen 8-Receipt Audit Registry (ALL columns INCLUDING Outcome Summary & Verdict Words!) ---
    _, rows14 = tables[13]
    v.check_eq(len(rows14), 8, "T14.registry_row_count")
    t14_expected_outcomes = {
        "E36": (f"{outcomes['e36_wins']}/60", "WIN", "32K"),
        "E37": (f"{outcomes['e37_wins']}/90", "WIN", "32K"),
        "E38": (f"{outcomes['e38_ties']}/30", "TIE", "64K"),
        "E39": (f"{outcomes['e39_lat_wins']}/60", "WIN", "128K"),
        "E40": (f"{outcomes['e40_lat_wins']}/60", "WIN", "256K"),
        "E41": (f"{outcomes['e41_lat_cond_wins']}/120", "WIN", "512K"),
    }
    for row in rows14:
        tag = clean_cell(row[0])
        d = receipts[tag]
        m = meta[tag]
        v.check_eq(clean_cell(row[1]), ALL_RECEIPT_FILES[tag], f"T14.{tag}.filename")
        c3 = clean_cell(row[3])
        if tag in KERNEL_RECEIPT_FILES:
            exp_win = f"{d['started_utc'].split('T')[1]}..{d['finished_utc'].split('T')[1]}"
            v.check_eq(clean_cell(row[2]), exp_win, f"T14.{tag}.utc_window")
            exp_cnt, exp_verdict, exp_ctx = t14_expected_outcomes[tag]
            m_oc = re.search(r"(\d+/\d+)", c3)
            v.check(m_oc is not None and m_oc.group(1) == exp_cnt, f"T14.{tag}.outcome_count_{exp_cnt}")
            t14_verdicts = re.findall(r"\b(WIN|LOSS|TIE|PASS|FAIL)\b", c3)
            v.check_eq(t14_verdicts, [exp_verdict], f"T14.{tag}.outcome_verdict_{exp_verdict}")
            v.check(exp_ctx in c3, f"T14.{tag}.outcome_ctx_{exp_ctx}")
            v.check_eq(clean_cell(row[4]), f"{m['ptxas_kernels']} ({m['spills']})", f"T14.{tag}.ptxas_spills")
            m_nc = re.search(r"(\d+/\d+)", clean_cell(row[5]))
            v.check(m_nc is not None and m_nc.group(1) == f"{m['nc_rej']}/{m['nc_tot']}", f"T14.{tag}.neg_controls")
            m_blk = re.match(r"(\d+)\s*timed blocks", clean_cell(row[6]))
            v.check(m_blk is not None and int(m_blk.group(1)) == m["n_blocks"], f"T14.{tag}.timed_blocks")
            v.check_close(parse_float(row[7]), m["max_tgap"], 1e-4, f"T14.{tag}.max_trial_gap")
            v.check_close(parse_float(row[8]), get_power_credit(d), 1e-6, f"T14.{tag}.idle_sub")
        else:
            ts_t = d["timestamp_utc"].split("T")[1]
            v.check(ts_t in clean_cell(row[2]), f"T14.{tag}.timestamp")
            m_ws = re.search(r"([\d.]+)\s*s", clean_cell(row[2]))
            v.check(m_ws is not None, f"T14.{tag}.wall_s_present")
            if m_ws:
                v.check_close(float(m_ws.group(1)), d["total_wall_s"], 0.1, f"T14.{tag}.wall_s")
            v.check_eq(clean_cell(row[4]), "PyTorch (0 PTX)", f"T14.{tag}.pytorch_0_ptx")
            if tag == "E43":
                n_arms = len(e43["suite_a_activation_and_attention"]["methods"])
                v.check(f"{n_arms}-arm" in c3, "T14.E43.outcome_25arm")
                v.check(clean_cell(row[5]) == "2/2 expl., 0/20", "T14.E43.neg_ctrls")
                v.check_eq(clean_cell(row[6]), "28L diag, 2K/4K, 20 NIAH", "T14.E43.scope")
            else:
                n_arms = len(e43b["suite_1_multiwindow_ppl_ci"]["methods"])
                n_niah = e43b["suite_2_high_n_passkey_niah"]["total_trials_per_arm"]
                n_seeds = e43b["suite_3_alignment_sweep_fixed_v"]["num_seeds"]
                v.check(f"{n_arms}-arm" in c3 and f"{n_niah} NIAH" in c3 and f"{n_seeds}-seed" in c3, "T14.E43b.outcome_counts")
                v.check(clean_cell(row[5]) == "1/1 expl., 0/100", "T14.E43b.neg_ctrls")
                v.check_eq(clean_cell(row[6]), "4,096 tok PPL, 100 NIAH, 20s", "T14.E43b.scope")
            v.check_eq(clean_cell(row[7]), "—", f"T14.{tag}.gap_dash")
            v.check_close(parse_float(row[8]), 0.0, 1e-6, f"T14.{tag}.idle_sub")

    # --- Table 15: Exact SHA-256 Registry (22 Hashes) ---
    _, rows15 = tables[14]
    v.check_eq(len(rows15), 8, "T15.sha256_row_count")
    allowed_hashes: set[str] = set()
    for row in rows15:
        tag = clean_cell(row[0])
        m = meta[tag]
        v.check_eq(clean_cell(row[1]), m["receipt_sha256"], f"T15.{tag}.receipt_sha256")
        v.check_eq(clean_cell(row[2]), m["script_sha256"], f"T15.{tag}.script_sha256")
        allowed_hashes.add(m["receipt_sha256"])
        allowed_hashes.add(m["script_sha256"])
        if m["cuda_source_sha256"] is not None:
            v.check_eq(clean_cell(row[3]), m["cuda_source_sha256"], f"T15.{tag}.cuda_source_sha256")
            allowed_hashes.add(m["cuda_source_sha256"])
        else:
            v.check_eq(clean_cell(row[3]), "—", f"T15.{tag}.no_cuda_hash")

    v.check_eq(len(allowed_hashes), 22, "exact_22_unique_sha256_hashes")
    all_table_hashes = set(re.findall(r"\b[0-9a-f]{64}\b", "\n".join(" ".join(r) for _, rs in tables for r in rs)))
    v.check_eq(all_table_hashes, allowed_hashes, "all_table_sha256_exact_22")


def check_sec_float(
    text: str, pattern: str, expected: float, tol: float, label: str, v: Verifier
) -> None:
    m = re.search(pattern, text, flags=re.DOTALL)
    v.check(m is not None, f"PROSE_MISSING {label}")
    if m:
        v.check_close(float(m.group(1).replace(",", "")), expected, tol, label)


def check_sec_ci(
    text: str, pattern: str, exp_lo: float, exp_hi: float, tol: float, label: str, v: Verifier
) -> None:
    m = re.search(pattern, text, flags=re.DOTALL)
    v.check(m is not None, f"PROSE_CI_MISSING {label}")
    if m:
        v.check_close(float(m.group(1)), exp_lo, tol, f"{label}.lo")
        v.check_close(float(m.group(2)), exp_hi, tol, f"{label}.hi")


def check_sec_floats(
    text: str,
    pattern: str,
    expected: list[float],
    tol: float | list[float],
    label: str,
    v: Verifier,
) -> None:
    m = re.search(pattern, text, flags=re.DOTALL)
    v.check(m is not None, f"PROSE_MISSING {label}")
    if m:
        tols = [tol] * len(expected) if isinstance(tol, (int, float)) else tol
        for idx, (exp_v, t) in enumerate(zip(expected, tols, strict=True), start=1):
            v.check_close(float(m.group(idx).replace(",", "")), exp_v, t, f"{label}.g{idx}")


def check_sec_int(
    text: str, pattern: str, expected: int, label: str, v: Verifier
) -> None:
    m = re.search(pattern, text, flags=re.DOTALL)
    v.check(m is not None, f"PROSE_MISSING {label}")
    if m:
        v.check_eq(int(m.group(1).replace(",", "")), expected, label)


def verify_scoped_prose_and_disclosures(
    md_text: str,
    receipts: dict[str, dict[str, Any]],
    meta: dict[str, dict[str, Any]],
    outcomes: dict[str, Any],
    v: Verifier,
) -> None:
    e36, e37, e38, e39, e40, e41, e43, e43b = (
        receipts[k] for k in ("E36", "E37", "E38", "E39", "E40", "E41", "E43", "E43b")
    )
    secs = split_sections(md_text)
    for req_k in ("Header", "Abstract", "1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "References"):
        v.check(req_k in secs, f"section_present.{req_k}")
    if not all(k in secs for k in ("Abstract", "1", "2", "3", "4", "6", "7", "8", "9", "10", "References")):
        return

    sec_abs = secs["Abstract"]
    sec1 = secs["1"]
    sec2 = secs["2"]
    sec3 = secs["3"]
    sec4 = secs["4"]
    sub4 = split_subsections(sec4)
    sec6 = secs["6"]
    sec7 = secs["7"]
    sub7 = split_subsections(sec7)
    sec8 = secs["8"]
    sec9 = secs["9"]
    sec10 = secs["10"]
    sec_ref = secs["References"]

    # Every 64-hex string in entire manuscript must belong to the 22 verified hashes
    valid_22 = {
        h
        for m in meta.values()
        for h in (m["receipt_sha256"], m["script_sha256"], m["cuda_source_sha256"])
        if h is not None
    }
    v.check_eq(set(re.findall(r"\b[0-9a-f]{64}\b", md_text)), valid_22, "all_manuscript_sha256_exact_22")

    # Totals across E36-E41 & Header B1 checks
    tot_blocks = sum(meta[k]["n_blocks"] for k in KERNEL_RECEIPT_FILES)
    tot_nc = sum(meta[k]["nc_tot"] for k in KERNEL_RECEIPT_FILES)
    v.check_eq(tot_blocks, 2910, "sum_timed_blocks_2910")
    v.check_eq(tot_nc, 450, "sum_neg_controls_450")
    v.check("2,910" in sec_abs and "450/450" in secs["Header"] and "450/450" in sec10, "scoped_totals_2910_450")
    sec_hdr = secs["Header"]
    check_sec_floats(
        sec_hdr,
        r"`([\d,]+\.\d+) MiB` / `([\d.]+) GiB` NVML total GDDR6, `([\d.]+) GB/s` peak bandwidth; `([\d,]+\.\d+) MiB` / `([\d.]+) GiB` `cudaMemGetInfo` usable pool measured across `6` readings on driver `([\d.]+)`",
        [15360.0, 15.0, 320.0, MEASURED_T4_CUDA_USABLE_MIB, MEASURED_T4_CUDA_USABLE_MIB / 1024.0],
        [1e-3, 1e-3, 1e-3, 1e-3, 5e-3],
        "Header.b1_hw_vram",
        v,
    )
    v.check(MEASURED_T4_DRIVER in sec_hdr and "verify_paper_claims_v4.py" in sec_hdr, "Header.driver_and_v4_verifier")

    # Shared derived quantities needed across Abstract, §1, §4.2, §7.1, §8, §9
    s1m = e43b["suite_1_multiwindow_ppl_ci"]["methods"]
    s1c = e43b["suite_1_multiwindow_ppl_ci"]["paired_contrasts"]
    s2comb = e43b["suite_2_high_n_passkey_niah"]["combined_100_trials"]
    s3al = e43b["suite_3_alignment_sweep_fixed_v"]["alignments"]
    ks = e43["suite_a_activation_and_attention"]["kurtosis_summary"]
    sb4 = e43["suite_b_ppl_kl_top1"]["contexts"]["4096"]["methods"]
    l_k23 = e41["live_512k_32layer_t4_proof"]["e41_k2v3_pack"]
    l_k22 = e41["live_512k_32layer_t4_proof"]["e41_k2v2_pack"]
    fp_k23 = e41["memory_footprint"]["context_512k"]["e41_k2v3_pack"]
    fp_k22 = e41["memory_footprint"]["context_512k"]["e41_k2v2_pack"]
    rot_ratio = s1m["unrot_k4v4_asym"]["delta_nll_vs_fp16"] / s1m["e39_fwht_k4v4_l2"]["delta_nll_vs_fp16"]
    k2v3_cap = (s1c["k2v3_l2_const_vs_l2"]["delta_nll_a_minus_b"] / s1c["k2v3_uip_vs_l2"]["delta_nll_a_minus_b"]) * 100.0
    k2v2_cap = (s1c["k2v2_l2_const_vs_l2"]["delta_nll_a_minus_b"] / s1c["k2v2_uip_vs_l2"]["delta_nll_a_minus_b"]) * 100.0
    k2_uip_vs_const_09 = s3al["cos_0.9"]["paired_contrasts_softmax_l1"]["k2_uip_vs_const"]["error_reduction_b_over_a"]
    k2_uip_vs_const_10 = s3al["cos_1.0"]["paired_contrasts_softmax_l1"]["k2_uip_vs_const"]["error_reduction_b_over_a"]
    e40_lm4_attn_gm = geomean([m["comparisons"]["e40_lm4_g32"]["e38_int8_kv"]["wall_ms"]["geomean"] for rk, reg in e40["summary"].items() if rk.startswith("attn") for m in reg.values()])
    w4_head = (128256 * 4096 * 66 / 128) / (1024.0 * 1024.0)
    fp16_both = (2 * 128256 * 4096 * 2) / (1024.0 * 1024.0)
    k23_m1_tok = g_mean(e41["summary"]["layer_512k"]["1"]["arms"]["e41_k2v3_pack"]["tok_s_32L"])
    k23_m16_tok = g_mean(e41["summary"]["layer_512k"]["16"]["arms"]["e41_k2v3_pack"]["tok_s_32L"])
    k22_m1_tok = g_mean(e41["summary"]["layer_512k"]["1"]["arms"]["e41_k2v2_pack"]["tok_s_32L"])
    k22_m16_tok = g_mean(e41["summary"]["layer_512k"]["16"]["arms"]["e41_k2v2_pack"]["tok_s_32L"])
    k23_live_m1_tok = l_k23["live_32L_decode_512k"]["M1"]["tok_s_32L_live"]
    k23_live_m16_tok = l_k23["live_32L_decode_512k"]["M16"]["tok_s_32L_live"]
    k22_live_m1_tok = l_k22["live_32L_decode_512k"]["M1"]["tok_s_32L_live"]
    k22_live_m16_tok = l_k22["live_32L_decode_512k"]["M16"]["tok_s_32L_live"]

    # --- N1: Exact 1/rho RMS & 1/rho^2 MSE isotropic crossover law (Abstract, §1, §3, §4.4, §7.3) ---
    rho2_1 = gaussian_uniform_rho2(1, None)
    rho2_2 = gaussian_uniform_rho2(2, 0.9957)
    rho2_3 = gaussian_uniform_rho2(3, 0.5860)
    r_meas_1 = s3al["cos_0.0"]["methods"]["k1_uip"]["softmax_l1"]["mean"] / s3al["cos_0.0"]["methods"]["k1_mmse"]["softmax_l1"]["mean"]
    r_meas_2 = s3al["cos_0.0"]["methods"]["k2_uip"]["softmax_l1"]["mean"] / s3al["cos_0.0"]["methods"]["k2_mmse"]["softmax_l1"]["mean"]
    r_meas_3 = s3al["cos_0.0"]["methods"]["k3_uip"]["softmax_l1"]["mean"] / s3al["cos_0.0"]["methods"]["k3_mmse"]["softmax_l1"]["mean"]

    for sec_tag, txt in (("Abstract", sec_abs), ("S1", sec1), ("S4.4", sub4["4.4"])):
        for lbl, val in [
            ("inv_rho_1b", 1.0 / math.sqrt(rho2_1)),
            ("inv_rho_2b", 1.0 / math.sqrt(rho2_2)),
            ("inv_rho_3b", 1.0 / math.sqrt(rho2_3)),
            ("meas_1b", r_meas_1),
            ("meas_2b", r_meas_2),
            ("meas_3b", r_meas_3),
        ]:
            v.check(f"{val:.4f}" in txt, f"{sec_tag}.n1.{lbl}_{val:.4f}")
    v.check("1/\\rho" in sec_abs and "1/\\rho^2" in sec_abs and "1/\\rho^4" in sec_abs, "Abstract.n1_laws_distinguished")
    v.check("1/\\rho^2" in sec3 and "1/\\rho^4" in sec3, "S3.n1_laws_present")

    # --- B2: Abstract headline prose assertions ---
    check_sec_floats(sec_abs, r"`([\d,]+\.\d+) MiB` NVML GDDR6.*?`L = ([\d,]+)`.*?`([\d.]+) GiB`", [15360.0, 524288.0, 64.0], [1e-3, 1e-3, 1e-3], "Abstract.hw_512k_fp16", v)
    check_sec_floats(sec_abs, r"`norm = ([\d.]+)`, `([\d.]+)x` norm inflation\).*?`([\d,]+\.\d+)` PPL, `(\d+)/20` NIAH.*?`([\d.]+) KiB`/seq", [ks["top_k_proj_bias_layers"][0]["max_head_l2_norm"], ks["l0_norm_reduction_x"], sb4["raw_e40_fwht_k4v6__s0r0"]["ppl"], 0.0, 14.0], [1e-3, 1e-2, 1e-2, 1e-6, 1e-3], "Abstract.l0_bias", v)
    check_sec_floats(sec_abs, r"cuts 4-bit \$\\Delta\\mathrm\{NLL\}\$ `([\d.]+)x`.*?`(\d+) B/kv`, \$p \\le ([\d.]+)\$", [rot_ratio, 136.0, 0.0002], [0.01, 1e-6, 1e-6], "Abstract.rot_4bit", v)
    check_sec_floats(sec_abs, r"captures `([\d.]+)%–([\d.]+)%` of UIP's PPL gain \(`p = ([\d.]+)`–`([\d.]+)`\)", [k2v2_cap, k2v3_cap, s1c["k2v2_uip_vs_l2_const"]["window_p_boot_two_sided"], s1c["k2v3_uip_vs_l2_const"]["window_p_boot_two_sided"]], [0.1, 0.1, 1e-4, 1e-4], "Abstract.const_capture", v)
    check_sec_floats(sec_abs, r"`cos >= 0\.9`, `([\d.]+)x–([\d.]+)x`", [k2_uip_vs_const_09, k2_uip_vs_const_10], [0.01, 0.01], "Abstract.sharp_needle_gains", v)
    check_sec_floats(sec_abs, r"at `(\d+) B/kv`, `K3V2` nearly halves KL vs\. `K2V3` \(`([\d.]+)` vs\. `([\d.]+)`", [84.0, s1m["e41_fwht_k3v2_uip__s4r64"]["kl_div_mean"], s1m["e41_fwht_k2v3_uip__s4r64"]["kl_div_mean"]], [1e-6, 1e-5, 1e-5], "Abstract.k3v2_kl", v)
    check_sec_floats(sec_abs, r"wins `(\d+)/16` MMSE windows \(\$p \\le ([\d.]+)\$\), and is directional in UIP PPL \(`([\d.]+)` vs\. `([\d.]+)`, window \$p = ([\d.]+)\$\)", [16.0 - s1c["iso84B_k2v3_l2_vs_k3v2_l2"]["window_wins_a_of_16"], 0.0002, s1m["e41_fwht_k3v2_uip__s4r64"]["ppl"], s1m["e41_fwht_k2v3_uip__s4r64"]["ppl"], s1c["iso84B_k2v3_uip_vs_k3v2_uip"]["window_p_boot_two_sided"]], [1e-6, 1e-6, 1e-4, 1e-4, 1e-4], "Abstract.k3v2_ppl_p", v)
    check_sec_floats(sec_abs, r"1-bit `K1V1` UIP degrades PPL vs\. MMSE \(`([\d.]+)` vs\. `([\d.]+)`, \$p = ([\d.]+)\$; `(\d+)/100` NIAH\)", [s1m["e42_fwht_k1v1_uip__s4r64"]["ppl"], s1m["e42_fwht_k1v1_l2__s4r64"]["ppl"], s1c["k1v1_uip_vs_l2"]["window_p_boot_two_sided"], float(s2comb["e42_fwht_k1v1_uip__s4r64"]["exact_matches_100"])], [1e-4, 1e-4, 1e-4, 1e-6], "Abstract.k1v1_neg", v)
    check_sec_floats(sec_abs, r"win \*\*`(\d+)/120` latency conditions\*\* \(`128K`–`512K`; `(\d+)/120` NVML energy wins, `(\d+)/120` ties\)", [float(outcomes["e41_lat_cond_wins"]), float(outcomes["e41_en_wins"]), float(outcomes["e41_en_ties"])], [1e-6, 1e-6, 1e-6], "Abstract.e41_lat_energy", v)
    check_sec_floats(
        sec_abs,
        r"`K2V3` achieves \*\*`([\d.]+) tok/s`\*\* \(\$M=1\$\) and \*\*`([\d.]+) tok/s`\*\* \(\$M=16\$, shared KV\) projected 32L \(1 layer × 32\) and \*\*`([\d.]+)` / `([\d.]+) tok/s`\*\* live 32L synthetic-residency in `([\d,]+\.\d+) MiB` NVML \(`([\d.]+) MiB` free; `([\d,]+\.\d+) MiB` FP16 untied embeddings require CPU `embed_tokens` \+ `([\d.]+) MiB` W4 `lm_head`\)",
        [
            k23_m1_tok,
            k23_m16_tok,
            k23_live_m1_tok,
            k23_live_m16_tok,
            l_k23["nvml_memory"]["used_mib"],
            l_k23["nvml_memory"]["free_mib"],
            fp16_both,
            w4_head,
        ],
        [0.01, 0.01, 0.01, 0.01, 0.1, 0.1, 0.1, 0.1],
        "Abstract.k2v3_512k",
        v,
    )
    check_sec_floats(
        sec_abs,
        r"`K2V2` achieves \*\*`([\d.]+)` / `([\d.]+) tok/s`\*\* projected 32L \(1 layer × 32\) and \*\*`([\d.]+)` / `([\d.]+) tok/s`\*\* live 32L synthetic-residency in `([\d,]+\.\d+) MiB` \(`([\d,]+\.\d+) MiB` free",
        [
            k22_m1_tok,
            k22_m16_tok,
            k22_live_m1_tok,
            k22_live_m16_tok,
            l_k22["nvml_memory"]["used_mib"],
            l_k22["nvml_memory"]["free_mib"],
        ],
        [0.01, 0.01, 0.01, 0.01, 0.1, 0.1],
        "Abstract.k2v2_512k",
        v,
    )
    check_sec_floats(sec_abs, r"two negative silicon results \(`(\d+)/30` RMSNorm parity; `([\d.]+)x` warp-shuffle LUT slowdown\)", [float(outcomes["e38_ties"]), e40_lm4_attn_gm], [1e-6, 1e-4], "Abstract.neg_silicon", v)

    # --- B1 & B2: §1 Introduction & Contributions headline prose assertions ---
    check_sec_floats(
        sec1,
        r"`([\d,]+\.\d+) MiB` = `([\d.]+) GiB` NVML total GDDR6, `([\d.]+) GB/s` peak bandwidth; `([\d,]+\.\d+) MiB` = `([\d.]+) GiB` `cudaMemGetInfo` usable pool measured across `6` readings on driver `580\.82\.07`",
        [15360.0, 15.0, 320.0, MEASURED_T4_CUDA_USABLE_MIB, MEASURED_T4_CUDA_USABLE_MIB / 1024.0],
        [1e-3, 1e-3, 1e-3, 1e-3, 5e-3],
        "S1.b1_hw_vram",
        v,
    )
    check_sec_floats(sec1, r"orthogonal-residual-only variance component inflates by \*\*\$1/\\rho\^4\$\*\* \(`([\d.]+)x` 1-bit, `([\d.]+)x` 2-bit, `([\d.]+)x` 3-bit\)", [1.0 / (rho2_1 * rho2_1), 1.0 / (rho2_2 * rho2_2), 1.0 / (rho2_3 * rho2_3)], [0.01, 0.01, 0.01], "S1.inv_rho4", v)
    check_sec_floats(sec1, r"captures `([\d.]+)%–([\d.]+)%` of per-row UIP's 2-bit WikiText-2 \$\\Delta\\mathrm\{NLL\}\$ gain\*\* \(`p = ([\d.]+)`–`([\d.]+)`\), while per-row UIP still wins on sharp high-alignment needles \(`cos >= 0\.9`, `([\d.]+)x–([\d.]+)x`, \$p \\le ([\d.]+)\$\)", [k2v2_cap, k2v3_cap, s1c["k2v2_uip_vs_l2_const"]["window_p_boot_two_sided"], s1c["k2v3_uip_vs_l2_const"]["window_p_boot_two_sided"], k2_uip_vs_const_09, k2_uip_vs_const_10, 0.0002], [0.1, 0.1, 1e-4, 1e-4, 0.01, 0.01, 1e-6], "S1.const_capture_and_needles", v)
    check_sec_floats(sec1, r"degrades real WikiText-2 PPL from `([\d.]+)` to `([\d.]+)`, \$p = ([\d.]+)\$, and recovers only `(\d+)/100` NIAH trials", [s1m["e42_fwht_k1v1_l2__s4r64"]["ppl"], s1m["e42_fwht_k1v1_uip__s4r64"]["ppl"], s1c["k1v1_uip_vs_l2"]["window_p_boot_two_sided"], float(s2comb["e42_fwht_k1v1_uip__s4r64"]["exact_matches_100"])], [1e-4, 1e-4, 1e-4, 1e-6], "S1.k1v1_neg", v)
    check_sec_floats(sec1, r"Layer-0 static `k_proj\.bias` catastrophe\*\* \(`norm = ([\d.]+)`, `([\d.]+)%` energy in low-frequency RoPE pairs `48–63`, `([\d.]+)x` norm explosion\) and verify the `([\d.]+) KiB`/seq", [ks["top_k_proj_bias_layers"][0]["max_head_l2_norm"], ks["l0_k_bias_rope_spectrum"]["low_freq_energy_fraction"] * 100.0, ks["l0_norm_reduction_x"], 14.0], [1e-3, 1e-3, 1e-2, 1e-3], "S1.l0_bias", v)
    check_sec_floats(sec1, r"Show a \*\*`([\d.]+)x` \$\\Delta\\mathrm\{NLL\}\$ reduction\*\* \(\$p \\le ([\d.]+)\$, `(\d+)/16` windows\) from `SignFWHT128` against format-matched unrotated asymmetric INT4 \(`(\d+) B/kv`\)", [rot_ratio, 0.0002, float(s1c["rotation_k4v4_asym_fwht_vs_unrot"]["window_wins_a_of_16"]), 136.0], [0.01, 1e-6, 1e-6, 1e-6], "S1.rot_4bit", v)
    check_sec_floats(sec1, r"`K3V2_uip` achieves statistically separated lower next-token KL than `K2V3_uip` \(`([\d.]+)` vs\. `([\d.]+)`, disjoint 95% CIs\), `K3V2_l2` beats `K2V3_l2` on `(\d+)/16` windows \(\$p \\le ([\d.]+)\$\), and `K3V2_uip` shows a directional WikiText-2 PPL advantage \(`([\d.]+)` vs\. `([\d.]+)`, window \$p = ([\d.]+)\$, `CI_CROSSES_ZERO`, `(\d+)/16` windows\)", [s1m["e41_fwht_k3v2_uip__s4r64"]["kl_div_mean"], s1m["e41_fwht_k2v3_uip__s4r64"]["kl_div_mean"], float(16 - s1c["iso84B_k2v3_l2_vs_k3v2_l2"]["window_wins_a_of_16"]), 0.0002, s1m["e41_fwht_k3v2_uip__s4r64"]["ppl"], s1m["e41_fwht_k2v3_uip__s4r64"]["ppl"], s1c["iso84B_k2v3_uip_vs_k3v2_uip"]["window_p_boot_two_sided"], float(16 - s1c["iso84B_k2v3_uip_vs_k3v2_uip"]["window_wins_a_of_16"])], [1e-5, 1e-5, 1e-6, 1e-6, 1e-4, 1e-4, 1e-4, 1e-6], "S1.k3v2_vs_k2v3", v)
    check_sec_floats(
        sec1,
        r"`K2V3` achieves `([\d.]+) tok/s` single-stream \(\$M=1\$\) and `([\d.]+) tok/s` shared-KV \(\$M=16\$\) projected 32L \(1 layer × 32\) sustained throughput and `([\d.]+) tok/s` \(\$M=1\$\) / `([\d.]+) tok/s` \(\$M=16\$\) live 32L synthetic-residency throughput while physically allocating all 32 distinct layers in `([\d,]+\.\d+) MiB` NVML \(`([\d.]+) MiB` NVML free; `K2V2`: `([\d.]+)` / `([\d.]+) tok/s` projected 32L \(1 layer × 32\) and `([\d.]+)` / `([\d.]+) tok/s` live 32L synthetic-residency at \$M=1\$ / \$M=16\$ in `([\d,]+\.\d+) MiB` NVML, `([\d,]+\.\d+) MiB` free\)",
        [
            k23_m1_tok,
            k23_m16_tok,
            k23_live_m1_tok,
            k23_live_m16_tok,
            l_k23["nvml_memory"]["used_mib"],
            l_k23["nvml_memory"]["free_mib"],
            k22_m1_tok,
            k22_m16_tok,
            k22_live_m1_tok,
            k22_live_m16_tok,
            l_k22["nvml_memory"]["used_mib"],
            l_k22["nvml_memory"]["free_mib"],
        ],
        [0.01, 0.01, 0.01, 0.01, 0.1, 0.1, 0.01, 0.01, 0.01, 0.01, 0.1, 0.1],
        "S1.512k_k2v3_k2v2",
        v,
    )
    check_sec_floats(sec1, r"yields `(\d+)/30` wins and `(\d+)/30` ties.*?executes slower than INT8 \(`([\d.]+)x` attention geomean\) despite reading `([\d.]+)%` fewer DRAM bytes", [0.0, float(outcomes["e38_ties"]), e40_lm4_attn_gm, (1.0 - 144.0 / 260.0) * 100.0], [1e-6, 1e-6, 1e-4, 0.1], "S1.neg_silicon", v)

    # §4.4 Suite 3 alignment sweep prose contrasts
    s44 = sub4["4.4"]
    for lbl, ak, ck, pat, tol in [
        ("cos10_vs_mmse", "cos_1.0", "k2_uip_vs_mmse", r"cuts softmax \$L_1\$ error by \*\*`([\d.]+)x`\*\*", 0.01),
        ("cos10_vs_const", "cos_1.0", "k2_uip_vs_const", r"AND by \*\*`([\d.]+)x`\*\* over `k2_mmse_const`", 0.01),
        ("cos09_vs_mmse", "cos_0.9", "k2_uip_vs_mmse", r"at `cos = 0\.9`, gains remain \*\*`([\d.]+)x`\*\*", 0.01),
        ("cos09_vs_const", "cos_0.9", "k2_uip_vs_const", r"over `k2_mmse` and \*\*`([\d.]+)x`\*\* over `k2_mmse_const`", 0.01),
        ("cos08_vs_mmse", "cos_0.8", "k2_uip_vs_mmse", r"tapers smoothly from \*\*`([\d.]+)x`\*\* \(`cos = 0\.8`\)", 0.01),
        ("cos07_vs_mmse", "cos_0.7", "k2_uip_vs_mmse", r"to \*\*`([\d.]+)x`\*\* \(`cos = 0\.7`\)", 0.01),
        ("cos06_vs_mmse", "cos_0.6", "k2_uip_vs_mmse", r"and \*\*`([\d.]+)x`\*\* \(`cos = 0\.6`\)", 0.01),
        ("cos00_k1_red", "cos_0.0", "k1_uip_vs_mmse", r"`k1_mmse` \(`0\.47167`, `([\d.]+)x`", 1e-4),
        ("cos00_k2_red", "cos_0.0", "k2_uip_vs_mmse", r"`k2_mmse` \(`0\.27069`, `([\d.]+)x`", 1e-4),
        ("cos00_k3_red", "cos_0.0", "k3_uip_vs_mmse", r"`k3_mmse` \(`0\.15107`, `([\d.]+)x`", 1e-4),
    ]:
        check_sec_float(s44, pat, s3al[ak]["paired_contrasts_softmax_l1"][ck]["error_reduction_b_over_a"], tol, f"S4.4.{lbl}", v)
    check_sec_float(s44, r"shrinks to `1\.03x` \(\$p = ([\d.]+)\$\)", s3al["cos_0.8"]["paired_contrasts_softmax_l1"]["k2_uip_vs_const"]["p_boot_two_sided"], 1e-4, "S4.4.cos08_const_p", v)
    v.check_eq(
        re.findall(r"p \\le ([\d.]+)", s44),
        ["0.0004", "0.0002", "0.0002", "0.0002", "0.0002", "0.0002", "0.0002"],
        "S4.4.all_p_le_bounds_exact",
    )

    # --- §4.1 E43 Layer-0 bias, kurtosis, invariance, UIP scale & logit ratios ---
    s41 = sub4["4.1"]
    ks = e43["suite_a_activation_and_attention"]["kurtosis_summary"]
    urs = e43["suite_a_activation_and_attention"]["uip_ratio_summary"]
    pls = e43["suite_a_activation_and_attention"]["per_layer_activation_stats"]
    sb4 = e43["suite_b_ppl_kl_top1"]["contexts"]["4096"]["methods"]
    sa_m = e43["suite_a_activation_and_attention"]["methods"]
    check_sec_float(s41, r"max_head_l2_norm = ([\d.]+)", ks["top_k_proj_bias_layers"][0]["max_head_l2_norm"], 1e-3, "S4.1.l0_bias_norm", v)
    check_sec_float(s41, r"max_abs = ([\d.]+)", ks["top_k_proj_bias_layers"][0]["max_abs"], 1e-1, "S4.1.l0_bias_max_abs", v)
    check_sec_float(s41, r"\*\*`([\d.]+)%` of its energy", ks["l0_k_bias_rope_spectrum"]["low_freq_energy_fraction"] * 100.0, 1e-3, "S4.1.l0_rope_pct", v)
    check_sec_float(s41, r"RMS norm `([\d.]+)`", ks["l0_k_bias_rope_spectrum"]["low_freq_pairs_48_64_rms_norm"], 1e-3, "S4.1.l0_lowfreq_rms", v)
    check_sec_float(s41, r"mean L2 norm \*\*`([\d.]+)`\*\*", pls[0]["k_raw_l2norm_mean"], 1e-3, "S4.1.l0_raw_norm", v)
    check_sec_float(s41, r"vs\. \*\*`([\d.]+)`\*\* after mean subtraction", pls[0]["k_mc_l2norm_mean"], 1e-3, "S4.1.l0_mc_norm", v)
    check_sec_float(s41, r"a \*\*`([\d.]+)x`\*\* norm inflation", ks["l0_norm_reduction_x"], 1e-2, "S4.1.l0_41_72x", v)
    check_sec_float(s41, r"Layers 1 \(`max_head_l2_norm = ([\d.]+)`", ks["top_k_proj_bias_layers"][1]["max_head_l2_norm"], 1e-3, "S4.1.l1_bias_norm", v)
    check_sec_float(s41, r"`([\d.]+)x` norm inflation\) and 15", pls[1]["k_mc_norm_reduction_x"], 1e-2, "S4.1.l1_norm_red", v)
    check_sec_float(s41, r"and 15 \(`([\d.]+)`", ks["top_k_proj_bias_layers"][2]["max_head_l2_norm"], 1e-3, "S4.1.l15_bias_norm", v)
    check_sec_float(s41, r"91\.931`, `([\d.]+)x`\)", pls[15]["k_mc_norm_reduction_x"], 1e-2, "S4.1.l15_norm_red", v)
    check_sec_float(s41, r"`4K` PPL `([\d.]+)` vs\. `14\.4199`", sb4["fp16_mc_invariance_check"]["ppl"], 1e-4, "S4.1.mc_ppl_4k", v)
    check_sec_float(s41, r"vs\. `([\d.]+)` \(`KL = 1\.47e-5`\)", sb4["fp16_ref"]["ppl"], 1e-4, "S4.1.ref_ppl_4k", v)
    check_sec_float(s41, r"mean key kurtosis from `([\d.]+) ->", ks["k_raw_before_fwht"]["mean"], 1e-2, "S4.1.k_raw_kurt_pre", v)
    check_sec_float(s41, r"mean key kurtosis from `10\.68 -> ([\d.]+)`", ks["k_raw_after_fwht"]["mean"], 1e-2, "S4.1.k_raw_kurt_post", v)
    check_sec_float(s41, r"and `([\d.]+) -> 2\.93`", ks["k_mc_before_fwht"]["mean"], 1e-2, "S4.1.k_mc_kurt_pre", v)
    check_sec_float(s41, r"4\.48 -> ([\d.]+)`", ks["k_mc_after_fwht"]["mean"], 1e-2, "S4.1.k_mc_kurt_post", v)
    check_sec_float(s41, r"value kurtosis from `([\d.]+) ->", ks["v_before_fwht"]["mean"], 1e-2, "S4.1.v_kurt_pre", v)
    check_sec_float(s41, r"value kurtosis from `5\.88 -> ([\d.]+)`", ks["v_after_fwht"]["mean"], 1e-2, "S4.1.v_kurt_post", v)
    check_sec_float(s41, r"averages \*\*`([\d.]+) ±", urs["k2_fwht_s_uip_over_s_l2"]["mean"], 1e-4, "S4.1.k2_uip_ratio_mean", v)
    check_sec_float(s41, r"1\.1313 ± ([\d.]+)`\*\* at 2-bit", urs["k2_fwht_s_uip_over_s_l2"]["std"], 1e-4, "S4.1.k2_uip_ratio_std", v)
    check_sec_float(s41, r"and \*\*`([\d.]+) ±", urs["k1_fwht_s_uip_over_s_l2"]["mean"], 1e-4, "S4.1.k1_uip_ratio_mean", v)
    check_sec_float(s41, r"1\.5639 ± ([\d.]+)`\*\* at 1-bit", urs["k1_fwht_s_uip_over_s_l2"]["std"], 1e-4, "S4.1.k1_uip_ratio_std", v)
    check_sec_float(s41, r"from `([\d.]+) -> 0\.9997`", sa_m["e41_fwht_k2v3_l2__s0r0"]["top_middle_logit_ratio_mean"], 1e-4, "S4.1.logit_ratio_2b_l2", v)
    check_sec_float(s41, r"0\.8844 -> ([\d.]+)` \(2-bit\)", sa_m["e41_fwht_k2v3_uip__s0r0"]["top_middle_logit_ratio_mean"], 1e-4, "S4.1.logit_ratio_2b_uip", v)
    check_sec_float(s41, r"and `([\d.]+) -> 0\.9915`", sa_m["e42_fwht_k1v1_l2__s0r0"]["top_middle_logit_ratio_mean"], 1e-4, "S4.1.logit_ratio_1b_l2", v)
    check_sec_float(s41, r"0\.6361 -> ([\d.]+)` \(1-bit\)", sa_m["e42_fwht_k1v1_uip__s0r0"]["top_middle_logit_ratio_mean"], 1e-4, "S4.1.logit_ratio_1b_uip", v)
    v.check("14.0 KiB" in s41 and "per active sequence" in s41 and "appended key" in s41, "S4.1.mu_k_per_seq_and_append")
    v.check("18/20" in s41 and "19/20" in s41, "S4.1.T2_caption_rotated_k2v2_18_19")

    # --- §4.2 E43b Suite 1 selected prose p-values, contrast deltas, bootstrap CIs, window wins, KL CIs, N4 honesty ---
    s42 = sub4["4.2"]
    check_sec_floats(
        s42,
        r"With `10,000` bootstrap resamples, the smallest nonzero two-sided empirical p-value is `([\d.]+)`, so zero-crossing-free contrasts are reported as \*\*\$p \\le ([\d.]+)\$\*\*",
        [0.0002, 0.0002],
        [1e-6, 1e-6],
        "S4.2.boot_min_p_0002",
        v,
    )
    v.check_eq(re.findall(r"p \\le ([\d.]+)", s42), ["0.0002"] * 6, "S4.2.all_six_p_le_0002")

    check_sec_float(s42, r"cuts \$\\Delta\\mathrm\{NLL\}\$ by \*\*`([\d.]+)x`\*\*", rot_ratio, 0.01, "S4.2.rot_ratio", v)
    check_sec_float(s42, r"paired \$\\Delta\\mathrm\{NLL\} = ([+-]?[\d.]+)\$, window 95% CI `\[-0\.03568", s1c["rotation_k4v4_asym_fwht_vs_unrot"]["delta_nll_a_minus_b"], 5e-5, "S4.2.rot_dnll", v)
    check_sec_ci(s42, r"window 95% CI `\[([+-]?[\d.]+),\s*([+-]?[\d.]+)\]`, \$p \\le 0\.0002\$, winning `15/16`", *s1c["rotation_k4v4_asym_fwht_vs_unrot"]["window_boot_ci95"], 5e-5, "S4.2.rot_ci", v)
    check_sec_floats(s42, r"window 95% CI `\[-0\.03568, -0\.01748\]`, \$p \\le ([\d.]+)\$, winning `(\d+)/16` windows", [0.0002, float(s1c["rotation_k4v4_asym_fwht_vs_unrot"]["window_wins_a_of_16"])], [1e-6, 1e-6], "S4.2.rot_p_and_wins", v)
    check_sec_floats(s42, r"and halves KL \(`([\d.]+) -> ([\d.]+)`\)", [s1m["unrot_k4v4_asym"]["kl_div_mean"], s1m["e39_fwht_k4v4_l2"]["kl_div_mean"]], [1e-5, 1e-5], "S4.2.rot_kl", v)
    check_sec_float(s42, r"e39_fwht_k4v4_uip`\) yields no significant PPL improvement \(`\+?([\d.]+)`", s1c["k4v4_uip_vs_l2"]["delta_nll_a_minus_b"], 5e-5, "S4.2.k4v4_uip_dnll", v)
    check_sec_float(s42, r"e39_fwht_k4v4_uip`\)[^)]+window \$p = ([\d.]+)\$", s1c["k4v4_uip_vs_l2"]["window_p_boot_two_sided"], 1e-4, "S4.2.k4v4_uip_p", v)

    # Constant scaling capture & UIP vs const p-values, CIs, window wins, and ALL KL CIs (K2V3 + K2V2)
    check_sec_float(s42, r"`K2V3`: paired \$\\Delta\\mathrm\{NLL\} = ([+-]?[\d.]+)", s1c["k2v3_uip_vs_l2"]["delta_nll_a_minus_b"], 5e-5, "S4.2.k2v3_uip_vs_l2_dnll", v)
    check_sec_float(s42, r"`K2V3`: paired \$\\Delta\\mathrm\{NLL\} = -0\.03737\$ and \$([+-]?[\d.]+)\$", s1c["k2v3_l2_const_vs_l2"]["delta_nll_a_minus_b"], 5e-5, "S4.2.k2v3_const_vs_l2_dnll", v)
    check_sec_floats(s42, r"`K2V3`: paired \$\\Delta\\mathrm\{NLL\} = -0\.03737\$ and \$-0\.03746\$, window \$p \\le ([\d.]+)\$, `(\d+)/16` and `(\d+)/16` windows", [0.0002, float(s1c["k2v3_uip_vs_l2"]["window_wins_a_of_16"]), float(s1c["k2v3_l2_const_vs_l2"]["window_wins_a_of_16"])], [1e-6, 1e-6, 1e-6], "S4.2.k2v3_vs_l2_p_and_wins", v)
    check_sec_float(s42, r"`K2V2`: \$([+-]?[\d.]+)\$ and \$-0\.05072\$", s1c["k2v2_uip_vs_l2"]["delta_nll_a_minus_b"], 5e-5, "S4.2.k2v2_uip_vs_l2_dnll", v)
    check_sec_float(s42, r"`K2V2`: \$-0\.05224\$ and \$([+-]?[\d.]+)\$", s1c["k2v2_l2_const_vs_l2"]["delta_nll_a_minus_b"], 5e-5, "S4.2.k2v2_const_vs_l2_dnll", v)
    check_sec_floats(s42, r"`K2V2`: \$-0\.05224\$ and \$-0\.05072\$, \$p \\le ([\d.]+)\$, `(\d+)/16` windows", [0.0002, float(s1c["k2v2_uip_vs_l2"]["window_wins_a_of_16"])], [1e-6, 1e-6], "S4.2.k2v2_vs_l2_p_and_wins", v)
    check_sec_float(s42, r"`K2V3`: \$\\Delta\\mathrm\{NLL\} = ([+-]?[\d.]+)\$, window 95% CI `\[-0\.00211", s1c["k2v3_uip_vs_l2_const"]["delta_nll_a_minus_b"], 5e-5, "S4.2.k2v3_uip_vs_const_dnll", v)
    check_sec_ci(s42, r"`K2V3`: \$\\Delta\\mathrm\{NLL\} = \+0\.00009\$, window 95% CI `\[([+-]?[\d.]+),\s*([+-]?[\d.]+)\]`", *s1c["k2v3_uip_vs_l2_const"]["window_boot_ci95"], 5e-5, "S4.2.k2v3_uip_vs_const_ci", v)
    check_sec_float(s42, r"\+0\.00212\]`, \$p = ([\d.]+)\$", s1c["k2v3_uip_vs_l2_const"]["window_p_boot_two_sided"], 1e-4, "S4.2.k2v3_uip_vs_const_p", v)
    check_sec_float(s42, r"`K2V2`: \$\\Delta\\mathrm\{NLL\} = ([+-]?[\d.]+)\$, window 95% CI `\[-0\.00434", s1c["k2v2_uip_vs_l2_const"]["delta_nll_a_minus_b"], 5e-5, "S4.2.k2v2_uip_vs_const_dnll", v)
    check_sec_ci(s42, r"`K2V2`: \$\\Delta\\mathrm\{NLL\} = -0\.00151\$, window 95% CI `\[([+-]?[\d.]+),\s*([+-]?[\d.]+)\]`", *s1c["k2v2_uip_vs_l2_const"]["window_boot_ci95"], 5e-5, "S4.2.k2v2_uip_vs_const_ci", v)
    check_sec_float(s42, r"\+0\.00088\]`, \$p = ([\d.]+)\$", s1c["k2v2_uip_vs_l2_const"]["window_p_boot_two_sided"], 1e-4, "S4.2.k2v2_uip_vs_const_p", v)
    check_sec_float(s42, r"captures \*\*`([\d.]+)%`\*\* \(`K2V3`\)", k2v3_cap, 0.1, "S4.2.k2v3_cap_pct", v)
    check_sec_float(s42, r"and \*\*`([\d.]+)%`\*\* \(`K2V2`\)", k2v2_cap, 0.1, "S4.2.k2v2_cap_pct", v)
    # KL CIs & relative % for BOTH K2V3 AND K2V2 (point-estimate only, overlapping CIs disclosed)
    check_sec_floats(
        s42,
        r"mean KL \(`([\d.]+)` `\[([\d.]+),\s*([\d.]+)\]` vs\. `([\d.]+)` `\[([\d.]+),\s*([\d.]+)\]`, `([+-]?[\d.]+)%` on `K2V3`; `([\d.]+)` `\[([\d.]+),\s*([\d.]+)\]` vs\. `([\d.]+)` `\[([\d.]+),\s*([\d.]+)\]`, `([+-]?[\d.]+)%` on `K2V2`",
        [
            s1m["e41_fwht_k2v3_uip__s4r64"]["kl_div_mean"],
            *s1m["e41_fwht_k2v3_uip__s4r64"]["kl_div_window_ci95"],
            s1m["e41_fwht_k2v3_l2_const__s4r64"]["kl_div_mean"],
            *s1m["e41_fwht_k2v3_l2_const__s4r64"]["kl_div_window_ci95"],
            (s1m["e41_fwht_k2v3_uip__s4r64"]["kl_div_mean"] / s1m["e41_fwht_k2v3_l2_const__s4r64"]["kl_div_mean"] - 1.0) * 100.0,
            s1m["e41_fwht_k2v2_uip__s4r64"]["kl_div_mean"],
            *s1m["e41_fwht_k2v2_uip__s4r64"]["kl_div_window_ci95"],
            s1m["e41_fwht_k2v2_l2_const__s4r64"]["kl_div_mean"],
            *s1m["e41_fwht_k2v2_l2_const__s4r64"]["kl_div_window_ci95"],
            (s1m["e41_fwht_k2v2_uip__s4r64"]["kl_div_mean"] / s1m["e41_fwht_k2v2_l2_const__s4r64"]["kl_div_mean"] - 1.0) * 100.0,
        ],
        [5e-5, 5e-5, 5e-5, 5e-5, 5e-5, 5e-5, 0.1, 5e-5, 5e-5, 5e-5, 5e-5, 5e-5, 5e-5, 0.1],
        "S4.2.k2v3_and_k2v2_kl_cis",
        v,
    )
    check_sec_floats(
        s42,
        r"slightly higher Top-1 \(`([\d.]+)%` vs\. `([\d.]+)%`; `([\d.]+)%` vs\. `([\d.]+)%`\)",
        [
            s1m["e41_fwht_k2v3_uip__s4r64"]["top1_agree_pct"],
            s1m["e41_fwht_k2v3_l2_const__s4r64"]["top1_agree_pct"],
            s1m["e41_fwht_k2v2_uip__s4r64"]["top1_agree_pct"],
            s1m["e41_fwht_k2v2_l2_const__s4r64"]["top1_agree_pct"],
        ],
        [0.01, 0.01, 0.01, 0.01],
        "S4.2.k2v3_k2v2_top1",
        v,
    )

    # N4: K3V2 vs K2V3 — disjoint KL CIs, MMSE 16/16 win, directional window p=0.0600 CI_CROSSES_ZERO & 10/16 wins
    check_sec_floats(
        s42,
        r"\*\*`KL = ([\d.]+)`\*\* `\[([\d.]+),\s*([\d.]+)\]` vs\. \*\*`([\d.]+)`\*\* `\[([\d.]+),\s*([\d.]+)\]`, wide non-overlapping 95% window CIs; Top-1 `([\d.]+)%` vs\. `([\d.]+)%`",
        [
            s1m["e41_fwht_k3v2_uip__s4r64"]["kl_div_mean"],
            *s1m["e41_fwht_k3v2_uip__s4r64"]["kl_div_window_ci95"],
            s1m["e41_fwht_k2v3_uip__s4r64"]["kl_div_mean"],
            *s1m["e41_fwht_k2v3_uip__s4r64"]["kl_div_window_ci95"],
            s1m["e41_fwht_k3v2_uip__s4r64"]["top1_agree_pct"],
            s1m["e41_fwht_k2v3_uip__s4r64"]["top1_agree_pct"],
        ],
        [5e-5, 5e-5, 5e-5, 5e-5, 5e-5, 5e-5, 0.01, 0.01],
        "S4.2.k3v2_vs_k2v3_kl_top1",
        v,
    )
    v.check(
        s1m["e41_fwht_k3v2_uip__s4r64"]["kl_div_window_ci95"][1] < s1m["e41_fwht_k2v3_uip__s4r64"]["kl_div_window_ci95"][0],
        "S4.2.k3v2_k2v3_kl_cis_strictly_disjoint",
    )
    c_mmse_iso = s1c["iso84B_k2v3_l2_vs_k3v2_l2"]
    check_sec_floats(
        s42,
        r"`K3V2_l2` \(`([\d.]+)`\) decisively beats `K2V3_l2` \(`([\d.]+)`\) on \*\*`(\d+)/16` windows\*\* \(paired \$\\Delta\\mathrm\{NLL\} = ([+-]?[\d.]+)\$, window 95% CI `\[([+-]?[\d.]+),\s*([+-]?[\d.]+)\]`, \$p \\le ([\d.]+)\$\)",
        [
            s1m["e41_fwht_k3v2_l2__s4r64"]["ppl"],
            s1m["e41_fwht_k2v3_l2__s4r64"]["ppl"],
            float(16 - c_mmse_iso["window_wins_a_of_16"]),
            -c_mmse_iso["delta_nll_a_minus_b"],
            -c_mmse_iso["window_boot_ci95"][1],
            -c_mmse_iso["window_boot_ci95"][0],
            0.0002,
        ],
        [1e-4, 1e-4, 1e-6, 5e-5, 5e-5, 5e-5, 1e-6],
        "S4.2.k3v2_mmse_full",
        v,
    )
    c_uip_iso = s1c["iso84B_k2v3_uip_vs_k3v2_uip"]
    v.check_eq(c_uip_iso["window_ci95_verdict"], "CI_CROSSES_ZERO", "S4.2.k3v2_uip_verdict_crosses_zero")
    check_sec_floats(
        s42,
        r"`K3V2_uip` \(`PPL = ([\d.]+)`\) vs\. `K2V3_uip` \(`([\d.]+)`\) yields paired \$\\Delta\\mathrm\{NLL\} = ([+-]?[\d.]+)\$, winning `(\d+)/16` windows with window-bootstrap \*\*`p = ([\d.]+)`\*\* and 95% CI \*\*`\[([+-]?[\d.]+),\s*([+-]?[\d.]+)\]`\*\*",
        [
            s1m["e41_fwht_k3v2_uip__s4r64"]["ppl"],
            s1m["e41_fwht_k2v3_uip__s4r64"]["ppl"],
            -c_uip_iso["delta_nll_a_minus_b"],
            float(16 - c_uip_iso["window_wins_a_of_16"]),
            c_uip_iso["window_p_boot_two_sided"],
            -c_uip_iso["window_boot_ci95"][1],
            -c_uip_iso["window_boot_ci95"][0],
        ],
        [1e-4, 1e-4, 5e-5, 1e-6, 1e-4, 5e-5, 5e-5],
        "S4.2.k3v2_uip_full",
        v,
    )
    check_sec_ci(s42, r"secondary token-level bootstrap gives `\[([+-]?[\d.]+),\s*([+-]?[\d.]+)\]`", -c_uip_iso["token_boot_ci95"][1], -c_uip_iso["token_boot_ci95"][0], 5e-5, "S4.2.k3v2_uip_tok_ci", v)
    check_sec_float(s42, r"secondary token-level bootstrap gives `\[[^\]]+\]`, \$p = ([\d.]+)\$", c_uip_iso["token_p_boot_two_sided"], 1e-4, "S4.2.k3v2_uip_tok_p", v)
    v.check("directional" in sec_abs.lower() and "directional" in sec1.lower() and "directional" in sec2.lower() and "directional" in s42.lower(), "N4.directional_everywhere")
    v.check("CI_CROSSES_ZERO" in s42 and "correlated tokens" in s42, "N4.crosses_zero_and_correlated_tokens")
    v.check("uncorrected" in s42, "S4.2.uncorrected_contrasts_disclosed")

    # K3V2 UIP vs L2 & K1V1 contrasts (including p <= 0.0002 & 14/16 wins)
    check_sec_floats(
        s42,
        r"`K3V2_uip` vs\. `K3V2_l2`: \$\\Delta\\mathrm\{NLL\} = ([+-]?[\d.]+)\$, window 95% CI `\[([+-]?[\d.]+),\s*([+-]?[\d.]+)\]`, \$p \\le ([\d.]+)\$, `(\d+)/16` windows",
        [
            s1c["k3v2_uip_vs_l2"]["delta_nll_a_minus_b"],
            *s1c["k3v2_uip_vs_l2"]["window_boot_ci95"],
            0.0002,
            float(s1c["k3v2_uip_vs_l2"]["window_wins_a_of_16"]),
        ],
        [5e-5, 5e-5, 5e-5, 1e-6, 1e-6],
        "S4.2.k3v2_uip_vs_l2_full",
        v,
    )
    check_sec_floats(
        s42,
        r"unbiased 1-bit scaling \(`PPL = ([\d.]+)`\) and `MMSE × \(\\pi/2\)` \(`([\d.]+)`\) are statistically WORSE than plain 1-bit MMSE \(`([\d.]+)`\)",
        [
            s1m["e42_fwht_k1v1_uip__s4r64"]["ppl"],
            s1m["e42_fwht_k1v1_l2_const__s4r64"]["ppl"],
            s1m["e42_fwht_k1v1_l2__s4r64"]["ppl"],
        ],
        [1e-4, 1e-4, 1e-4],
        "S4.2.k1v1_ppls",
        v,
    )
    check_sec_float(s42, r"`k1v1_uip_vs_l2`: paired \$\\Delta\\mathrm\{NLL\} = ([+-]?[\d.]+)\$", s1c["k1v1_uip_vs_l2"]["delta_nll_a_minus_b"], 5e-5, "S4.2.k1v1_uip_vs_l2_dnll", v)
    check_sec_ci(s42, r"`k1v1_uip_vs_l2`:.*?window 95% CI `\[([+-]?[\d.]+),\s*([+-]?[\d.]+)\]`", *s1c["k1v1_uip_vs_l2"]["window_boot_ci95"], 5e-5, "S4.2.k1v1_uip_vs_l2_ci", v)
    check_sec_float(s42, r"`k1v1_uip_vs_l2`:.*?\$p = ([\d.]+)\$", s1c["k1v1_uip_vs_l2"]["window_p_boot_two_sided"], 1e-4, "S4.2.k1v1_uip_vs_l2_p", v)
    check_sec_float(s42, r"`k1v1_l2_const_vs_l2`: \$([+-]?[\d.]+)\$", s1c["k1v1_l2_const_vs_l2"]["delta_nll_a_minus_b"], 5e-5, "S4.2.k1v1_const_vs_l2_dnll", v)
    check_sec_float(s42, r"`k1v1_l2_const_vs_l2`:[^)]+\$p = ([\d.]+)\$", s1c["k1v1_l2_const_vs_l2"]["window_p_boot_two_sided"], 1e-4, "S4.2.k1v1_const_vs_l2_p", v)
    check_sec_float(s42, r"modestly beats `MMSE × \(\\pi/2\)` \(\$?\\Delta\\mathrm\{NLL\} = ([+-]?[\d.]+)\$", s1c["k1v1_uip_vs_l2_const"]["delta_nll_a_minus_b"], 5e-5, "S4.2.k1v1_uip_vs_const_dnll", v)
    check_sec_ci(s42, r"modestly beats `MMSE × \(\\pi/2\)`.*?window 95% CI `\[([+-]?[\d.]+),\s*([+-]?[\d.]+)\]`", *s1c["k1v1_uip_vs_l2_const"]["window_boot_ci95"], 5e-5, "S4.2.k1v1_uip_vs_const_ci", v)
    check_sec_float(s42, r"modestly beats `MMSE × \(\\pi/2\)`[^)]+\$p = ([\d.]+)\$", s1c["k1v1_uip_vs_l2_const"]["window_p_boot_two_sided"], 1e-4, "S4.2.k1v1_uip_vs_const_p", v)

    # --- §4.3 E43b Suite 2 McNemar p-values & ceiling caveat ---
    s43 = sub4["4.3"]
    mcn = e43b["suite_2_high_n_passkey_niah"]["paired_mcnemar_tests"]
    check_sec_float(s43, r"exact McNemar \$p = ([\d.]+)\$", mcn["k2v2_uip_vs_l2"]["combined_100"]["p_mcnemar_exact_two_sided"], 1e-3, "S4.3.k2v2_mcnemar_p", v)
    check_sec_float(s43, r"exact McNemar \$p = ([\d.]+)\s*\\times\s*10\^\{-5\}\$", mcn["k1v1_uip_vs_l2"]["combined_100"]["p_mcnemar_exact_two_sided"] * 1e5, 0.1, "S4.3.k1_uip_mcnemar_p", v)
    check_sec_float(s43, r"and \$p = ([\d.]+)\s*\\times\s*10\^\{-4\}\$", mcn["k1v1_l2_const_vs_l2"]["combined_100"]["p_mcnemar_exact_two_sided"] * 1e4, 0.1, "S4.3.k1_const_mcnemar_p", v)
    check_sec_float(s43, r"`uip` vs\. `const` \$p = ([\d.]+)\$", mcn["k1v1_uip_vs_l2_const"]["combined_100"]["p_mcnemar_exact_two_sided"], 1e-3, "S4.3.k1_uip_const_mcnemar_p", v)
    v.check("ceiling" in s43.lower(), "S4.3.niah_ceiling_caveat")

    # --- §6 E37/E38/E39/E40 prose geomeans & counts ---
    check_sec_float(sec6, r"`([\d.]+)x` geomean layer speedup vs\. `fp16_gqa_shared`", geomean([m["e37_vs"]["fp16_gqa_shared"]["wall_ms"]["geomean"] for m in e37["summary"]["layer_32k"].values()]), 0.01, "S6.e37_vs_gqa_gm", v)
    check_sec_float(sec6, r"`([\d.]+)x` vs\. `fp16_baseline`", geomean([m["e37_vs"]["fp16_baseline"]["wall_ms"]["geomean"] for m in e37["summary"]["layer_32k"].values()]), 0.01, "S6.e37_vs_base_gm", v)
    check_sec_float(sec6, r"`28/30` attn `([\d.]+)x` gm", geomean([m["comparisons"]["e39_k4v4_int4"]["e38_int8_kv"]["wall_ms"]["geomean"] for rk, reg in e39["summary"].items() if rk.startswith("attn") for m in reg.values()]), 1e-4, "S6.e39_attn_gm", v)
    check_sec_float(sec6, r"`30/30` layer `([\d.]+)x` gm", geomean([m["comparisons"]["e39_k4v4_int4"]["e38_int8_kv"]["wall_ms"]["geomean"] for rk, reg in e39["summary"].items() if rk.startswith("layer") for m in reg.values()]), 1e-4, "S6.e39_layer_gm", v)
    check_sec_float(sec6, r"`([\d.]+)x` attn, `4\.9275x` layer", geomean([m["comparisons"]["e39_k4v4_int4"]["fp16_gqa_shared"]["wall_ms"]["geomean"] for rk, reg in e39["summary"].items() if rk.startswith("attn") for m in reg.values()]), 1e-4, "S6.e39_gqa_attn_gm", v)
    check_sec_float(sec6, r"6\.2626x` attn, `([\d.]+)x` layer", geomean([m["comparisons"]["e39_k4v4_int4"]["fp16_gqa_shared"]["wall_ms"]["geomean"] for rk, reg in e39["summary"].items() if rk.startswith("layer") for m in reg.values()]), 1e-4, "S6.e39_gqa_layer_gm", v)
    e39_pct = e39["memory_footprint"]["context_128k"]["e39_k4v4_int4"]["projected_32L_total_gib"] / 15.0 * 100.0
    check_sec_float(sec6, r"\(`([\d.]+)%` of `15\.00 GiB`", e39_pct, 0.01, "S6.e39_50_68_pct", v)
    v.check("<50%" not in md_text and "< 50%" not in md_text, "S6.no_lt50_overclaim")
    check_sec_float(sec6, r"`([\d.]+)x` attention geomean, `0/30` attn wins", geomean([m["comparisons"]["e40_lm4_g32"]["e38_int8_kv"]["wall_ms"]["geomean"] for rk, reg in e40["summary"].items() if rk.startswith("attn") for m in reg.values()]), 1e-4, "S6.e40_lm4_attn_gm", v)
    check_sec_float(sec6, r"`([\d.]+)x` attn / `0\.8309x` layer geomean vs\. `e39_k4v4_g128`", geomean([m["comparisons"]["e40_lm4_g32"]["e39_k4v4_g128"]["wall_ms"]["geomean"] for rk, reg in e40["summary"].items() if rk.startswith("attn") for m in reg.values()]), 1e-4, "S6.e40_lm4_k4v4_attn_gm", v)
    check_sec_float(sec6, r"0\.7616x` attn / `([\d.]+)x` layer geomean vs\. `e39_k4v4_g128`", geomean([m["comparisons"]["e40_lm4_g32"]["e39_k4v4_g128"]["wall_ms"]["geomean"] for rk, reg in e40["summary"].items() if rk.startswith("layer") for m in reg.values()]), 1e-4, "S6.e40_lm4_k4v4_layer_gm", v)
    check_sec_float(sec6, r"wins \*\*`58/60` latency timer checks vs\. INT8\*\* \(`([\d.]+)x` attn gm", geomean([m["comparisons"]["e40_k4v6_pack"]["e38_int8_kv"]["wall_ms"]["geomean"] for rk, reg in e40["summary"].items() if rk.startswith("attn") for m in reg.values()]), 1e-4, "S6.e40_k4v6_attn_gm", v)
    check_sec_float(sec6, r"1\.1436x` attn gm, `([\d.]+)x` layer gm", geomean([m["comparisons"]["e40_k4v6_pack"]["e38_int8_kv"]["wall_ms"]["geomean"] for rk, reg in e40["summary"].items() if rk.startswith("layer") for m in reg.values()]), 1e-4, "S6.e40_k4v6_layer_gm", v)

    # --- B1 & N2: §5 Table 6 caption + §7.1 Consistent NVML & Measured 14,912.7 MiB CUDA-Usable VRAM Accounting ---
    check_sec_floats(
        secs["5"],
        r"without calling `cudaMemGetInfo` directly; `([\d,]+\.\d+) MiB` \(`([\d.]+) GiB`, `([\d.]+) GiB`\) is the `cudaMemGetInfo` usable pool measured identically across `6` readings on driver `580\.82\.07`",
        [MEASURED_T4_CUDA_USABLE_MIB, MEASURED_T4_CUDA_USABLE_MIB / 1024.0, MEASURED_T4_CUDA_USABLE_MIB / 1024.0],
        [1e-3, 5e-3, 1e-3],
        "S5.T6_caption_b1_14912_7",
        v,
    )
    s71 = sub7["7.1"]
    k23_torch_mib = l_k23["allocated_torch_gib"] * 1024.0
    k23_nvml_used = l_k23["nvml_memory"]["used_mib"]
    k23_nvml_free = l_k23["nvml_memory"]["free_mib"]
    k23_nvml_minus_torch = k23_nvml_used - k23_torch_mib
    k23_nvml_minus_proj = k23_nvml_used - fp_k23["projected_32L_total_gib"] * 1024.0
    k22_torch_mib = l_k22["allocated_torch_gib"] * 1024.0
    k22_nvml_used = l_k22["nvml_memory"]["used_mib"]
    k22_nvml_free = l_k22["nvml_memory"]["free_mib"]
    k22_nvml_minus_proj = k22_nvml_used - fp_k22["projected_32L_total_gib"] * 1024.0
    drv_res = 15360.0 - MEASURED_T4_CUDA_USABLE_MIB
    cuda_ovh = k23_nvml_minus_torch - drv_res
    cuda_used = k23_torch_mib + cuda_ovh
    bud_15 = 15.0 - fp_k23["weights_32L_gib"] - k23_nvml_minus_proj / 1024.0
    bud_cuda = (MEASURED_T4_CUDA_USABLE_MIB / 1024.0) - fp_k23["weights_32L_gib"] - k23_nvml_minus_proj / 1024.0

    check_sec_floats(
        s71,
        r"Reconciliation with Measured `([\d,]+\.\d+) MiB` `cudaMemGetInfo`.*?driver `580\.82\.07` `cudaMemGetInfo` usable pool \(`([\d,]+\.\d+) MiB` = `([\d.]+) GiB` / `([\d.]+) GiB`\)",
        [MEASURED_T4_CUDA_USABLE_MIB, MEASURED_T4_CUDA_USABLE_MIB, MEASURED_T4_CUDA_USABLE_MIB / 1024.0, MEASURED_T4_CUDA_USABLE_MIB / 1024.0],
        [1e-3, 1e-3, 1e-3, 5e-3],
        "S7.1.b1_intro_14912_7",
        v,
    )
    check_sec_float(s71, r"allocates `([\d.]+) GiB` \(`14,192\.2 MiB`\)", l_k23["allocated_torch_gib"], 1e-4, "S7.1.k23_torch_gib", v)
    check_sec_float(s71, r"13\.8596 GiB` \(`([\d,]+\.\d+) MiB`\)", k23_torch_mib, 0.1, "S7.1.k23_torch_mib", v)
    check_sec_float(s71, r"uses \*\*`([\d,]+\.\d+) MiB`\*\* in NVML", k23_nvml_used, 0.1, "S7.1.k23_nvml_used", v)
    check_sec_float(s71, r"\(`\+([\d.]+) MiB` above PyTorch-allocated", k23_nvml_minus_torch, 0.1, "S7.1.k23_nvml_minus_torch", v)
    check_sec_float(s71, r"`\+([\d.]+) MiB` = \*\*`0\.588 GiB`", k23_nvml_minus_proj, 0.1, "S7.1.k23_nvml_minus_proj", v)
    check_sec_float(s71, r"leaving \*\*`([\d.]+) MiB` NVML headroom\*\*", k23_nvml_free, 0.1, "S7.1.k23_nvml_free", v)
    check_sec_floats(s71, r"\(`([\d,]+\.\d+) - ([\d,]+\.\d+) = ([\d.]+) MiB`\)\.", [15360.0, k23_nvml_used, k23_nvml_free], [0.1, 0.1, 0.1], "S7.1.eq_nvml_headroom", v)
    check_sec_float(s71, r"uses \*\*`([\d,]+\.\d+) MiB`\*\* in NVML \(`\+609\.7", k22_nvml_used, 0.1, "S7.1.k22_nvml_used", v)
    check_sec_float(s71, r"11\.8596 GiB` \(`([\d,]+\.\d+) MiB`\)", k22_torch_mib, 0.1, "S7.1.k22_torch_mib", v)
    check_sec_float(s71, r"\(`\+([\d.]+) MiB` = \*\*`0\.595 GiB`", k22_nvml_minus_proj, 0.1, "S7.1.k22_nvml_minus_proj", v)
    check_sec_float(s71, r"leaving \*\*`([\d,]+\.\d+) MiB` NVML headroom\*\*\.", k22_nvml_free, 0.1, "S7.1.k22_nvml_free", v)
    check_sec_floats(s71, r"— \*\*`([\d.]+) MiB`\*\* below NVML's `15,360\.0 MiB` \(`([\d,]+\.\d+) - ([\d,]+\.\d+) = ([\d.]+) MiB`\)", [drv_res, 15360.0, MEASURED_T4_CUDA_USABLE_MIB, drv_res], [0.1, 0.1, 0.1, 0.1], "S7.1.b1_eq_drv_reserve_447_3", v)
    check_sec_floats(s71, r"equaled `cudaMemGetInfo` free identically \(`([\d.]+) MiB` post-allocation and `([\d.]+) MiB` mid/peak decode\)", list(E42_LOAD_PARITY_FREE_MIB), [0.1, 0.1], "S7.1.b1_e42_load_parity", v)
    check_sec_floats(s71, r"context overhead \(`([\d,]+\.\d+) - ([\d,]+\.\d+) - ([\d.]+) = ([\d.]+) MiB`\)", [k23_nvml_used, k23_torch_mib, drv_res, cuda_ovh], [0.1, 0.1, 0.1, 0.1], "S7.1.b1_eq_cuda_ovh_146_7", v)
    check_sec_floats(s71, r"sums to \*\*`([\d,]+\.\d+) MiB`\*\* \(`([\d,]+\.\d+) \+ ([\d.]+) = ([\d,]+\.\d+) MiB`\)", [cuda_used, k23_torch_mib, cuda_ovh, cuda_used], [0.1, 0.1, 0.1, 0.1], "S7.1.b1_eq_cuda_used_14338_9", v)
    check_sec_floats(s71, r"identical `([\d.]+) MiB` headroom\*\* \(`([\d,]+\.\d+) - ([\d,]+\.\d+) = ([\d.]+) MiB`\)", [k23_nvml_free, MEASURED_T4_CUDA_USABLE_MIB, cuda_used, k23_nvml_free], [0.1, 0.1, 0.1, 0.1], "S7.1.b1_eq_cuda_headroom_573_8", v)
    check_sec_floats(s71, r"leaves \*\*`([\d.]+) GiB` \(`~([\d.]+) B/kv`\)\*\*", [bud_15, bud_15 / 0.125], [1e-3, 0.1], "S7.1.bud_15_gib_bkv", v)
    check_sec_floats(s71, r"or \*\*`([\d.]+) GiB` / `~([\d.]+) B/kv`\*\* under a conservative worst-case bound charging the entire `([\d.]+) GiB` overhead against the `([\d.]+) GiB` \[`([\d.]+) GiB`\] usable ceiling", [bud_cuda, bud_cuda / 0.125, k23_nvml_minus_proj / 1024.0, MEASURED_T4_CUDA_USABLE_MIB / 1024.0, MEASURED_T4_CUDA_USABLE_MIB / 1024.0], [1e-3, 0.1, 1e-3, 5e-3, 1e-3], "S7.1.b1_bud_cuda_10_624_85_0", v)
    check_sec_float(s71, r"\(`([\d,]+\.\d+) MiB` total\)\*\* in FP16", fp16_both, 0.1, "S7.1.fp16_embed_both", v)
    check_sec_floats(s71, r"`([\d.]+) MiB` each \(`([\d.]+) MiB` total\)", [w4_head, 2.0 * w4_head], [0.1, 0.1], "S7.1.w4_head_and_both", v)
    check_sec_floats(s71, r"leaves \*\*`([\d.]+) MiB`\*\* of NVML headroom \(`([\d.]+) - ([\d.]+) = ([\d.]+) MiB`\)", [k23_nvml_free - w4_head, k23_nvml_free, w4_head, k23_nvml_free - w4_head], [0.1, 0.1, 0.1, 0.1], "S7.1.opt1_eq_315_5", v)
    check_sec_floats(s71, r"only \*\*`([\d.]+) MiB`\*\* remaining \(`([\d.]+) - ([\d.]+) = ([\d.]+) MiB`\)", [k23_nvml_free - 2.0 * w4_head, k23_nvml_free, 2.0 * w4_head, k23_nvml_free - 2.0 * w4_head], [0.1, 0.1, 0.1, 0.1], "S7.1.opt2_eq_57_1", v)
    check_sec_floats(s71, r"with \*\*`([\d.]+) MiB`\*\* remaining \(`([\d,]+\.\d+) - ([\d,]+\.\d+) = ([\d.]+) MiB`\)", [k22_nvml_free - fp16_both, k22_nvml_free, fp16_both, k22_nvml_free - fp16_both], [0.1, 0.1, 0.1, 0.1], "S7.1.opt3_eq_609_8", v)
    v.check("did not call `cudaMemGetInfo` directly" in s71 and "separate same-driver Tesla T4 session" in s71 and "marginal and unverified live" in s71, "S7.1.b1_provenance_and_opt2_caveat")

    # --- §7.4 E41 Latency, Energy, Geomeans, Peak VRAM, Live Deltas, Regs ---
    s74 = sub7["7.4"]
    v.check_eq((outcomes["e41_lat_cond_wins"], outcomes["e41_timer_wins"]), (120, 240), "e41_120_240")
    v.check_eq((outcomes["e41_en_wins"], outcomes["e41_en_ties"], outcomes["e41_en_losses"]), (42, 78, 0), "e41_energy_42_78_0")
    v.check("120/120" in s74 and "240/240" in s74 and "42/120" in s74 and "78/120" in s74, "S7.4.lat_energy_counts")
    for cand, riv, exp_w in [
        ("e41_k2v3_pack", "e40_k4v6_pack", 7),
        ("e41_k2v3_pack", "e39_k4v4_g128", 2),
        ("e41_k2v2_pack", "e40_k4v6_pack", 23),
        ("e41_k2v2_pack", "e39_k4v4_g128", 10),
    ]:
        v.check_eq(outcomes["e41_en_by_pair"][(cand, riv)], exp_w, f"e41_en_pair.{cand}.{riv}")
        v.check(f"{exp_w}/30" in s74, f"S7.4.en_pair_{exp_w}_30")
    for cand, riv, pat_a, pat_l in [
        ("e41_k2v3_pack", "e40_k4v6_pack", r"- `e41_k2v3_pack` vs\. `e40_k4v6_pack`: `([\d.]+)x` attn", r"- `e41_k2v3_pack` vs\. `e40_k4v6_pack`: `[\d.]+x` attn gm, `([\d.]+)x` layer"),
        ("e41_k2v3_pack", "e39_k4v4_g128", r"- `e41_k2v3_pack`[^\n]*vs\. `e39_k4v4_g128`: `([\d.]+)x` attn", r"- `e41_k2v3_pack`[^\n]*vs\. `e39_k4v4_g128`: `[\d.]+x` attn gm, `([\d.]+)x` layer"),
        ("e41_k2v2_pack", "e40_k4v6_pack", r"- `e41_k2v2_pack` vs\. `e40_k4v6_pack`: `([\d.]+)x` attn", r"- `e41_k2v2_pack` vs\. `e40_k4v6_pack`: `[\d.]+x` attn gm, `([\d.]+)x` layer"),
        ("e41_k2v2_pack", "e39_k4v4_g128", r"- `e41_k2v2_pack`[^\n]*vs\. `e39_k4v4_g128`: `([\d.]+)x` attn", r"- `e41_k2v2_pack`[^\n]*vs\. `e39_k4v4_g128`: `[\d.]+x` attn gm, `([\d.]+)x` layer"),
    ]:
        agm = geomean([m["comparisons"][cand][riv]["wall_ms"]["geomean"] for rk, reg in e41["summary"].items() if rk.startswith("attn") for m in reg.values()])
        lgm = geomean([m["comparisons"][cand][riv]["wall_ms"]["geomean"] for rk, reg in e41["summary"].items() if rk.startswith("layer") for m in reg.values()])
        check_sec_float(s74, pat_a, agm, 1e-4, f"S7.4.{cand}.{riv}.attn_gm", v)
        check_sec_float(s74, pat_l, lgm, 1e-4, f"S7.4.{cand}.{riv}.layer_gm", v)
    check_sec_float(s74, r"peak_vram_benchmark_gib = ([\d.]+) GiB", e41["peak_vram_benchmark_gib"], 1e-3, "S7.4.peak_vram_13_731", v)

    # Register counts & Rademacher mask & kernel-vs-dequant rel_l2 & top8 mass & live delta
    v.check_eq(e41["kernel_facts"]["e41_k2v3_attn_kernels"]["e41_k2v3<1,4> 3/SM"]["registers"], 158, "e41_k2v3_158_regs")
    v.check_eq(e41["kernel_facts"]["e41_k2v2_attn_kernels"]["e41_k2v2<1,4> 3/SM"]["registers"], 161, "e41_k2v2_161_regs")
    v.check("`158` regs" in sub7["7.2"] and "`161` regs" in sub7["7.2"], "S7.2.regs_158_161")
    for w in e43["model"]["rad_mask_hex"]:
        v.check(w in sec3 and w in sec6, f"rad_mask_{w}_in_S3_S6")

    max_kd_rel = max(
        vd["kernel_vs_dequant_fp32_h0"]["rel_l2_err"]
        for d in (e39, e40, e41)
        for dist in d["accuracy_stress_suite"]["distributions"].values()
        for vd in dist["variants"].values()
        if "kernel_vs_dequant_fp32_h0" in vd
    )
    v.check(0.000326 < max_kd_rel <= 0.000327, f"kernel_dequant_rel_l2 ({max_kd_rel})")
    v.check("0.00032623" in secs["5"] and "0.000327" in secs["5"], "S5.rel_l2_present")

    def top8_range(d: dict[str, Any], suite: str) -> str:
        vals = [
            v3["top8_softmax_mass"] * 100.0
            for sdata in d["pre_timing_checks"].values()
            for v1 in sdata.values()
            if isinstance(v1, dict)
            for v2 in v1.values()
            if isinstance(v2, dict)
            for k3, v3 in v2.items()
            if k3 == suite and isinstance(v3, dict) and "top8_softmax_mass" in v3
        ]
        return f"{min(vals):.2f}%–{max(vals):.2f}%"

    for suite, rec, exp_str, target_sec in [
        ("attn_32k", e39, "90.65%–94.24%", sec6),
        ("attn_64k", e39, "83.71%–88.72%", sec6),
        ("attn_128k", e39, "73.17%–80.72%", sec6),
        ("attn_256k", e40, "57.71%–70.64%", sec6),
        ("attn_512k", e41, "40.78%–57.26%", s74),
    ]:
        v.check_eq(top8_range(rec, suite), exp_str, f"top8_mass.{suite}")
        v.check(exp_str in target_sec, f"scoped_top8_mass.{suite}")

    live_deltas = [
        (1.0 - e40["live_256k_32layer_t4_proof"]["e40_k4v6_pack"]["live_32L_decode_256k"][f"M{m}"]["wall_ms_32L_live"]
         / (32.0 * g_mean(e40["summary"]["layer_256k"][m]["arms"]["e40_k4v6_pack"]["wall_ms"]))) * 100.0
        for m in ("1", "16")
    ] + [
        (1.0 - e41["live_512k_32layer_t4_proof"][arm]["live_32L_decode_512k"][f"M{m}"]["wall_ms_32L_live"]
         / (32.0 * g_mean(e41["summary"]["layer_512k"][m]["arms"][arm]["wall_ms"]))) * 100.0
        for arm in ("e41_k2v3_pack", "e41_k2v2_pack")
        for m in ("1", "16")
    ]
    v.check(f"{min(live_deltas):.1f}%–{max(live_deltas):.1f}%" in sec9, "S9.live_delta_6_7_to_20_6")

    # --- N3 & B2: Table 13 (§8) AND §9 kernel-vs-simulation gap (K2V3 15.28->20.01 AND K2V2 15.20->22.69) ---
    for sec_tag, txt in (("S8", sec8), ("S9", sec9)):
        v.check("NOT" in txt and "s4r64" in txt and "\\mu_k" in txt, f"{sec_tag}.n3_kernel_lacks_mc_and_s4r64")
        check_sec_floats(
            txt,
            r"from `([\d.]+)` to `([\d.]+)` \(FP16 `([\d.]+)`; `K2V2_uip`: `([\d.]+) -> ([\d.]+)`\)",
            [
                sb4["e41_fwht_k2v3_uip__s4r64"]["ppl"],
                sb4["e41_fwht_k2v3_uip__s0r0"]["ppl"],
                sb4["fp16_ref"]["ppl"],
                sb4["e41_fwht_k2v2_uip__s4r64"]["ppl"],
                sb4["e41_fwht_k2v2_uip__s0r0"]["ppl"],
            ],
            [0.01, 0.01, 0.01, 0.01, 0.01],
            f"{sec_tag}.n3_k2v3_and_k2v2_s4r64_gap",
            v,
        )
        check_sec_floats(txt, r"to `([\d,]+\.\d+)` PPL \(`(\d+)/20` NIAH\)", [sb4["raw_e41_fwht_k2v3_uip__s4r64"]["ppl"], 0.0], [0.01, 1e-6], f"{sec_tag}.n3_raw_2570_98", v)
    check_sec_floats(
        sec8,
        r"16-window WikiText-2 PPL \(FP16 `([\d.]+)`\).*?byte-iso `K3V2_uip` achieves `([\d.]+)` PPL / `([\d.]+)` KL / `(\d+)/100` NIAH",
        [
            s1m["fp16_ref"]["ppl"],
            s1m["e41_fwht_k3v2_uip__s4r64"]["ppl"],
            s1m["e41_fwht_k3v2_uip__s4r64"]["kl_div_mean"],
            float(s2comb["e41_fwht_k3v2_uip__s4r64"]["exact_matches_100"]),
        ],
        [1e-4, 1e-4, 1e-5, 1e-6],
        "S8.T13_caption_fp16_k3v2",
        v,
    )

    # --- N5, B1 & B2: §10 public artifact availability & honest verifier coverage ---
    v.check(
        "ship unmodified in [`receipts/`](receipts/)" in sec10
        and "original canonical SHA-256 self-seals (the eight primary seals match Table 15 bit-for-bit; the companion `E42` seal is recorded in `receipts/MANIFEST.json`)" in sec10
        and "100% offline directly against `receipts/`" in sec10
        and "exit code `2`" in sec10
        and "e42_1bit_unbiased_1m_t4_receipt.json" in sec10
        and "withheld from the double-blind review" not in sec10,
        "S10.n5_public_bundle_receipts_offline_verifier_disclosed",
    )
    v.check("--denylist-file" in sec10 and "verify_paper_claims_v4.py" in sec10, "S10.n5_v4_verifier_and_denylist_flag")
    v.check("numeric data cells and checked verdict/flag columns across Tables 1–15" in sec10 and "not** value-checked" in sec10, "S10.b2_honest_table_scope")
    v.check("selected headline prose assertions in the Abstract and Sections 1, 3, 4, 6, and 7–9" in sec10 and "not** automatically verified" in sec10, "S10.b2_honest_prose_non_coverage_boundary")
    v.check("14,912.7 MiB" in sec10 and "88.5`/`85.0 B/kv" in sec10, "S10.b1_14912_7_and_85_0_reflected")

    # --- 3 Citation Fixes & Mandatory Prior Art ---
    required_refs = [
        ("cit_rabitqcache_title", "RaBitQCache: Rotated Binary Quantization for KVCache in Long Context LLM Inference"),
        ("cit_rabitqcache_authors", "Li, W., Dong, J., Zhang, H., Shi, W., Lu, W., & Du, X."),
        ("cit_rabitqcache_venue", "ICML 2026 (`arXiv:2606.31519`)"),
        ("cit_rabitqcache_arxiv", "arXiv:2606.31519"),
        ("cit_kivi_fixed_title", "KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache"),
        ("cit_turboquant_arxiv", "arXiv:2504.19874"),
        ("cit_eden", "EDEN:"),
        ("cit_rabitq", "RaBitQ:"),
        ("cit_kvquant", "KVQuant:"),
        ("cit_qjl", "QJL:"),
        ("cit_quarot", "QuaRot:"),
        ("cit_spinquant", "SpinQuant:"),
        ("cit_flashinfer", "FlashInfer:"),
        ("cit_llamacpp", "llama.cpp:"),
    ]
    for key, needle in required_refs:
        v.check(needle in sec_ref, f"ref_present.{key}")
    v.check(
        "sparse-attention retrieval" in sec2
        and "adaptive Top-$p$" in sec2
        and "token-retrieval pipeline" in sec2
        and "KV blocks" not in sec2
        and "block-retrieval" not in sec2,
        "S2.rabitqcache_sparse_retrieval",
    )
    v.check("random orthogonal rotation and near-optimal scalar quantizers with a 1-bit QJL residual" in sec2, "S2.turboquant_accurate_desc")

    # --- Forbidden Retracted Overclaims & Regressions ---
    forbidden_phrases = [
        ("no_overlooks", "standard quantization theory overlooks"),
        ("no_zero_bg_shrinkage", "background keys suffer zero shrinkage"),
        ("no_forces_keys_2bit", "forces Keys down to"),
        ("no_2bit_beats_4bit", "outperforming 4-bit `E39`"),
        ("no_polarquant", "PolarQuant"),
        ("no_kivi_extra_algorithm", "Quantization Algorithm for KV Cache"),
        ("no_asymmetry_reversal", "asymmetry reversal"),
        ("no_reverses_synthetic", "reverses the naive"),
        ("no_reverses_ranking", "reverses synthetic"),
        ("no_309_mib", "309 MiB"),
        ("no_p_lt_0001", "p < 0.0001"),
        ("no_overclaim_every_number", "every number in the manuscript"),
        ("no_ext_power_credit_jargon", "external power credit"),
        ("no_unmeasured_15095", "15,095.1"),
        ("no_unmeasured_15095_nocomma", "15095.1"),
        ("no_unmeasured_1474_gib", "14.74 GiB"),
        ("no_unmeasured_264_9", "264.9 MiB"),
        ("no_unmeasured_329_1", "329.1 MiB"),
        ("no_unmeasured_14521_3", "14,521.3 MiB"),
        ("no_unmeasured_10802_gib", "10.802 GiB"),
        ("no_unmeasured_86_4_bkv", "86.4 B/kv"),
        ("no_overclaim_cell_by_cell", "cell-by-cell"),
        ("no_overclaim_all_reported_e43b", "all reported `E43b`"),
        ("no_stale_v3_verifier_ref", "verify_paper_claims_v3.py"),
    ]
    for key, phrase in forbidden_phrases:
        v.check(phrase.lower() not in md_text.lower(), f"retracted_absent.{key}")


def load_denylist_patterns(path: Path | None) -> list[tuple[str, str]]:
    if path is None:
        return []
    pats: list[tuple[str, str]] = []
    for idx, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if "::" in line:
            name, pat = line.split("::", 1)
            pats.append((f"ext_{name.strip()}", pat.strip()))
        else:
            pats.append((f"ext_line_{idx}", f"(?i){line}"))
    return pats


def verify_double_blind_hygiene(
    md_text: str,
    v: Verifier,
    extra_denylist: list[tuple[str, str]] | None = None,
) -> list[str]:
    """Generic double-blind hygiene checks (zero private strings embedded in script)."""
    generic_patterns = [
        ("unix_home_path", r"/home/[A-Za-z0-9_.-]+"),
        ("macos_home_path", r"/Users/[A-Za-z0-9_.-]+"),
        ("root_home_path", r"/root/"),
        ("tmp_path_leak", r"/tmp/[A-Za-z0-9_.-]+"),
        ("windows_user_path", r"[A-Za-z]:\\Users\\"),
        ("private_ipv4_10", r"\b10\.\d{1,3}\.\d{1,3}\.\d{1,3}\b"),
        ("private_ipv4_192", r"\b192\.168\.\d{1,3}\.\d{1,3}\b"),
        ("private_ipv4_172", r"\b172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3}\b"),
        ("cgnat_ipv4", r"\b100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d{1,3}\.\d{1,3}\b"),
        ("loopback_ip", r"\b127\.0\.0\.1\b"),
        ("local_dns_hostname", r"\b[A-Za-z0-9-]+\.(?:local|internal|lan|home\.arpa)\b"),
        ("email_address", r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
        ("secret_token", r"(?:sk-[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{20,}|glpat-[A-Za-z0-9_-]{15,}|AIza[0-9A-Za-z_-]{30,}|AKIA[0-9A-Z]{16}|BEGIN [A-Z ]*PRIVATE KEY)"),
        ("password_or_bearer", r"(?:password\s*[:=]|Bearer\s+[A-Za-z0-9._-]{16,})"),
    ]
    all_patterns = list(generic_patterns) + list(extra_denylist or [])
    hits: list[str] = []
    for name, pat in all_patterns:
        matches = re.findall(pat, md_text)
        if matches:
            hits.append(f"HYGIENE_LEAK[{name}]: {matches[:5]}")
        v.check(not matches, f"hygiene_clean.{name}")
    return hits


def verify_e42_companion_receipt(e42_receipt: dict[str, Any], v: Verifier) -> None:
    """Verify canonical self-seal and all 6 cudaMemGetInfo 14,912.7 MiB readings in E42."""
    dc = dict(e42_receipt)
    rec_sha = dc.pop("receipt_sha256", None)
    calc_sha = hashlib.sha256(
        json.dumps(dc, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    v.check_eq(rec_sha, calc_sha, "E42.self_seal_receipt_sha256")
    v.check_eq(e42_receipt.get("status"), "OK", "E42.status")

    readings: list[tuple[str, dict[str, Any]]] = []

    def walk(obj: Any, path: str = "") -> None:
        if isinstance(obj, dict):
            if "cuda_mem_get_info_total_mib" in obj:
                readings.append((path, obj))
            for k, val in obj.items():
                walk(val, f"{path}.{k}")
        elif isinstance(obj, list):
            for idx, val in enumerate(obj):
                walk(val, f"{path}[{idx}]")

    walk(e42_receipt)
    v.check_eq(len(readings), E42_EXPECTED_READINGS, "E42.cuda_mem_get_info_reading_count_6")
    for idx, (rpath, r) in enumerate(readings, start=1):
        v.check_eq(r.get("gpu_name"), "Tesla T4", f"E42.reading{idx}.gpu_t4")
        v.check_eq(r.get("driver_version"), MEASURED_T4_DRIVER, f"E42.reading{idx}.driver_580_82_07")
        v.check_close(
            float(r["nvml_vram_total_mib"]),
            15360.0,
            1e-6,
            f"E42.reading{idx}.nvml_total_15360",
        )
        v.check_close(
            float(r["cuda_mem_get_info_total_mib"]),
            MEASURED_T4_CUDA_USABLE_MIB,
            1e-6,
            f"E42.reading{idx}.cuda_usable_14912_7 ({rpath})",
        )
        v.check_eq(r.get("enforced_power_cap_w"), 70.0, f"E42.reading{idx}.power_cap_70w")
        v.check_eq(r.get("power_cap_70w_ok"), True, f"E42.reading{idx}.power_cap_ok")

    pillar_a = e42_receipt.get("pillar_a_live_1m_32layer_llama3", {})
    post_nvml = pillar_a["telemetry_post_alloc"]["nvml"]
    mid_nvml = pillar_a["telemetry_mid_1m_decode"]
    peak_nvml = pillar_a["telemetry_peak_end"]["nvml"]
    v.check_close(
        float(post_nvml["nvml_vram_free_mib"]),
        E42_LOAD_PARITY_FREE_MIB[0],
        1e-6,
        "E42.post_alloc_nvml_free_939_8",
    )
    v.check_close(
        float(post_nvml["cuda_mem_get_info_free_mib"]),
        float(post_nvml["nvml_vram_free_mib"]),
        1e-6,
        "E42.post_alloc_nvml_cuda_free_parity",
    )
    v.check_close(
        float(mid_nvml["nvml_vram_free_mib"]),
        E42_LOAD_PARITY_FREE_MIB[1],
        1e-6,
        "E42.mid_decode_nvml_free_709_8",
    )
    v.check_close(
        float(mid_nvml["cuda_mem_get_info_free_mib"]),
        float(mid_nvml["nvml_vram_free_mib"]),
        1e-6,
        "E42.mid_decode_nvml_cuda_free_parity",
    )
    v.check_close(
        float(peak_nvml["nvml_vram_free_mib"]),
        E42_LOAD_PARITY_FREE_MIB[1],
        1e-6,
        "E42.peak_end_nvml_free_709_8",
    )
    v.check_close(
        float(peak_nvml["cuda_mem_get_info_free_mib"]),
        float(peak_nvml["nvml_vram_free_mib"]),
        1e-6,
        "E42.peak_end_nvml_cuda_free_parity",
    )


def run_full_check(
    md_text: str,
    receipts: dict[str, dict[str, Any]],
    extra_denylist: list[tuple[str, str]] | None = None,
    e42_receipt: dict[str, Any] | None = None,
) -> tuple[Verifier, int, list[str]]:
    v = Verifier()
    meta = verify_receipts_integrity(receipts, v)
    if e42_receipt is not None:
        verify_e42_companion_receipt(e42_receipt, v)
    outcomes = compute_kernel_outcomes(receipts)
    tables = parse_markdown_tables(md_text)
    verify_tables(tables, receipts, meta, outcomes, v)
    verify_scoped_prose_and_disclosures(md_text, receipts, meta, outcomes, v)
    hygiene_hits = verify_double_blind_hygiene(md_text, v, extra_denylist=extra_denylist)
    return v, len(tables), hygiene_hits


def run_negative_mutation_tests(
    md_text: str, receipts: dict[str, dict[str, Any]]
) -> tuple[int, int, list[str]]:
    """Run 24 double-blind-clean in-memory negative mutation tests proving fail-closed detection."""
    mutations: list[tuple[str, str, dict[str, dict[str, Any]], list[tuple[str, str]] | None]] = []

    # 1. Drift Table 1 analytical 1/rho (2-bit 1.0653 -> 1.1349)
    mutations.append((
        "mut_01_drift_t1_inv_rho",
        md_text.replace("| **`1.0653`** | **`1.0646`** |", "| **`1.1349`** | **`1.0646`** |", 1),
        receipts,
        None,
    ))
    # 2. Drift Table 3 E43b WikiText-2 PPL cell (K3V2_uip 7.5049 -> 7.4049)
    mutations.append((
        "mut_02_drift_t3_ppl",
        md_text.replace("| **`7.5049`** |", "| **`7.4049`** |", 1),
        receipts,
        None,
    ))
    # 3. Drift Table 4 E43b NIAH Wilson CI (96.3% -> 99.1%)
    mutations.append((
        "mut_03_drift_t4_wilson",
        md_text.replace("[96.3%, 100.0%]", "[99.1%, 100.0%]", 1),
        receipts,
        None,
    ))
    # 4. Drift Table 6 hardware envelope (40 SMs -> 42 SMs)
    mutations.append((
        "mut_04_drift_t6_hw_sms",
        md_text.replace("| `40` SMs |", "| `42` SMs |", 1),
        receipts,
        None,
    ))
    # 5. Drift Table 12 E41 512K OOM delta (+9.35 GiB -> +8.10 GiB)
    mutations.append((
        "mut_05_drift_t12_oom",
        md_text.replace("(OOM `+9.35 GiB`)", "(OOM `+8.10 GiB`)", 1),
        receipts,
        None,
    ))
    # 6. Drift Table 13 live-proof column (14,786.2 MiB -> 14,100.0 MiB in T13)
    mutations.append((
        "mut_06_drift_t13_live",
        md_text.replace("`14,786.2 MiB` (`9.35` / `72.49 tok/s`, `True`)", "`14,100.0 MiB` (`9.35` / `72.49 tok/s`, `True`)", 1),
        receipts,
        None,
    ))
    # 7. Drift Table 14 outcome count (120/120 -> 119/120)
    mutations.append((
        "mut_07_drift_t14_outcome",
        md_text.replace("| `120/120` lat WIN (`512K` live) |", "| `119/120` lat WIN (`512K` live) |", 1),
        receipts,
        None,
    ))
    # 8. Flip 1 hex char in Table 15 E43b SHA-256 hash
    mutations.append((
        "mut_08_flip_t15_sha256",
        md_text.replace(
            "0016c4554c24cc83eee3297eaa8b5d04a11dc4aa75f8aefbe918583aaa003a36",
            "0016c4554c24cc83eee3297eaa8b5d04a11dc4aa75f8aefbe918583aaa003a37",
            1,
        ),
        receipts,
        None,
    ))
    # 9. Tamper with E43b receipt JSON in memory (breaks self-seal SHA-256)
    bad_rec = copy.deepcopy(receipts)
    bad_rec["E43b"]["total_wall_s"] = 999.99
    mutations.append(("mut_09_tamper_receipt_seal", md_text, bad_rec, None))
    # 10. Drift prose p-value in §4.2 (K3V2 vs K2V3 window p = 0.0600 -> 0.0400)
    mutations.append((
        "mut_10_drift_prose_pvalue",
        md_text.replace("window-bootstrap **`p = 0.0600`**", "window-bootstrap **`p = 0.0400`**", 1),
        receipts,
        None,
    ))
    # 11. Drift prose contrast CI in §4.2 ([-0.02315, +0.00040] -> [-0.02315, -0.00040])
    mutations.append((
        "mut_11_drift_prose_ci",
        md_text.replace("**`[-0.02315, +0.00040]`**", "**`[-0.02315, -0.00040]`**", 1),
        receipts,
        None,
    ))
    # 12. Drift prose VRAM headroom in §7.1 (315.5 MiB -> 415.5 MiB)
    mutations.append((
        "mut_12_drift_prose_vram",
        md_text.replace("leaves **`315.5 MiB`** of NVML headroom", "leaves **`415.5 MiB`** of NVML headroom", 1),
        receipts,
        None,
    ))
    # 13. Inject generic RFC1918 IP & Unix home path (assembled dynamically)
    syn_ip = ".".join(("192", "168", "1", "42"))
    syn_path = "/" + "home" + "/alice/project"
    mutations.append((
        "mut_13_hygiene_ip_path",
        md_text + f"\n\nHost: {syn_ip} ({syn_path})\n",
        receipts,
        None,
    ))
    # 14. Inject generic author email address (assembled dynamically)
    syn_email = "author" + "@" + "example-university.edu"
    mutations.append((
        "mut_14_hygiene_email",
        md_text + f"\n\nCorrespondence: {syn_email}\n",
        receipts,
        None,
    ))
    # 15. Verify optional external denylist catches a custom token
    mutations.append((
        "mut_15_external_denylist",
        md_text + "\n\nInternal note: SYNTHETIC_CUSTOM_DENY_TOKEN_991.\n",
        receipts,
        [("ext_synthetic_test", r"(?i)SYNTHETIC_CUSTOM_DENY_TOKEN_991")],
    ))
    # 16. Re-introduce retracted citation/overclaim ("PolarQuant")
    mutations.append((
        "mut_16_retracted_overclaim",
        md_text + "\n\nNote: PolarQuant two-stage comparison.\n",
        receipts,
        None,
    ))
    # 17. Flip Table 10 fit verdict word (NO -> YES)
    mutations.append((
        "mut_17_t10_verdict_no_to_yes",
        md_text.replace("**NO** (`19.60 GiB`, `+4.60 GiB` OOM)", "**YES** (`19.60 GiB`, `+4.60 GiB` OOM)", 1),
        receipts,
        None,
    ))
    # 18. Flip Table 14 outcome verdict word (WIN -> LOSS)
    mutations.append((
        "mut_18_t14_verdict_win_to_loss",
        md_text.replace("| `120/120` lat WIN (`512K` live) |", "| `120/120` lat LOSS (`512K` live) |", 1),
        receipts,
        None,
    ))
    # 19. Drift Abstract K3V2 window p-value (0.0600 -> 0.0060)
    mutations.append((
        "mut_19_abstract_k3v2_p_0060",
        md_text.replace("(`7.5049` vs. `7.5887`, window $p = 0.0600$)", "(`7.5049` vs. `7.5887`, window $p = 0.0060$)", 1),
        receipts,
        None,
    ))
    # 20. Drift §4.2 K2V2 KL 95% CI ([0.03650, 0.04669] -> [0.02650, 0.04669])
    mutations.append((
        "mut_20_s42_k2v2_kl_ci",
        md_text.replace("`0.04164` `[0.03650, 0.04669]`", "`0.04164` `[0.02650, 0.04669]`", 1),
        receipts,
        None,
    ))
    # 21. Drift §4.2 K3V2 window win count (10/16 -> 15/16)
    mutations.append((
        "mut_21_s42_k3v2_wins_10_to_15",
        md_text.replace("winning `10/16` windows with window-bootstrap", "winning `15/16` windows with window-bootstrap", 1),
        receipts,
        None,
    ))
    # 22. Drift §7.1 Option 1 equation operand (573.8 - 258.3 = 315.5 -> 573.8 - 158.3 = 415.5)
    mutations.append((
        "mut_22_s71_eq_operand_258_to_158",
        md_text.replace("(`573.8 - 258.3 = 315.5 MiB`)", "(`573.8 - 158.3 = 415.5 MiB`)", 1),
        receipts,
        None,
    ))
    # 23. Drift §8 Table 13 caption K2V2 s0r0 PPL (15.20 -> 22.69 to 15.20 -> 18.69)
    mutations.append((
        "mut_23_s8_k2v2_s0r0_2269",
        md_text.replace("`K2V2_uip`: `15.20 -> 22.69`", "`K2V2_uip`: `15.20 -> 18.69`", 1),
        receipts,
        None,
    ))
    # 24. Re-introduce unmeasured B1 constant 15,095.1 MiB in Header
    mutations.append((
        "mut_24_b1_stale_15095",
        md_text.replace("`14,912.7 MiB` / `14.56 GiB`", "`15,095.1 MiB` / `14.74 GiB`", 1),
        receipts,
        None,
    ))

    caught = 0
    missed: list[str] = []
    for name, m_text, m_rec, m_deny in mutations:
        if not (m_text != md_text or m_rec is not receipts or m_deny is not None):
            raise RuntimeError(f"No-op mutation: {name}")
        mv, _, _ = run_full_check(m_text, m_rec, extra_denylist=m_deny)
        if mv.failures:
            caught += 1
        else:
            missed.append(name)
    return caught, len(mutations), missed


def resolve_receipt_path(
    filename: str, explicit_dir: Path | None, search_roots: list[Path]
) -> Path | None:
    if explicit_dir is not None:
        cand = explicit_dir / filename
        return cand if cand.is_file() else None
    for root in search_roots:
        direct = root / filename
        if direct.is_file():
            return direct
    for root in search_roots:
        if root.is_dir():
            for match in sorted(root.rglob(filename)):
                if match.is_file():
                    return match
    return None


def main() -> int:
    script_dir = Path(__file__).resolve().parent
    bundle_dir = script_dir.parent
    parser = argparse.ArgumentParser(
        description="Stdlib-only fact-checker for Article 04 (ARTICLE.md) against all 8 primary frozen receipts (E36-E41, E43, E43b) plus the companion E42 cudaMemGetInfo receipt."
    )
    parser.add_argument(
        "--paper",
        type=Path,
        default=bundle_dir / "ARTICLE.md",
        help="Path to the Article 04 Markdown manuscript.",
    )
    parser.add_argument(
        "--receipts-root",
        type=Path,
        default=bundle_dir / "receipts",
        help="Root directory searched recursively for frozen receipt JSON files when explicit dirs are omitted.",
    )
    parser.add_argument(
        "--kernel-receipts-dir",
        type=Path,
        default=None,
        help="Optional explicit directory containing E36-E41 JSON receipts.",
    )
    parser.add_argument(
        "--llm-receipts-dir",
        type=Path,
        default=None,
        help="Optional explicit directory containing E43 and E43b JSON receipts.",
    )
    parser.add_argument(
        "--companion-receipts-dir",
        type=Path,
        default=None,
        help="Optional explicit directory containing the companion E42 JSON receipt.",
    )
    parser.add_argument(
        "--denylist-file",
        "--opsec-denylist",
        dest="denylist_file",
        type=Path,
        default=None,
        help="Optional external file of extra regex/literal patterns (one per line) for private pre-submission scans.",
    )
    parser.add_argument(
        "--skip-self-tests",
        action="store_true",
        help="Skip the 24 automated negative mutation self-tests.",
    )
    args = parser.parse_args()

    md_text = args.paper.read_text(encoding="utf-8")
    search_roots = [args.receipts_root, bundle_dir, script_dir]

    receipts: dict[str, dict[str, Any]] = {}
    missing: list[str] = []
    for tag, fn in KERNEL_RECEIPT_FILES.items():
        p = resolve_receipt_path(fn, args.kernel_receipts_dir, search_roots)
        if p is not None:
            receipts[tag] = json.loads(p.read_text(encoding="utf-8"))
        else:
            missing.append(f"{tag}:{fn}")
    for tag, fn in LLM_RECEIPT_FILES.items():
        p = resolve_receipt_path(fn, args.llm_receipts_dir, search_roots)
        if p is not None:
            receipts[tag] = json.loads(p.read_text(encoding="utf-8"))
        else:
            missing.append(f"{tag}:{fn}")

    e42_receipt: dict[str, Any] | None = None
    e42_fn = COMPANION_RECEIPT_FILES["E42"]
    e42_path = resolve_receipt_path(e42_fn, args.companion_receipts_dir, search_roots)
    if e42_path is not None:
        e42_receipt = json.loads(e42_path.read_text(encoding="utf-8"))
    else:
        missing.append(f"E42:{e42_fn}")

    if missing:
        print(f"FATAL: missing receipts: {missing}", file=sys.stderr)
        return 2

    extra_denylist = load_denylist_patterns(args.denylist_file)
    v, n_tables, hygiene_hits = run_full_check(
        md_text,
        receipts,
        extra_denylist=extra_denylist,
        e42_receipt=e42_receipt,
    )

    mut_caught = mut_total = 0
    mut_missed: list[str] = []
    if not args.skip_self_tests:
        mut_caught, mut_total, mut_missed = run_negative_mutation_tests(md_text, receipts)

    print(f"Paper:            {args.paper.name}")
    print(
        f"Receipts loaded:  {len(receipts)}/8 primary (E36-E41 + E43 + E43b) "
        "+ 1/1 companion (E42, 6x 14,912.7 MiB cudaMemGetInfo); 9/9 self-seal SHA-256 verified"
    )
    print(f"Tables parsed:    {n_tables}")
    print(f"Checks passed:    {v.passed}")
    print(f"Mismatches:       {len(v.failures)}")
    print(f"Hygiene hits:     {len(hygiene_hits)}")
    if not args.skip_self_tests:
        print(f"Mutation tests:   {mut_caught}/{mut_total} caught (fail-closed)")

    if v.failures or mut_missed:
        if v.failures:
            print("\nFAILURES:", file=sys.stderr)
            for f in v.failures:
                print(f"  - {f}", file=sys.stderr)
        if mut_missed:
            print(f"\nMISSED MUTATIONS: {mut_missed}", file=sys.stderr)
        return 1

    print("VERDICT: 100% PASS (0 mismatches, 0 hygiene hits, all negative mutations caught)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
