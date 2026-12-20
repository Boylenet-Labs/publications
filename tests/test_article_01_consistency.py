"""Automated consistency, integrity, citation, and OPSEC tests for Publication #1."""

from __future__ import annotations

import ast
import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parent.parent
PUB1 = ROOT / "articles" / "01-arrow-lake-triad"
ARTICLE = PUB1 / "ARTICLE.md"
FIGURES = PUB1 / "figures"
RECEIPTS = PUB1 / "receipts"
REPRO = PUB1 / "repro" / "repro_openvino_matmul_int32_f16_nan.py"
OUTLINE2 = ROOT / "articles" / "02-llamacpp-rpc-serialization" / "OUTLINE.md"
SOURCE_COMMIT = "31c281e490c632c8ba0216be8ab9b6e07a77e59f"

EXPECTED_SHA256SUMS_PATHS = {
    "figures/MANIFEST.json",
    "figures/npu_40411_and_f16_matrix.png",
    "figures/triad_3node_scaling.png",
    "figures/triad_retention_and_additivity.png",
    "figures/triad_throughput_power.png",
    "receipts/MANIFEST.json",
    "receipts/arc_f16_nan_triage.json",
    "receipts/arrow_lake_npu_40411.json",
    "receipts/arrow_lake_triad_benchmark.json",
    "receipts/triad_3node_scaling.json",
    "repro/repro_openvino_matmul_int32_f16_nan.py",
}

TEXT_SUFFIXES = {".md", ".json", ".cff", ".bib", ".py", ".toml", ".txt", ""}
IGNORE_DIRS = {".git", ".pytest_cache", ".ruff_cache", ".mypy_cache", "__pycache__"}

# Build synthetic OPSEC test patterns via concatenation so self-scans stay clean.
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
        re.compile(r"\b(?:node\d+|bm-[a-z0-9-]+|hub-[a-z0-9-]+)\b", re.IGNORECASE),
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


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_strict_json(path: Path) -> Any:
    def _reject_constant(token: str) -> None:
        raise ValueError(f"Non-RFC-8259 token {token!r} in {path}")

    def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"Duplicate JSON key {key!r} in {path}")
            result[key] = value
        return result

    return json.loads(
        path.read_text(encoding="utf-8"),
        parse_constant=_reject_constant,
        object_pairs_hook=_reject_duplicate_keys,
    )


def _table_row(text: str, key: str) -> str:
    prefix = f"| {key} |"
    matches = [line for line in text.splitlines() if line.startswith(prefix)]
    assert len(matches) == 1, f"Expected 1 table row starting with {prefix!r}, got {len(matches)}"
    return matches[0]


def _scan_text_opsec(text: str) -> list[str]:
    hits: list[str] = []
    for lineno, line in enumerate(text.splitlines(), start=1):
        for name, pattern in OPSEC_RULES:
            if pattern.search(line):
                hits.append(f"L{lineno}:{name}")
    return hits


def test_manifests_and_sha256sums_match_artifacts() -> None:
    fig_manifest = _load_strict_json(FIGURES / "MANIFEST.json")
    assert fig_manifest["source_repository"] == "Boylenet-Labs/triad"
    assert fig_manifest["source_commit"] == SOURCE_COMMIT
    assert len(fig_manifest["figures"]) == 4

    for item in fig_manifest["figures"]:
        target = FIGURES / item["filename"]
        assert target.is_file()
        assert target.stat().st_size == item["bytes"]
        assert target.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
        assert _sha256(target) == item["sha256"]

    rcpt_manifest = _load_strict_json(RECEIPTS / "MANIFEST.json")
    assert rcpt_manifest["source_repository"] == "Boylenet-Labs/triad"
    assert rcpt_manifest["source_commit"] == SOURCE_COMMIT
    assert len(rcpt_manifest["files"]) == 5

    for item in rcpt_manifest["files"]:
        target = PUB1 / item["local_path"]
        assert target.is_file()
        assert _sha256(target) == item["sha256"]
        if target.suffix == ".json":
            data = _load_strict_json(target)
            assert data["schema_version"] == 1
            assert target.stat().st_size == item["bytes"]

    # Confirm SHA256SUMS covers the exact unique set of 11 expected paths
    sums_lines = [
        line.strip()
        for line in (PUB1 / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    seen_paths: list[str] = []
    for line in sums_lines:
        digest, rel = line.split("  ", maxsplit=1)
        assert _sha256(PUB1 / rel) == digest
        seen_paths.append(rel)
    assert len(seen_paths) == len(set(seen_paths))
    assert set(seen_paths) == EXPECTED_SHA256SUMS_PATHS

    assert (
        _sha256(RECEIPTS / "triad_3node_scaling.json")
        == "73b44661d57f57847c26b14b1807a08e702ace01182986b6f0eb49e38e16c914"
    )


def test_repro_script_ast_defaults_and_self_contained() -> None:
    text = REPRO.read_text(encoding="utf-8")
    assert len(text.splitlines()) == 58
    tree = ast.parse(text)

    # Confirm build_model default arguments via AST (k=1024, scale1=1.0 / 122880.0)
    build_fn = next(
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "build_model"
    )
    defaults = {
        arg.arg: ast.unparse(default)
        for arg, default in zip(build_fn.args.args, build_fn.args.defaults, strict=True)
    }
    assert defaults["k"] == "1024"
    assert defaults["scale1"] == "1.0 / 122880.0"

    # Confirm main() hard-codes x=120 and calls build_model() with zero arguments
    main_fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main")
    main_src = ast.unparse(main_fn)
    assert "np.full((1, 1024), 120" in main_src
    assert "build_model()" in main_src

    str_constants = {
        n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)
    }
    assert "MatMulInteger" in str_constants
    assert "INFERENCE_PRECISION_HINT" in str_constants
    assert "EXECUTION_MODE_HINT" in str_constants
    lowered = text.lower()
    assert "http://" not in lowered
    assert "https://" not in lowered
    assert "huggingface" not in lowered


def test_article_01_row_bound_numeric_parity_and_honesty() -> None:
    article = ARTICLE.read_text(encoding="utf-8")
    triad = _load_strict_json(RECEIPTS / "arrow_lake_triad_benchmark.json")
    triad3 = _load_strict_json(RECEIPTS / "triad_3node_scaling.json")
    npu = _load_strict_json(RECEIPTS / "arrow_lake_npu_40411.json")
    triage = _load_strict_json(RECEIPTS / "arc_f16_nan_triage.json")

    # Mission, provenance, and honest scope disclosures
    assert "How much useful computation can we extract from hardware people already own?" in article
    assert SOURCE_COMMIT in article
    assert "NOT external wall-meter" in article
    assert "includes_wall_overhead" not in article
    assert "3 × 32.0 s" in article
    assert "12/12 per-node measurements" in article
    assert "vulkan_size_vram_bytes" in article
    assert "25/25 layers offloaded to Vulkan0" in article
    assert "25/25 tensors" not in article
    assert "no separate JSON receipt in this bundle" in article
    lowered = article.lower()
    assert "100% safe" not in lowered
    assert "100% immune" not in lowered

    # B1 check: QDQ f32-hint 0.987687 vs CPU FP32 must be clearly separated from 0.999996-0.999997
    qdq_f32 = triage["config_matrix_b1"]["gpu_quant_hint_f32"]
    assert qdq_f32["cos_vs_cpu_quant_f32_pooled"] == 1.0
    assert qdq_f32["cos_vs_cpu_fp32_pooled"] == 0.987687
    scope_line = next(
        line for line in article.splitlines() if "Empirical numerical agreement" in line
    )
    assert "cos_vs_cpu_quant_f32_pooled = 1.0" in scope_line
    assert "cos_vs_cpu_fp32_pooled = 0.987687" in scope_line
    assert "below the `0.99` FP32 gate" in scope_line
    assert "tested on GPU only" in scope_line

    # Single-node phase rows (bound per row!)
    p = triad["phases"]
    for phase_key in (
        "idle_baseline",
        "solo_cpu",
        "solo_arc_vulkan",
        "solo_npu_3720",
        "pair_npu_plus_arc_vulkan",
        "triad_cpu_plus_arc_vulkan_plus_npu",
    ):
        row = _table_row(article, f"`{phase_key}`")
        rp = p[phase_key]["rapl_power"]
        hw = p[phase_key]["hw_summary"]
        assert f"{rp['pkg_w']:.2f} W / {rp['psys_w']:.2f} W" in row
        assert f"{hw['pkg_temp_c_mean']:.1f} / {hw['pkg_temp_c_max']:.1f}°C" in row
        assert f"{hw['cpu_util_pct']}%" in row
        if p[phase_key]["cpu_result"]:
            assert f"{p[phase_key]['cpu_result']['sent_per_s']:.2f}" in row
        if p[phase_key]["npu_result"]:
            assert f"{p[phase_key]['npu_result']['sent_per_s']:.2f}" in row
        if p[phase_key]["arc_vulkan_result"]:
            ar = p[phase_key]["arc_vulkan_result"]
            assert f"{ar['eval_tok_per_s_kernel']:.2f} / {ar['prompt_tok_per_s_kernel']:.2f}" in row

    idle_pkg = p["idle_baseline"]["rapl_power"]["pkg_w"]
    idle_psys = p["idle_baseline"]["rapl_power"]["psys_w"]
    cpu_s = p["solo_cpu"]["cpu_result"]["sent_per_s"]
    cpu_pkg = p["solo_cpu"]["rapl_power"]["pkg_w"]
    cpu_psys = p["solo_cpu"]["rapl_power"]["psys_w"]
    npu_s = p["solo_npu_3720"]["npu_result"]["sent_per_s"]
    npu_pkg = p["solo_npu_3720"]["rapl_power"]["pkg_w"]
    npu_psys = p["solo_npu_3720"]["rapl_power"]["psys_w"]
    arc_pkg = p["solo_arc_vulkan"]["rapl_power"]["pkg_w"]
    arc_psys = p["solo_arc_vulkan"]["rapl_power"]["psys_w"]
    pair_pkg = p["pair_npu_plus_arc_vulkan"]["rapl_power"]["pkg_w"]
    pair_psys = p["pair_npu_plus_arc_vulkan"]["rapl_power"]["psys_w"]
    tri_cpu_s = p["triad_cpu_plus_arc_vulkan_plus_npu"]["cpu_result"]["sent_per_s"]
    tri_npu_s = p["triad_cpu_plus_arc_vulkan_plus_npu"]["npu_result"]["sent_per_s"]
    tri_pkg = p["triad_cpu_plus_arc_vulkan_plus_npu"]["rapl_power"]["pkg_w"]
    tri_psys = p["triad_cpu_plus_arc_vulkan_plus_npu"]["rapl_power"]["psys_w"]

    # Power efficiency ratio table (every derived figure checked)
    dc = triad["derived_comparisons"]
    assert f"`{npu_s / cpu_s:.3f}×`" in _table_row(article, "Throughput (`sent/s`)")
    assert f"`{npu_pkg / cpu_pkg:.3f}×`" in _table_row(article, "Total RAPL `pkg` power (W)")
    assert f"`{(npu_pkg - idle_pkg) / (cpu_pkg - idle_pkg):.3f}×`" in _table_row(
        article, f"Incremental `pkg` above `{idle_pkg:.2f} W` idle (W)"
    )
    assert f"{npu_s / npu_pkg:.2f}" in _table_row(article, "`sent/s` per total `pkg` W")
    assert f"{cpu_s / cpu_pkg:.2f}" in _table_row(article, "`sent/s` per total `pkg` W")
    assert f"`{(npu_s / npu_pkg) / (cpu_s / cpu_pkg):.2f}×`" in _table_row(
        article, "`sent/s` per total `pkg` W"
    )
    assert f"{npu_s / (npu_pkg - idle_pkg):.2f}" in _table_row(
        article, "`sent/s` per incremental `pkg` W"
    )
    assert f"{cpu_s / (cpu_pkg - idle_pkg):.2f}" in _table_row(
        article, "`sent/s` per incremental `pkg` W"
    )
    assert (
        f"`{(npu_s / (npu_pkg - idle_pkg)) / (cpu_s / (cpu_pkg - idle_pkg)):.2f}×`"
        in _table_row(article, "`sent/s` per incremental `pkg` W")
    )
    assert f"`{npu_psys / cpu_psys:.3f}×`" in _table_row(article, "Total RAPL `psys` power (W)")
    assert f"`{(npu_psys - idle_psys) / (cpu_psys - idle_psys):.3f}×`" in _table_row(
        article, f"Incremental `psys` above `{idle_psys:.2f} W` idle (W)"
    )
    assert f"{npu_s / npu_psys:.2f}" in _table_row(article, "`sent/s` per total `psys` W")
    assert f"{cpu_s / cpu_psys:.2f}" in _table_row(article, "`sent/s` per total `psys` W")
    assert f"`{(npu_s / npu_psys) / (cpu_s / cpu_psys):.2f}×`" in _table_row(
        article, "`sent/s` per total `psys` W"
    )
    assert f"{npu_s / (npu_psys - idle_psys):.2f}" in _table_row(
        article, "`sent/s` per incremental `psys` W"
    )
    assert f"{cpu_s / (cpu_psys - idle_psys):.2f}" in _table_row(
        article, "`sent/s` per incremental `psys` W"
    )
    assert (
        f"`{(npu_s / (npu_psys - idle_psys)) / (cpu_s / (cpu_psys - idle_psys)):.2f}×`"
        in _table_row(article, "`sent/s` per incremental `psys` W")
    )

    # Retentions, additivity residuals, delta vs solo_cpu, temps, and clocks
    pair_add = dc["pair_npu_plus_arc_additivity"]
    tri_int = dc["triad_interference_and_aggregate"]
    pred_pkg = (npu_pkg - idle_pkg) + (arc_pkg - idle_pkg)
    meas_pkg = pair_pkg - idle_pkg
    pred_psys = (npu_psys - idle_psys) + (arc_psys - idle_psys)
    meas_psys = pair_psys - idle_psys
    temp_diff_c = (
        p["solo_cpu"]["hw_summary"]["pkg_temp_c_mean"]
        - p["solo_npu_3720"]["hw_summary"]["pkg_temp_c_mean"]
    )
    npu_mhz_solo = p["solo_npu_3720"]["hw_summary"]["npu_mhz_mean"]
    npu_mhz_tri = p["triad_cpu_plus_arc_vulkan_plus_npu"]["hw_summary"]["npu_mhz_mean"]
    gpu_mhz_solo = p["solo_arc_vulkan"]["hw_summary"]["gpu_act_mhz_mean"]
    gpu_mhz_tri = p["triad_cpu_plus_arc_vulkan_plus_npu"]["hw_summary"]["gpu_act_mhz_mean"]
    for token in (
        f"{temp_diff_c:.1f}°C cooler",
        f"{pair_add['npu_retention_pct']:.2f}%",
        f"{pair_add['arc_vulkan_decode_retention_pct']:.2f}%",
        f"{tri_int['cpu_retention_pct']:.2f}%",
        f"{tri_int['npu_retention_pct']:.2f}%",
        f"{tri_int['arc_vulkan_decode_retention_pct']:.2f}%",
        f"+{pred_pkg:.2f} W",
        f"+{meas_pkg:.2f} W",
        f"`+{meas_pkg - pred_pkg:.2f} W` residual",
        f"+{pred_psys:.2f} W",
        f"+{meas_psys:.2f} W",
        f"`{meas_psys - pred_psys:.2f} W` residual",
        f"{tri_cpu_s + tri_npu_s:.2f} sent/s",
        f"+{((tri_cpu_s + tri_npu_s) / cpu_s - 1) * 100:.2f}%",
        f"{cpu_pkg - tri_pkg:.2f} W",
        f"{cpu_psys - tri_psys:.2f} W",
        f"{npu_mhz_solo} → {npu_mhz_tri} MHz",
        f"{gpu_mhz_solo} → {gpu_mhz_tri} MHz",
    ):
        assert token in article, f"Missing single-node derived token {token!r}"

    # 3-node Ollama version + loaded Vulkan footprint binding per node
    nodes = triad3["nodes"]
    assert "0.40.18" in nodes["arrow_lake_node_a"]["ollama_version"]
    assert "0.40.18" in nodes["arrow_lake_node_b"]["ollama_version"]
    assert "0.40.12" in nodes["arrow_lake_node_c"]["ollama_version"]
    assert nodes["arrow_lake_node_a"]["vulkan_size_vram_bytes"] == 460_817_693
    assert nodes["arrow_lake_node_b"]["vulkan_size_vram_bytes"] == 460_817_693
    assert nodes["arrow_lake_node_c"]["vulkan_size_vram_bytes"] == 460_062_719
    assert "Nodes A and B ran Ollama `0.40.18`" in article
    assert "vulkan_size_vram_bytes = 460,817,693" in article
    assert "Node C ran Ollama `0.40.12`" in article
    assert "vulkan_size_vram_bytes = 460,062,719" in article
    for node_id in ("arrow_lake_node_a", "arrow_lake_node_b", "arrow_lake_node_c"):
        assert f"{nodes[node_id]['ntp_offset_s_at_ready']} s" in article

    # 3-node table rows + all 12 per-node PL1/PROCHOT & soak values
    row_map = {
        "`t1_1node_a` (`node_a`)": triad3["counterbalanced_trials"]["trial_1"]["single_node"],
        "`t2_1node_b` (`node_b`)": triad3["counterbalanced_trials"]["trial_2"]["single_node"],
        "`t3_1node_c` (`node_c`)": triad3["counterbalanced_trials"]["trial_3"]["single_node"],
        "`t1_3node_sync`": triad3["counterbalanced_trials"]["trial_1"]["three_node_sync"],
        "`t2_3node_sync`": triad3["counterbalanced_trials"]["trial_2"]["three_node_sync"],
        "`t3_3node_sync`": triad3["counterbalanced_trials"]["trial_3"]["three_node_sync"],
    }
    meas_count = 0
    for row_key, grp in row_map.items():
        row = _table_row(article, row_key)
        assert f"{grp['sum_embed_win_sent_per_s']:.2f}" in row
        assert f"{grp['sum_embed_full_sent_per_s']:.2f}" in row
        assert f"{grp['sum_llm_win_tok_per_s']:.2f}" in row
        assert f"{grp['sum_llm_eval_tok_per_s_kernel']:.2f}" in row
        assert f"{grp['combined_rapl_pkg_w']:.2f} W / {grp['combined_rapl_psys_w']:.2f} W" in row
        assert f"{grp['embed_win_sent_per_total_pkg_w']:.2f}" in row

        per_node = grp["per_node"].values()
        meas_count += len(per_node)
        assert (
            abs(sum(v["embed_win_sent_per_s"] for v in per_node) - grp["sum_embed_win_sent_per_s"])
            <= 0.02
        )
        assert abs(sum(v["rapl_pkg_w"] for v in per_node) - grp["combined_rapl_pkg_w"]) <= 0.02
        assert all(v["throttle_pl1_any"] is True for v in per_node)
        assert all(v["throttle_pl2_any"] is False for v in per_node)
        assert all(v["throttle_pl4_any"] is False for v in per_node)
        assert all(v["throttle_prochot_any"] is False for v in per_node)
        assert all(v["llm_chunk_to_eval_ratio"] == 1.0 for v in per_node)
        for v in per_node:
            assert f"{v['rapl_pkg_w']}" in article
            assert f"{v['embed_win_sent_per_s']:.2f}" in article
    assert meas_count == 12

    s3 = triad3["summary"]
    t3s = s3["three_node_sync_triad"]
    sc = s3["scaling_vs_same_session_1node_mean"]
    sv1 = s3["scaling_vs_v1_single_node_reference"]
    for token in (
        f"{t3s['embed_win_sent_per_s']['stdev']:.2f} sent/s",
        f"{t3s['llm_win_tok_per_s']['stdev']:.2f} tok/s",
        f"{t3s['llm_eval_tok_per_s_kernel']['stdev']:.2f} tok/s",
        f"{sc['embed_speedup_x']:.3f}×",
        f"{sc['embed_efficiency_pct_of_3x']:.2f}%",
        f"{sc['llm_win_speedup_x']:.3f}×",
        f"{sc['llm_win_efficiency_pct_of_3x']:.2f}%",
        f"{sc['llm_kernel_speedup_x']:.3f}×",
        f"{sc['llm_kernel_efficiency_pct_of_3x']:.2f}%",
        f"{sv1['embed_efficiency_pct_of_3x']:.2f}%",
        f"{sv1['llm_kernel_efficiency_pct_of_3x']:.2f}%",
        f"{t3s['agg_embed_sent_per_total_pkg_w']:.3f} sent/s/W",
        f"{t3s['agg_embed_sent_per_incr_pkg_w']:.3f} sent/s/W",
        f"+{t3s['combined_incr_rapl_pkg_w_vs_idle']:.2f} W",
        f"{t3s['agg_embed_sent_per_total_psys_w']:.3f} sent/s/W",
        f"{t3s['agg_embed_sent_per_incr_psys_w']:.3f} sent/s/W",
        f"+{t3s['combined_incr_rapl_psys_w_vs_idle']:.2f} W",
        f"{s3['max_ntp_abs_offset_ms_across_trials']:.4f} ms",
        f"{s3['correctness']['npu_vs_cpu_fp32_cos_min_across_all_nodes']:.6f}",
        "61.954–62.973 W",
        "54.324–55.634 W",
    ):
        assert token in article, f"Missing 3-node summary token {token!r}"

    # #40411 matrix row-bound checks + MatMulInteger triage numbers
    by_tag = {c["tag"]: c for c in npu["cells"]}
    for tag in ("cpu_fp32_b6", "gpu_fp32_b6", "npu_default_fp32_b1", "npu_default_fp32_b2"):
        row = _table_row(article, f"`{tag}`")
        assert f"{by_tag[tag]['cos_min']:.6f}" in row
        assert f"{by_tag[tag]['max_abs_diff']:.6f}" in row
    assert f"{by_tag['npu_default_quant_b1']['cos_min']:.6f}" in article
    assert f"{by_tag['npu_default_quant_b6']['cos_min']:.6f}" in article
    assert [r["distinct_outputs"] for r in npu["odd_b_identical_row_test"]] == [1, 1, 3, 1, 5, 3]
    assert triage["attribution_verdict"]["is_compute_runtime_neo_driver_bug"] is False
    assert triage["attribution_verdict"]["is_openvino_40715_shared_constant_noclamp"] is False
    assert triage["attribution_verdict"]["is_same_family_as_openvino_41305_f16_overflow"] is True
    for token in (
        "98,304/98,304",
        "589,824/589,824",
        "107,629",
        "120,880",
        "156,570",
        "228,606",
        "inf=22",
        "inf=21",
        "inf=2,048",
        "inf=12,288",
        "0.985802",
        "0.985197",
        "0.988701",
        "0.990098",
        "1.001953125",
    ):
        assert token in article, f"Missing correctness token {token!r}"

    for img_rel in re.findall(r"!\[[^\]]*\]\(([^)]+)\)", article):
        assert not img_rel.startswith("/"), f"Absolute image path not allowed: {img_rel}"
        assert (PUB1 / img_rel).is_file(), f"Missing image {img_rel}"


def test_citation_cff_schema_bibtex_zenodo_and_pub2_outline() -> None:
    cff = yaml.safe_load((PUB1 / "CITATION.cff").read_text(encoding="utf-8"))
    assert cff["cff-version"] == "1.2.0"
    # CFF 1.2.0 permits only "software" or "dataset" at root level
    assert cff.get("type") in {"software", "dataset"}
    assert cff["license"] == "Apache-2.0"
    assert str(cff["date-released"]) == "2026-12-20"
    assert cff["authors"][0]["family-names"] == "Boyle"
    assert cff["authors"][0]["given-names"] == "Matthew"
    assert cff["authors"][0]["email"] == "132790785+mcboyle@users.noreply.github.com"
    assert cff["references"][0]["commit"] == SOURCE_COMMIT

    pref = cff["preferred-citation"]
    assert pref["type"] == "report"
    assert pref["institution"] == {"name": "Boylenet Labs"}
    assert pref["year"] == 2026
    assert pref["month"] == 12
    assert pref["authors"][0]["email"] == "132790785+mcboyle@users.noreply.github.com"

    zenodo = _load_strict_json(PUB1 / ".zenodo.json")
    assert zenodo["upload_type"] == "publication"
    assert zenodo["publication_type"] == "report"
    assert zenodo["license"] == "apache-2.0"
    assert zenodo["title"] == pref["title"]
    assert zenodo["creators"] == [{"name": "Boyle, Matthew", "affiliation": "Boylenet Labs"}]
    assert SOURCE_COMMIT in zenodo["description"]
    assert "includes_wall_overhead" not in json.dumps(zenodo)
    assert "doi" not in zenodo
    assert "orcid" not in json.dumps(zenodo).lower()

    bib_text = (PUB1 / "references.bib").read_text(encoding="utf-8")
    depth = 0
    for ch in bib_text:
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            assert depth >= 0, "Unbalanced closing brace in references.bib"
    assert depth == 0, "Unbalanced opening brace in references.bib"
    keys = re.findall(r"^@\w+\{([^,\s]+),", bib_text, flags=re.MULTILINE)
    assert len(keys) >= 10
    assert len(keys) == len(set(keys)), f"Duplicate BibTeX keys: {keys}"
    assert bib_text.count("url          =") + bib_text.count("url         =") == len(keys)

    outline = OUTLINE2.read_text(encoding="utf-8")
    assert "DRAFT — HELD PENDING EXTERNAL MAINTAINER REVIEW" in outline
    assert "ggml-org/llama.cpp#35331" in outline
    assert "86.9×" in outline
    assert "140.7×" in outline
    assert "17.7×" in outline
    assert "19.65–20.06×" in outline
    assert "19.15–20.59×" in outline
    assert "bit-exact" not in outline.lower()
    assert "766cf2196e75d8ac55f756bae84d2117271cec07da0db62cb301a7ff7e48556b" in outline


def test_no_symlinks_and_opsec_with_positive_controls() -> None:
    # Rule 7 positive controls covering every rule and IPv4/token branch
    synthetic_bad = "\n".join(
        [
            "10." + "20.30.40",
            "172." + "16.0.1",
            "192." + "168.1.50",
            "100." + "64.0.1",
            "169." + "254.1.2",
            "bm-" + "testbox",
            "node" + "01",
            "/" + "ho" + "me/exampleuser/file",
            "gh" + "p_" + "A" * 24,
            "github_" + "pat_" + "A" * 24,
            "xo" + "xb-" + "1234567890ab",
            "Be" + "arer " + "A" * 24,
            "alice" + "@example.org",
            "TO" + "DO: fill later",
        ]
    )
    hits = _scan_text_opsec(synthetic_bad)
    triggered = {hit.split(":")[1] for hit in hits}
    assert triggered == {name for name, _ in OPSEC_RULES}
    assert sum(1 for h in hits if h.endswith(":private_ipv4")) == 5
    assert sum(1 for h in hits if h.endswith(":secret_token")) == 4
    assert sum(1 for h in hits if h.endswith(":internal_hostname")) == 2
    assert (
        _scan_text_opsec(
            "Matthew Boyle <132790785+mcboyle@users.noreply.github.com> commit " + SOURCE_COMMIT
        )
        == []
    )

    # Sibling published bundles carry their own OPSEC test suites and are
    # checksum-locked; Article 02 cites a udev rule filename that triggers the
    # host-prefix regex false positive. Symlinks are still checked across ROOT.
    delegated_text_dirs = (
        ROOT / "articles" / "02-usbc-multipath",
        ROOT / "articles" / "03-turing-sm75",
    )
    symlinks: list[str] = []
    findings: list[str] = []
    for dirpath, dirnames, filenames in os.walk(ROOT, followlinks=False):
        dirnames[:] = sorted(d for d in dirnames if d not in IGNORE_DIRS)
        dp = Path(dirpath)
        in_delegated = any(dp == d or d in dp.parents for d in delegated_text_dirs)
        for entry in dirnames + filenames:
            path = dp / entry
            rel = path.relative_to(ROOT).as_posix()
            if path.is_symlink():
                symlinks.append(rel)
                continue
            if not in_delegated and path.is_file() and path.suffix.lower() in TEXT_SUFFIXES:
                text = path.read_text(encoding="utf-8")
                for hit in _scan_text_opsec(text):
                    findings.append(f"{rel}:{hit}")

    assert symlinks == [], f"Symlinks prohibited: {symlinks}"
    assert findings == [], f"OPSEC findings: {findings}"
