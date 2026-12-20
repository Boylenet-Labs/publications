# SPDX-License-Identifier: GPL-2.0-only
"""Consistency, provenance, CFF 1.2.0 schema, checksum, and OPSEC tests for Publication #2."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from typing import Any

import jsonschema
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
ARTICLE = ROOT / "ARTICLE.md"
README = ROOT / "README.md"
CITATION = ROOT / "CITATION.cff"
ZENODO = ROOT / ".zenodo.json"
BIB = ROOT / "references.bib"
PYPROJECT = ROOT / "pyproject.toml"
RECEIPTS = ROOT / "receipts"
FIGURES = ROOT / "figures"
SHA256SUMS = ROOT / "SHA256SUMS"

USBC_NET_COMMIT = "b12ab0f7d6eb9852b3695fa8c1e6555a23572c42"
MULTIPATH_COMMIT = "9191eb05ee91747ef1234a475f3efaf2a2afd009"
NEG_CTRL_SHA256 = "852c52839d1f616f8c6cd1414202ab1f18abb305e093a71621229e2314c4a388"
EXPECTED_VERSION = "1.0.0"
EXPECTED_TITLE_SNIPPET = "4.4 Gbps Bidirectional Over a Debug Port"
EXPECTED_COMBINED_SNIPPET = "4.322 Gbps Combined"
SKIP_DIRS = {".git", "__pycache__", ".pytest_cache", ".ruff_cache", ".mypy_cache"}

CFF_PERSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": ["family-names", "given-names"],
    "additionalProperties": False,
    "properties": {
        "family-names": {"type": "string", "minLength": 1},
        "given-names": {"type": "string", "minLength": 1},
        "email": {"type": "string", "pattern": r"^[^@\s]+@[^@\s]+\.[^@\s]+$"},
        "affiliation": {"type": "string", "minLength": 1},
    },
}

# Local subset of Citation File Format (CFF) 1.2.0 schema rules (does not
# substitute for full official SPDX enum / URI format validation via cffconvert).
# Enforces root type enum (dataset|software only), preferred-citation, and
# strict additionalProperties checks to catch misplaced/invalid fields.
CFF_1_2_0_SCHEMA: dict[str, Any] = {
    "$schema": "http://json-schema.org/draft-07/schema#",
    "type": "object",
    "required": ["cff-version", "message", "title", "authors"],
    "additionalProperties": False,
    "properties": {
        "cff-version": {"const": "1.2.0"},
        "message": {"type": "string", "minLength": 1},
        "title": {"type": "string", "minLength": 1},
        "type": {"enum": ["software", "dataset"]},
        "authors": {"type": "array", "minItems": 1, "items": CFF_PERSON_SCHEMA},
        "date-released": {"type": "string", "pattern": r"^\d{4}-\d{2}-\d{2}$"},
        "version": {"type": ["string", "number"]},
        "license": {"type": "string", "minLength": 1},
        "repository-code": {"type": "string", "pattern": r"^https?://"},
        "url": {"type": "string", "pattern": r"^https?://"},
        "abstract": {"type": "string", "minLength": 1},
        "keywords": {"type": "array", "minItems": 1, "items": {"type": "string", "minLength": 1}},
        "preferred-citation": {
            "type": "object",
            "required": ["type", "title", "authors"],
            "additionalProperties": False,
            "properties": {
                "type": {
                    "enum": [
                        "article",
                        "book",
                        "conference-paper",
                        "dataset",
                        "manual",
                        "report",
                        "software",
                        "thesis",
                        "unpublished",
                    ]
                },
                "title": {"type": "string", "minLength": 1},
                "authors": {"type": "array", "minItems": 1, "items": CFF_PERSON_SCHEMA},
                "institution": {
                    "type": "object",
                    "required": ["name"],
                    "additionalProperties": False,
                    "properties": {"name": {"type": "string", "minLength": 1}},
                },
                "year": {"type": "integer", "minimum": 1900},
                "month": {"type": "integer", "minimum": 1, "maximum": 12},
                "date-released": {"type": "string", "pattern": r"^\d{4}-\d{2}-\d{2}$"},
                "version": {"type": ["string", "number"]},
                "url": {"type": "string", "pattern": r"^https?://"},
            },
        },
        "references": {
            "type": "array",
            "minItems": 1,
            "items": {
                "type": "object",
                "required": ["type", "title", "authors"],
                "additionalProperties": False,
                "properties": {
                    "type": {"enum": ["software", "dataset", "report", "article", "generic"]},
                    "title": {"type": "string", "minLength": 1},
                    "authors": {"type": "array", "minItems": 1, "items": CFF_PERSON_SCHEMA},
                    "repository-code": {"type": "string", "pattern": r"^https?://"},
                    "commit": {"type": "string", "pattern": r"^[0-9a-f]{40}$"},
                    "license": {"type": "string", "minLength": 1},
                },
            },
        },
    },
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_strict_json(path: Path) -> Any:
    def _bad_const(val: str) -> Any:
        raise ValueError(f"Non-RFC8259 JSON constant {val!r} in {path}")

    return json.loads(path.read_text(encoding="utf-8"), parse_constant=_bad_const)


def _norm(text: str) -> str:
    """Normalize markdown formatting for cell and phrase checks."""
    return text.replace("`", "").replace("**", "").strip()


def _round_half_up_1(val: float) -> str:
    return str(Decimal(str(val)).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


def _parse_table2_rows(article_text: str) -> tuple[list[str], list[list[str]]]:
    lines = article_text.splitlines()
    header_idx = next(
        i for i, ln in enumerate(lines) if ln.startswith("| Epoch & Mode |")
    )
    headers = [_norm(c) for c in lines[header_idx].strip().strip("|").split("|")]
    rows: list[list[str]] = []
    for ln in lines[header_idx + 2 :]:
        if not ln.startswith("|"):
            break
        cells = [_norm(c) for c in ln.strip().strip("|").split("|")]
        assert len(cells) == len(headers), f"Column mismatch in row: {ln}"
        rows.append(cells)
    return headers, rows


def test_required_layout_and_no_absolute_symlinks() -> None:
    required = [
        "LICENSE",
        "README.md",
        "ARTICLE.md",
        "CITATION.cff",
        ".zenodo.json",
        "references.bib",
        "SHA256SUMS",
        "pyproject.toml",
        "scripts/generate_figures.py",
        "tests/test_pub02_consistency.py",
        "receipts/MANIFEST.json",
        "figures/MANIFEST.json",
        "figures/fig1_usbc_progression_and_asymmetry.svg",
        "figures/fig1_usbc_progression_and_asymmetry.png",
        "figures/fig2_physical_mptcp_stall_and_recovery.svg",
        "figures/fig2_physical_mptcp_stall_and_recovery.png",
        "figures/fig3_netns_inverted_and_3path_modes.svg",
        "figures/fig3_netns_inverted_and_3path_modes.png",
    ]
    for rel in required:
        assert (ROOT / rel).is_file(), f"Missing required file: {rel}"

    for dirpath, dirnames, filenames in os.walk(ROOT):
        dirnames[:] = [d for d in dirnames if d != ".git"]
        for name in filenames + dirnames:
            p = Path(dirpath) / name
            if p.is_symlink():
                target = os.readlink(p)
                assert not os.path.isabs(target), f"Absolute symlink forbidden: {p} -> {target}"


def test_pinned_commits_consistent_everywhere() -> None:
    for path in (ARTICLE, README, CITATION, ZENODO, BIB, RECEIPTS / "MANIFEST.json"):
        txt = path.read_text(encoding="utf-8")
        assert USBC_NET_COMMIT in txt, f"{path.name} missing usbc-net commit {USBC_NET_COMMIT}"
        assert MULTIPATH_COMMIT in txt, f"{path.name} missing multipath commit {MULTIPATH_COMMIT}"


def test_receipts_strict_json_and_manifest_sha256() -> None:
    manifest = _load_strict_json(RECEIPTS / "MANIFEST.json")
    entries = manifest["receipts"]
    assert len(entries) == 5

    found_neg = False
    for entry in entries:
        fpath = RECEIPTS / entry["file"]
        assert fpath.is_file(), f"Missing receipt {entry['file']}"
        _load_strict_json(fpath)  # strict RFC 8259 check
        digest = _sha256(fpath)
        assert digest == entry["sha256"], f"SHA-256 mismatch for {entry['file']}"
        if entry["file"] == "physical_usbc_blest_active_active.json":
            assert digest == NEG_CTRL_SHA256
            found_neg = True
    assert found_neg

    v2 = _load_strict_json(RECEIPTS / "physical_usbc_blest_v2_fixed.json")
    assert len(v2["runs"]) == 24
    assert sum(1 for r in v2["runs"] if r["endpoint_mode"] == "nobackup") == 12
    assert sum(1 for r in v2["runs"] if r["endpoint_mode"] == "backup") == 12
    assert all(r["rcvbuf_bytes"] == 4194304 for r in v2["runs"])
    # Explicit per-config run counts: 4 runs per config (2 nobackup + 2 backup) x 6 configs = 24
    expected_configs = (
        "default",
        "usbc_blest_v1",
        "v2_agg",
        "v2_usbc_pref",
        "v2_low_lat",
        "v2_adaptive",
    )
    for cfg in expected_configs:
        cfg_runs = [r for r in v2["runs"] if r["config"] == cfg]
        assert len(cfg_runs) == 4, f"Expected 4 runs for {cfg}, got {len(cfg_runs)}"
        assert sum(1 for r in cfg_runs if r["endpoint_mode"] == "nobackup") == 2
        assert sum(1 for r in cfg_runs if r["endpoint_mode"] == "backup") == 2
    v1_runs_in_v2 = [r for r in v2["runs"] if r["config"] == "usbc_blest_v1"]
    v1_eth_all4 = [r["tx_eth_mib"] for r in v1_runs_in_v2]
    v1_eth_nb = [r["tx_eth_mib"] for r in v1_runs_in_v2 if r["endpoint_mode"] == "nobackup"]
    v1_eth_bk_ab = next(
        r["tx_eth_mib"]
        for r in v1_runs_in_v2
        if r["endpoint_mode"] == "backup" and "node-a_to_node-b" in r["direction"]
    )
    article_norm = _norm(ARTICLE.read_text(encoding="utf-8"))
    assert "all 4 of its runs" in article_norm
    assert "all 8 of its runs" not in article_norm
    assert f"{min(v1_eth_nb):.2f}–{max(v1_eth_nb):.2f} MiB" in article_norm
    assert f"{min(v1_eth_all4):.2f}–{max(v1_eth_all4):.2f} MiB" in article_norm
    assert f"node-a → node-b = {v1_eth_bk_ab:.2f} MiB" in article_norm


def test_figures_manifest_and_article_references() -> None:
    manifest = _load_strict_json(FIGURES / "MANIFEST.json")
    entries = manifest["figures"]
    assert len(entries) == 6
    article = ARTICLE.read_text(encoding="utf-8")
    for entry in entries:
        fpath = FIGURES / entry["file"]
        assert fpath.is_file()
        assert _sha256(fpath) == entry["sha256"]
        assert fpath.stat().st_size == entry["bytes"]
        if entry["file"].endswith(".png"):
            assert f"figures/{entry['file']}" in article


def test_sha256sums_exact_coverage_and_verify() -> None:
    lines = [ln.strip() for ln in SHA256SUMS.read_text(encoding="utf-8").splitlines() if ln.strip()]
    seen: set[str] = set()
    for line in lines:
        digest, rel = line.split(None, 1)
        rel = rel.lstrip("*")
        assert rel not in seen, f"Duplicate SHA256SUMS entry: {rel}"
        fpath = ROOT / rel
        assert fpath.is_file(), f"SHA256SUMS entry missing: {rel}"
        assert _sha256(fpath) == digest, f"SHA256SUMS mismatch for {rel}"
        seen.add(rel)

    expected_files: set[str] = set()
    for p in ROOT.rglob("*"):
        if SKIP_DIRS & set(p.parts) or not p.is_file():
            continue
        rel = p.relative_to(ROOT).as_posix()
        if rel == "SHA256SUMS":
            continue
        expected_files.add(rel)

    assert seen == expected_files, (
        f"SHA256SUMS coverage mismatch: missing={sorted(expected_files - seen)}, "
        f"extra={sorted(seen - expected_files)}"
    )
    assert len(seen) == 23


def test_article_table2_all_16_rows_and_retrans_split() -> None:
    raw_article = ARTICLE.read_text(encoding="utf-8")
    headers, rows = _parse_table2_rows(raw_article)
    assert headers == [
        "Epoch & Mode",
        "Direction",
        "Config",
        "Bulk (Gbps)",
        "USB-C TX (MiB)",
        "Eth TX (MiB)",
        "RPC p50 / p95 / p99 (ms)",
        "MPTCP Retr.",
        "TCP Retr. (cli)",
        "Sender CPU (%)",
    ]
    assert len(rows) == 16  # 4 historical v1 + ALL 12 v2 nobackup (incl. usbc_blest_v1)

    def _dir_short(d: str) -> str:
        return "node-a → node-b" if "node-a_to_node-b" in d else "node-b → node-a"

    v1_aa = _load_strict_json(RECEIPTS / "physical_usbc_blest_active_active.json")
    v1_by_key = {(r[1], r[2]): r for r in rows[:4]}
    assert len(v1_by_key) == 4
    for run in v1_aa["runs"]:
        key = (_dir_short(run["direction"]), run["scheduler"])
        assert key in v1_by_key, f"Table 2 missing v1 run {key}"
        row = v1_by_key[key]
        assert "v1" in row[0]
        assert row[3] == f"{run['bulk_gbps']:.3f}"
        assert row[4] == f"{run['tx_usbc_mib']:.1f}"
        assert row[5] == f"{run['tx_eth_mib']:.1f}"
        assert row[6] == (
            f"{run['rpc_p50_ms']:.3f} / {run['rpc_p95_ms']:.3f} / {run['rpc_p99_ms']:.3f}"
        )
        assert row[7] == "n/r"
        assert row[8] == "n/r"
        assert row[9] == "n/r"

    v2 = _load_strict_json(RECEIPTS / "physical_usbc_blest_v2_fixed.json")
    v2_nobackup = [r for r in v2["runs"] if r["endpoint_mode"] == "nobackup"]
    assert len(v2_nobackup) == 12
    # Verify NO run (including usbc_blest_v1) is skipped
    row_by_key = {(r[1], r[2]): r for r in rows[4:]}
    assert len(row_by_key) == 12
    for run in v2_nobackup:
        key = (_dir_short(run["direction"]), run["config"])
        assert key in row_by_key, f"Table 2 missing v2 nobackup run {key}"
        row = row_by_key[key]
        assert row[0] == "v2 (4 MiB rcvbuf)"
        assert row[3] == f"{run['bulk_gbps']:.3f}"
        assert row[4] == f"{run['tx_usbc_mib']:.2f}"
        assert row[5] == f"{run['tx_eth_mib']:.2f}"
        rpc = run["rpc"]
        assert row[6] == f"{rpc['p50_ms']:.3f} / {rpc['p95_ms']:.3f} / {rpc['p99_ms']:.3f}"
        cli = run["cli_nstat_delta"]
        mptcp_r = cli.get("MPTcpExtMPTCPRetrans", 0)
        tcp_r = cli.get("TcpRetransSegs", 0)
        assert row[7] == str(mptcp_r)
        srv_tcp = run["srv_nstat_delta"].get("TcpRetransSegs", 0)
        expected_tcp = f"{tcp_r}*" if srv_tcp else str(tcp_r)
        assert row[8] == expected_tcp
        assert row[9] == f"{run['sender_cpu_pct']:.2f}"

    # Verify server-side TcpRetransSegs disclosure matches receipt exactly
    srv_nonzero = [
        (r["config"], _dir_short(r["direction"]), r["srv_nstat_delta"]["TcpRetransSegs"])
        for r in v2_nobackup
        if r["srv_nstat_delta"].get("TcpRetransSegs", 0) != 0
    ]
    assert srv_nonzero == [("v2_low_lat", "node-b → node-a", 2)]
    assert "srv_nstat_delta.TcpRetransSegs = 2" in _norm(raw_article)


def test_derived_ratios_backup_rootcause_and_netns_receipts() -> None:
    article = _norm(ARTICLE.read_text(encoding="utf-8"))

    # Hardware fact correction & immutable negative control
    assert "1000Mb/s" in article and "MTU 9000" in article
    assert NEG_CTRL_SHA256 in article
    assert "15.019" in article and "CLOSE-WAIT" in article
    assert "bulk_mib = 2.8 MiB exceeds tx_usbc_mib + tx_eth_mib = 0.9 MiB" in article

    # Compute exact v1 & v2 physical ratios directly from receipt JSON
    v1_aa = _load_strict_json(RECEIPTS / "physical_usbc_blest_active_active.json")
    v1_ab_def = next(
        r
        for r in v1_aa["runs"]
        if r["scheduler"] == "default" and "node-a_to_node-b" in r["direction"]
    )
    v1_ab_blest = next(
        r
        for r in v1_aa["runs"]
        if r["scheduler"] == "usbc_blest" and "node-a_to_node-b" in r["direction"]
    )
    v1_ratio = round(v1_ab_def["tx_eth_mib"] / v1_ab_blest["tx_eth_mib"])
    assert f"~{v1_ratio:,}×" in article

    v2 = _load_strict_json(RECEIPTS / "physical_usbc_blest_v2_fixed.json")
    v2_nb = {
        (r["config"], r["direction"][:6]): r
        for r in v2["runs"]
        if r["endpoint_mode"] == "nobackup"
    }
    ratio_ab = (
        v2_nb[("default", "node-a")]["tx_eth_mib"]
        / v2_nb[("v2_usbc_pref", "node-a")]["tx_eth_mib"]
    )
    ratio_ba = (
        v2_nb[("default", "node-b")]["tx_eth_mib"]
        / v2_nb[("v2_usbc_pref", "node-b")]["tx_eth_mib"]
    )
    assert f"{_round_half_up_1(ratio_ba)}–{float(_round_half_up_1(ratio_ab)):,.1f}×" in article

    uplift_ab = (
        v2_nb[("v2_agg", "node-a")]["bulk_gbps"]
        / v2_nb[("usbc_blest_v1", "node-a")]["bulk_gbps"]
        - 1
    ) * 100
    uplift_ba = (
        v2_nb[("v2_agg", "node-b")]["bulk_gbps"]
        / v2_nb[("usbc_blest_v1", "node-b")]["bulk_gbps"]
        - 1
    ) * 100
    assert f"+{uplift_ab:.1f}%" in article
    assert f"+{uplift_ba:.1f}%" in article

    # Combined 4.322 Gbps component breakdown (USB-C + Ethernet TX over 5.0 s)
    usbc_gbps = v2_nb[("v2_agg", "node-a")]["tx_usbc_mib"] * 1024 * 1024 * 8 / 5e9
    eth_gbps = v2_nb[("v2_agg", "node-a")]["tx_eth_mib"] * 1024 * 1024 * 8 / 5e9
    assert f"~{usbc_gbps:.2f} Gbps" in article
    assert f"~{eth_gbps:.2f} Gbps" in article

    # All 12 backup-flag runs
    bk = [r for r in v2["runs"] if r["endpoint_mode"] == "backup"]
    bk_ab = [r["bulk_gbps"] for r in bk if "node-a_to_node-b" in r["direction"]]
    bk_ba = [r["bulk_gbps"] for r in bk if "node-b_to_node-a" in r["direction"]]
    assert f"{min(bk_ab):.3f}–{max(bk_ab):.3f} Gbps" in article
    assert f"{min(bk_ba):.3f}–{max(bk_ba):.3f} Gbps" in article
    max_other_eth = max(r["tx_eth_mib"] for r in bk if r["tx_eth_mib"] < 10.0)
    outlier_eth = max(r["tx_eth_mib"] for r in bk)
    assert f"<= {max_other_eth:.2f} MiB" in article
    assert f"{outlier_eth:.2f} MiB" in article
    assert all(r["cli_nstat_delta"].get("MPTcpExtMPTCPRetrans", 0) == 0 for r in bk)
    assert all(r["cli_nstat_delta"].get("TcpRetransSegs", 0) == 0 for r in bk)

    # Root Cause A bundled fields & Root Cause B 7-item numbering + synthetic netns label
    rc = v2["root_causes"]
    rc_a = rc["primary_core_mptcp_backlog_livelock"]
    for frag in (
        "131072",
        "16 MiB",
        "11.6 MB",
        "909 MB",
        "44,620",
        "0.006",
        "0.004",
        "3.371",
        "3.292",
        "a7ba9265ff",
        "protocol.c:773-780",
        "2445-2455",
    ):
        assert frag in rc_a["summary"] or frag in rc_a["upstream_status"]
        assert frag in article, f"ARTICLE.md missing bundled Root Cause A value {frag!r}"
    assert len(rc["scheduler_defects_fixed"]) == 7
    assert "scheduler_defects_fixed[1..7]" in article
    assert "synthetic netns inverted_asym_joined — not physical hardware" in article

    # Synthetic netns receipts: netns_asym_v2_receipt.json
    asym_v2 = _load_strict_json(RECEIPTS / "netns_asym_v2_receipt.json")
    asym_by_sched = {r["scheduler"]: r for r in asym_v2["results"] if r["scenario"] == "asym"}
    asym_v1 = asym_by_sched["usbc_blest"]
    asym_v2_r = asym_by_sched["usbc_blest_v2"]
    asym_def = asym_by_sched["default"]
    assert f"{asym_v1['eth_spillover']['eth_bytes_sent']:,} B" in article
    assert f"{asym_v1['eth_spillover']['eth_bytes_acked']:,} B" in article
    assert f"results[].retransmits = {asym_v1['retransmits']}" in article
    assert f"results[].retransmits = {asym_v2_r['retransmits']}" in article
    assert f"results[].retransmits = {asym_def['retransmits']}" in article
    for r in asym_v2["results"]:
        if r["scheduler"] == "usbc_blest_v2" or (
            r["scheduler"] in ("default", "usbc_blest") and r["scenario"] == "asym"
        ):
            assert f"{r['goodput_mbps']:.2f}" in article

    # Synthetic netns receipts: netns_inverted_and_4modes_receipt.json (joined + extended)
    inv = _load_strict_json(RECEIPTS / "netns_inverted_and_4modes_receipt.json")
    joined = inv["joined_mp_join_verified_runs"]
    assert len(joined) == 18

    inv_runs = [r for r in joined if r["scenario"] == "inverted_asym_joined"]
    assert all(r["bulk"]["srv_nstat_delta"]["MPTcpExtMPJoinAckRx"] == 3 for r in inv_runs)
    for r in inv_runs:
        assert f"{r['bulk']['goodput_gbps']:.3f}" in article
        assert r["bulk"]["cli_nstat_delta"].get("MPTcpExtMPTCPRetrans", 0) == 0
        assert r["bulk"]["cli_nstat_delta"].get("TcpRetransSegs", 0) == 0
    inv_eth_agg = [
        r["bulk"]["per_path_tx_mib"]["eth"]
        for r in inv_runs
        if r["config"] in ("default", "v2_agg", "v2_low_lat", "v2_adaptive")
    ]
    assert f"{min(inv_eth_agg):.2f}–{max(inv_eth_agg):.2f} MiB" in article

    m3_runs = [r for r in joined if r["scenario"] == "mixed_3path_sym_delay"]
    assert all(r["bulk"]["srv_nstat_delta"]["MPTcpExtMPJoinAckRx"] == 4 for r in m3_runs)
    m3_by_cfg = {r["config"]: r for r in m3_runs}
    for cfg in ("default", "usbc_blest_v1", "v2_agg", "v2_usbc_pref", "v2_adaptive"):
        assert f"{m3_by_cfg[cfg]['bulk']['goodput_gbps']:.3f}" in article
    assert m3_by_cfg["default"]["bulk"]["cli_nstat_delta"].get("TcpRetransSegs", 0) == 1
    assert m3_by_cfg["usbc_blest_v1"]["bulk"]["cli_nstat_delta"].get("MPTcpExtMPTCPRetrans", 0) == 1
    assert "MPTcpExtMPTCPRetrans = 0, TcpRetransSegs = 1" in article
    assert "MPTcpExtMPTCPRetrans = 1, TcpRetransSegs = 0" in article

    ext = inv["extended_suite_runs"]
    assert len(ext) == 36
    ext_map = {(r["scenario"], r["config"]): r for r in ext}
    assert f"{ext_map[('asym_fwd', 'v2_agg')]['bulk']['goodput_gbps']:.3f}" in article
    assert f"{ext_map[('asym_fwd', 'default')]['bulk']['goodput_gbps']:.3f}" in article
    assert f"{ext_map[('flap_recovery', 'default')]['bulk']['goodput_gbps']:.3f}" in article
    assert f"{ext_map[('flap_recovery', 'usbc_blest_v1')]['bulk']['goodput_gbps']:.3f}" in article
    flap_v2 = [
        ext_map[("flap_recovery", c)]["bulk"]["goodput_gbps"]
        for c in ("v2_agg", "v2_usbc_pref", "v2_low_lat", "v2_adaptive")
    ]
    assert f"{min(flap_v2):.3f}–{max(flap_v2):.3f} Gbps" in article
    tg_pref = ext_map[("tight_rcvbuf_guard", "v2_usbc_pref")]["bulk"]
    tg_def = ext_map[("tight_rcvbuf_guard", "default")]["bulk"]
    assert f"{tg_pref['goodput_gbps']:.3f}" in article
    assert f"{tg_pref['per_path_tx_mib']['eth']:.2f} MiB" in article
    assert f"{tg_def['goodput_gbps']:.3f}" in article
    assert f"{tg_def['per_path_tx_mib']['eth']:.2f} MiB" in article

    # Unbundled boylenet-usbc-net summary tokens: text presence + arithmetic sanity ONLY
    # against published upstream prose (NOT verified against bundled JSON receipts).
    assert abs((2.223 / 0.925 - 1) * 100 - 140.3) < 0.2 and "+140%" in article
    assert abs((3.424 / 2.223 - 1) * 100 - 54.0) < 0.2 and "+54%" in article
    assert abs(1.159 / 0.065 - 17.83) < 0.1 and "17.8×" in article
    assert abs((2 * 0.516) / (8192 / 2910) * 100 - 36.7) < 0.2 and "36.7%" in article
    assert 254 * 1024 == 260096 and "260,096 B" in article
    assert 62 * 1024 == 63488 and "63,488 B" in article
    assert round(2.165 + 2.214, 3) == 4.379 and "4.379 Gbps" in article
    for token in (
        "925 Mbps",
        "2.03–2.06 Gbps",
        "2.223 Gbps",
        "2.80–3.33 Gbps",
        "2.82–2.84 Gbps",
        "3.424 Gbps",
        "2.165",
        "2.214",
        "2.329 Gbps",
        "3.29 Gbps",
        "3.47",
        "1.159 ms",
        "0.065 ms",
        "65 µs",
        "0.083–0.087 ms",
        "1.65%",
        "84.8%–97.4%",
        "84.4%–99.1%",
        "28/28",
        "8086:7f6e",
        "1d5c:5500",
        "516 ns",
        "Bugzilla #222348",
        "7ee645963075",
    ):
        assert token in article, f"ARTICLE.md missing unbundled usbc-net figure {token!r}"

    # All 5 EXPORT_SYMBOL_GPL symbols from patch 0003
    for sym in (
        "mptcp_subflow_active",
        "mptcp_sched_find",
        "mptcp_register_scheduler",
        "mptcp_unregister_scheduler",
        "mptcp_subflow_set_scheduled",
    ):
        assert sym in article, f"ARTICLE.md missing exported symbol {sym}"

    # Bidirectional median-RTT 73 us guard (both word orders) + positive control
    bad_median_73 = re.compile(
        r"(?:median[^\n]{0,40}\b73\b|\b73\b[^\n]{0,40}median)", re.IGNORECASE
    )
    assert bad_median_73.search("a 73 us median RTT")
    assert bad_median_73.search("median RTT of 73 us")
    assert not bad_median_73.search(article), "Unverified 73 us median RTT claim detected"
    assert "not recorded" in article.lower()
    assert "COULD NOT LOOK" in article
    assert "no separate S3" in article


def test_citation_cff_schema_zenodo_version_and_bibtex() -> None:
    cff = yaml.safe_load(CITATION.read_text(encoding="utf-8"))
    jsonschema.validate(instance=cff, schema=CFF_1_2_0_SCHEMA)
    # Positive control: root type: report MUST fail schema validation
    bad_cff = dict(cff, type="report")
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(instance=bad_cff, schema=CFF_1_2_0_SCHEMA)

    assert cff["type"] == "software"
    assert cff["license"] == "GPL-2.0-only"
    assert "repository-code" not in cff and "url" not in cff
    assert cff["version"] == EXPECTED_VERSION
    assert cff["preferred-citation"]["type"] == "report"
    assert cff["preferred-citation"]["version"] == EXPECTED_VERSION
    assert EXPECTED_TITLE_SNIPPET in cff["preferred-citation"]["title"]
    assert EXPECTED_COMBINED_SNIPPET in cff["preferred-citation"]["title"]
    assert len(cff["references"]) == 2

    zen = _load_strict_json(ZENODO)
    assert zen["upload_type"] == "publication"
    assert zen["license"] == "gpl-2.0-only"
    assert zen["access_right"] == "open"
    assert zen["version"] == EXPECTED_VERSION
    assert EXPECTED_TITLE_SNIPPET in zen["title"]
    assert EXPECTED_COMBINED_SNIPPET in zen["title"]
    assert zen["creators"][0]["name"] == "Boyle, Matthew"

    pyproj_txt = PYPROJECT.read_text(encoding="utf-8")
    assert f'version = "{EXPECTED_VERSION}"' in pyproj_txt

    article_txt = ARTICLE.read_text(encoding="utf-8")
    assert f"**Version:** `{EXPECTED_VERSION}`" in article_txt
    assert EXPECTED_TITLE_SNIPPET in article_txt.splitlines()[0]
    assert EXPECTED_COMBINED_SNIPPET in article_txt.splitlines()[0]
    assert EXPECTED_TITLE_SNIPPET in README.read_text(encoding="utf-8")

    # Parse every @entry{key, in references.bib and require citation + References section entry
    bib = BIB.read_text(encoding="utf-8")
    assert bib.count("{") == bib.count("}")
    keys = re.findall(r"^@\w+\{([^,\s]+),", bib, flags=re.MULTILINE)
    assert len(keys) == 10
    body, _, refs_section = article_txt.partition("## References")
    assert refs_section, "ARTICLE.md missing '## References' section"
    for key in keys:
        assert f"[@{key}]" in body, f"Uncited BibTeX key in ARTICLE.md body: {key}"
        assert f"[@{key}]" in refs_section, f"Missing BibTeX key in References section: {key}"


def test_opsec_hygiene_self_test_and_repo_scan() -> None:
    private_ip = re.compile(
        r"(?<![\d.])(?:"
        + r"10\.\d{1,3}\.\d{1,3}\.\d{1,3}"
        + r"|172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3}"
        + r"|192\.168\.\d{1,3}\.\d{1,3}"
        + r"|100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d{1,3}\.\d{1,3}"
        + r")(?![\d.])"
    )
    home_path = re.compile(r"/ho" + r"me/[a-zA-Z0-9._-]+")
    email_re = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
    mac_re = re.compile(r"\b[0-9a-fA-F]{2}(?::[0-9a-fA-F]{2}){5}\b")
    secret_re = re.compile(
        r"(?:"
        + r"gh" + r"p_[A-Za-z0-9]{20,}"
        + r"|gh" + r"o_[A-Za-z0-9]{20,}"
        + r"|github_" + r"pat_[A-Za-z0-9_]{20,}"
        + r"|sk" + r"-[A-Za-z0-9]{20,}"
        + r"|AK" + r"IA[0-9A-Z]{16}"
        + r"|BEGIN [A-Z ]*PRI" + r"VATE KEY"
        + r")"
    )
    fleet_re = re.compile(
        r"\b(?:" + r"no" + r"de3" + r"|b" + r"m-[a-z0-9]+" + r"|es" + r"xi" + r")\b",
        re.IGNORECASE,
    )

    # Positive controls proving each regex catches synthetic leaks
    assert private_ip.search("192." + "168.1.10")
    assert private_ip.search("100." + "64.0.1")
    assert home_path.search("/ho" + "me/alice")
    assert email_re.search("alice" + "@example.org")
    assert mac_re.search("aa:bb:" + "cc:dd:ee:ff")
    assert secret_re.search("gh" + "p_" + "A" * 24)
    assert fleet_re.search("no" + "de3")

    for p in ROOT.rglob("*"):
        if SKIP_DIRS & set(p.parts) or not p.is_file() or p.suffix == ".png":
            continue
        txt = p.read_text(encoding="utf-8")
        assert not private_ip.search(txt), f"Private/CGNAT IPv4 found in {p}"
        assert not home_path.search(txt), f"Absolute home path found in {p}"
        for em in email_re.findall(txt):
            assert em.endswith("@users.noreply.github.com"), f"Non-noreply email {em} in {p}"
        assert not mac_re.search(txt), f"MAC address found in {p}"
        assert not secret_re.search(txt), f"Secret/token pattern found in {p}"
        assert not fleet_re.search(txt), f"Internal fleet term found in {p}"

    # External boylenet-bench opsec-check (sibling staging checkout or PATH)
    cli_cmd: list[str] | None = None
    exe = shutil.which("boylenet-bench")
    if exe:
        cli_cmd = [exe]
    else:
        sibling_src = ROOT.parent / "boylenet-bench" / "src"
        if (sibling_src / "boylenet_bench" / "cli.py").is_file():
            cli_cmd = [sys.executable, "-m", "boylenet_bench.cli"]

    if cli_cmd is None:
        pytest.skip("boylenet-bench CLI not installed or present in sibling staging directory")

    env = dict(os.environ)
    sibling_src = ROOT.parent / "boylenet-bench" / "src"
    if sibling_src.is_dir():
        env["PYTHONPATH"] = str(sibling_src) + (
            os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
        )

    st = subprocess.run(
        [*cli_cmd, "opsec-check", "--self-test"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert st.returncode == 0, f"opsec-check --self-test failed: {st.stdout}\n{st.stderr}"

    scan = subprocess.run(
        [*cli_cmd, "opsec-check", str(ROOT)],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert scan.returncode == 0, f"opsec-check failed: {scan.stdout}\n{scan.stderr}"
    assert "0 finding(s)" in scan.stdout
