"""Automated consistency, CFF 1.2.0 schema, checksum, binary-GiB, hype, and OPSEC tests for Publication #3.

Standalone checks (always run with zero external checkout required):
  - ``CITATION.cff`` CFF 1.2.0 ``jsonschema`` validation (with Rule 7 positive control rejecting root ``type: report``)
  - Uniform ``1.0.0`` version alignment across ``pyproject.toml``, ``CITATION.cff``, ``.zenodo.json``,
    ``ARTICLE.md``, ``README.md``, and ``references.bib``
  - ``SHA256SUMS`` completeness across all tracked deliverables, ``figures/MANIFEST.json``, and relative links
  - Binary ``MiB <-> GiB`` conversions (``GiB == MiB / 1024``) and required honest-disclosure tokens
  - Prohibited hype and ``PENDING_*`` scans with Rule 7 positive controls
  - Zero absolute symlinks and embedded self-contained regex OPSEC scan with Rule 7 positive controls

Source-receipt checks (run whenever ``BOYLENET_TURING_REPO`` or a local ``boylenet-turing`` checkout
is present; explicitly ``pytest.skip`` otherwise):
  - SHA-256, byte size, and strict RFC 8259 JSON verification for all 53 receipts (52 JSON + 1 TXT)
  - Cross-checks of headline metrics and table cells in ``ARTICLE.md`` against the raw receipts
  - External ``boylenet-bench opsec-check --self-test`` and ``opsec-check .`` when installed/sibling
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import statistics
import subprocess
import sys
from pathlib import Path
from typing import Any

import jsonschema
import pytest
import yaml

BUNDLE_ROOT = Path(__file__).resolve().parents[1]
PINNED_COMMIT = "da38d6222c5765f6c509d1daa2ede67fd46c9c7e"
EXPECTED_VERSION = "1.0.0"
AUTHOR_EMAIL = "132790785+mcboyle@users.noreply.github.com"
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

# Faithful subset of Citation File Format (CFF) 1.2.0 enforcing root type in
# {software, dataset} only, preferred-citation, and strict additionalProperties.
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
                    "type": {"enum": ["software", "dataset", "report", "article", "misc"]},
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
)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _assert_finite(value: Any, label: str) -> None:
    if isinstance(value, float):
        assert math.isfinite(value), f"Non-finite float {value!r} at {label}"
    elif isinstance(value, dict):
        for k, v in value.items():
            _assert_finite(v, f"{label}.{k}")
    elif isinstance(value, list):
        for i, item in enumerate(value):
            _assert_finite(item, f"{label}[{i}]")


def _load_strict_json(path: Path) -> dict[str, Any]:
    def _reject_const(token: str) -> None:
        raise ValueError(f"Disallowed JSON constant {token!r} in {path.name}")

    data = json.loads(path.read_text(encoding="utf-8"), parse_constant=_reject_const)
    assert isinstance(data, dict) and data, f"Expected non-empty JSON object in {path.name}"
    _assert_finite(data, path.name)
    return data


def _extract_float(pattern: str, text: str, label: str) -> float:
    m = re.search(pattern, text)
    assert m is not None, f"Could not parse {label!r} from ARTICLE.md using {pattern!r}"
    return float(m.group(1).replace(",", ""))


def _extract_pair(pattern: str, text: str, label: str) -> tuple[float, float]:
    m = re.search(pattern, text)
    assert m is not None, f"Could not parse {label!r} from ARTICLE.md using {pattern!r}"
    return float(m.group(1).replace(",", "")), float(m.group(2).replace(",", ""))


def _markdown_files() -> list[Path]:
    files = sorted(BUNDLE_ROOT.glob("*.md"))
    assert len(files) >= 2, f"Positive control failed: found only {files}"
    return files


def _resolve_receipts_dir() -> Path:
    env_repo = os.environ.get("BOYLENET_TURING_REPO")
    if env_repo:
        receipts = Path(env_repo) / "benchmarks" / "receipts"
        assert receipts.is_dir(), f"BOYLENET_TURING_REPO set to {env_repo!r} but {receipts} missing"
        return receipts
    candidates = [
        Path("/var/tmp") / "boylenet-turing-repo",
        BUNDLE_ROOT.parent / "boylenet-turing",
    ]
    for cand in candidates:
        receipts = cand / "benchmarks" / "receipts"
        if receipts.is_dir():
            return receipts
    pytest.skip("No local boylenet-turing checkout found (set BOYLENET_TURING_REPO to verify raw receipts)")


def _walk_telemetry_blocks(obj: Any) -> list[dict[str, Any]]:
    hits: list[dict[str, Any]] = []
    if isinstance(obj, dict):
        if "max_temp_c" in obj and isinstance(obj["max_temp_c"], (int, float)):
            hits.append(obj)
        for v in obj.values():
            hits.extend(_walk_telemetry_blocks(v))
    elif isinstance(obj, list):
        for item in obj:
            hits.extend(_walk_telemetry_blocks(item))
    return hits


def test_source_receipts_manifest_and_strict_json() -> None:
    receipts_dir = _resolve_receipts_dir()
    manifest = _load_strict_json(BUNDLE_ROOT / "receipts" / "MANIFEST.json")
    assert manifest["source_commit"] == PINNED_COMMIT
    assert manifest["json_receipt_count"] == 52
    assert manifest["text_receipt_count"] == 1
    assert manifest["total_receipt_files"] == 53
    assert len(manifest["receipts"]) == 53

    actual_files = sorted(p.name for p in receipts_dir.iterdir() if p.is_file() and p.suffix in (".json", ".txt"))
    assert actual_files == sorted(e["filename"] for e in manifest["receipts"])

    for entry in manifest["receipts"]:
        p = receipts_dir / entry["filename"]
        assert p.stat().st_size == entry["bytes"], f"Size mismatch for {entry['filename']}"
        assert _sha256_file(p) == entry["sha256"], f"SHA-256 mismatch for {entry['filename']}"
        if entry["kind"] == "json":
            _load_strict_json(p)


def test_figures_manifest_sha256sums_and_markdown_links() -> None:
    fig_manifest = _load_strict_json(BUNDLE_ROOT / "figures" / "MANIFEST.json")
    assert fig_manifest["source_commit"] == PINNED_COMMIT
    assert fig_manifest["figure_count"] == 9

    src_repo: Path | None = None
    env_repo = os.environ.get("BOYLENET_TURING_REPO")
    if env_repo:
        src_repo = Path(env_repo)
    else:
        for cand in (Path("/var/tmp") / "boylenet-turing-repo", BUNDLE_ROOT.parent / "boylenet-turing"):
            if (cand / "charts").is_dir():
                src_repo = cand
                break

    for entry in fig_manifest["figures"]:
        local_fig = BUNDLE_ROOT / "figures" / entry["filename"]
        assert local_fig.is_file(), f"Missing local figure: {entry['filename']}"
        assert local_fig.stat().st_size == entry["bytes"]
        assert _sha256_file(local_fig) == entry["sha256"]
        if src_repo is not None:
            src_fig = src_repo / entry["source_path"]
            assert _sha256_file(src_fig) == entry["sha256"], f"Figure drifted from source: {entry['filename']}"

    sums_lines = [
        ln.strip() for ln in (BUNDLE_ROOT / "SHA256SUMS").read_text(encoding="utf-8").splitlines() if ln.strip()
    ]
    covered: set[str] = set()
    for line in sums_lines:
        expected_hash, rel_path = line.split(None, 1)
        rel_path = rel_path.lstrip("*").strip()
        target = BUNDLE_ROOT / rel_path
        assert target.is_file(), f"SHA256SUMS missing file: {rel_path}"
        assert _sha256_file(target) == expected_hash, f"SHA256SUMS mismatch: {rel_path}"
        covered.add(rel_path)

    # Every tracked deliverable (except SHA256SUMS itself) must be checksum-verified
    ls_proc = subprocess.run(
        ["git", "-C", str(BUNDLE_ROOT), "ls-files"],
        capture_output=True,
        text=True,
        check=False,
    )
    if ls_proc.returncode == 0:
        tracked = {ln.strip() for ln in ls_proc.stdout.splitlines() if ln.strip() and ln.strip() != "SHA256SUMS"}
        missing_from_sums = sorted(tracked - covered)
        assert missing_from_sums == [], f"Tracked files missing from SHA256SUMS: {missing_from_sums}"
    assert len(covered) >= 20, f"Positive control failed: SHA256SUMS covers only {len(covered)} files"

    article = (BUNDLE_ROOT / "ARTICLE.md").read_text(encoding="utf-8")
    embedded = set(re.findall(r"!\[[^\]]*\]\((figures/[A-Za-z0-9_.-]+\.png)\)", article))
    expected = {f"figures/{e['filename']}" for e in fig_manifest["figures"]}
    assert embedded == expected, (
        f"Embedded figures mismatch: missing={expected - embedded}, extra={embedded - expected}"
    )

    for md in _markdown_files():
        text = md.read_text(encoding="utf-8")
        for target in re.findall(r"\]\(((?!https?://|#)[^)]+)\)", text):
            assert (BUNDLE_ROOT / target).exists(), f"{md.name}: broken relative link {target!r}"


def test_citation_cff_schema_and_metadata_version_alignment() -> None:
    cff_txt = (BUNDLE_ROOT / "CITATION.cff").read_text(encoding="utf-8")
    cff = yaml.safe_load(cff_txt)
    jsonschema.validate(instance=cff, schema=CFF_1_2_0_SCHEMA)

    # Rule 7 positive control: CFF 1.2.0 prohibits root type: report
    bad_cff = dict(cff, type="report")
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(instance=bad_cff, schema=CFF_1_2_0_SCHEMA)

    assert cff["type"] == "software"
    assert cff["version"] == EXPECTED_VERSION
    assert cff["license"] == "Apache-2.0"
    assert cff["preferred-citation"]["type"] == "report"
    assert cff["preferred-citation"]["version"] == EXPECTED_VERSION
    assert PINNED_COMMIT in cff_txt
    assert AUTHOR_EMAIL in cff_txt

    zen = _load_strict_json(BUNDLE_ROOT / ".zenodo.json")
    assert zen["version"] == EXPECTED_VERSION
    assert PINNED_COMMIT in zen["description"]
    assert zen["creators"] == [{"name": "Boyle, Matthew", "affiliation": "Boylenet Labs"}]
    assert zen["license"] == "apache-2.0"

    pyproj = (BUNDLE_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert f'version = "{EXPECTED_VERSION}"' in pyproj

    article = (BUNDLE_ROOT / "ARTICLE.md").read_text(encoding="utf-8")
    assert f"**Version:** `{EXPECTED_VERSION}`" in article
    assert "1.0.0-draft" not in article

    readme = (BUNDLE_ROOT / "README.md").read_text(encoding="utf-8")
    assert f"**Version:** `{EXPECTED_VERSION}`" in readme

    bib = (BUNDLE_ROOT / "references.bib").read_text(encoding="utf-8")
    assert PINNED_COMMIT in bib
    assert "9ef98fcb506bb1e2fe3cece50935e2935bf6b124" in bib
    assert "4558dc36ecd503fd26057bce1f19aac73956f1d0" in bib
    assert "Boyle, Matthew" in bib
    assert f"version     = {{{EXPECTED_VERSION}}}" in bib
    assert "@software{" not in bib, "Use plain-BibTeX-compatible @misc instead of BibLaTeX @software"
    assert bib.count("{") == bib.count("}")
    for key in ("dao2022flashattention", "dao2023flashattention2", "zhang2024sageattention"):
        assert key in bib, f"Missing foundational paper citation: {key}"

    lic = (BUNDLE_ROOT / "LICENSE").read_text(encoding="utf-8")
    assert "Copyright 2026 Matthew Boyle / Boylenet Labs" in lic
    assert "mag-roce-kv contributors" not in lic


def test_zero_prohibited_hype_and_pending_markers() -> None:
    pending_re = re.compile(r"\bPENDING_[A-Z0-9_]+\b")
    # Rule 7 positive controls
    assert any(p.search("a world-record speedup") for p in PROHIBITED_HYPE_PATTERNS)
    assert pending_re.search("PENDING_AUDIT")

    violations: list[str] = []
    scanned = 0
    for md in _markdown_files():
        text = md.read_text(encoding="utf-8")
        scanned += len(text)
        for lineno, line in enumerate(text.splitlines(), 1):
            for pat in PROHIBITED_HYPE_PATTERNS:
                m = pat.search(line)
                if m:
                    violations.append(f"{md.name}:{lineno}: hype {m.group(0)!r}")
            pm = pending_re.search(line)
            if pm:
                violations.append(f"{md.name}:{lineno}: pending {pm.group(0)!r}")
    assert scanned > 15_000, f"Positive control failed: scanned only {scanned} chars"
    assert violations == [], "Violations found:\n" + "\n".join(violations)


def test_mib_to_gib_binary_conversions_and_preserved_labels() -> None:
    article = (BUNDLE_ROOT / "ARTICLE.md").read_text(encoding="utf-8")
    pair_re = re.compile(
        r"(?<!\d)(\d[\d,]*(?:\.\d+)?)\s*MiB\s*(?:=|\(|/|≈)\s*(?:[-+~`*\s]*)(\d+(?:\.\d+)?)\s*GiB",
        re.IGNORECASE,
    )
    rev_re = re.compile(
        r"(?<!\d)(\d+(?:\.\d+)?)\s*GiB[)`*\s]*(?:=|\(|≈)\s*(?:[-+~`*\s]*)(\d[\d,]*(?:\.\d+)?)\s*MiB",
        re.IGNORECASE,
    )
    errors: list[str] = []
    checked = 0
    for lineno, line in enumerate(article.splitlines(), 1):
        for m in pair_re.finditer(line):
            mib, gib = float(m.group(1).replace(",", "")), float(m.group(2))
            checked += 1
            if abs(gib - mib / 1024.0) > 0.01:
                errors.append(f"ARTICLE.md:{lineno}: {mib} MiB vs {gib} GiB (expected {mib / 1024.0:.3f})")
        for m in rev_re.finditer(line):
            gib, mib = float(m.group(1)), float(m.group(2).replace(",", ""))
            checked += 1
            if abs(gib - mib / 1024.0) > 0.01:
                errors.append(f"ARTICLE.md:{lineno}: {gib} GiB vs {mib} MiB (expected {mib / 1024.0:.3f})")
    assert checked >= 5, f"Positive control failed: only checked {checked} MiB/GiB pairs"
    assert errors == [], "\n".join(errors)

    for required in (
        "SKIPPED_VRAM_SPILL",
        "SKIPPED_THERMAL",
        "NONFINITE_OUTPUT",
        "OutOfResources: 98304 > 65536 B",
        "RLIMIT_MEMLOCK",
        "transport/mag_roce_kv/csrc/roce_rdma_xfer.c:958,960,1000",
        "m3_arc_vulkan_swarm_clean.json",
        "NO-GO",
        "synthetic KV slabs",
        "COULD NOT LOOK",
        "async0x42/Qwen3-1.7B-exl3_4.0bpw",
        "Huihui Qwen3.6 35B A3B Claude 4.7 Opus Abliterated",
        "gemma-4-26b-a4b-it-ultra-uncensored-heretic-q3_k_l:21998d43485e",
        "15900/15900",
        "<pad>",
        AUTHOR_EMAIL,
        PINNED_COMMIT,
    ):
        assert required in article, f"Missing required honest-disclosure token in ARTICLE.md: {required!r}"


def test_headline_numbers_match_source_turing_receipts() -> None:
    receipts_dir = _resolve_receipts_dir()
    article = (BUNDLE_ROOT / "ARTICLE.md").read_text(encoding="utf-8")
    errors: list[str] = []

    def _chk(label: str, claimed: float, expected: float, tol: float = 0.05) -> None:
        if abs(claimed - expected) > tol:
            errors.append(f"{label}: ARTICLE={claimed} vs receipt={expected:.4f} (tol={tol})")

    # 1. P0-A FlashAttention-Turing 3-way (2080 Ti & T4)
    p0a_rtx_raw = (receipts_dir / "p0a_2080ti_3way.json").read_text(encoding="utf-8")
    p0a_rtx = _load_strict_json(receipts_dir / "p0a_2080ti_3way.json")
    _chk(
        "2080Ti SwPowerCap count",
        _extract_float(r"`(\d+)` NVML `SwPowerCap` hits", article, "2080Ti SwPowerCap"),
        p0a_rtx_raw.count("SwPowerCap"),
        tol=0,
    )
    rtx_s512 = next(r for r in p0a_rtx["e2e_qwen3_1_7b_3way"]["prefill"] if r["seq_len"] == 512)
    rtx_s4096 = next(r for r in p0a_rtx["e2e_qwen3_1_7b_3way"]["prefill"] if r["seq_len"] == 4096)
    _chk(
        "2080Ti S=512 C/B",
        _extract_float(r"\| `512` \|[^\n]*?\*\*`([\d.]+)x` \(`-3\.81%`\)\*\*", article, "2080Ti S=512 C/B"),
        rtx_s512["speedup_C_vs_B_x"],
        tol=0.001,
    )
    _chk(
        "2080Ti S=4096 B/A",
        _extract_float(r"already delivers `([\d.]+)x`", article, "2080Ti B/A"),
        rtx_s4096["speedup_B_vs_A_x"],
        tol=0.01,
    )
    _chk(
        "2080Ti S=4096 C/A",
        _extract_float(r"\*\*`([\d.]+)x`\*\* \| `1\.0611x`", article, "2080Ti C/A"),
        rtx_s4096["speedup_C_vs_A_x"],
        tol=0.01,
    )
    _chk(
        "2080Ti S=4096 C/B",
        _extract_float(r"\*\*`([\d.]+)x` \(`\+0\.77%`\)\*\*", article, "2080Ti C/B"),
        rtx_s4096["speedup_C_vs_B_x"],
        tol=0.001,
    )
    _chk(
        "2080Ti S=4096 delta_C_vs_B_pct",
        _extract_float(r"delta_C_vs_B_pct` reports `([\d.]+)%`", article, "delta_C_vs_B_pct"),
        rtx_s4096["delta_C_vs_B_pct"],
        tol=0.005,
    )
    _chk(
        "2080Ti S=4096 B==C VRAM",
        rtx_s4096["backends"]["B_upstream"]["peak_alloc_mib"],
        rtx_s4096["backends"]["C_patched"]["peak_alloc_mib"],
        tol=0.01,
    )
    for dim in (64, 96, 128):
        med = statistics.median(r["speedup_C_vs_B_x"] for r in p0a_rtx["kernel_3way"]["rows"] if r["D"] == dim)
        claimed = _extract_float(
            rf"RTX 2080 Ti `C/B`:[^\n]*?`D={dim}`[^\n]*?median `([\d.]+)x`", article, f"2080Ti D={dim} med"
        )
        _chk(f"2080Ti D={dim} med", claimed, med, tol=0.0005)

    p0a_t4 = _load_strict_json(receipts_dir / "p0a_t4_3way.json")
    assert p0a_t4["thermal_purity_audit"]["residual_ge80c_or_throttled_after_rerun_count"] == 0
    assert p0a_t4["thermal_purity_audit"]["rejected_original_count"] == 76
    t4_pf_ok = [
        bd
        for row in p0a_t4["e2e_qwen3_1_7b_3way"]["prefill"]
        for bd in row["backends"].values()
        if bd.get("status") != "SKIPPED_VRAM_SPILL"
    ]
    assert len(t4_pf_ok) == 23
    assert sum(1 for bd in t4_pf_ok if max(bd.get("pre_temp_c_range", [0])) > 66.0) == 19
    assert sum(1 for bd in t4_pf_ok if "SwPowerCap" in str(bd.get("non_idle_throttles", []))) == 22
    assert "19/23" in article and "22/23" in article

    t4_s4096 = next(r for r in p0a_t4["e2e_qwen3_1_7b_3way"]["prefill"] if r["seq_len"] == 4096)
    t4_s8192 = next(r for r in p0a_t4["e2e_qwen3_1_7b_3way"]["prefill"] if r["seq_len"] == 8192)
    _chk(
        "T4 S=4096 C/A",
        _extract_float(r"C/A=([\d.]+)x` at `S=4096`", article, "T4 S=4096 C/A"),
        t4_s4096["speedup_C_vs_A_x"],
        tol=0.01,
    )
    _chk(
        "T4 S=8192 C/A",
        _extract_float(r"C/A=([\d.]+)x` at `S=8192`", article, "T4 S=8192 C/A"),
        t4_s8192["speedup_C_vs_A_x"],
        tol=0.01,
    )
    for dim in (64, 96, 128):
        med = statistics.median(r["speedup_C_vs_B_x"] for r in p0a_t4["kernel_3way"]["rows"] if r["D"] == dim)
        claimed = _extract_float(
            rf"Tesla T4 `C/B`:[^\n]*?`D={dim}`[^\n]*?median `([\d.]+)x`", article, f"T4 D={dim} med"
        )
        _chk(f"T4 D={dim} med", claimed, med, tol=0.0005)
    gains = [
        (
            r["backends"]["A_sdpa_eff"]["decode_tok_s"]["median"] / r["backends"]["A_sdpa"]["decode_tok_s"]["median"]
            - 1.0
        )
        * 100.0
        for r in p0a_t4["e2e_qwen3_1_7b_3way"]["decode"]
    ]
    g_lo, g_hi = _extract_pair(r"autoregressive decode by \*\*`\+([\d.]+)%–([\d.]+)%`\*\*", article, "T4 decode bonus")
    _chk("T4 decode bonus min", g_lo, min(gains), tol=0.1)
    _chk("T4 decode bonus max", g_hi, max(gains), tol=0.1)

    # P0-A PPL values & T4 math_reasoning_nat greedy parity disclosure
    for p0a_tag, p0a_obj in (("2080Ti", p0a_rtx), ("T4", p0a_t4)):
        ppl_vals = [
            p0a_obj["e2e_qwen3_1_7b_3way"]["perplexity"][arm]["ppl"]["median"]
            for arm in ("A_sdpa", "A_sdpa_eff", "B_upstream", "C_patched")
        ]
        m_ppl = re.search(r"PPL `([\d.]+) / ([\d.]+) / ([\d.]+) / ([\d.]+)`", article)
        assert m_ppl is not None, "Could not parse P0-A PPL quadruple"
        for i, exp in enumerate(ppl_vals, 1):
            _chk(f"P0-A {p0a_tag} PPL[{i}]", float(m_ppl.group(i)), exp, tol=0.0002)

    t4_math = next(r for r in p0a_t4["e2e_qwen3_1_7b_3way"]["decode"] if r.get("label") == "math_reasoning_nat")
    tp = t4_math["token_parity_128"]
    assert tp["C_vs_B"]["exact_match_count"] == 128
    assert tp["B_vs_A"]["exact_match_count"] == 48 and tp["C_vs_A"]["exact_match_count"] == 48
    assert tp["C_vs_Aeff"]["exact_match_count"] == 14 and tp["Aeff_vs_A"]["exact_match_count"] == 17
    for tok in ("`48/128`", "`14/128`", "`17/128`"):
        assert tok in article, f"Missing T4 greedy parity disclosure {tok}"

    # CUDAGraph max_abs_diff & guards
    cg = _load_strict_json(receipts_dir / "p0a_cudagraph_and_guards.json")
    gkeys = [
        k for k in cg["hosts"]["rtx_2080_ti"]["B_upstream"]["guards_and_edge_cases"] if k != "accuracy_gqa_16_8_s512"
    ]
    assert (
        sum(1 for k in gkeys if cg["hosts"]["rtx_2080_ti"]["B_upstream"]["guards_and_edge_cases"][k]["guard_pass"]) == 2
    )
    assert (
        sum(1 for k in gkeys if cg["hosts"]["rtx_2080_ti"]["C_patched"]["guards_and_edge_cases"][k]["guard_pass"]) == 7
    )
    b_diffs = [
        v
        for h in cg["hosts"].values()
        for entry in h["B_upstream"]["cudagraph"].values()
        if isinstance(entry, dict)
        for k, v in entry.items()
        if "max_abs_diff" in k and isinstance(v, (int, float))
    ]
    c_rtx_diffs = [
        v
        for entry in cg["hosts"]["rtx_2080_ti"]["C_patched"]["cudagraph"].values()
        if isinstance(entry, dict)
        for k, v in entry.items()
        if "max_abs_diff" in k and isinstance(v, (int, float))
    ]
    c_t4_diffs = [
        v
        for entry in cg["hosts"]["tesla_t4"]["C_patched"]["cudagraph"].values()
        if isinstance(entry, dict)
        for k, v in entry.items()
        if "max_abs_diff" in k and isinstance(v, (int, float))
    ]
    cg_lo, cg_hi = _extract_pair(r"max_abs_diff = ([\d.]+)–([\d.]+)", article, "CUDAGraph B max_abs_diff range")
    _chk("CG B min diff", cg_lo, min(b_diffs), tol=0.001)
    _chk("CG B max diff", cg_hi, max(b_diffs), tol=0.001)
    _chk(
        "CG B T4 d64 replay2",
        2.941406,
        cg["hosts"]["tesla_t4"]["B_upstream"]["cudagraph"]["fwd_d64_causal"]["replay2_mutated_max_abs_diff"],
        tol=1e-6,
    )
    _chk(
        "CG C 2080Ti max diff",
        _extract_float(r"max_abs_diff <= ([\d.]+)` 2080 Ti", article, "CG C 2080Ti max"),
        max(c_rtx_diffs),
        tol=1e-6,
    )
    _chk("CG C T4 max diff", _extract_float(r"<= ([\d.]+)` T4", article, "CG C T4 max"), max(c_t4_diffs), tol=1e-6)

    # 2. P0-C ExLlamaV3 72-shape crossover & HMMA ratios
    p0c_rtx = _load_strict_json(receipts_dir / "p0c_2080ti_crossover.json")["results"]
    rtx_w64 = sum(
        1
        for r in p0c_rtx
        if r["impls"]["exl3_cfg64"]["tflops_median"]
        > max(
            r["impls"]["cublas_fp32acc"]["tflops_median"],
            r["impls"]["cublas_fp16acc"]["tflops_median"],
            r["impls"]["ext_hgemm"]["tflops_median"],
        )
    )
    rtx_w128 = sum(
        1
        for r in p0c_rtx
        if r["impls"]["exl3_cfg128"]["tflops_median"]
        > max(
            r["impls"]["cublas_fp32acc"]["tflops_median"],
            r["impls"]["cublas_fp16acc"]["tflops_median"],
            r["impls"]["ext_hgemm"]["tflops_median"],
        )
    )
    _chk(
        "P0-C 2080Ti cfg64 wins",
        _extract_float(r"wins only \*\*`(\d+)/72` shapes on RTX 2080 Ti\*\*", article, "P0-C 2080Ti wins"),
        rtx_w64,
        tol=0,
    )
    _chk(
        "P0-C 2080Ti cfg128 wins",
        _extract_float(r"Config<128,true>` wins \*\*`(\d+)/72`\*\*", article, "P0-C cfg128 wins"),
        rtx_w128,
        tol=0,
    )
    r14336 = next(r for r in p0c_rtx if (r["m"], r["n"], r["k"]) == (128, 4096, 14336))
    _chk(
        "P0-C (128,4096,14336) cfg64",
        _extract_float(r"\(128, 4096, 14336\)` \| `([\d.]+)`", article, "P0-C 14336 cfg64"),
        r14336["impls"]["exl3_cfg64"]["tflops_median"],
        tol=0.01,
    )
    r160 = next(r for r in p0c_rtx if (r["m"], r["n"], r["k"]) == (160, 4096, 11008))
    r4096 = next(r for r in p0c_rtx if (r["m"], r["n"], r["k"]) == (4096, 4096, 11008))
    c160, b160 = _extract_pair(r"M >= 160` \(`([\d.]+)` vs `([\d.]+) TF`\)", article, "P0-C M=160 collapse")
    c4096, b4096 = _extract_pair(r"M=4096` \(`([\d.]+)` vs `([\d.]+) TF`\)", article, "P0-C M=4096 collapse")
    _chk("P0-C M=160 cfg64", c160, r160["impls"]["exl3_cfg64"]["tflops_median"], tol=0.01)
    _chk("P0-C M=160 ext", b160, r160["impls"]["ext_hgemm"]["tflops_median"], tol=0.01)
    _chk("P0-C M=4096 cfg64", c4096, r4096["impls"]["exl3_cfg64"]["tflops_median"], tol=0.01)
    _chk("P0-C M=4096 cuBLAS f16", b4096, r4096["impls"]["cublas_fp16acc"]["tflops_median"], tol=0.01)

    p0c_t4 = _load_strict_json(receipts_dir / "p0c_t4_crossover.json")["results"]
    t4_w64 = sum(
        1
        for r in p0c_t4
        if r["impls"]["exl3_cfg64"]["tflops_median"]
        > max(
            r["impls"]["cublas_fp32acc"]["tflops_median"],
            r["impls"]["cublas_fp16acc"]["tflops_median"],
            r["impls"]["ext_hgemm"]["tflops_median"],
        )
    )
    t4_w128 = sum(
        1
        for r in p0c_t4
        if r["impls"]["exl3_cfg128"]["tflops_median"]
        > max(
            r["impls"]["cublas_fp32acc"]["tflops_median"],
            r["impls"]["cublas_fp16acc"]["tflops_median"],
            r["impls"]["ext_hgemm"]["tflops_median"],
        )
    )
    _chk(
        "P0-C T4 losses",
        _extract_float(r"\*\*`(\d+)/72` shapes lose on Tesla T4\*\*", article, "P0-C T4 losses"),
        len(p0c_t4) - t4_w64,
        tol=0,
    )
    _chk(
        "P0-C T4 cfg128 wins",
        _extract_float(r"Config<128,true>` also wins \*\*`(\d+)/72`\*\*", article, "P0-C T4 cfg128 wins"),
        t4_w128,
        tol=0,
    )
    cliff = next(r for r in p0c_t4 if (r["m"], r["n"], r["k"]) == (4096, 11008, 4096))
    _chk(
        "P0-C T4 cliff cfg128",
        _extract_float(r"wins \*\*`1/72`\*\* at \*\*`([\d.]+) TF`\*\*", article, "T4 cliff cfg128"),
        cliff["impls"]["exl3_cfg128"]["tflops_median"],
        tol=0.005,
    )
    _chk(
        "P0-C T4 cliff cfg64",
        _extract_float(r"cfg64` reaches `([\d.]+) TF`", article, "T4 cliff cfg64"),
        cliff["impls"]["exl3_cfg64"]["tflops_median"],
        tol=0.005,
    )
    _chk(
        "P0-C T4 cliff cuBLAS",
        _extract_float(r"anomalous cliff to \*\*`([\d.]+) TF`\*\*", article, "P0-C T4 cliff"),
        cliff["impls"]["cublas_fp32acc"]["tflops_median"],
        tol=0.005,
    )

    occ = _load_strict_json(receipts_dir / "p0c_occupancy_ptxas.json")["devices"]
    _chk(
        "HMMA 2080Ti f32/f16",
        _extract_float(r"HMMA at \*\*`([\d.]+)x`\*\*", article, "HMMA 2080Ti"),
        occ["rtx_2080_ti"]["rate_probe"]["ratio_f32_over_f16"],
        tol=0.0005,
    )
    _chk(
        "HMMA T4 f32/f16",
        _extract_float(r"executes both at \*\*`([\d.]+)x`\*\*", article, "HMMA T4"),
        occ["tesla_t4"]["rate_probe"]["ratio_f32_over_f16"],
        tol=0.0005,
    )

    # 3. Humming, FA75, SageAttention Amdahl roofline
    hf4_2080 = _load_strict_json(receipts_dir / "humming_fork4_2080ti.json")
    hf4_t4 = _load_strict_json(receipts_dir / "humming_fork4_t4_full.json")
    h2080_p = _load_strict_json(receipts_dir / "humming_2080ti_patch.json")
    h2080_np = _load_strict_json(receipts_dir / "humming_2080ti_nopatch.json")
    _chk(
        "Humming 2080Ti W4A4 gs=0",
        _extract_float(r"up to \*\*`([\d.]+) TOPS`\*\* on RTX 2080 Ti", article, "Humming 2080Ti W4A4"),
        max(b["compute_tops"] for b in hf4_2080["rungs"]["W4A4_gs0_m8n8k32"]["benchmarks"]),
        tol=0.01,
    )
    t4_w4a4 = hf4_t4["rungs"]["W4A4_m8n8k32"]["benchmarks"]
    _chk(
        "Humming T4 W4A4 peak",
        _extract_float(r"\*\*`([\d.]+) TOPS` peak \(`M=512`\)", article, "Humming T4 W4A4 peak"),
        max(b["compute_tops"] for b in t4_w4a4),
        tol=0.01,
    )
    _chk(
        "Humming T4 W4A4 M=2048",
        _extract_float(r"peak \(`M=512`\) / `([\d.]+) TOPS` \(`M=2048`", article, "Humming T4 W4A4 M=2048"),
        next(b["compute_tops"] for b in t4_w4a4 if b["shape_m"] == 2048),
        tol=0.01,
    )
    for rung, label, pat in (
        (
            "W4A16_f32acc_m16n8k8",
            "W4A16_f32acc",
            r"`W4A16_f32acc M=1` `[\d.]+ -> [\d.]+ GB/s` \([^)]*\*\*`-([\d.]+)%`\*\*\)",
        ),
        (
            "W4A16_f16acc_m16n8k8",
            "W4A16_f16acc",
            r"`W4A16_f16acc M=1` `[\d.]+ -> [\d.]+ GB/s` \([^)]*\*\*`-([\d.]+)%`\*\*\)",
        ),
        ("W8A16_m16n8k8", "W8A16", r"`W8A16 M=1` `396\.91 -> 17\.80 GB/s` \([^)]*\*\*`-([\d.]+)%`\*\*\)"),
        ("W8A8_m8n8k16", "W8A8", r"`W8A8 M=1` `400\.03 -> 17\.90 GB/s` \(\*\*`-([\d.]+)%`\*\*\)"),
    ):
        pm1 = next(b for b in h2080_p["rungs"][rung]["benchmarks"] if b["shape_m"] == 1)
        nm1 = next(b for b in h2080_np["rungs"][rung]["benchmarks"] if b["shape_m"] == 1)
        exp_drop = (1.0 - nm1["memory_gbps"] / pm1["memory_gbps"]) * 100.0
        _chk(f"Humming 2080Ti {label} drop%", _extract_float(pat, article, label), exp_drop, tol=0.1)
    assert h2080_p["rungs"]["MXFP4xFP16_m16n8k8"]["correctness"]["status"] == "PASS"
    assert all(b.get("error") == "NONFINITE_OUTPUT" for b in h2080_p["rungs"]["MXFP4xFP16_m16n8k8"]["benchmarks"])

    fa75_t4 = _load_strict_json(receipts_dir / "fa75_t4.json")["results"]
    fa75_2080 = _load_strict_json(receipts_dir / "fa75_2080ti.json")["results"]
    _chk(
        "FA75 T4 max speedup",
        _extract_float(r"\*\*`([\d.]+)x`\*\* max speedup on Tesla T4", article, "FA75 T4"),
        max(r["speedup"] for r in fa75_t4),
        tol=0.01,
    )
    _chk(
        "FA75 2080Ti max TF",
        _extract_float(r"peak \*\*`([\d.]+) TF`\*\* at `9\.48x`", article, "FA75 2080Ti TF"),
        max(r["fa75_tflops"] for r in fa75_2080),
        tol=0.01,
    )

    sage_fp16 = _extract_float(r"3\.94 \(QK\^T\) \+ 3\.94 \(PV\) \+ 0\.98 \(exp2\) = ([\d.]+) ps", article, "Sage FP16")
    sage_int8 = _extract_float(r"1\.97 \(QK\^T\) \+ 3\.94 \(PV\) \+ 0\.98 \(exp2\) = ([\d.]+) ps", article, "Sage INT8")
    sage_ratio = _extract_float(r"8\.86 / 6\.89 =` \*\*`([\d.]+)x`\*\*", article, "Sage ratio")
    _chk("Sage FP16 sum", sage_fp16, 3.94 + 3.94 + 0.98, tol=0.001)
    _chk("Sage INT8 sum", sage_int8, 1.97 + 3.94 + 0.98, tol=0.001)
    _chk("Sage ratio", sage_ratio, sage_fp16 / sage_int8, tol=0.005)

    # 4. P1-A 4-engine serving matrix (INCLUDING all 4 CUDAGraph & eager arms for FA-Turing!)
    for tag, ft_pat, vl_pat, ex_pat, ppl_val_pat in (
        (
            "2080ti",
            r"`fix/sm75-extend-tile-smem`, `c50c63e`\)\*\* \| \*\*`([\d.]+)`\*\*",
            r"`fp16_auto`\)\*\* \| `([\d.]+)`",
            r"497\.7 / 496\.1 / ([\d.]+)`",
            r"`PPL=([\d.]+) /",
        ),
        (
            "t4",
            r"c50c63e`\)\*\* \| \*\*`[\d.]+`\*\* \| `[\d.]+ GiB` \| \*\*`([\d.]+)`\*\*",
            r"`fp16_auto`\)\*\* \| `[\d.]+` \| `[\d.]+ GiB` \| `([\d.]+)`",
            r"229\.2 / 227\.5 / ([\d.]+)`",
            r"`PPL=[\d.]+ / ([\d.]+)`",
        ),
    ):
        ft = _load_strict_json(receipts_dir / f"p1a_freetoken_serve_{tag}.json")
        _chk(
            f"FT {tag} c=8",
            _extract_float(ft_pat, article, f"FT {tag}"),
            ft["variants"]["fix_sm75_extend_tile_smem"]["concurrency_runs"]["8"]["summary"]["output_throughput"],
            tol=0.1,
        )
        vl = _load_strict_json(receipts_dir / f"p1a_vllm_serve_{tag}.json")
        _chk(
            f"vLLM {tag} c=8",
            _extract_float(vl_pat, article, f"vLLM {tag}"),
            vl["variants"]["fp16_auto"]["concurrency_runs"]["8"]["output_throughput_tok_s"],
            tol=0.1,
        )
        ex = _load_strict_json(receipts_dir / f"p1a_exllamav3_serve_{tag}.json")
        _chk(
            f"EXL3 {tag} c=8 f16acc1",
            _extract_float(ex_pat, article, f"EXL3 {tag}"),
            ex["variants"]["fork2_9dfc7714_f16acc1"]["generator_serving"]["8"]["output_throughput_tok_s"],
            tol=0.1,
        )
        _chk(
            f"EXL3 {tag} PPL",
            _extract_float(ppl_val_pat, article, f"EXL3 {tag} PPL"),
            ex["variants"]["upstream_master_4a6d9e2"]["perplexity"]["ppl"],
            tol=0.001,
        )

    ft_t4 = _load_strict_json(receipts_dir / "p1a_freetoken_serve_t4.json")
    rj = ft_t4["rejected_throttled_fix_sm75_att1"]["concurrency_runs"]
    assert rj["1"]["telemetry"]["max_temp_c"] == 82.0 and rj["8"]["telemetry"]["max_temp_c"] == 89.0
    assert rj["4"]["telemetry"]["avg_clock_sm_mhz"] == 300.0 and rj["8"]["telemetry"]["avg_clock_sm_mhz"] == 300.0

    for tag, cg_sdpa_pat, cg_bc_pat, ratio_pat in (
        (
            "2080ti",
            r"PyTorch SDPA\)\*\* \| `([\d.]+) / ([\d.]+)` \*\(eager `([\d.]+) / ([\d.]+)`\)\*",
            r"FA-Turing` `B` / `C`\*\* \| `([\d.]+) / ([\d.]+)` \*\(eager `([\d.]+) / ([\d.]+)`\)\*",
            r"\*\*`([\d.]+)x`\*\* on RTX 2080 Ti",
        ),
        (
            "t4",
            r"PyTorch SDPA\)\*\* \| `[\d.]+ / [\d.]+` \*\(eager `[\d.]+ / [\d.]+`\)\* \| `[^`]+` \*\(tel\)\* \| `([\d.]+) / ([\d.]+)` \*\(eager `([\d.]+) / ([\d.]+)`\)\*",
            r"FA-Turing` `B` / `C`\*\* \| `[\d.]+ / [\d.]+` \*\(eager `[\d.]+ / [\d.]+`\)\* \| `[^`]+` \([^)]+\) \| `([\d.]+) / ([\d.]+)` \*\(eager `([\d.]+) / ([\d.]+)`\)\*",
            r"\*\*`([\d.]+)x`\*\* on Tesla T4",
        ),
    ):
        fa = _load_strict_json(receipts_dir / f"p1a_fa_turing_serve_{tag}.json")
        m_a = re.search(cg_sdpa_pat, article)
        m_bc = re.search(cg_bc_pat, article)
        assert m_a is not None and m_bc is not None, f"Could not parse FA-Turing 4-arm row for {tag}"
        _chk(
            f"FA {tag} A_sdpa cg",
            float(m_a.group(1)),
            fa["backends"]["A_sdpa"]["cudagraph_serving"]["8"]["output_throughput_tok_s"],
            tol=0.1,
        )
        _chk(
            f"FA {tag} A_sdpa_eff cg",
            float(m_a.group(2)),
            fa["backends"]["A_sdpa_eff"]["cudagraph_serving"]["8"]["output_throughput_tok_s"],
            tol=0.1,
        )
        _chk(
            f"FA {tag} A_sdpa eager",
            float(m_a.group(3)),
            fa["backends"]["A_sdpa"]["eager_serving"]["8"]["output_throughput_tok_s"],
            tol=0.1,
        )
        _chk(
            f"FA {tag} A_sdpa_eff eager",
            float(m_a.group(4)),
            fa["backends"]["A_sdpa_eff"]["eager_serving"]["8"]["output_throughput_tok_s"],
            tol=0.1,
        )
        _chk(
            f"FA {tag} B cg",
            float(m_bc.group(1)),
            fa["backends"]["B_upstream"]["cudagraph_serving"]["8"]["output_throughput_tok_s"],
            tol=0.1,
        )
        _chk(
            f"FA {tag} C cg",
            float(m_bc.group(2)),
            fa["backends"]["C_patched"]["cudagraph_serving"]["8"]["output_throughput_tok_s"],
            tol=0.1,
        )
        _chk(
            f"FA {tag} B eager",
            float(m_bc.group(3)),
            fa["backends"]["B_upstream"]["eager_serving"]["8"]["output_throughput_tok_s"],
            tol=0.1,
        )
        _chk(
            f"FA {tag} C eager",
            float(m_bc.group(4)),
            fa["backends"]["C_patched"]["eager_serving"]["8"]["output_throughput_tok_s"],
            tol=0.1,
        )
        cg_vs_eager = (
            fa["backends"]["C_patched"]["cudagraph_serving"]["8"]["output_throughput_tok_s"]
            / fa["backends"]["C_patched"]["eager_serving"]["8"]["output_throughput_tok_s"]
        )
        _chk(
            f"FA {tag} CUDAGraph/eager ratio",
            _extract_float(ratio_pat, article, f"FA {tag} CG/eager"),
            cg_vs_eager,
            tol=0.01,
        )

    fa_t4 = _load_strict_json(receipts_dir / "p1a_fa_turing_serve_t4.json")
    all_tel = _walk_telemetry_blocks(fa_t4)
    hot_tel = [t for t in all_tel if t["max_temp_c"] >= 80.0]
    assert len(all_tel) == 48 and len(hot_tel) == 12
    assert "12` telemetry blocks (of `48` total)" in article
    assert fa_t4["backends"]["C_patched"]["cudagraph_serving"]["8"]["telemetry"]["max_temp_c"] == 83.0
    assert fa_t4["backends"]["C_patched"]["cudagraph_serving"]["8"]["telemetry"]["avg_clock_sm_mhz"] == 617.3
    assert "83°C / 617.3 MHz" in article

    # 5. FreeToken PCIe 3.0 x16 offload & upstream validations
    off_txt = (receipts_dir / "freetoken_offload_2080ti.txt").read_text(encoding="utf-8")
    bws = [
        float(m.group(1))
        for m in re.finditer(
            r"^\s*\d+\s+\d+\s+[\d.]+\s+[1-9]\d*\s+[\d.]+\s+[\d.]+\s+([\d.]+)", off_txt, flags=re.MULTILINE
        )
    ]
    assert bws and min(bws) == 13.0 and max(bws) == 13.2
    assert "13.0–13.2 GB/s" in article

    fi = _load_strict_json(receipts_dir / "vllm_47549_t4_receipt.json")["summary"]
    fi_sum = sum(
        int(fi[k].split("/")[0])
        for k in (
            "prefill_paged_pass",
            "prefill_qlen_repack_probe_pass",
            "decode_paged_pass",
            "qwen36_27b_and_edge_prefill_pass",
            "emp7i_std1_fp16_bs16_bs32_pass",
        )
    )
    assert fi_sum == 59 and "59/59" in article
    ct2 = _load_strict_json(receipts_dir / "ctranslate2_2064_t4_receipt.json")
    assert ct2["verdict"] == "NOT_REPRODUCED" and "54/54" in ct2["summary"] and "54/54" in article

    # 6. P1-B RoCEv2 sync-window, ws3e, double-SHA, server-wire ratios, KV ΔPPL, and S*
    sw_all = _load_strict_json(receipts_dir / "p1b_rdma_sync_window.json")
    sw = sw_all["ib_write_bw_sustained"]["clean_pair1_pair2"]["summary"]
    bd_sw = sw_all["bd_roce_kv_xfer_crc32c_sustained"]["clean_pair1_pair2"]["summary"]
    _chk(
        "RoCEv2 peak",
        _extract_float(r"\*\*`([\d.]+) Gbps` peak", article, "RoCEv2 peak"),
        sw["cw_agg_rx_hw_gbps_max"],
        tol=0.005,
    )
    _chk(
        "RoCEv2 median",
        _extract_float(r"`([\d.]+) Gbps` median", article, "RoCEv2 median"),
        sw["cw_agg_rx_hw_gbps_median"],
        tol=0.005,
    )
    _chk(
        "bd_roce_kv HW median",
        _extract_float(r"HW median \*\*`([\d.]+) Gbps`\*\*", article, "bd_roce HW"),
        bd_sw["cw_agg_rx_hw_gbps_median"],
        tol=0.01,
    )
    _chk(
        "bd_roce_kv app goodput",
        _extract_float(r"\(`([\d.]+) Gbps` app duty-cycled goodput\)", article, "bd_roce app"),
        bd_sw["agg_app_goodput_gbps_median"],
        tol=0.01,
    )
    assert '"crc32c_verify_ms": 0.0' in (receipts_dir / "p1b_rdma_sync_window.json").read_text(encoding="utf-8")

    ws3e = _load_strict_json(receipts_dir / "ws3e_dual_pair_roce_uncontended.json")
    r3 = next(r for r in ws3e["dual_pair_roce"]["rounds"] if r["round"] == 3)
    m_w = re.search(r"([\d.]+) \+ ([\d.]+) = ([\d.]+) Gbps", article)
    assert m_w is not None
    _chk("ws3e p1_tx", float(m_w.group(1)), r3["pair1"]["sender_wire_gbps"], tol=0.002)
    _chk("ws3e p2_tx", float(m_w.group(2)), r3["pair2"]["sender_wire_gbps"], tol=0.002)
    _chk("ws3e sum", float(m_w.group(3)), r3["pair1"]["sender_wire_gbps"] + r3["pair2"]["sender_wire_gbps"], tol=0.002)

    eq_all = _load_strict_json(receipts_dir / "p1b_tcp_vs_rdma_equiv.json")
    eq = eq_all["equivalent_matrix_slots8"]
    sha_pcts = [eq[e]["tcp_server_double_sha256_pct_of_client_wall"] for e in ("fp16", "k8v4", "k4v4")]
    sha_mbs = [eq[e]["implied_single_pass_sha256_mb_s"] for e in ("fp16", "k8v4", "k4v4")]
    s_lo, s_hi = _extract_pair(r"consuming \*\*`([\d.]+)%–([\d.]+)%`\*\*", article, "SHA-256 pct range")
    _chk("SHA pct min", s_lo, min(sha_pcts), tol=0.05)
    _chk("SHA pct max", s_hi, max(sha_pcts), tol=0.05)
    for mb in sha_mbs:
        assert f"{mb:.1f}" in article, f"Missing Broadwell SHA-256 speed {mb:.1f} MiB/s"
    for enc in ("fp16", "k8v4", "k4v4"):
        ratio = eq[enc]["tcp"]["server_summary"]["median_wall_ms"] / eq[enc]["rdma"]["client_summary"]["median_wall_ms"]
        claimed = _extract_float(
            rf"\| `{enc}` \(`iters=\d+`\) \|[^\n]*?\| \*\*`([\d.]+)x`\*\* \|", article, f"RDMA/TCP wire {enc}"
        )
        _chk(f"RDMA/TCP wire {enc}", claimed, ratio, tol=0.01)
    fp16_tcp_srv = eq["fp16"]["tcp"]["server_summary"]["median_wall_ms"]
    k4v4_rdma_srv = eq["k4v4"]["rdma"]["server_summary"]["median_wall_ms"]
    k4v4_rdma_cli = eq["k4v4"]["rdma"]["client_summary"]["median_wall_ms"]
    _chk(
        "cross-enc 6.17x (rdma srv)",
        _extract_float(r"to \*\*`([\d.]+)x`\*\* using RDMA \*\*server\*\*", article, "6.17x"),
        fp16_tcp_srv / k4v4_rdma_srv,
        tol=0.005,
    )
    _chk(
        "cross-enc 6.18x (rdma cli)",
        _extract_float(r"or \*\*`([\d.]+)x`\*\* if dividing by RDMA \*\*client\*\*", article, "6.18x"),
        fp16_tcp_srv / k4v4_rdma_cli,
        tol=0.005,
    )
    _chk(
        "ao client 41.18x",
        _extract_float(r"illusory `([\d.]+)x` client ratio", article, "41.18x"),
        eq_all["apples_to_oranges_ref_fp16_tcp_vs_k4v4_rdma_client_reported"],
        tol=0.01,
    )
    m2_tcp_med = statistics.median(
        i["wall_ms"] for i in _load_strict_json(receipts_dir / "m2_roce_kv_tcp_fp16.json")["iterations"]
    )
    m2_k4_med = _load_strict_json(receipts_dir / "m2_roce_kv_k4v4.json")["summary"]["median_wall_ms"]
    _chk(
        "m2 39.45x",
        _extract_float(r"\(`([\d.]+)x` in earlier `m2_roce_kv_\*\.json`\)", article, "39.45x"),
        m2_tcp_med / m2_k4_med,
        tol=0.01,
    )

    kp = _load_strict_json(receipts_dir / "p1b_kv_codec_ppl_2080ti.json")["results"]["ctx2048_eval512"]
    kb_all = _load_strict_json(receipts_dir / "p1b_bonus_2080ti.json")
    kb = kb_all["k4_rescue_ablations_ctx2048"]
    fp16_ppl = next(r["ppl"] for r in kp if r["codec"] == "fp16")
    for codec, expected_ppl in (
        ("fp16", fp16_ppl),
        ("k8v4", next(r["ppl"] for r in kp if r["codec"] == "k8v4")),
        ("k4v4", next(r["ppl"] for r in kp if r["codec"] == "k4v4")),
        ("k4_rot_only", next(r["ppl"] for r in kp if r["codec"] == "k4_rot_only")),
        ("k4v4_sink4", next(r["ppl"] for r in kb if r["codec"] == "k4v4_sink4")),
        ("k4v4_sink16", next(r["ppl"] for r in kb if r["codec"] == "k4v4_sink16")),
        ("k4v4_L01_fp16", next(r["ppl"] for r in kb if r["codec"] == "k4v4_L01_fp16")),
    ):
        assert f"{expected_ppl:.4f}" in article, f"Missing KV codec PPL {expected_ppl:.4f} for {codec}"
    _chk(
        "KV k8v4 dPPL",
        _extract_float(r"`k8v4` \(`AffineK8V4`\)\*\* \|[^\n]*?\| \*\*`([+-]?[\d.]+)%`\*\*", article, "k8v4 dPPL"),
        (next(r["ppl"] for r in kp if r["codec"] == "k8v4") / fp16_ppl - 1.0) * 100.0,
        tol=0.02,
    )
    _chk(
        "KV k4v4 dPPL",
        _extract_float(
            r"`k4v4` \(`RotatedK4V4` surrogate\) \|[^\n]*?\| \*\*`([+-]?[\d.]+)%`\*\*", article, "k4v4 dPPL"
        ),
        (next(r["ppl"] for r in kp if r["codec"] == "k4v4") / fp16_ppl - 1.0) * 100.0,
        tol=0.02,
    )
    _chk(
        "KV k4v4_L01_fp16 dPPL",
        _extract_float(
            r"`k4v4_L01_fp16`\*\* \(`2/28` L K FP16\) \|[^\n]*?\| \*\*`([+-]?[\d.]+)%`\*\*", article, "L01 dPPL"
        ),
        next(r["delta_ppl_pct"] for r in kb if r["codec"] == "k4v4_L01_fp16"),
        tol=0.02,
    )
    _chk("Kurtosis L0", kb_all["rotated_k4_z_stats"]["layer_0"]["raw_k_kurtosis"], 191.02, tol=0.01)
    _chk("Kurtosis L14", kb_all["rotated_k4_z_stats"]["layer_14"]["raw_k_kurtosis"], 37.76, tol=0.01)
    assert "191.02" in article and "37.76" in article

    kv_all = _load_strict_json(receipts_dir / "p1b_kv_transfer_vs_recompute.json")
    kv_ideal = kv_all["crossovers_same_scale_qwen3_1_7b"]["rtx_2080ti_fa_turing"]["roce_ib_line_rate_clean"]
    kv_mag = kv_all["crossovers_same_scale_qwen3_1_7b"]["rtx_2080ti_fa_turing"]["roce_mag_kv_slots8"]
    m_id = re.search(r"\(`([\d.]+) / ([\d.]+) / ([\d.]+)`\) on RTX 2080 Ti", article)
    assert m_id is not None
    for idx, enc in enumerate(("fp16", "k8v4", "k4v4"), 1):
        _chk(f"S* ideal {enc}", float(m_id.group(idx)), kv_ideal[enc]["wire_plus_oob"]["s_star_tokens"], tol=0.1)
    m_sstar = re.search(r"sharply to \*\*`([\d,.]+) / ([\d,.]+) / ([\d,.]+)` tokens\*\*", article)
    assert m_sstar is not None
    for idx, enc in enumerate(("fp16", "k8v4", "k4v4"), 1):
        _chk(
            f"S* mag {enc}",
            float(m_sstar.group(idx).replace(",", "")),
            kv_mag[enc]["wire_plus_oob"]["s_star_tokens"],
            tol=0.2,
        )
    c32 = next(r for r in kv_all["curve_table_S512_to_S32768"] if r["seq_len"] == 32768)
    pref32 = c32["prefill_qwen3_1_7b_ms"]["rtx_2080ti_fa_turing"]["ms"]
    _chk(
        "S=32768 prefill",
        _extract_float(r"S=32768` on RTX 2080 Ti \(`([\d,.]+) ms`", article, "S32K prefill"),
        pref32,
        tol=0.05,
    )
    _chk(
        "S=32768 ideal ratio",
        _extract_float(r"`529\.68 ms` \(`([\d.]+)x`\)", article, "S32K ideal ratio"),
        pref32 / c32["transfer_qwen3_1_7b_wire_ms"]["roce_ib_line_rate_clean"]["k8v4"]["total_ms"],
        tol=0.01,
    )
    _chk(
        "S=32768 mag ratio",
        _extract_float(r"`2,095\.98 ms` \(`([\d.]+)x`\)", article, "S32K mag ratio"),
        pref32 / c32["transfer_qwen3_1_7b_wire_ms"]["roce_mag_kv_slots8"]["k8v4"]["total_ms"],
        tol=0.01,
    )
    _chk(
        "S=32768 full ratio",
        _extract_float(r"`3,533\.8 ms` \(`([\d.]+)x`\)", article, "S32K full ratio"),
        pref32 / c32["transfer_qwen3_1_7b_full_ms"]["roce_mag_kv_slots8"]["k8v4"]["total_ms"],
        tol=0.01,
    )
    _chk(
        "cross-scale S*",
        kv_all["crossovers_cross_scale_1_7b_prefill_vs_32b_kv"]["rtx_2080ti_fa_turing"]["roce_ib_line_rate_clean"][
            "fp16"
        ]["wire_plus_oob"]["s_star_tokens"],
        4724.8,
        tol=0.1,
    )

    # 7. Arrow Lake matched whole-run RAPL gross & net J/tok, 3-node scaling, UMA failures
    diag = _load_strict_json(receipts_dir / "p1b_arl_cpu_diag_followup.json")
    sb = _load_strict_json(receipts_dir / "p1b_arl_sustained_batching.json")
    idle_pkg, idle_psys = diag["cold_idle"]["pkg_w"], diag["cold_idle"]["psys_w"]
    cpu_s = diag["cpu_gemma4_sustained"]
    vk_s = sb["sustained_640tok"]
    r_cg_pkg, r_cg_psys = _extract_pair(r"BOTH gross \(`([\d.]+) / ([\d.]+)` vs", article, "CPU gross J/tok")
    r_vg_pkg, r_vg_psys = _extract_pair(
        r"gross \(`[\d.]+ / [\d.]+` vs `([\d.]+) / ([\d.]+) J/tok`\) and net-of-idle", article, "Vulkan gross J/tok"
    )
    r_cn_pkg, r_cn_psys = _extract_pair(r"net-of-idle \(`([\d.]+) / ([\d.]+)` vs", article, "CPU net J/tok")
    r_vn_pkg, r_vn_psys = _extract_pair(
        r"net-of-idle \(`[\d.]+ / [\d.]+` vs `([\d.]+) / ([\d.]+) J/tok`\) RAPL", article, "Vulkan net J/tok"
    )
    _chk("CPU gross pkg", r_cg_pkg, cpu_s["avg_pkg_w_all"] / cpu_s["result"]["tg_tok_s"], tol=0.02)
    _chk("CPU gross psys", r_cg_psys, cpu_s["avg_psys_w_all"] / cpu_s["result"]["tg_tok_s"], tol=0.02)
    _chk("Vulkan gross pkg", r_vg_pkg, vk_s["power"]["avg_pkg_w"] / vk_s["tg_tok_s"], tol=0.02)
    _chk("Vulkan gross psys", r_vg_psys, vk_s["power"]["avg_psys_w"] / vk_s["tg_tok_s"], tol=0.02)
    _chk("CPU net pkg", r_cn_pkg, (cpu_s["avg_pkg_w_all"] - idle_pkg) / cpu_s["result"]["tg_tok_s"], tol=0.02)
    _chk("CPU net psys", r_cn_psys, (cpu_s["avg_psys_w_all"] - idle_psys) / cpu_s["result"]["tg_tok_s"], tol=0.02)
    _chk("Vulkan net pkg", r_vn_pkg, (vk_s["power"]["avg_pkg_w"] - idle_pkg) / vk_s["tg_tok_s"], tol=0.02)
    _chk("Vulkan net psys", r_vn_psys, (vk_s["power"]["avg_psys_w"] - idle_psys) / vk_s["tg_tok_s"], tol=0.02)
    assert "Swap:          15900       15900" in diag["cpu_gemma4_sustained"]["end_temp_and_mem"]

    uma = _load_strict_json(receipts_dir / "p1b_mag_uma_experiments.json")["cases"]
    c16 = next(c for c in uma if c["name"] == "clamp_16gib_host_and_vram")
    c14d = next(c for c in uma if c["name"] == "clamp_14gib_device_only")
    assert c16["new_fence_timeouts"] == 1 and "device lost" in json.dumps(c16).lower()
    assert c14d["new_fence_timeouts"] == 4 and "<pad>" in json.dumps(c14d)

    # 8. M1 QSA & 3-node Arrow Lake scaling
    for g_tag, rx_fp16, rx_k8v5 in (
        (
            "t4",
            r"Tesla T4 \(`m1_qsa_t4\.json`\):\*\* \*\*`([\d.]+)x–([\d.]+)x`\*\* FP16",
            r"\*\*`([\d.]+)x–([\d.]+)x`\*\* K8V5 \(`2\.951 ms`",
        ),
        (
            "2080ti",
            r"RTX 2080 Ti \(`m1_qsa_2080ti\.json`\):\*\* \*\*`([\d.]+)x–([\d.]+)x`\*\* FP16",
            r"\*\*`([\d.]+)x–([\d.]+)x`\*\* K8V5 \(`0\.359 ms`",
        ),
    ):
        mq_txt = (receipts_dir / f"m1_qsa_{g_tag}.json").read_text(encoding="utf-8")
        assert len(re.findall(r'"pass": true', mq_txt)) == 52 and '"pass": false' not in mq_txt
        mq = _load_strict_json(receipts_dir / f"m1_qsa_{g_tag}.json")
        fsp = [b["timings"]["triton_fp16"]["median_ms"] / b["timings"]["fp16_f32acc"]["median_ms"] for b in mq["bench"]]
        ksp = [b["timings"]["triton_k8v5"]["median_ms"] / b["timings"]["k8v5_f32acc"]["median_ms"] for b in mq["bench"]]
        flo, fhi = _extract_pair(rx_fp16, article, f"QSA {g_tag} FP16")
        klo, khi = _extract_pair(rx_k8v5, article, f"QSA {g_tag} K8V5")
        _chk(f"QSA {g_tag} FP16 min", flo, min(fsp), tol=0.05)
        _chk(f"QSA {g_tag} FP16 max", fhi, max(fsp), tol=0.05)
        _chk(f"QSA {g_tag} K8V5 min", klo, min(ksp), tol=0.05)
        _chk(f"QSA {g_tag} K8V5 max", khi, max(ksp), tol=0.05)

    m3 = _load_strict_json(receipts_dir / "m3_arc_vulkan_swarm_clean.json")
    _chk(
        "ARL 3-node sum",
        _extract_float(r"\*\*`([\d.]+) tok/s` summed", article, "ARL 3-node sum"),
        m3["swarm_3node_concurrent"]["sum_node_tg_tok_s"],
        tol=0.05,
    )
    assert (receipts_dir / "m3_arc_vulkan_swarm_clean.json").read_text(encoding="utf-8").count(
        "VK_ERROR_DEVICE_LOST"
    ) == 1

    assert errors == [], "ARTICLE.md vs receipt mismatches:\n" + "\n".join(errors)


def test_no_absolute_symlinks_and_embedded_opsec_scan() -> None:
    abs_links: list[str] = []
    for p in BUNDLE_ROOT.rglob("*"):
        if ".git" in p.parts:
            continue
        if p.is_symlink() and os.path.isabs(os.readlink(p)):
            abs_links.append(f"{p.relative_to(BUNDLE_ROOT)} -> {os.readlink(p)}")
    assert abs_links == [], f"Absolute symlinks found: {abs_links}"

    # Self-contained regex OPSEC scan (ALWAYS runs standalone with Rule 7 positive controls)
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
        + r"gh"
        + r"p_[A-Za-z0-9]{20,}"
        + r"|gh"
        + r"o_[A-Za-z0-9]{20,}"
        + r"|github_"
        + r"pat_[A-Za-z0-9_]{20,}"
        + r"|sk"
        + r"-[A-Za-z0-9]{20,}"
        + r"|AK"
        + r"IA[0-9A-Z]{16}"
        + r"|BEGIN [A-Z ]*PRI"
        + r"VATE KEY"
        + r")"
    )
    fleet_re = re.compile(r"\b(?:" + r"no" + r"de3" + r"|b" + r"m-[a-z0-9]+" + r"|es" + r"xi" + r")\b", re.IGNORECASE)

    # Rule 7 positive controls: every detector must catch a synthetic sentinel
    assert private_ip.search("192." + "168.1.10")
    assert private_ip.search("100." + "64.0.1")
    assert home_path.search("/ho" + "me/alice")
    assert email_re.search("alice" + "@example.org")
    assert mac_re.search("aa:bb:" + "cc:dd:ee:ff")
    assert secret_re.search("gh" + "p_" + "A" * 24)
    assert fleet_re.search("no" + "de3")

    scanned_files = 0
    for p in BUNDLE_ROOT.rglob("*"):
        if SKIP_DIRS & set(p.parts) or not p.is_file() or p.suffix == ".png":
            continue
        txt = p.read_text(encoding="utf-8")
        scanned_files += 1
        assert not private_ip.search(txt), f"Private/CGNAT IPv4 found in {p.relative_to(BUNDLE_ROOT)}"
        assert not home_path.search(txt), f"Absolute home path found in {p.relative_to(BUNDLE_ROOT)}"
        for em in email_re.findall(txt):
            assert em.endswith("@users.noreply.github.com"), f"Non-noreply email {em} in {p.relative_to(BUNDLE_ROOT)}"
        assert not mac_re.search(txt), f"MAC address found in {p.relative_to(BUNDLE_ROOT)}"
        assert not secret_re.search(txt), f"Secret/token pattern found in {p.relative_to(BUNDLE_ROOT)}"
        assert not fleet_re.search(txt), f"Internal fleet term found in {p.relative_to(BUNDLE_ROOT)}"
    assert scanned_files >= 10, f"Positive control failed: scanned only {scanned_files} files"


def test_external_boylenet_bench_opsec_check() -> None:
    cli_cmd: list[str] | None = None
    exe = shutil.which("boylenet-bench")
    if exe:
        cli_cmd = [exe]
    else:
        sibling_src = BUNDLE_ROOT.parent / "boylenet-bench" / "src"
        if (sibling_src / "boylenet_bench" / "cli.py").is_file():
            cli_cmd = [sys.executable, "-m", "boylenet_bench.cli"]

    if cli_cmd is None:
        pytest.skip(
            "boylenet-bench CLI not installed or present in sibling staging directory (embedded OPSEC test ran)"
        )

    env = dict(os.environ)
    sibling_src = BUNDLE_ROOT.parent / "boylenet-bench" / "src"
    if sibling_src.is_dir():
        env["PYTHONPATH"] = str(sibling_src) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")

    st = subprocess.run(
        [*cli_cmd, "opsec-check", "--self-test"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert st.returncode == 0, f"opsec-check --self-test failed:\n{st.stdout}\n{st.stderr}"

    scan = subprocess.run(
        [*cli_cmd, "opsec-check", "--json", str(BUNDLE_ROOT)],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert scan.returncode == 0, f"opsec-check failed:\n{scan.stdout}\n{scan.stderr}"
    payload = json.loads(scan.stdout)
    assert payload["passed"] is True and payload["finding_count"] == 0, f"OPSEC findings: {payload}"
