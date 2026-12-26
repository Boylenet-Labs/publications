"""Automated consistency, SHA256SUMS, MANIFEST.json, 11-receipt self-seal,
CFF 1.2.0 schema, strict RFC 8259 Zenodo, BibTeX/LaTeX bijection, claim-verifier
(normal & -O + missing-receipt exit-2), and OPSEC tests for Boylenet Labs
Publication #5 (E42-E50).
"""

from __future__ import annotations

import ast
import copy
import hashlib
import importlib.util
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import jsonschema
import pytest
import yaml

BUNDLE_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = BUNDLE_ROOT.parents[1]
SKIP_DIRS = {".git", "__pycache__", ".pytest_cache", ".ruff_cache", ".mypy_cache"}
EXPECTED_VERSION = "1.0.0"
AUTHOR_EMAIL = "132790785+mcboyle@users.noreply.github.com"

EXPECTED_BUNDLE_FILES = {
    ".gitignore",
    ".zenodo.json",
    "CITATION.cff",
    "LICENSE",
    "MANIFEST.json",
    "README.md",
    "paper/main.tex",
    "paper/paper.md",
    "paper/references.bib",
    "pyproject.toml",
    "receipts/e42_1bit_unbiased_1m_t4_receipt.json",
    "receipts/e43_real_llm_kv_validation_t4_receipt.json",
    "receipts/e43b_real_llm_ablation_ci_t4_receipt.json",
    "receipts/e44_llama32_3b_kv_t4_receipt.json",
    "receipts/e45_qwen25_3b_kv_t4_receipt.json",
    "receipts/e46_llama32_1b_d64_kv_t4_receipt.json",
    "receipts/e47_k3v2_512k_sm75_t4_receipt.json",
    "receipts/e48_uip_det_eb_rescue_t4_receipt.json",
    "receipts/e49_damped_amgm_1bit_pareto_t4_receipt.json",
    "receipts/e49_llama32_3b_n60_supplement_t4_receipt.json",
    "receipts/e50_k1v1_cn_1m_sm75_t4_receipt.json",
    "scripts/verify_paper_claims_v1.py",
    "tests/test_pub05_consistency.py",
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
    re.compile(r"\blossless\b", re.IGNORECASE),
    re.compile(r"\bsustained\b", re.IGNORECASE),
)

# Synthetic OPSEC regexes built via concatenation so self-scans remain clean.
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


def _check(cond: bool, msg: str) -> None:
    """Assertion helper immune to Python -O assert stripping."""
    if not cond:
        raise AssertionError(msg)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _assert_finite(value: Any, label: str) -> None:
    if isinstance(value, float):
        _check(math.isfinite(value), f"Non-finite float {value!r} at {label}")
    elif isinstance(value, dict):
        for k, v in value.items():
            _assert_finite(v, f"{label}.{k}")
    elif isinstance(value, list):
        for i, item in enumerate(value):
            _assert_finite(item, f"{label}[{i}]")


def _load_strict_json(path: Path) -> dict[str, Any]:
    def _reject_const(token: str) -> None:
        raise ValueError(f"Non-RFC-8259 JSON token {token!r} in {path.name}")

    def _reject_dupes(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for key, val in pairs:
            if key in out:
                raise ValueError(f"Duplicate JSON key {key!r} in {path.name}")
            out[key] = val
        return out

    data = json.loads(
        path.read_text(encoding="utf-8"),
        parse_constant=_reject_const,
        object_pairs_hook=_reject_dupes,
    )
    _check(isinstance(data, dict) and bool(data), f"Expected non-empty JSON object in {path.name}")
    _assert_finite(data, path.name)
    return data


def _load_verifier_module() -> Any:
    vpath = BUNDLE_ROOT / "scripts" / "verify_paper_claims_v1.py"
    spec = importlib.util.spec_from_file_location("verify_paper_claims_v1", vpath)
    if spec is None or spec.loader is None:
        raise AssertionError(f"Could not load spec for {vpath}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _load_cff_schema() -> dict[str, Any]:
    pub03_tests = REPO_ROOT / "articles" / "03-turing-sm75" / "tests"
    if str(pub03_tests) not in sys.path:
        sys.path.insert(0, str(pub03_tests))
    from test_pub03_consistency import CFF_1_2_0_SCHEMA

    return CFF_1_2_0_SCHEMA


def _scan_opsec(text: str) -> list[str]:
    hits: list[str] = []
    for lineno, line in enumerate(text.splitlines(), start=1):
        for name, pat in OPSEC_RULES:
            if pat.search(line):
                hits.append(f"L{lineno}:{name}")
    return hits


def test_sha256sums_exact_coverage_and_markdown_links() -> None:
    sums_path = BUNDLE_ROOT / "SHA256SUMS"
    _check(sums_path.is_file(), "Missing SHA256SUMS")
    entries: dict[str, str] = {}
    for line in sums_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        digest, rel = line.split("  ", 1)
        _check(rel not in entries, f"Duplicate SHA256SUMS entry: {rel}")
        entries[rel] = digest

    _check(
        set(entries) == EXPECTED_BUNDLE_FILES,
        f"SHA256SUMS set mismatch: missing={sorted(EXPECTED_BUNDLE_FILES - set(entries))}, "
        f"extra={sorted(set(entries) - EXPECTED_BUNDLE_FILES)}",
    )
    for rel, expected_digest in entries.items():
        target = BUNDLE_ROOT / rel
        _check(target.is_file(), f"SHA256SUMS target missing: {rel}")
        _check(_sha256_file(target) == expected_digest, f"SHA-256 mismatch for {rel}")

    # Verify relative links in markdown deliverables resolve inside the bundle
    for rel_md in ("README.md", "paper/paper.md"):
        md_path = BUNDLE_ROOT / rel_md
        text = md_path.read_text(encoding="utf-8")
        for target_rel in re.findall(r"\]\(((?!https?://|#)[^)]+)\)", text):
            resolved = (md_path.parent / target_rel).resolve()
            _check(resolved.exists(), f"{rel_md}: broken relative link {target_rel!r}")
            _check(
                BUNDLE_ROOT.resolve() in resolved.parents or resolved == BUNDLE_ROOT.resolve(),
                f"{rel_md}: link escapes bundle root {target_rel!r}",
            )


def test_manifest_strict_json_and_all_11_canonical_self_seals() -> None:
    manifest = _load_strict_json(BUNDLE_ROOT / "MANIFEST.json")
    _check(manifest["schema"] == "boylenet.labs.receipt_manifest.v1", "Unexpected MANIFEST schema")
    _check(manifest["bundle"] == "articles/05-single-l2-norm-1bit-1m-kv", "Unexpected bundle name")
    _check(manifest["primary_receipt_count"] == 11, "Expected 11 primary receipts")
    _check(manifest["total_receipt_files"] == 11, "Expected 11 total receipt files")
    _check(len(manifest["files"]) == 11, "Expected 11 MANIFEST file entries")

    receipts_dir = BUNDLE_ROOT / "receipts"
    actual_receipts = sorted(f"receipts/{p.name}" for p in receipts_dir.glob("*.json"))
    listed_receipts = sorted(entry["local_path"] for entry in manifest["files"])
    _check(actual_receipts == listed_receipts, f"Receipt list mismatch: {actual_receipts} vs {listed_receipts}")

    for entry in manifest["files"]:
        rpath = BUNDLE_ROOT / entry["local_path"]
        _check(rpath.is_file(), f"Missing receipt file: {entry['local_path']}")
        _check(rpath.stat().st_size == entry["bytes"], f"Byte count mismatch for {rpath.name}")
        _check(_sha256_file(rpath) == entry["sha256"], f"File SHA-256 mismatch for {rpath.name}")

        data = _load_strict_json(rpath)
        _check(data["status"] == entry["status"], f"Status mismatch for {rpath.name}")
        _check(data["script_sha256"] == entry["script_sha256"], f"script_sha256 mismatch for {rpath.name}")

        cuda_sha = (
            data.get("cuda_source_sha256")
            or data.get("cuda_build", {}).get("cuda_src_sha256")
            or data.get("cuda_build_and_spill_proof", {}).get("cuda_src_sha256")
        )
        _check(cuda_sha == entry["cuda_source_sha256"], f"cuda_source_sha256 mismatch for {rpath.name}")

        payload_without_hash = {k: v for k, v in data.items() if k != "receipt_sha256"}
        canonical = json.dumps(payload_without_hash, sort_keys=True, separators=(",", ":")).encode("utf-8")
        calc_seal = hashlib.sha256(canonical).hexdigest()
        _check(data["receipt_sha256"] == calc_seal, f"Broken canonical self-seal in {rpath.name}")
        _check(entry["canonical_receipt_sha256"] == calc_seal, f"MANIFEST self-seal mismatch for {rpath.name}")


def test_hardware_invariants_and_fail_closed_receipt_tamper() -> None:
    mod = _load_verifier_module()
    manifest = _load_strict_json(BUNDLE_ROOT / "MANIFEST.json")
    receipts: dict[str, dict[str, Any]] = {}
    raw_bytes: dict[str, bytes] = {}
    for exp, fname in mod.RECEIPT_FILES.items():
        p = BUNDLE_ROOT / "receipts" / fname
        raw_bytes[exp] = p.read_bytes()
        receipts[exp] = _load_strict_json(p)

    v = mod.Verifier()
    info = mod.verify_receipts_and_manifest(receipts, raw_bytes, manifest, v)
    _check(v.failures == [], f"Hardware/manifest verification failed: {v.failures}")
    _check(info["total_disc"] == 0 and info["total_trials"] == 252, f"Expected 0/252 discordance, got {info}")
    _check(len(info["unique_hashes"]) == 24, f"Expected 24 unique SHA-256 digests, got {len(info['unique_hashes'])}")

    # Rule 7 positive control: tampering with E50's byte-iso count must fail closed
    tampered = copy.deepcopy(receipts)
    tampered["E50"]["suite1_kernels_and_paired_abba"]["e42_byte_iso_verified"]["extra_bytes_vs_e42"] = 4
    v_bad = mod.Verifier()
    mod.verify_receipts_and_manifest(tampered, raw_bytes, manifest, v_bad)
    _check(len(v_bad.failures) >= 2, f"Expected E50 tamper to fail seal + byte-iso check, got {v_bad.failures}")


def test_cff_1_2_0_schema_strict_zenodo_and_version_alignment() -> None:
    schema = _load_cff_schema()
    cff_txt = (BUNDLE_ROOT / "CITATION.cff").read_text(encoding="utf-8")
    cff = yaml.safe_load(cff_txt)
    jsonschema.validate(instance=cff, schema=schema)

    # Rule 7 positive control: CFF 1.2.0 prohibits root type: report
    bad_cff = dict(cff, type="report")
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(instance=bad_cff, schema=schema)

    _check(cff["type"] == "software", "CITATION.cff root type must be software")
    _check(cff["version"] == EXPECTED_VERSION, "CITATION.cff version mismatch")
    _check(cff["license"] == "Apache-2.0", "CITATION.cff license mismatch")
    _check(cff["preferred-citation"]["type"] == "report", "preferred-citation type must be report")
    _check(cff["preferred-citation"]["version"] == EXPECTED_VERSION, "preferred-citation version mismatch")
    _check(AUTHOR_EMAIL in cff_txt, "Missing canonical noreply email in CITATION.cff")

    _check("shared-prefix" in cff_txt.lower(), "CITATION.cff missing shared-prefix disclosure")
    _check("kv-attention" in cff_txt.lower(), "CITATION.cff missing KV-attention decode disclosure")

    zen = _load_strict_json(BUNDLE_ROOT / ".zenodo.json")
    _check("doi" not in zen, ".zenodo.json must not declare a pre-minted doi key")
    _check(zen["upload_type"] == "publication", ".zenodo.json upload_type mismatch")
    _check(zen["publication_type"] == "report", ".zenodo.json publication_type mismatch")
    _check(zen["version"] == EXPECTED_VERSION, ".zenodo.json version mismatch")
    _check(zen["license"] == "apache-2.0", ".zenodo.json license mismatch")
    _check(zen["creators"] == [{"name": "Boyle, Matthew", "affiliation": "Boylenet Labs"}], "Creator mismatch")
    _check(zen["title"] == cff["preferred-citation"]["title"], "Zenodo vs CFF title mismatch")

    paper_md = (BUNDLE_ROOT / "paper" / "paper.md").read_text(encoding="utf-8")
    first_h1 = next(ln[2:].strip() for ln in paper_md.splitlines() if ln.startswith("# "))
    _check(first_h1 == zen["title"], f"paper.md H1 mismatch: {first_h1!r} vs {zen['title']!r}")
    _check("**Author:** Matthew Boyle, Boylenet Labs" in paper_md, "Missing public author header in paper.md")
    _check("Anonymous Submission" not in paper_md, "Stale double-blind text in paper.md")

    main_tex = (BUNDLE_ROOT / "paper" / "main.tex").read_text(encoding="utf-8")
    _check("Matthew Boyle" in main_tex and "Boylenet Labs" in main_tex, "Missing public author in main.tex")
    _check("Anonymous Submission" not in main_tex, "Stale double-blind text in main.tex")

    pyproj = (BUNDLE_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    _check(f'version = "{EXPECTED_VERSION}"' in pyproj, "pyproject.toml version mismatch")
    readme = (BUNDLE_ROOT / "README.md").read_text(encoding="utf-8")
    _check(f"**Version:** `{EXPECTED_VERSION}`" in readme, "README.md version mismatch")
    lic = (BUNDLE_ROOT / "LICENSE").read_text(encoding="utf-8")
    _check("Apache License" in lic and "Version 2.0" in lic, "LICENSE must be Apache-2.0")
    _check("Copyright 2026 Matthew Boyle / Boylenet Labs" in lic, "Missing copyright line in LICENSE")


def test_bibtex_latex_and_markdown_citation_integrity() -> None:
    mod = _load_verifier_module()
    bib = (BUNDLE_ROOT / "paper" / "references.bib").read_text(encoding="utf-8")
    tex = (BUNDLE_ROOT / "paper" / "main.tex").read_text(encoding="utf-8")
    md = (BUNDLE_ROOT / "paper" / "paper.md").read_text(encoding="utf-8")

    v = mod.Verifier()
    mod.verify_bibtex_and_latex_structure(tex, md, bib, v)
    _check(v.failures == [], f"BibTeX/LaTeX/Markdown citation checks failed: {v.failures}")
    _check(v.passed >= 30, f"Positive control failed: only {v.passed} citation/structure checks ran")


def test_verify_paper_claims_v1_cli_normal_opt_and_missing_receipt_exit2(tmp_path: Path) -> None:
    script = BUNDLE_ROOT / "scripts" / "verify_paper_claims_v1.py"
    tree = ast.parse(script.read_text(encoding="utf-8"), filename=str(script))
    bare_asserts = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Assert)]
    _check(bare_asserts == [], f"verify_paper_claims_v1.py must have 0 bare asserts, found lines {bare_asserts}")

    for flags in (["-B"], ["-B", "-O"]):
        proc = subprocess.run(
            [sys.executable, *flags, str(script)],
            capture_output=True,
            text=True,
            check=False,
        )
        _check(proc.returncode == 0, f"verifier ({flags}) failed ({proc.returncode}):\n{proc.stdout}\n{proc.stderr}")
        _check("11/11 self-seal SHA-256 verified" in proc.stdout, f"Missing 11/11 proof:\n{proc.stdout}")
        _check("Tables parsed:    12 (paper.md) + 12 (main.tex)" in proc.stdout, f"Missing 12+12 tables:\n{proc.stdout}")
        _check("Mismatches:       0" in proc.stdout, f"Unexpected mismatches:\n{proc.stdout}")
        _check("Hygiene hits:     0" in proc.stdout, f"Unexpected hygiene hits:\n{proc.stdout}")
        _check("Mutation tests:   34/34 caught (fail-closed)" in proc.stdout, f"Mutation suite incomplete:\n{proc.stdout}")
        _check("VERDICT: 100% PASS" in proc.stdout, f"Missing PASS verdict:\n{proc.stdout}")

    # Rule 7 positive control: empty receipt directory must fail closed with exit code 2
    empty_dir = tmp_path / "empty_receipts"
    empty_dir.mkdir()
    bad_proc = subprocess.run(
        [sys.executable, "-B", str(script), "--receipts-dir", str(empty_dir), "--skip-self-tests"],
        capture_output=True,
        text=True,
        check=False,
    )
    _check(bad_proc.returncode == 2, f"Expected exit code 2 on missing receipts, got {bad_proc.returncode}")


def test_no_symlinks_zero_hype_and_full_tree_opsec_with_positive_controls() -> None:
    # Rule 7 positive controls for hype & every OPSEC detector
    _check(any(p.search("a world-record speedup") for p in PROHIBITED_HYPE_PATTERNS), "Hype detector broken")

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
            "aa:bb:" + "cc:dd:ee:ff",
            "gh" + "p_" + "A" * 24,
            "github_" + "pat_" + "A" * 24,
            "xo" + "xb-" + "1234567890ab",
            "Be" + "arer " + "A" * 24,
            "alice" + "@example.org",
            "TO" + "DO: fill later",
        ]
    )
    pc_hits = _scan_opsec(synthetic_bad)
    triggered = {hit.split(":")[1] for hit in pc_hits}
    _check(triggered == {name for name, _ in OPSEC_RULES}, f"OPSEC positive control missed rules: {triggered}")
    _check(sum(1 for h in pc_hits if h.endswith(":private_ipv4")) == 5, "Missed IPv4 branch")
    _check(sum(1 for h in pc_hits if h.endswith(":secret_token")) == 4, "Missed secret_token branch")
    _check(
        _scan_opsec(f"Matthew Boyle <{AUTHOR_EMAIL}>") == [],
        "Canonical noreply email falsely flagged",
    )

    # Zero symlinks + full-tree OPSEC scan across all Article 05 files (including all 11 receipts)
    symlinks: list[str] = []
    opsec_findings: list[str] = []
    hype_findings: list[str] = []
    scanned_files = 0
    for dirpath, dirnames, filenames in os.walk(BUNDLE_ROOT, followlinks=False):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS)
        dp = Path(dirpath)
        for entry in dirnames + filenames:
            p = dp / entry
            rel = p.relative_to(BUNDLE_ROOT).as_posix()
            if p.is_symlink():
                symlinks.append(rel)
                continue
            if not p.is_file():
                continue
            txt = p.read_text(encoding="utf-8")
            scanned_files += 1
            for hit in _scan_opsec(txt):
                opsec_findings.append(f"{rel}:{hit}")
            if p.suffix in (".md", ".tex"):
                for lineno, line in enumerate(txt.splitlines(), start=1):
                    for pat in PROHIBITED_HYPE_PATTERNS:
                        m = pat.search(line)
                        if m:
                            hype_findings.append(f"{rel}:L{lineno}:{m.group(0)!r}")

    _check(scanned_files >= 23, f"Positive control failed: scanned only {scanned_files} files")
    _check(symlinks == [], f"Symlinks prohibited: {symlinks}")
    _check(opsec_findings == [], "OPSEC findings in Article 05:\n" + "\n".join(opsec_findings))
    _check(hype_findings == [], "Prohibited hype findings:\n" + "\n".join(hype_findings))
