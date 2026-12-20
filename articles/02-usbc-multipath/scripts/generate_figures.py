#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""Generate Publication #2 SVG + PNG figures directly from frozen receipts.

Figure 1 plots the published lab progression table from
boylenet-usbc-net/docs/benchmarks.md (commit b12ab0f7...; no raw JSON receipt
exists in that repository at the pinned commit). Figures 2 and 3 read all
numerical values dynamically from the verbatim JSON receipts under receipts/
(copied byte-for-byte from boylenet-multipath commit 9191eb05...).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RECEIPTS = ROOT / "receipts"
FIGURES = ROOT / "figures"

USBC_NET_COMMIT = "b12ab0f7d6eb9852b3695fa8c1e6555a23572c42"
MULTIPATH_COMMIT = "9191eb05ee91747ef1234a475f3efaf2a2afd009"

# Clean editorial palette (colorblind-safe, high contrast on white)
NAVY = "#1b365d"
TEAL = "#007f8c"
SLATE = "#64748b"
AMBER = "#c97a10"
CRIMSON = "#b91c1c"
VIOLET = "#5b4b8a"
BG_LIGHT = "#f8fafc"
GRID_COLOR = "#cbd5e1"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def style_axes(ax: plt.Axes) -> None:
    ax.set_facecolor(BG_LIGHT)
    ax.grid(axis="y", color=GRID_COLOR, linestyle="--", linewidth=0.7, alpha=0.8)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#475569")
    ax.spines["bottom"].set_color("#475569")


def build_fig1_usbc_progression() -> list[str]:
    """Figure 1: boylenet-usbc-net measured progression (docs/benchmarks.md)."""
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13.0, 5.2), gridspec_kw={"width_ratios": [1.55, 1.0]}
    )
    fig.patch.set_facecolor("white")

    # Left panel: 1-hop iperf3 -P 4 throughput progression (Gbps)
    labels = ["H→T\n(iperf3 -P 4)", "T→H\n(iperf3 -P 4 -R)", "BIDIR\n(iperf3 -P 4 --bidir)"]
    x = np.arange(len(labels))
    w = 0.25

    v3_vals = [0.925, 3.065, 0.0]  # T->H reported range 2.80-3.33 Gbps (midpoint 3.065)
    v3_err = [[0.0, 0.265, 0.0], [0.0, 0.265, 0.0]]
    v4_vals = [2.045, 2.830, 0.0]  # H->T 2.03-2.06, T->H 2.82-2.84
    v4_err = [[0.015, 0.010, 0.0], [0.015, 0.010, 0.0]]

    b1 = ax1.bar(
        x[:2] - w,
        v3_vals[:2],
        width=w,
        color=SLATE,
        edgecolor="white",
        label="Stock ttyDBC0 / usbfs v3",
        zorder=3,
    )
    ax1.errorbar(
        x[1] - w,
        v3_vals[1],
        yerr=[[v3_err[0][1]], [v3_err[1][1]]],
        fmt="none",
        ecolor="#1e293b",
        capsize=4,
        linewidth=1.2,
        zorder=4,
    )

    b2 = ax1.bar(
        x[:2],
        v4_vals[:2],
        width=w,
        color=TEAL,
        edgecolor="white",
        label="Phase 1A (usb_dbc_net + v4)",
        zorder=3,
    )
    ax1.errorbar(
        x[:2],
        v4_vals[:2],
        yerr=[v4_err[0][:2], v4_err[1][:2]],
        fmt="none",
        ecolor="#0f172a",
        capsize=4,
        linewidth=1.2,
        zorder=4,
    )

    ax1.bar(
        x[:2] + w,
        [2.223, 3.424],
        width=w,
        color=NAVY,
        edgecolor="white",
        label="v5 Superframes + TSO (wire_mode=2)",
        zorder=3,
    )
    ax1.bar(
        x[2] + w,
        2.165,
        width=w,
        color=NAVY,
        edgecolor="white",
        label="v5 BIDIR H→T component (2.165)",
        zorder=3,
    )
    ax1.bar(
        x[2] + w,
        2.214,
        bottom=2.165,
        width=w,
        color="#3b6ea5",
        edgecolor="white",
        label="v5 BIDIR T→H component (2.214)",
        zorder=3,
    )

    # Exact annotations
    ax1.text(
        x[0] - w,
        0.925 + 0.08,
        "0.925",
        ha="center",
        va="bottom",
        fontsize=8.0,
        fontweight="bold",
        color="#334155",
    )
    ax1.text(
        x[0], 2.06 + 0.08, "2.03–\n2.06", ha="center", va="bottom", fontsize=7.6, color="#0f172a"
    )
    ax1.text(
        x[0] + w,
        2.223 + 0.08,
        "2.223",
        ha="center",
        va="bottom",
        fontsize=8.0,
        fontweight="bold",
        color=NAVY,
    )

    ax1.text(
        x[1] - w,
        3.33 + 0.08,
        "2.80–\n3.33",
        ha="center",
        va="bottom",
        fontsize=7.6,
        color="#334155",
    )
    ax1.text(
        x[1], 2.84 + 0.08, "2.82–\n2.84", ha="center", va="bottom", fontsize=7.6, color="#0f172a"
    )
    ax1.text(
        x[1] + w,
        3.424 + 0.08,
        "3.424",
        ha="center",
        va="bottom",
        fontsize=8.0,
        fontweight="bold",
        color=NAVY,
    )

    ax1.text(
        x[2] - 0.125,
        0.16,
        "n/r\nin doc",
        ha="center",
        va="bottom",
        fontsize=7.2,
        color="#64748b",
        style="italic",
    )
    ax1.text(
        x[2] + w,
        4.379 + 0.09,
        "4.379 Gbps\n(2.165 + 2.214)",
        ha="center",
        va="bottom",
        fontsize=7.8,
        fontweight="bold",
        color=NAVY,
    )

    _ = (b1, b2)
    style_axes(ax1)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=9.5)
    ax1.set_ylabel("Throughput (Gbps)", fontsize=10, fontweight="bold")
    ax1.set_ylim(0, 5.95)
    ax1.set_title(
        "A. 1-Hop Physical Lab Throughput (8086:7f6e + DA310)",
        fontsize=10.5,
        fontweight="bold",
        pad=10,
    )
    ax1.legend(
        loc="upper left", fontsize=7.8, frameon=True, facecolor="white", edgecolor=GRID_COLOR
    )

    # Right panel: 64 B ping min RTT (ms) + control-plane callouts
    rtt_labels = [
        "Stock v3\n(usbfs + ttyDBC0)",
        "Phase 1A\n(usb_dbc_net + v4)",
        "992 B ZLP\n(control range)",
    ]
    rx = np.arange(len(rtt_labels))
    ax2.bar(rx[0], 1.159, width=0.52, color=SLATE, edgecolor="white", zorder=3)
    ax2.bar(rx[1], 0.065, width=0.52, color=TEAL, edgecolor="white", zorder=3)
    ax2.bar(rx[2], 0.085, width=0.52, color="#2a9d8f", edgecolor="white", zorder=3)
    ax2.errorbar(
        rx[2], 0.085, yerr=0.002, fmt="none", ecolor="#0f172a", capsize=4, linewidth=1.2, zorder=4
    )

    ax2.text(
        rx[0],
        1.159 + 0.03,
        "1.159 ms",
        ha="center",
        va="bottom",
        fontsize=8.8,
        fontweight="bold",
        color="#334155",
    )
    ax2.text(
        rx[1],
        0.065 + 0.03,
        "0.065 ms\n(65 µs, 17.8× ↓)",
        ha="center",
        va="bottom",
        fontsize=8.2,
        fontweight="bold",
        color=TEAL,
    )
    ax2.text(
        rx[2],
        0.087 + 0.03,
        "0.083–0.087 ms",
        ha="center",
        va="bottom",
        fontsize=8.0,
        color="#0f172a",
    )

    note = (
        "Host CPU @ ~2.0 Gbps:\n"
        "• Stock v3: ~45% (1 core)\n"
        "• Phase 1A: 1.65% total\n"
        "• v5 P-core 5: 84.8%–97.4% idle\n\n"
        "Source note: median RTT not\n"
        "recorded in pinned repo docs."
    )
    ax2.text(
        0.96,
        0.72,
        note,
        transform=ax2.transAxes,
        ha="right",
        va="top",
        fontsize=7.7,
        color="#1e293b",
        bbox={
            "boxstyle": "round,pad=0.45",
            "facecolor": "white",
            "edgecolor": GRID_COLOR,
            "alpha": 0.95,
        },
    )

    style_axes(ax2)
    ax2.set_xticks(rx)
    ax2.set_xticklabels(rtt_labels, fontsize=8.8)
    ax2.set_ylabel("Minimum RTT (ms)", fontsize=10, fontweight="bold")
    ax2.set_ylim(0, 1.38)
    ax2.set_title("B. 1-Hop Minimum RTT & Host CPU", fontsize=10.5, fontweight="bold", pad=10)

    fig.suptitle(
        "boylenet-usbc-net: Physical xHCI DbC Performance "
        "(Arrow Lake 8086:7f6e rev 10, bMaxBurst=0 RO, Dell DA310)",
        fontsize=11.5,
        fontweight="bold",
        y=0.98,
    )
    fig.text(
        0.5,
        0.01,
        f"Source: mcboyle/boylenet-usbc-net docs/benchmarks.md "
        f"(commit {USBC_NET_COMMIT[:12]}). "
        "Whiskers denote published ranges; n/r = not reported.",
        ha="center",
        fontsize=8.0,
        color="#475569",
    )
    fig.tight_layout(rect=(0, 0.03, 1, 0.93))

    out_files = []
    for ext in ("svg", "png"):
        out = FIGURES / f"fig1_usbc_progression_and_asymmetry.{ext}"
        fig.savefig(out, dpi=180 if ext == "png" else None)
        out_files.append(out.name)
    plt.close(fig)
    return out_files


def build_fig2_physical_mptcp() -> list[str]:
    """Figure 2: Physical MPTCP stall (immutable negative control) & v2 recovery."""
    v1_aa = json.loads((RECEIPTS / "physical_usbc_blest_active_active.json").read_text())
    v2 = json.loads((RECEIPTS / "physical_usbc_blest_v2_fixed.json").read_text())

    def find_aa(
        runs: list[dict[str, Any]], sched_or_cfg: str, direction_prefix: str, key: str
    ) -> dict[str, Any]:
        for r in runs:
            if (
                r.get(key) == sched_or_cfg
                and r["direction"].startswith(direction_prefix)
                and r.get("endpoint_mode", "nobackup") == "nobackup"
            ):
                return r
        raise KeyError(f"Missing run {sched_or_cfg} {direction_prefix}")

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13.6, 5.6), gridspec_kw={"width_ratios": [1.35, 1.0]}
    )
    fig.patch.set_facecolor("white")

    # Left panel: Active-active (nobackup) bulk goodput across v1 (incl. neg. ctrl) & 12 v2 runs
    configs = [
        (
            "v1\ndefault",
            find_aa(v1_aa["runs"], "default", "active_active_node-a", "scheduler")["bulk_gbps"],
            find_aa(v1_aa["runs"], "default", "active_active_node-b", "scheduler")["bulk_gbps"],
        ),
        (
            "v1\nusbc_blest\n(neg. ctrl)",
            find_aa(v1_aa["runs"], "usbc_blest", "active_active_node-a", "scheduler")["bulk_gbps"],
            find_aa(v1_aa["runs"], "usbc_blest", "active_active_node-b", "scheduler")["bulk_gbps"],
        ),
        (
            "v2\ndefault",
            find_aa(v2["runs"], "default", "node-a", "config")["bulk_gbps"],
            find_aa(v2["runs"], "default", "node-b", "config")["bulk_gbps"],
        ),
        (
            "v2\nusbc_blest\nv1 (4 MiB)",
            find_aa(v2["runs"], "usbc_blest_v1", "node-a", "config")["bulk_gbps"],
            find_aa(v2["runs"], "usbc_blest_v1", "node-b", "config")["bulk_gbps"],
        ),
        (
            "v2\nagg\n(mode=0)",
            find_aa(v2["runs"], "v2_agg", "node-a", "config")["bulk_gbps"],
            find_aa(v2["runs"], "v2_agg", "node-b", "config")["bulk_gbps"],
        ),
        (
            "v2\nusbc_pref\n(mode=1)",
            find_aa(v2["runs"], "v2_usbc_pref", "node-a", "config")["bulk_gbps"],
            find_aa(v2["runs"], "v2_usbc_pref", "node-b", "config")["bulk_gbps"],
        ),
        (
            "v2\nlow_lat\n(mode=2)",
            find_aa(v2["runs"], "v2_low_lat", "node-a", "config")["bulk_gbps"],
            find_aa(v2["runs"], "v2_low_lat", "node-b", "config")["bulk_gbps"],
        ),
        (
            "v2\nadaptive\n(mode=3)",
            find_aa(v2["runs"], "v2_adaptive", "node-a", "config")["bulk_gbps"],
            find_aa(v2["runs"], "v2_adaptive", "node-b", "config")["bulk_gbps"],
        ),
    ]

    x = np.arange(len(configs))
    w = 0.36
    a_vals = [c[1] for c in configs]
    b_vals = [c[2] for c in configs]
    b_colors = [TEAL if i != 1 else CRIMSON for i in range(len(configs))]

    ax1.bar(
        x - w / 2,
        a_vals,
        width=w,
        color=NAVY,
        edgecolor="white",
        label="node-a → node-b (3.4G USB-C + 1G Eth)",
        zorder=3,
    )
    ax1.bar(
        x + w / 2,
        b_vals,
        width=w,
        color=b_colors,
        edgecolor="white",
        label="node-b → node-a (2.2G USB-C + 1G Eth)",
        zorder=3,
    )

    # Vertical divider between historical v1 and fixed v2 (SO_RCVBUF=4 MiB)
    ax1.axvline(1.5, color="#334155", linestyle=":", linewidth=1.3, zorder=2)
    ax1.text(
        0.5,
        5.72,
        "Historical v1\n(16 MiB default rmem)",
        ha="center",
        va="top",
        fontsize=7.5,
        color="#475569",
    )
    ax1.text(
        4.5,
        5.72,
        "Fixed v2 (SO_RCVBUF=4 MiB, 24/24 zero-stall)",
        ha="center",
        va="top",
        fontsize=7.5,
        color="#0f172a",
        fontweight="bold",
    )

    for i, (av, bv) in enumerate(zip(a_vals, b_vals, strict=True)):
        ax1.text(
            x[i] - w / 2,
            av + 0.06,
            f"{av:.3f}",
            ha="center",
            va="bottom",
            fontsize=6.5,
            fontweight="bold",
            color=NAVY,
            rotation=90,
        )
        if i == 1:
            ax1.annotate(
                "0.002 Gbps\nCLOSE-WAIT stall\n(sha256: 852c5283)",
                xy=(x[1] + w / 2, 0.03),
                xytext=(x[1] + 0.12, 1.55),
                ha="center",
                va="bottom",
                fontsize=7.0,
                fontweight="bold",
                color=CRIMSON,
                arrowprops={"arrowstyle": "->", "color": CRIMSON, "lw": 1.2},
                bbox={
                    "boxstyle": "round,pad=0.3",
                    "facecolor": "#fef2f2",
                    "edgecolor": CRIMSON,
                    "lw": 0.9,
                },
            )
        else:
            ax1.text(
                x[i] + w / 2,
                bv + 0.06,
                f"{bv:.3f}",
                ha="center",
                va="bottom",
                fontsize=6.5,
                fontweight="bold",
                color="#0f766e",
                rotation=90,
            )

    style_axes(ax1)
    ax1.set_xticks(x)
    ax1.set_xticklabels([c[0] for c in configs], fontsize=7.0)
    ax1.set_ylabel("Bulk Goodput (Gbps)", fontsize=10, fontweight="bold")
    ax1.set_ylim(0, 5.95)
    ax1.set_title(
        "A. Physical Active-Active (nobackup): Stall & Recovery",
        fontsize=10.5,
        fontweight="bold",
        pad=10,
    )
    ax1.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.17),
        ncol=2,
        fontsize=7.8,
        frameon=True,
        facecolor="white",
        edgecolor=GRID_COLOR,
    )

    # Right panel: Traffic split (USB-C TX MiB vs Ethernet TX MiB) for v2 nobackup
    split_specs = [
        ("a→b\ndefault", find_aa(v2["runs"], "default", "node-a", "config")),
        ("a→b\nv1\n(4 MiB)", find_aa(v2["runs"], "usbc_blest_v1", "node-a", "config")),
        ("a→b\nv2_agg", find_aa(v2["runs"], "v2_agg", "node-a", "config")),
        ("a→b\nv2_usbc\n_pref", find_aa(v2["runs"], "v2_usbc_pref", "node-a", "config")),
        ("b→a\ndefault", find_aa(v2["runs"], "default", "node-b", "config")),
        ("b→a\nv1\n(4 MiB)", find_aa(v2["runs"], "usbc_blest_v1", "node-b", "config")),
        ("b→a\nv2_agg", find_aa(v2["runs"], "v2_agg", "node-b", "config")),
        ("b→a\nv2_usbc\n_pref", find_aa(v2["runs"], "v2_usbc_pref", "node-b", "config")),
    ]
    sx = np.arange(len(split_specs))
    usbc_tx = [s[1]["tx_usbc_mib"] for s in split_specs]
    eth_tx = [s[1]["tx_eth_mib"] for s in split_specs]

    ax2.bar(
        sx,
        usbc_tx,
        width=0.58,
        color=NAVY,
        edgecolor="white",
        label="USB-C TX (MiB, MTU 16384)",
        zorder=3,
    )
    ax2.bar(
        sx,
        eth_tx,
        bottom=usbc_tx,
        width=0.58,
        color=AMBER,
        edgecolor="white",
        label="Ethernet TX (MiB, 1000Mb/s MTU 9000)",
        zorder=3,
    )

    for i, (u, e) in enumerate(zip(usbc_tx, eth_tx, strict=True)):
        fmt_e = f"{e:.2f}" if e < 10.0 else f"{e:.1f}"
        ax2.text(
            sx[i],
            u + e + 45,
            f"Eth:\n{fmt_e} MiB",
            ha="center",
            va="bottom",
            fontsize=7.0,
            fontweight="bold" if e < 1.0 else "normal",
            color=TEAL if e < 1.0 else "#92400e",
        )

    ax2.axvline(3.5, color="#94a3b8", linestyle="--", linewidth=0.9, zorder=2)
    style_axes(ax2)
    ax2.set_xticks(sx)
    ax2.set_xticklabels([s[0] for s in split_specs], fontsize=6.9)
    ax2.set_ylabel("Subflow TX Volume (MiB, 5 s run)", fontsize=10, fontweight="bold")
    ax2.set_ylim(0, 3150)
    ax2.set_title(
        "B. Physical v2 Subflow Split (Aggregation vs Isolation)",
        fontsize=10.5,
        fontweight="bold",
        pad=10,
    )
    ax2.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.17),
        ncol=1,
        fontsize=7.8,
        frameon=True,
        facecolor="white",
        edgecolor=GRID_COLOR,
    )

    sha_neg = sha256_file(RECEIPTS / "physical_usbc_blest_active_active.json")[:8]
    sha_v2 = sha256_file(RECEIPTS / "physical_usbc_blest_v2_fixed.json")[:8]
    fig.suptitle(
        "Physical 2-Node MPTCP Hardware Receipts "
        "(USB-C xhci_dbc MTU 16384 + 1000Mb/s Ethernet MTU 9000)",
        fontsize=11.5,
        fontweight="bold",
        y=0.98,
    )
    fig.text(
        0.5,
        0.01,
        f"PHYSICAL HARDWARE | Receipts: physical_usbc_blest_active_active.json "
        f"(sha256 {sha_neg}...) & physical_usbc_blest_v2_fixed.json ({sha_v2}...).",
        ha="center",
        fontsize=7.8,
        color="#475569",
    )
    fig.tight_layout(rect=(0, 0.04, 1, 0.93))

    out_files = []
    for ext in ("svg", "png"):
        out = FIGURES / f"fig2_physical_mptcp_stall_and_recovery.{ext}"
        fig.savefig(out, dpi=180 if ext == "png" else None)
        out_files.append(out.name)
    plt.close(fig)
    return out_files


def build_fig3_netns_modes() -> list[str]:
    """Figure 3: Synthetic isolated netns (sch_tbf + sch_netem) 4-mode validation."""
    data = json.loads((RECEIPTS / "netns_inverted_and_4modes_receipt.json").read_text())
    joined = data["joined_mp_join_verified_runs"]

    def get_run(scenario: str, cfg: str) -> dict[str, Any]:
        for r in joined:
            if r["scenario"] == scenario and r["config"] == cfg:
                return r
        raise KeyError(f"Missing netns run {scenario} {cfg}")

    cfgs = ["default", "usbc_blest_v1", "v2_agg", "v2_usbc_pref", "v2_low_lat", "v2_adaptive"]
    cfg_labels = [
        "default",
        "v1\nusbc_blest",
        "v2\nagg",
        "v2\nusbc_pref",
        "v2\nlow_lat",
        "v2\nadaptive",
    ]
    colors = [SLATE, CRIMSON, NAVY, TEAL, VIOLET, "#2563eb"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2))
    fig.patch.set_facecolor("white")

    # Left panel: inverted_asym_joined (2.5G Eth > 2.2G USB-C)
    inv_runs = [get_run("inverted_asym_joined", c) for c in cfgs]
    inv_vals = [r["bulk"]["goodput_gbps"] for r in inv_runs]
    inv_eth = [r["bulk"]["per_path_tx_mib"]["eth"] for r in inv_runs]
    x = np.arange(len(cfgs))

    ax1.bar(x, inv_vals, width=0.62, color=colors, edgecolor="white", zorder=3)
    ax1.axhline(
        4.7,
        color="#475569",
        linestyle="--",
        linewidth=0.95,
        zorder=1,
        label="TBF sum ceiling (4.7 Gbps)",
    )
    label_bbox = {
        "boxstyle": "round,pad=0.14",
        "facecolor": BG_LIGHT,
        "edgecolor": "none",
        "alpha": 0.92,
    }
    for i, (v, eth_mib) in enumerate(zip(inv_vals, inv_eth, strict=True)):
        eth_lbl = f"{eth_mib:.2f}M" if eth_mib < 1.0 else f"{eth_mib:.0f}M"
        ax1.text(
            x[i],
            v + 0.14,
            f"{v:.3f}\n(Eth: {eth_lbl})",
            ha="center",
            va="bottom",
            fontsize=6.9,
            fontweight="bold",
            color="#1e293b",
            bbox=label_bbox,
            zorder=5,
        )
    style_axes(ax1)
    ax1.set_xticks(x)
    ax1.set_xticklabels(cfg_labels, fontsize=8.4)
    ax1.set_ylabel("Bulk Goodput (Gbps)", fontsize=10, fontweight="bold")
    ax1.set_ylim(0, 5.95)
    ax1.set_title(
        "A. Inverted Asymmetry: 2.5G Eth > 2.2G USB-C\n(MPTcpExtMPJoinAckRx = 3)",
        fontsize=10.2,
        fontweight="bold",
        pad=10,
    )
    ax1.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.15),
        ncol=1,
        fontsize=7.9,
        frameon=True,
        facecolor="white",
        edgecolor=GRID_COLOR,
    )

    # Right panel: mixed_3path_sym_delay (3.4G + 1.0G + 3.4G = 7.8G cap)
    m3_runs = [get_run("mixed_3path_sym_delay", c) for c in cfgs]
    m3_vals = [r["bulk"]["goodput_gbps"] for r in m3_runs]
    m3_eth = [r["bulk"]["per_path_tx_mib"]["eth"] for r in m3_runs]

    ax2.bar(x, m3_vals, width=0.62, color=colors, edgecolor="white", zorder=3)
    ax2.axhline(
        7.8,
        color="#475569",
        linestyle="--",
        linewidth=0.95,
        zorder=1,
        label="TBF sum ceiling (7.8 Gbps)",
    )
    for i, (v, eth_mib) in enumerate(zip(m3_vals, m3_eth, strict=True)):
        eth_lbl = f"{eth_mib:.2f}M" if eth_mib < 1.0 else f"{eth_mib:.1f}M"
        ax2.text(
            x[i],
            v + 0.22,
            f"{v:.3f}\n(Eth: {eth_lbl})",
            ha="center",
            va="bottom",
            fontsize=6.9,
            fontweight="bold",
            color="#1e293b",
            bbox=label_bbox,
            zorder=5,
        )
    style_axes(ax2)
    ax2.set_xticks(x)
    ax2.set_xticklabels(cfg_labels, fontsize=8.4)
    ax2.set_ylabel("Bulk Goodput (Gbps)", fontsize=10, fontweight="bold")
    ax2.set_ylim(0, 9.65)
    ax2.set_title(
        "B. 3-Path Symmetric Delay: 3.4G + 1.0G + 3.4G\n(MPTcpExtMPJoinAckRx = 4)",
        fontsize=10.2,
        fontweight="bold",
        pad=10,
    )
    ax2.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.15),
        ncol=1,
        fontsize=7.9,
        frameon=True,
        facecolor="white",
        edgecolor=GRID_COLOR,
    )

    # Prominent synthetic banner
    sha_netns = sha256_file(RECEIPTS / "netns_inverted_and_4modes_receipt.json")[:8]
    fig.suptitle(
        "SYNTHETIC EMULATION (Linux netns + sch_tbf + sch_netem) — "
        "Inverted Asymmetry & 4 Objective Modes",
        fontsize=11.3,
        fontweight="bold",
        color="#92400e",
        y=0.98,
    )
    fig.text(
        0.5,
        0.01,
        f"NOT PHYSICAL HARDWARE | Receipt: netns_inverted_and_4modes_receipt.json "
        f"(sha256 {sha_netns}..., mcboyle/boylenet-multipath {MULTIPATH_COMMIT[:12]}). "
        "v2_usbc_pref intentionally isolates Ethernet.",
        ha="center",
        fontsize=7.7,
        color="#92400e",
    )
    fig.tight_layout(rect=(0, 0.03, 1, 0.93))

    out_files = []
    for ext in ("svg", "png"):
        out = FIGURES / f"fig3_netns_inverted_and_3path_modes.{ext}"
        fig.savefig(out, dpi=180 if ext == "png" else None)
        out_files.append(out.name)
    plt.close(fig)
    return out_files


def main() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    generated: list[dict[str, Any]] = []

    for name, files, src_type, sources in [
        (
            "fig1_usbc_progression_and_asymmetry",
            build_fig1_usbc_progression(),
            "published_markdown_table_physical_lab",
            [f"mcboyle/boylenet-usbc-net@{USBC_NET_COMMIT}:docs/benchmarks.md"],
        ),
        (
            "fig2_physical_mptcp_stall_and_recovery",
            build_fig2_physical_mptcp(),
            "frozen_json_receipts_physical_hardware",
            [
                "receipts/physical_usbc_blest_active_active.json",
                "receipts/physical_usbc_blest_v2_fixed.json",
            ],
        ),
        (
            "fig3_netns_inverted_and_3path_modes",
            build_fig3_netns_modes(),
            "frozen_json_receipts_synthetic_netns",
            ["receipts/netns_inverted_and_4modes_receipt.json"],
        ),
    ]:
        for fname in files:
            fpath = FIGURES / fname
            generated.append(
                {
                    "figure_id": name,
                    "file": fname,
                    "sha256": sha256_file(fpath),
                    "bytes": fpath.stat().st_size,
                    "provenance_type": src_type,
                    "sources": sources,
                }
            )

    manifest = {
        "schema": "boylenet.pub02.figures_manifest.v1",
        "generator": "scripts/generate_figures.py",
        "matplotlib_version": matplotlib.__version__,
        "figures": generated,
    }
    (FIGURES / "MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Generated {len(generated)} figure artifacts and figures/MANIFEST.json")


if __name__ == "__main__":
    main()
