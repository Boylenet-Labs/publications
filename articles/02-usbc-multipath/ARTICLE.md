# 4.4 Gbps Bidirectional Over a Debug Port: In-Kernel USB-C `xhci_dbc` Networking, Heterogeneous MPTCP Scheduling (4.322 Gbps Combined), and a `0.002 Gbps` Stall Investigation

**Matthew Boyle** — Boylenet Labs  
**Date:** December 20, 2026 | **Version:** `1.0.0` | **Status:** Local staged draft (unpublished) | **License:** `GPL-2.0-only`  
**Pinned Sources:** `mcboyle/boylenet-usbc-net` @ `b12ab0f7d6eb9852b3695fa8c1e6555a23572c42` · `mcboyle/boylenet-multipath` @ `9191eb05ee91747ef1234a475f3efaf2a2afd009`

---

## Abstract

Consumer desktops and mini-PCs ship with 10 Gbps USB-C ports driven by standard xHCI controllers, yet local multi-node labs still default to 1 GbE switches because USB-C networking lacks a reliable, low-overhead kernel path. Directly aligned with the Boylenet Labs mission — *how much useful computation, and interconnect bandwidth, can we extract from hardware people already own?* — this engineering study presents two open-source Linux kernel subsystems and one preserved failure investigation:

1. **`boylenet-usbc-net` [@boylenet_usbc_net_2026]** replaces the legacy `/dev/ttyDBC0` serial TTY and userspace `usbfs` bridge over the xHCI Debug Capability (`xhci_dbc`) with cooperating target (`xhci-dbgnet`) and host (`usb_dbc_net`) `net_device` drivers, multi-segment rings, `page_pool`-backed `64 KiB` RX TRBs, adaptive `hrtimer` + NAPI/GRO polling, CRC32C-protected v5 superframes with TSO, and native XDP `DEVMAP_HASH` cut-through forwarding. On Intel 800-Series (Arrow Lake) PCH xHCI (`8086:7f6e` rev 10, `DCCTRL.bMaxBurst = 0` RO) through a Dell DA310 dock hub (`1d5c:5500`, `wHubDelay = 516 ns`), 1-hop `iperf3 -P 4` host-to-target throughput rises from **`0.925 Gbps` (`925 Mbps`)** to **`2.223 Gbps`** (`+140%`), target-to-host reaches **`3.424 Gbps`** (`+54%` faster than H→T on identical silicon), **debug-port-only bidirectional aggregate reaches `4.379 Gbps` (`~4.4 Gbps`)** (`2.165` H→T + `2.214` T→H, `0` CRC errors), and `64 B` ping minimum RTT drops **`17.8×`** from **`1.159 ms`** to **`0.065 ms` (`65 µs`)** at **`1.65%`** total host CPU (Phase 1A) / `84.8%–97.4%` idle P-core 5 in the `docs/benchmarks.md` summary table (`84.4%–99.1%` in the `docs/v7-tuning.md` `perf` sweep; §3.1). Along the way, we isolated a deterministic upstream Linux regression (**Kernel Bugzilla #222348** [@linux_bugzilla_222348], commit `7ee645963075`) that permanently wedges stock `xhci_dbc` after exactly `254` transfers (`260,096 B`).
2. **`boylenet-multipath` (`usbc_blest`) [@boylenet_multipath_2026]** pairs asymmetric high-MTU USB-C links (`MTU 16384`) with Ethernet (`1000Mb/s`, `MTU 9000`) under Multipath TCP (MPTCP [@rfc8684_mptcp]). **We lead honestly with a preserved failure:** our immutable v1 active-active receipt (`physical_usbc_blest_active_active.json`, SHA-256 `852c52839d1f616f8c6cd1414202ab1f18abb305e093a71621229e2314c4a388`) captured a catastrophic **`0.002 Gbps` `CLOSE-WAIT` reverse-direction stall** (`node-b → node-a`, `0.5 MiB` USB-C TX, `0.4 MiB` Eth TX over `15.019 s`). Investigation uncovered **one stall-causing kernel livelock plus a separate set of scheduler and ABI defects**: (a) an uncapped `backlog_list` livelock in Ubuntu `7.0.0-48` core MPTCP (reproduced under `default` + `backup` at `0.006 Gbps` `bbr` / `0.004 Gbps` `cubic`, already fixed upstream in `mptcp_net-next` `a7ba9265ff` [@mptcp_net_next_a7ba9265]), and (b) six scheduler defects plus standalone BTF shadow-struct offset drift (items 1–7 in `physical_usbc_blest_v2_fixed.json`). **Applying `SO_RCVBUF=4 MiB` alone eliminated the stall across all `24/24` physical v2 runs** — including the 4 unfixed `default` runs and the 4 unfixed `usbc_blest_v1` runs (`3.416 Gbps` `node-a → node-b` / `2.217 Gbps` `node-b → node-a` in `nobackup`, `0.18–0.19 MiB` Ethernet TX in `nobackup` and `0.18–0.34 MiB` across all 4 runs with backup `node-a → node-b = 0.34 MiB`, zero stall). Fixing the scheduler, enforcing build-time BTF ABI verification (`gen_btf_abi.py`), adding four runtime objective modes (`agg`, `usbc_pref`, `low_lat`, `adaptive`), and exporting five `EXPORT_SYMBOL_GPL` hooks in patch `0003` delivered **physical heterogeneous active-active aggregation of `4.322 Gbps` combined** (`v2_agg`, `node-a → node-b`: `~3.44 Gbps` USB-C + `~0.90 Gbps` Ethernet; **`+26.5%`** over `usbc_blest_v1` at `4 MiB`) and **`3.120 Gbps`** (`node-b → node-a`; **`+40.7%`** over `usbc_blest_v1` at `4 MiB`), policy separation, and bounded-progress guarantees — while isolating synthetic `netns` (`sch_tbf` + `sch_netem`) experiments for inverted asymmetry (`2.5G Eth > 2.2G USB-C`, `4.538 Gbps` vs `2.187 Gbps` v1 starvation) and 3-path aggregation (`7.700 Gbps` `v2_adaptive`).

---

## Quick Verification Boundaries & Corrections Up Front

> [!IMPORTANT]
> **Five honesty boundaries readers should know before interpreting any table:**
> 1. **Physical vs. synthetic separation:** Every physical 2-node MPTCP result (`receipts/physical_*.json`) is strictly separated from Linux `netns` + `sch_tbf` + `sch_netem` emulations (`receipts/netns_*.json`). Figure 2 shows physical hardware; Figure 3 carries an explicit synthetic banner.
> 2. **Hardware labeling correction on immutable v1 receipts:** Direct `ethtool` inspection on both lab hosts (`node-a`, `node-b`) proved the secondary Ethernet NIC negotiated **`Speed: 1000Mb/s`, `Duplex: Full`, `MTU 9000`** — *not* `2.5GbE` / `MTU 1500` as originally written inside the frozen v1 receipts (`physical_usbc_blest_backup.json` and `physical_usbc_blest_active_active.json`). Those v1 files are preserved byte-for-byte; true inverted asymmetry (`2.5G Eth > 2.2G USB-C`) was evaluated only in isolated `netns`.
> 3. **Missing raw JSON receipts and unrecorded median RTT in `boylenet-usbc-net`:** At commit `b12ab0f7...`, `boylenet-usbc-net` commits published Markdown summaries (`README.md`, `docs/benchmarks.md`, `docs/v7-tuning.md`) rather than raw `iperf3`/ping JSON logs. Only **`65 µs` (`0.065 ms`) min RTT** (`64 B` ping) and **`0.083–0.087 ms`** (`992 B` ZLP control) are recorded in `boylenet-usbc-net` (plus `0.052 ms` min RTT USB-C vs `0.110 ms` Ethernet in `boylenet-multipath` receipts). **A median RTT figure from the `boylenet-usbc-net` ping sweep is NOT recorded in either pinned repository (`COULD NOT LOOK`)** and is therefore not asserted as a verified metric in this paper.
> 4. **Compile-verified vs. hardware-benchmarked features:** Target patch `0005` (v7 opt-in knobs: `dbc_adaptive_coalesce`, `dbc_rx_zerocopy`, `dbc_tx_ring_depth`, per-CPU stats) defaults to `0` and is compile- and unit-test-verified only — not yet A/B-swept on hardware. Similarly, third-party/informal baselines citing `1.88–1.92 Gbps` H→T / `2.54 Gbps` T→H (`4.42 Gbps` bidir) lack raw logs (`COULD NOT LOOK`) and are excluded from headline claims.
> 5. **Upstream ABI constraint:** Stock Ubuntu `7.0.0-48-generic` and upstream Linux kernels compile `net/mptcp/` built-in and do **not** export the five `mptcp_*` scheduler symbols required to load `usbc_blest` as an out-of-tree `.ko`. Loading `usbc_blest` requires kernel patch `0003` (or a BPF `struct_ops` port).

---

## 1. Motivation: Extracting Interconnect Bandwidth From Existing Silicon

In an earlier Boylenet Labs study, we measured how much compute remains idle inside a consumer Arrow Lake-S desktop package when only one engine runs at a time. The same asymmetry appears on the rear I/O panel. Commodity nodes already include `10 Gbps` SuperSpeedPlus USB-C controllers, yet multi-node clusters fall back to `1 GbE` switches because USB-C host-to-host networking falls between two poor choices:

- **Dedicated USB4 / Thunderbolt P2P networking** requires controllers and cables not present on budget desktop PCH boards.
- **Stock xHCI Debug Capability (`xhci_dbc`)** works on standard PCH controllers as a class-`0xdc/0x02/0x01` device (`1d6b:0010`), yet Linux exposes only a byte-stream serial TTY (`/dev/ttyDBC0` on the target, `usb_debug` on the host) layered atop `n_tty` and userspace `usbfs` bridges. Pushing packets through a TTY forces per-packet userspace copies, destroys TCP segmentation offload, burns `~45%` of a CPU core at `~2.0 Gbps`, adds millisecond-scale wake latency, and tops out at **`925 Mbps` (`0.925 Gbps`)** host-to-target.

Even more critically, when we paired a working kernel USB-C link (`MTU 16384`, `3.4 Gbps` T→H / `2.2 Gbps` H→T) with the node's onboard `1000Mb/s` Ethernet (`MTU 9000`) under MPTCP, real-world asymmetric bandwidth and latency immediately broke naive assumptions — culminating in a complete **`0.002 Gbps`** stall that forced us to examine both our scheduler and the distribution kernel's MPTCP core.

---

## 2. `boylenet-usbc-net`: Turning `xhci_dbc` Into an In-Kernel L3 NIC

`boylenet-usbc-net` replaces `/dev/ttyDBC0` and userspace `usbfs` bridges with two cooperating Linux kernel `net_device` drivers (`driver/target/xhci-dbgnet.{c,h}`, 4,272 + 692 LOC; `driver/host/usb_dbc_net.c`, 4,481 LOC) plus an optional native XDP cut-through forwarder (`xdp/xdp_usbc_transit.bpf.c`, 212 LOC).

```text
  Host (usb_dbc_net.ko, 1d6b:0010)              Target (xhci-dbgnet, built-in patch)
  ────────────────────────────────              ────────────────────────────────────
  TCP/UDP/IPv4/IPv6 + GSO/TSO                   xhci_dbc (4..8-seg rings, 4096-TRB ERST)
         │                                             │
  Coherent / SG URBs + v5 Superframes           64 KiB order-4 page_pool RX TRBs
  (optional lockless SPSC completion ring)      (zero per-1KiB VT-d DMA map/clflush)
         │                                             │
         └── USB 3.2 Gen 2x1 Bulk ═══► DA310 ═══► adaptive hrtimer (20 µs–1 ms) + NAPI
                                                       │ (zero MMIO reads in TRB drain loop)
                                                dbc0 ──► XDP DEVMAP (xdp_usbc_transit)
                                                       │      │
                                                Linux stack   ▼ transit IPv4 (TTL>1, non-local)
                                                              dbc1 (next hop)
```

### 2.1 Fixing Stock `xhci_dbc` First: Bugzilla #222348 & Teardown DMAR Fault `0x0`

Before networking over `xhci_dbc` is possible at all, two bugs in `drivers/usb/host/xhci-dbgcap.c` had to be eliminated (`driver/target/patches/0001-xhci-dbc-fix-dequeue-pointer-and-multi-segment-rings.patch`):

1. **Deterministic 254-TRB Permanent TX Wedge (Kernel Bugzilla #222348):** Commit `7ee645963075651d72f8d85bee428a9b7f1f148c` (*"usb: xhci: remove legacy 'num_trbs_free' tracking"*, merged for `v7.2-rc1` and backported to Ubuntu 26.04 `7.0.0-44-generic`) switched `xhci_dbc_queue_bulk_tx()` to `xhci_num_trbs_free(ring) <= num_trbs`, computing free slots dynamically from `ring->enqueue` to `ring->dequeue`. However, `xhci-dbgcap.c` *never* advanced `dep->ring->dequeue` for `BULK_IN`/`BULK_OUT` transfer rings (`inc_evt_deq()` ran only on `dbc->ring_evt`). On a single-segment DbC transfer ring (`TRBS_PER_SEGMENT = 256`, Link TRB at index `255`), transfers `1..254` advance `enqueue` to `trbs[254]`, leaving `255 - 254 = 1` free slot. On transfer `#255`, `1 <= 1` evaluates true, returning `-EBUSY` permanently and logging `failed to queue trbs` at exactly **`254 × 1024 B = 260,096 B`**. Even paced at `300 × 1024 B` with `2 ms` gaps (`~4 Mbps`), stock `xhci_dbc` still wedges at `260,096 B`, proving a deterministic TRB-count leak rather than congestion. Per `docs/bugzilla-222348-254trb.md`, this regression remained present on `torvalds/linux` master (`v7.4-rc5`). Patch `0001` introduces `dbc_inc_deq(ring)` in both `dbc_handle_xfer_event()` and stale/stalled `xhci_dbc_giveback()`, wrapping across Link TRBs and advancing `deq_seg`.
2. **Multi-Segment Transfer Rings & 4096-TRB ERST:** Patch `0001` expands DbC bulk transfer rings from `1` segment (`256` TRBs) to configurable `1..8` segments (default `DBC_XFER_RING_SEGS_DEFAULT = 4`, max `8`), and raises event-ring segments up to `DBC_EVT_RING_SEGS_MAX = 16` (`DBC_NET_EVT_TRBS = 4096`), eliminating ring-exhaustion stalls under bidirectional burst traffic.
3. **Teardown VT-d DMAR Fault `0x0` (Fault Reason `0x71`):** Writing zero to either 32-bit half of `DCERSTBA` while stopping a halted DbC caused Intel VT-d to report `DMAR: [DMA Read] ... fault addr 0x0` (fault reason `0x71`), because the controller fetches the ERST at the partially cleared pointer — the same hazard documented in `xhci_remove_interrupter()`. Patch `0001` leaves `DCERSTSZ`/`DCERSTBA`/`DCERDP`/`DCCP` untouched once halted; `xhci_dbc_mem_init()` rewrites all four before re-enabling `DBC_CTRL_DBC_ENABLE`.

Patch `0002` then wires `CONFIG_USB_XHCI_DBGCAP_NET`, `xhci-dbgnet.{c,h}`, and an exclusive `/sys/bus/pci/devices/.../dbc_mode` toggle (`tty` or `net`) permitted only in state `DS_DISABLED`.

### 2.2 Target Data Path: `page_pool`, Adaptive `hrtimer` + NAPI, and Zero-MMIO Drain

Unlike Ethernet NICs, xHCI DbC endpoints do not fire per-packet MSI-X completion interrupts tuned for line-rate L2 networking, and every unaligned DMA mapping pays VT-d IOMMU page-table and `clflush` overhead. `xhci-dbgnet` addresses each bottleneck directly:

- **Pre-mapped `page_pool` RX TRBs (`order-4` / `order-2`):** The target allocates `order-4` (`64 KiB`) `page_pool` pages (falling back to `order-2`, `16 KiB`), posting **`63,488 B` (`62 × 1024 B`)** or **`15,360 B` (`15 × 1024 B`)** 1024-byte-multiple RX TRBs (`DBC_NET_RX_CHUNK_ORDER4` / `DBC_NET_RX_CHUNK_ORDER2`). Maintaining `1024 B` multiples preserves USB SuperSpeedPlus bulk short-packet termination semantics while reserving `XDP_PACKET_HEADROOM + 32` bytes and eliminating per-`1 KiB` VT-d DMA map/`clflush` calls. Frames up to `DBC_NET_RX_COPYBREAK = 1024 B` are copied out via `napi_alloc_skb()` so the backing `order-4` page recycles immediately; larger frames use `napi_build_skb()` + `skb_mark_for_recycle()`.
- **Adaptive `hrtimer` + NAPI Polling:** Rather than spinning hot at idle or sleeping for milliseconds under burst, `dbc_net_arm_timer()` pins a relative `hrtimer` (`HRTIMER_MODE_REL_PINNED`) starting at **`20 µs`** (`DBC_NET_POLL_MIN_US`) and backing off exponentially across **`20 µs → 100 µs → 500 µs → 1 ms`** (`DBC_NET_POLL_MAX_US`). New TX/RX activity pulls an armed `1 ms` deadline back in immediately (never mutating a running callback). Inside `dbc_net_napi_poll()`, the TRB drain loop polls the event-ring cycle bit with `dma_rmb()` and **zero MMIO reads**, updating `ERDP` once per poll batch (with netpoll `budget == 0` restricted strictly to SKB TX completions).
- **Host Driver (`usb_dbc_net.c`) Optimizations:** On the host side, coherent DMA URB rings (`URB_NO_TRANSFER_DMA_MAP`) pair with `NAPI` + `napi_gro_receive()`, optional scatter-gather TX URBs (`tx_sg`) mapping `skb` fragments directly without linear staging copies, and a cache-line-aligned lockless single-producer/single-consumer TX completion ring (`struct dbc_tx_spsc`, producer-owned `head` and consumer-owned `tail` with acquire/release ordering) decoupling URB completion softirqs from `tx_lock`. Both drivers expose L3 `ARPHRD_NONE` point-to-point `net_device` interfaces with default `MTU 16384` (target range `68–65500`, host range `576–65500`).

### 2.3 Wire Framing Evolution (`v3 → v4 → v5`) & Checksum Safety Contract

| Mode | `wire_mode` | Magic | Framing & Max Size | Integrity & Checksum Contract |
|---|---:|---|---|---|
| **v3** | `0` (default) | `0x5542` | `4 B` header (`0x55 0x42 <be16 len>`) + IP packet | Byte-stream compatible with legacy `/dev/ttyDBC0`; finished L4 checksums, `CHECKSUM_NONE` on RX. |
| **v4** | `1` | `0x5543` | `14 B` `dbc_net_v4_hdr` (`<be32 len>`, flags, reserved, `gso_size`, `csum_*`), one record per TD/URB | ZLP-terminated on `1024 B` multiples; `flags`/`rsv`/`gso`/`csum` forced `0` (fail-closed `dbc_net_v4_hdr_check()`), `CHECKSUM_NONE` on RX. |
| **v5** | `2` | `0x5544` | `16 B` `dbc_net_v5_sf_hdr` + `1..64` × 4-byte-aligned `12 B` `dbc_net_v5_sub_hdr` (`<= 65,536 B` target / `<= 63,488 B` host) | Superframe aggregation + TSO/TSO6; **CRC32C** (`v5_crc_mode=full\|hdr\|off`, `full` required for TSO). Non-GSO frames remain `CHECKSUM_NONE`; only CRC-verified TSO superframes call `skb_partial_csum_set()`. |

This design deliberately prevents a subtle silent-corruption class: receivers **never** stamp non-GSO packets `CHECKSUM_UNNECESSARY` merely because a link-layer CRC32C passed, because CRC32C protects USB link transport only — not host memory corruption prior to framing. Packet-aligned TX TDs (`tx_td_align=Y`) additionally prevent `1024 B` USB packets from spanning TRB boundaries.

### 2.4 Native XDP Cut-Through Forwarding vs. Conventional Ethernet

Conventional Ethernet switches forward packets in ASICs at line rate with no host CPU intervention. On a USB-C ring topology where each node has two point-to-point links (`dbc0`, `dbc1`), forwarding transit packets through the Linux `sk_buff` stack incurs allocation, GRO, routing, and `qdisc` overhead at every hop.

`xdp/xdp_usbc_transit.bpf.c` attaches a `BPF_MAP_TYPE_DEVMAP_HASH` native XDP forwarder [@hoiland2018xdp] directly inside the `xhci-dbgnet` / `usb_dbc_net` RX path (synthesizing a transient `ETH_P_IP` header for `ndo_bpf` / `ndo_xdp_xmit` parity across both drivers). For eligible transit IPv4 frames, it runs `bpf_fib_lookup()`, decrements TTL with an incremental **RFC 1624** [@rfc1624_csum] checksum update, and redirects straight to the peer `dbc%d` via `xdp_do_redirect()` with zero `sk_buff` allocation. Six fail-safe guards pass packets cleanly to the Linux stack (`XDP_PASS`):

1. Non-IPv4 frames (ARP, IPv6, LLDP).
2. IPv4 frames with IP options (`ihl != 5`) or fragmentation (`IP_MF | IP_OFF_MASK`).
3. OSPF and all multicast (`224.0.0.0/4`), broadcast (`255.255.255.255`), and `0.0.0.0`.
4. Loopback (`127.0.0.0/8`) and node-local interface IPs (`local_ips` hash map).
5. `TTL <= 1` (prevents forwarding loops and lets Linux emit ICMP Time Exceeded).
6. Unresolved FIB lookups, disallowed egress interfaces (`allowed_egress`), or hairpin same-ifindex redirects.

---

## 3. `boylenet-usbc-net` Physical Lab Results & Hardware Ceiling

All `boylenet-usbc-net` measurements below are published lab figures from `mcboyle/boylenet-usbc-net` (`docs/benchmarks.md`, `docs/HARDWARE_AND_CABLE_MATRIX.md`, `docs/v7-tuning.md`, commit `b12ab0f7d6eb9852b3695fa8c1e6555a23572c42`) collected on **Intel 800-Series (Arrow Lake) PCH xHCI (`8086:7f6e` rev 10)** connected through a **Dell DA310 dock hub** (`413c:c010` / `1d5c:5500` / `1d5c:5510`, `wHubDelay = 516 ns`, `bHubDecLat = 0.4 µs`). Because both ports assert `Rp` (`Rp ↔ Rp`) without PD DRP swap, a passive C-to-C cable fails to enumerate; routing through the DA310 (or USB-A-to-C) breaks the lockout reliably.

![boylenet-usbc-net physical lab progression](figures/fig1_usbc_progression_and_asymmetry.png)

*Figure 1: Published physical lab progression from `mcboyle/boylenet-usbc-net` (`docs/benchmarks.md`, commit `b12ab0f7d6eb`). Left: 1-hop `iperf3 -P 4` throughput across `usbfs` v3, Phase 1A (`usb_dbc_net` + v4), and v5 superframes + TSO; whiskers show published ranges (`n/r` = not reported). Right: `64 B` ping minimum RTT and host CPU comparison (note: median RTT is not recorded in either pinned repo).*

| Workload / Metric | Stock `ttyDBC0` / `usbfs` v3 | Phase 1A (`usb_dbc_net` + v4) | v5 Superframes + TSO (`wire_mode=2`) | Verified Notes |
|---|---:|---:|---:|---|
| 1-hop `H→T` (`iperf3 -P 4`) | `0.925 Gbps` (`925 Mbps`) | `2.03–2.06 Gbps` | **`2.223 Gbps`** | `+140%` vs baseline; `0` CRC / `0` trunc errors |
| 1-hop `T→H` (`iperf3 -P 4 -R`) | `2.80–3.33 Gbps` | `2.82–2.84 Gbps` | **`3.424 Gbps`** | `+54%` faster `T→H` than `H→T` on identical silicon |
| 1-hop `BIDIR` (`-P 4 --bidir`) | n/r | n/r | **`4.379 Gbps`** | `2.165` H→T + `2.214` T→H, `0` CRC errors |
| 4-hop ECMP forward (`-P 8 -w 16M`) | `2.329 Gbps` | **`3.29 Gbps` recv** (`3.47` send) | n/r | `fib_multipath_hash_policy=1` across 2 links, `0` retr |
| 1-hop min RTT (`64 B` ping) | `1.159 ms` | **`0.065 ms` (`65 µs`)** | n/r | `17.8×` lower min RTT (`0.083–0.087 ms` `992 B` ZLP control); *median RTT unrecorded* |
| Host CPU @ `~2.0 Gbps` | `~45%` (1 core) | **`1.65%` total** | P-core 5 `84.8%–97.4%` idle* | Coherent DMA URBs + NAPI GRO |
| 10-node super-ring (`OSPF+BFD`) | no BFD | **`28/28` OSPF Full & `28/28` BFD Up** | n/r | 10 USB-C `/30` links + 4 GbE chords, BFD `50 ms × 3` |

*\*Note on P-core 5 idle ranges across pinned upstream docs:* `docs/benchmarks.md` (and `README.md`) reports **`84.8%–97.4%` idle** in its summary table above, whereas `docs/v7-tuning.md` reports **`84.4%–99.1%` idle** for its `iperf3 -t 11 -P 4` `perf` cycle-sink sweep (raw `perf`/mpstat logs are unbundled upstream, `COULD NOT LOOK`).

### 3.1 Why It Stops at `3.424 Gbps` (Not `9.4 Gbps`): Hardwired `bMaxBurst = 0`

Why does a `10 Gbps` SuperSpeedPlus link peak at `3.424 Gbps` unidirectional and `4.379 Gbps` bidirectional? Direct register readout on Intel `8086:7f6e` rev 10 shows **`DCCTRL[23:16]` (`bMaxBurst`) is hardwired read-only `0x00`** per xHCI 1.2 §7.6.8.6 [@xhci_spec_1_2] (positive control on the *same* controller: `r8152` reports `bMaxBurst = 3`). Every bulk transaction is therefore forced into **`1 × 1024 B` stop-and-wait** across the DA310 hub, whose `wHubDelay = 516 ns` adds **`1.032 µs` RTT — `36.7%` of a `2.815 µs` cycle at `2.91 Gbps`**. Concurrent bulk traffic on the DA310's internal Realtek `0bda:8153` GbE NIC collapses H→T throughput by `-43.7%` mean / `-67.7%` median, so `udev/99-usbc-hub-no-lpm.rules` disables autosuspend/LPM and keeps bulk GbE off the shared hub.

At v5 line rate (`iperf3 -t 11 -P 4`), `perf` telemetry on P-core 5 (`IPC = 0.51–0.59`, `84.4%–99.1%` idle per `docs/v7-tuning.md`, vs `84.8%–97.4%` in the `docs/benchmarks.md` summary table above) identifies the remaining CPU sinks: `crc32c_x86_3way` (`18.66%` bidir), `xhci_update_erst_dequeue` (`20.14%` T→H / `13.44%` bidir), `xhci_ring_ep_doorbell` (`13.18%` H→T / `12.15%` bidir), `__pi_memcpy` (`15.77%` H→T / `8.79%` bidir), and target VT-d IOMMU maintenance (`clflush_cache_range`, `__map_range_leaf`). Patch `0004` adds opt-in `dbc_max_burst` (`0..15`, fail-closed clamped to RO `DCCTRL.MaxBurst` for non-Arrow-Lake silicon), and patch `0005` adds four default-`0` v7 knobs (`dbc_adaptive_coalesce`, `dbc_rx_zerocopy`, `dbc_tx_ring_depth`, per-CPU `u64_stats_sync` counters) that await a controlled 2-node hardware A/B sweep.

---

## 4. `boylenet-multipath` & `usbc_blest`: Starting With the `0.002 Gbps` Stall

Pairing an asymmetric USB-C link (`MTU 16384`, `3.4 Gbps` / `2.2 Gbps`, `0.052 ms` min RTT in multipath receipts) with a node's secondary Ethernet (`MTU 9000`, `1000Mb/s`, `0.110 ms` min RTT) under MPTCP (RFC 8684 [@rfc8684_mptcp]) using a Blocking Estimation-Based Scheduler (BLEST, following Ferlin et al. [@ferlin2016blest]) seems straightforward — until asymmetric RTT, MTU, BBR startup pacing spikes, and receive-window pressure collide.

### 4.1 The Preserved Immutable Negative Control (`0.002 Gbps` `CLOSE-WAIT` Stall)

In our initial physical active-active (`nobackup`) test (`receipts/physical_usbc_blest_active_active.json`, **immutable SHA-256 `852c52839d1f616f8c6cd1414202ab1f18abb305e093a71621229e2314c4a388`**), `usbc_blest` v1 worked in the fast `node-a → node-b` direction (`3.426 Gbps`, `0.4 MiB` Eth TX vs `632.3 MiB` for `default`), but **collapsed completely in the reverse `node-b → node-a` direction**:

- **Measured goodput:** **`0.002 Gbps` (`1.5 Mbps`)**, **`2.8 MiB`** reported `bulk_mib` over **`15.019 s`** (vs `6.001 s` / `3.098 Gbps` for `default`).
- **Per-path TX:** `tx_usbc_mib = 0.5 MiB`, `tx_eth_mib = 0.4 MiB` *(note: `bulk_mib = 2.8 MiB` exceeds `tx_usbc_mib + tx_eth_mib = 0.9 MiB` inside this frozen v1 receipt, preserved verbatim without alteration)*.
- **Socket state:** `CLOSE-WAIT` (`subflows:1 add_addr_signal:2 add_addr_accepted:1`).

Rather than deleting or overwriting that receipt, we froze it as an immutable negative control and preserved its original hardware header text (which mislabeled the Ethernet link `2.5GbE` / `MTU 1500` before `ethtool` confirmed **`1000Mb/s`, `Duplex: Full`, `MTU 9000`** on both nodes).

### 4.2 Root-Cause Separation: Core MPTCP Stall (Cause A) vs. Scheduler & ABI Defects (Cause B)

Systematic reproduction separated **one stall-causing kernel livelock (sufficient on its own to reproduce the `0.002 Gbps` stall)** from **a separate set of scheduler and ABI defects that affected aggregation, forward-progress guarantees, and policy/ABI correctness** (the bundled physical receipts do *not* show Cause B causing the `0.002 Gbps` stall — see §5.2):

#### Root Cause A — Ubuntu `7.0.0-48` Core MPTCP `backlog_list` Livelock (Sufficient Alone; Affects `default` Too)
Under `tcp_rmem[1] = 131072` with `wmem_default = rmem_default = 16 MiB`, bursting at `t = 0` before `MP_JOIN` + `MP_PRIO` finished settling filled `sk_rcvbuf` on Ethernet (`rcv_wnd = 0`) while USB-C still advertised `rcv_wnd = 43,592`. Inside Ubuntu `7.0.0-48`, `__mptcp_add_backlog()` appended duplicate `len = 20,836` retransmits **without a memory cap** (`Recv-Q` ballooned from `11.6 MB` to `909 MB` in `FIN-WAIT-2`), while `mptcp_can_spool_backlog()` refused to drain whenever `sk_rmem_alloc_get(sk) > sk->sk_rcvbuf`, permanently freezing `bytes_received = 44,620`.

Crucially, this reproduced **with the stock `default` scheduler + `backup` flag** under both `bbr` (`0.006 Gbps`) and `cubic` (`0.004 Gbps`), as well as `usbc_blest` (`0.004 Gbps`), and disappeared immediately under either `SO_RCVBUF = 4 MiB` (`3.371 Gbps`) or a `50 ms` initial settle delay (`3.292 Gbps`). *(Provenance note: `131072`, `16 MiB`, `11.6 MB → 909 MB`, `44,620`, `0.006`/`0.004`/`0.004`, `3.371`/`3.292`, and `a7ba9265ff` are recorded inside bundled `physical_usbc_blest_v2_fixed.json`; `rcv_wnd = 43,592`, `len = 20,836`, `FIN-WAIT-2`, and the `backup` reproduction label come from unbundled upstream triage notes.)* **Upstream status:** already fixed in `multipath-tcp/mptcp_net-next` [@mptcp_net_next_a7ba9265] (verified at `export` HEAD `a7ba9265ff`: `net/mptcp/protocol.c:773-780` caps `backlog_len` via `MPTCP_MIB_BACKLOGDROP`, and `2445-2455` removes the `sk_rmem_alloc_get > sk_rcvbuf` gate from `mptcp_can_spool_backlog()`).

#### Root Cause B — Six Scheduler Defects + Standalone BTF ABI Fix (`scheduler_defects_fixed[1..7]`)
Independently of the `SO_RCVBUF = 4 MiB` stall mitigation, auditing `scheduler/mptcp_usbc_blest.c` exposed **six algorithmic/implementation defects plus one standalone BTF/stub fix** (numbered 1–7 below to match `root_causes.scheduler_defects_fixed[]` in `receipts/physical_usbc_blest_v2_fixed.json` 1-to-1):

1. **Bounded forward-progress fallback chain:** Returning `-EINVAL` when `has_any_usbc` was true yet USB-C lacked send buffer room while Ethernet was writable violated bounded forward progress. *Fix:* enforce **`t1_ready_fast → t2_spill → any_ready_fallback → bkup_best`**. Whenever any usable active subflow has `sk_stream_memory_free(ssk) == true`, `get_send()` never returns `-EINVAL`.
2. **Zero-window probe exclusion scope:** Filtering `snd_wnd == 0` out of candidates would suppress MPTCP zero-window probes if a window-update ACK were lost. *Fix:* exclude `snd_wnd == 0` legs **only** from acting as the blocking BLEST `fast_ref` (keeping them eligible for zero-window probes).
3. **BBR startup pacing spikes:** BBR startup `2.89×` pacing spikes (`18–50 Gbps` on fresh `1 Gbps` legs) poisoned BLEST [@ferlin2016blest] head-of-line projections. *Fix:* compute effective rate from measured `tp->rate_delivered * mss / tp->rate_interval_us` (exact quotient/remainder decomposition with zero millisecond truncation), falling back to `avg_pacing_rate` EWMA, then capped `sk_pacing_rate <= 2.5 GB/s`, then `125 MB/s`.
4. **Unmeasured `srtt_us == 0` prior for short RPCs:** Freshly joined subflows with `srtt_us == 0` spuriously beat measured low-RTT paths. *Fix:* assign a `500 µs` one-way prior (`USBC_BLEST_UNKNOWN_ONE_WAY_US`) and rank short RPCs (`msk->bytes_sent < 64 KiB`) by queue-aware `est_us = one_way_us + drain_us`.
5. **`msk->snd_burst` batching, EWMA & wrap-safe window guard:** Leaving `msk->snd_burst <= 0` forced `__subflow_push_pending()` to stop after every `dfrag`, while naive window checks risked double-counting in-flight bytes or breaking across 64-bit DSN wraparound. *Fix:* `usbc_blest_commit_pick()` always writes `msk->snd_burst` (up to `65,400 B`, including `0` on closed windows) and updates overflow-safe `sf->avg_pacing_rate` EWMA; `usbc_blest_guard_ok()` uses wrap-safe `after64(wnd_end, snd_nxt)` and compares `wnd_end - snd_nxt` directly against `λ · rate_fast · T_slow + slow_mss`.
6. **Stale recovery, `request_bkup`, idle-first `get_retrans()`, & 4 runtime modes:** `get_send()` and `get_retrans()` must mirror `mptcp_subflow_active()` stale recovery (`stale_rcv_tstamp != tp->rcv_tstamp`), refresh `msk->timer_ival` (`max(tout, TCP_RTO_MIN)`), honor `sf->request_bkup`, and in `get_retrans()` skip busy queues (`!tcp_rtx_and_write_queues_empty(ssk)`), selecting idle non-backup legs first and idle backup legs only when `min_stale_count > 1`. Meanwhile, hardcoded USB-C dominance starved a faster `2.5G` Ethernet leg at **`2.187 Gbps`** (vs `4.538 Gbps`, **synthetic `netns` `inverted_asym_joined` — not physical hardware**). *Fix:* expose runtime module parameters (`0644`): `mode` (`0=agg`, `1=usbc_pref`, `2=low_lat`, `3=adaptive`), `rpc_thresh_bytes` (`65536`), `spill_cap_bytes` (`262144`), `usbc_min_mtu` (`16384`), `lambda_num` (`11`), `lambda_den` (`10`).
7. **Standalone BTF shadow-struct drift & `__mptcp_subflow_active()` stub:** Hardcoded offsets broke across same-release kernels with different `struct inet_connection_sock` sizes (`1424` vs `1440 B`, shifting `snd_nxt` from `1456` to `1472 B`). `scheduler/gen_btf_abi.py` (514 LOC) now dumps target `vmlinux` BTF via `bpftool -j btf dump`, generates `mptcp_usbc_blest_btf_abi.h` with corrected `7.0.0-48-boylenet-dbcnet-v6` offsets (`backup=101.3`, `tcp_sock=224`), and emits fail-closed compile-time `BUILD_BUG_ON()` checks. Additionally, `__mptcp_subflow_active()` was fixed so initial `MP_CAPABLE` subflows (`request_join == 0 && fully_established == 0`) are no longer falsely rejected.

### 4.3 Runtime Objective Modes & Patch `0003` Exports

| `mode` | Name | Scheduling Objective |
|---:|---|---|
| `0` | `agg` | Maximum aggregate throughput: capacity-proportional minimum `drain_us` across all active non-backup subflows (link-agnostic). |
| `1` | `usbc_pref` | **Default.** Short RPCs (`< 64 KiB`) pick lowest `est_us`; bulk aggregates USB-C (`dst_mtu >= usbc_min_mtu` or `mss_cache > 9000`) with `λ = 1.1×` BLEST guard; Ethernet spillover requires `sk_wmem_queued < 256 KiB` (burst clamped to remaining headroom, or `1 × MSS` under the explicit progress exception). |
| `2` | `low_lat` | Low tail latency: queue-penalized `RTT/2 + 2× drain_us` picker guarded by a strict `λ = 1.0×` BLEST check against any faster ready non-backup leg. |
| `3` | `adaptive` | Link-agnostic minimum `RTT/2 + drain_us` selection handling inverted asymmetry (`Eth > USB-C`) without assuming USB-C dominance. |

Because stock Ubuntu `7.0.0-48-generic` and upstream kernels compile `net/mptcp/` built-in without exporting scheduler registration hooks, patch `scheduler/patches/0003-mptcp-export-sched-ops-and-add-usbc-blest.patch` adds **`EXPORT_SYMBOL_GPL`** for exactly five symbols:

1. `mptcp_subflow_active` (`net/mptcp/protocol.c`) — added in PR #4 so tristate (`=m`) builds preserve `MPTCP_MIB_SUBFLOWRECOVER` accounting.
2. `mptcp_sched_find` (`net/mptcp/sched.c`).
3. `mptcp_register_scheduler` (`net/mptcp/sched.c`).
4. `mptcp_unregister_scheduler` (`net/mptcp/sched.c`).
5. `mptcp_subflow_set_scheduled` (`net/mptcp/sched.c`).

---

## 5. Verification: Behavioral C-Harness, Physical Recovery, and Synthetic `netns`

### 5.1 Userspace C-Harness (`S1..S10`) & BTF Fail-Closed Tests

`boylenet-multipath/tests/test_scheduler_behavior.py` compiles the *actual* `scheduler/mptcp_usbc_blest.c` translation unit under `gcc -O2 -Wall -Wextra -Werror` against minimal kernel shim headers (both standalone and in-tree paths) and verifies `gen_btf_abi.py` handles `1424`/`1440 B` struct variants, shifted bitfields, and fails closed on invalid layouts. For complete transparency, the test suite names its behavioral battery `S1..S10`; the explicit comment labels inside the C harness are:

- **`S1`:** Timeout refresh after ACK-all, stale-subflow exclusion, `-EINVAL` minimum `TCP_RTO_MIN`, and `jiffies` wraparound delta.
- **`S2`:** `get_retrans()` skips non-empty RTX/write queues, respects `stale_count` (`1` vs `2` to trigger backup), and prefers lowest-`est_us` idle primary.
- **`S4`:** Window accounting does not double-count in-flight bytes (exact boundary rejection at `40,960 B` demand on `40,960 B` free).
- **`S5` (+ `S5 extra`):** `low_lat` strict `λ = 1.0×` BLEST guard, zero-window fast-leg exclusion from `fast_ref`, `agg` & `adaptive` modes under inverted asymmetry, and `500 µs` unmeasured `srtt_us == 0` prior.
- **`S6`:** Ethernet spillover cap boundary at `cap - 1` (`snd_burst = 1`), `cap` (progress exception, `1 MSS = 1500 B`), and `cap + 1` (prefers second under-cap Ethernet leg).
- **`S7`:** 64-bit DSN rollover, wrapped `wnd_end == 0`, and stale `snd_burst = 65400` cleared to `0` on closed windows.
- **`S8`:** Overflow-exact `usbc_blest_mul_div_usec()` (zero ms truncation), `eff_rate` sub-ms overflow clamp to `USBC_BLEST_RATE_SANITY_CAP`, and negative `sk_wmem_queued` clamped to `0`.
- **`S9` (standalone):** Stale recovery (`rcv_tstamp` change clears `stale`) and `NULL` `tcp_sock` guard.
- **`S10`:** `usbc_blest_register()` preserves `-EEXIST` instead of collapsing to `-EINVAL`.

*(Note: there is no separate `S3` comment label in the source file at commit `9191eb05...`; `test_scheduler_behavior.py` skips directly from `S2` to `S4`.)*

### 5.2 Physical 2-Node Hardware Recovery (`24/24` Zero-Stall)

![Physical 2-node MPTCP stall and recovery](figures/fig2_physical_mptcp_stall_and_recovery.png)

*Figure 2: **PHYSICAL HARDWARE** receipts (`physical_usbc_blest_active_active.json`, SHA-256 `852c5283...`; `physical_usbc_blest_v2_fixed.json`, SHA-256 `d0a73531...`). Left: all 4 historical v1 and all 12 v2 active-active (`nobackup`) runs — including unfixed `usbc_blest_v1` at `SO_RCVBUF = 4 MiB` (`3.416` / `2.217 Gbps`, zero stall) — demonstrating that `SO_RCVBUF = 4 MiB` alone eliminated the `0.002 Gbps` stall while `v2_agg` unlocked active-active aggregation (`4.322` / `3.120 Gbps`). Right: subflow TX split across `default`, unfixed `usbc_blest_v1` (`0.18` / `0.19 MiB` Eth TX), `v2_agg`, and `v2_usbc_pref`.*

Table 2 reports **all 4 historical v1 active-active runs** from `receipts/physical_usbc_blest_active_active.json` and **all 12 v2 `nobackup` runs** (including unfixed `usbc_blest_v1` at `SO_RCVBUF = 4 MiB`) from `receipts/physical_usbc_blest_v2_fixed.json` (`5.0 s` bulk + `100 × 4 KiB` RPCs). Both client-side retransmit counters are reported separately (`cli_nstat_delta.MPTcpExtMPTCPRetrans` and `cli_nstat_delta.TcpRetransSegs`; absent key in `nstat` delta = `0`):

| Epoch & Mode | Direction | Config | Bulk (Gbps) | USB-C TX (MiB) | Eth TX (MiB) | RPC p50 / p95 / p99 (ms) | MPTCP Retr. | TCP Retr. (cli) | Sender CPU (%) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| v1 (`16 MiB` rmem) | `node-a → node-b` | `default` | `4.290` | `2444.2` | `632.3` | `0.320 / 0.475 / 0.527` | n/r | n/r | n/r |
| v1 (`16 MiB` rmem) | `node-a → node-b` | `usbc_blest` | `3.426` | `2450.3` | `0.4` | `0.446 / 0.968 / 1.502` | n/r | n/r | n/r |
| v1 (`16 MiB` rmem) | `node-b → node-a` | `default` | `3.098` | `1583.2` | `640.9` | `0.927 / 1.208 / 1.253` | n/r | n/r | n/r |
| **v1 (neg. control)** | **`node-b → node-a`** | **`usbc_blest`** | **`0.002`** | **`0.5`** | **`0.4`** | `0.620 / 1.666 / 2.204` | n/r | n/r | n/r |
| v2 (`4 MiB` rcvbuf) | `node-a → node-b` | `default` | `4.314` | `2047.19` | `533.70` | `0.234 / 0.357 / 0.590` | `0` | `1` | `1.81` |
| v2 (`4 MiB` rcvbuf) | `node-b → node-a` | `default` | `3.100` | `1319.82` | `536.81` | `0.254 / 0.350 / 1.451` | `0` | `2` | `1.31` |
| v2 (`4 MiB` rcvbuf) | `node-a → node-b` | `usbc_blest_v1` | `3.416` | `2040.94` | `0.18` | `0.253 / 0.372 / 0.526` | `0` | `0` | `1.80` |
| v2 (`4 MiB` rcvbuf) | `node-b → node-a` | `usbc_blest_v1` | `2.217` | `1323.90` | `0.19` | `0.253 / 0.373 / 0.882` | `0` | `0` | `0.86` |
| **v2 (`4 MiB` rcvbuf)** | **`node-a → node-b`** | **`v2_agg`** | **`4.322`** | **`2048.92`** | **`537.03`** | `0.253 / 0.380 / 0.500` | **`0`** | **`2`** | **`1.98`** |
| **v2 (`4 MiB` rcvbuf)** | **`node-b → node-a`** | **`v2_agg`** | **`3.120`** | **`1322.23`** | **`546.01`** | `0.256 / 0.368 / 1.367` | **`0`** | **`1`** | **`0.96`** |
| v2 (`4 MiB` rcvbuf) | `node-a → node-b` | `v2_usbc_pref` | `3.437` | `2052.28` | **`0.40`** | `0.253 / 0.370 / 0.559` | `0` | `0` | `1.47` |
| v2 (`4 MiB` rcvbuf) | `node-b → node-a` | `v2_usbc_pref` | `2.216` | `1323.25` | **`0.65`** | `0.258 / 0.419 / 0.940` | `0` | `0` | `1.17` |
| v2 (`4 MiB` rcvbuf) | `node-a → node-b` | `v2_low_lat` | `4.312` | `2045.89` | `534.67` | `0.254 / 0.380 / 0.549` | `0` | `1` | `1.99` |
| v2 (`4 MiB` rcvbuf) | `node-b → node-a` | `v2_low_lat` | `3.066` | `1313.53` | `522.20` | `0.253 / 0.356 / 1.098` | `4` | `0`* | `1.42` |
| v2 (`4 MiB` rcvbuf) | `node-a → node-b` | `v2_adaptive` | `4.310` | `2045.18` | `534.08` | `0.253 / 0.353 / 0.571` | `0` | `1` | `1.89` |
| v2 (`4 MiB` rcvbuf) | `node-b → node-a` | `v2_adaptive` | `3.118` | `1321.93` | `544.88` | `0.254 / 0.389 / 1.206` | `0` | `2` | `1.20` |

*\*Counter definitions & server-side note:* `MPTCP Retr.` = `cli_nstat_delta.MPTcpExtMPTCPRetrans`; `TCP Retr. (cli)` = `cli_nstat_delta.TcpRetransSegs`. For `v2_low_lat` `node-b → node-a`, `srv_nstat_delta.TcpRetransSegs = 2` (all other 11 v2 `nobackup` rows have `srv_nstat_delta.TcpRetransSegs = 0`).

**Causal attribution & remaining 12 `backup`-flag runs:** Including unfixed `usbc_blest_v1` at `SO_RCVBUF = 4 MiB` clarifies what fixed what: **`SO_RCVBUF = 4 MiB` alone** eliminated the `0.002 Gbps` `CLOSE-WAIT` stall across all `24/24` v2 runs — unfixed `usbc_blest_v1` ran stall-free in all 4 of its runs (2 `nobackup` + 2 `backup`; 8 total unfixed runs when combining 4 `default` + 4 `usbc_blest_v1`; `3.416 Gbps` `node-a → node-b`, `0.18 MiB` Eth TX; `2.217 Gbps` `node-b → node-a`, `0.19 MiB` Eth TX in `nobackup`). The **v2 scheduler fixes** delivered the additional active-active aggregation (`v2_agg`: **`+26.5%`** `node-a → node-b`, `4.322` vs `3.416 Gbps`, comprising `~3.44 Gbps` USB-C TX + `~0.90 Gbps` Ethernet TX over `5.0 s`; **`+40.7%`** `node-b → node-a`, `3.120` vs `2.217 Gbps`), runtime policy separation (`agg`/`low_lat`/`adaptive` aggregating Ethernet vs `usbc_pref` isolating it), and bounded-progress guarantees. In the remaining 12 physical `backup`-flag runs (all in `receipts/physical_usbc_blest_v2_fixed.json`), every configuration hit zero stalls (`3.416–3.437 Gbps` `node-a → node-b`, `2.216–2.366 Gbps` `node-b → node-a`, `0` `MPTcpExtMPTCPRetrans` and `0` `TcpRetransSegs` on client). One honest anomaly deserves mention: in `backup` `node-b → node-a`, `v2_adaptive` spilled **`91.38 MiB`** onto Ethernet during initial `MP_PRIO` settle (`2.366 Gbps`), whereas all other backup runs stayed **`<= 0.57 MiB`**. Also note that `v2_usbc_pref` intentionally trades aggregate Ethernet bandwidth for near-zero Ethernet TX (`0.40–0.65 MiB`, **`825.9–1,334.3×` less** than same-direction `default` in v2 `nobackup`: `536.81 / 0.65 = 825.9×` `b→a`, `533.70 / 0.40 = 1,334.3×` `a→b`; and `~1,581×` less in v1 `node-a → node-b`, `632.3 / 0.4`); throughput parity with `default` belongs to `v2_agg` and `v2_adaptive`.

### 5.3 Synthetic Isolated `netns` Emulation (`sch_tbf` + `sch_netem`)

Because our physical Ethernet links are `1000Mb/s`, we evaluated inverted asymmetry (`2.5G Eth > 2.2G USB-C`), 3-path aggregation, and mid-flow link flapping in isolated Linux network namespaces with `sch_tbf` (`burst 2mbit`) + `sch_netem` (**not physical hardware**).

![Synthetic netns inverted asymmetry and 3-path results](figures/fig3_netns_inverted_and_3path_modes.png)

*Figure 3: **SYNTHETIC EMULATION (`netns` + `sch_tbf` + `sch_netem`)** from `receipts/netns_inverted_and_4modes_receipt.json` (SHA-256 `941d4f96...`). Left: `inverted_asym_joined` (`2.5G Eth > 2.2G USB-C`, `MPTcpExtMPJoinAckRx = 3`). Right: `mixed_3path_sym_delay` (`3.4G + 1.0G + 3.4G`, `MPTcpExtMPJoinAckRx = 4`). `v2_agg`, `v2_low_lat`, and `v2_adaptive` eliminate the v1 inverted-asymmetry starvation (`2.187 → 4.537–4.539 Gbps`).*

- **`inverted_asym_joined` (`2.5G Eth > 2.2G USB-C`, `MPTcpExtMPJoinAckRx = 3`):** `usbc_blest_v1` starved the faster `2.5G` Ethernet leg at `2.187 Gbps` (`0.10 MiB` Eth TX). `v2_agg` (`4.538 Gbps`), `v2_low_lat` (`4.539 Gbps`), and `v2_adaptive` (`4.537 Gbps`) matched `default` (`4.538 Gbps`, `1124.42–1124.56 MiB` Eth TX, `MPTcpExtMPTCPRetrans = 0` and `TcpRetransSegs = 0` across all 6 configs). `v2_usbc_pref` intentionally held Eth TX to `0.13 MiB` (`2.189 Gbps`).
- **`mixed_3path_sym_delay` (`3.4G + 1.0G + 3.4G = 7.8G` cap, `MPTcpExtMPJoinAckRx = 4`):** `v2_adaptive` reached **`7.700 Gbps`** (`MPTcpExtMPTCPRetrans = 0`, `TcpRetransSegs = 0`) and `v2_agg` reached **`7.695 Gbps`** (`0` / `0`) vs `default` `7.671 Gbps` (`MPTcpExtMPTCPRetrans = 0`, `TcpRetransSegs = 1`) and `v1` `6.293 Gbps` (`MPTcpExtMPTCPRetrans = 1`, `TcpRetransSegs = 0`); `v2_usbc_pref` rose from `6.293` to `6.758 Gbps` while keeping Eth TX at `0.13 MiB`.
- **Official `netns_asym_bench.py --execute` (`receipts/netns_asym_v2_receipt.json`, SHA-256 `38d80def...`):** In `asym`, `usbc_blest` v1 spilled `28,345,064 B` (`eth_bytes_sent`; `eth_bytes_acked = 28,345,065 B`) onto Ethernet (`results[].retransmits = 55`, `3213.55 Mbps`); `usbc_blest_v2` (`mode=1 usbc_pref`) achieved **`3184.74 Mbps`** with **`0 B` Ethernet TX** and `results[].retransmits = 2` (matching `default` `3178.67 Mbps`, `0 B` Eth TX, `results[].retransmits = 1`). Across `flap` (`3173.79 Mbps`) and `mixed-eth-usbc` (`3181.54 Mbps`), `v2` matched `default` cleanly. *(Unlike Table 2's `nstat` deltas, `netns_asym_v2_receipt.json` reports TCP/iperf-level `results[].retransmits` only.)*
- **Extended `netns` runs:** In `extended_suite_runs` *(synthetic `netns` — distinct from Table 2's physical hardware `4.322 Gbps` headline)*, `asym_fwd` hit `4.322 Gbps` (`v2_agg`, `v2_low_lat`) vs `default` `4.311 Gbps`, `flap_recovery` improved from `default` `4.131 Gbps` / `v1` `3.469 Gbps` to `4.304–4.313 Gbps` across all four v2 modes, and `tight_rcvbuf_guard` kept `v2_usbc_pref` at `3.379 Gbps` with `0.00 MiB` Eth TX (vs `default` `3.167 Gbps` / `207.72 MiB` Eth TX). **Disclosure:** early unswapped `asym_rev` / `inverted_asym` entries in `extended_suite_runs` recorded `MPTcpExtMPJoinAckRx = 0` and are explicitly retained verbatim for auditability, superseded by `joined_mp_join_verified_runs`.

---

## 6. Explicit Limitations & Kernel RFC Readiness Criteria

### 6.1 Measured Limitations

| Limitation | Scope & Evidence |
|---|---|
| **Arrow Lake `bMaxBurst = 0` RO ceiling** | `8086:7f6e` rev 10 prevents USB 3.2 bursts `> 1 × 1024 B`; DA310 `wHubDelay = 516 ns` consumes `36.7%` of a `2.815 µs` cycle. Direct `10G` USB-A-to-C cables and non-Intel xHCI controllers are **unverified**. |
| **No raw JSON logs in `boylenet-usbc-net`** | Published numbers come from `README.md` / `docs/benchmarks.md` (`b12ab0f7...`). Median RTT from the ping sweep is **not recorded (`COULD NOT LOOK`)**; only `65 µs` min RTT (`64 B`) and `0.083–0.087 ms` (`992 B` ZLP) are verified. |
| **v7 knobs unbenchmarked on hardware** | Patch `0005` (`dbc_adaptive_coalesce`, `dbc_rx_zerocopy`, `dbc_tx_ring_depth`, per-CPU stats) is compile- and unit-test-verified only; default `0`. |
| **Physical secondary link is `1000Mb/s`, not `2.5GbE`** | Corrected via `ethtool`; true `Eth > USB-C` asymmetry exists only in synthetic `netns` receipts. |
| **Short 5–6 s physical MPTCP windows & `n = 1` per cell** | No multi-hour thermal/soak receipt or multi-trial confidence intervals are committed yet for `usbc_blest` (`benchmarks/soak_24h.sh` exists for `boylenet-usbc-net`). |
| **Ubuntu `7.0.0-48` core MPTCP livelock** | Physical v2 runs used `SO_RCVBUF = 4 MiB` to avoid the unpatched distribution `backlog_list` livelock (fixed upstream in `mptcp_net-next` `a7ba9265ff`). |
| **Stock kernels cannot load `usbc_blest.ko`** | Requires kernel patch `0003` exporting 5 `EXPORT_SYMBOL_GPL` hooks (or BPF `struct_ops`). |
| **`v2_adaptive` `MP_PRIO` settle spillover** | Spilled `91.38 MiB` onto Ethernet in `backup` `node-b → node-a` during initial `MP_PRIO` convergence. |

### 6.2 Kernel RFC & Upstreaming Readiness Matrix

Per `boylenet-usbc-net/docs/NETDEV_RFC_CHECKLIST.md` and `boylenet-multipath/docs/MPTCP_NET_NEXT_UPSTREAM_PLAN.md`:

- **`linux-usb` / `usb-next` (Greg Kroah-Hartman, Mathias Nyman):**
  1. Split Bugzilla #222348 (`0001` `dbc_inc_deq`) as a standalone regression fix with `Fixes: 7ee645963075 ("usb: xhci: remove legacy 'num_trbs_free' tracking")` and a `Cc: stable` tag for `vger.kernel.org`.
  2. Separate multi-segment ring expansion, `ERSTBA`/halt DMAR fix, and `dbc_mode` sysfs toggle into atomic `< 200`-line patches.
  3. Complete `scripts/checkpatch.pl --strict --codespell`, `make C=1 W=1` (`sparse`), `CONFIG_PROVE_LOCKING` (`lockdep`), `CONFIG_KASAN` + `SLUB_DEBUG` over a 24 h soak, `CONFIG_KCSAN` on `dbc_tx_spsc`, and `syzkaller`/`libFuzzer` fuzzing of v4/v5 decoders.
- **`netdev` / `net-next` (David S. Miller, Jakub Kicinski, Eric Dumazet, Paolo Abeni):**
  1. Rename vendor-specific sysfs group `boylenet7/` to a neutral ABI (`dbc_tuning/` or `ethtool`/netlink) and freeze `ethtool -S` ordering.
  2. Add `Documentation/ABI/testing/sysfs-class-net-usb-dbc`, `Documentation/networking/xhci-dbgnet.rst`, and `selftests/drivers/net/usb_dbc/`.
  3. Eliminate `#ifdef XHCI_DBGNET_STANDALONE` shadow structs in favor of direct in-tree headers and DCO `Signed-off-by:` trailers.
- **`mptcp_net-next` (`mptcp` mailing list on `lists.linux.dev`):**
  1. **Preferred Track A:** Port `usbc_blest` to **BPF `struct_ops`** (`SEC("struct_ops/mptcp_sched_ops")`), avoiding all five `EXPORT_SYMBOL_GPL` churn points (`mptcp_subflow_active`, `mptcp_sched_find`, `mptcp_register_scheduler`, `mptcp_unregister_scheduler`, `mptcp_subflow_set_scheduled`).
  2. **Alternative Track B:** Rebase patch `0003` onto `mptcp_net-next` `a7ba9265ff+`, drop `MPTCP_USBC_BLEST_STANDALONE` and `BUILD_BUG_ON` Ubuntu offsets, replace module parameters if reviewers prefer netlink/BPF per-socket policy, pass `checkpatch.pl --strict`, `sparse`, `KASAN`, `KCSAN`, and contribute `tools/testing/selftests/net/mptcp/mptcp_usbc_blest.sh` covering all 7 test cases (short-RPC steering, asymmetric aggregation, inverted asymmetry, tight-`rcvbuf` BLEST guard, zero-window probe liveness, link-flap retransmit, non-USB-C fallback).
- **`FRRouting/frr` Topotests:** Contribute `ospf_bfd_fast_spf_asymmetric_ring`, `ospf_unnumbered_ptp_json_schema`, and `ospf_chord_cost_floor_guard` regression tests.

---

## 7. Reproducibility, Receipt Provenance & Integrity Verification

All five MPTCP JSON receipts are copied verbatim under `receipts/` and verified by `SHA256SUMS` (covering all 23 tracked deliverables except `SHA256SUMS` itself), `receipts/MANIFEST.json`, and `tests/test_pub02_consistency.py` [@boyle_pub02_usbc_multipath_2026]:

| File | Environment | SHA-256 |
|---|---|---|
| `receipts/physical_usbc_blest_active_active.json` | Physical (immutable v1 neg. control) | `852c52839d1f616f8c6cd1414202ab1f18abb305e093a71621229e2314c4a388` |
| `receipts/physical_usbc_blest_backup.json` | Physical (historical v1 backup) | `2c3f9771ed4cdd6dbfe36b86e8efbbec053ae9b488a3d419ef284f0af4c747b5` |
| `receipts/physical_usbc_blest_v2_fixed.json` | Physical (`24/24` zero-stall v2) | `d0a735314fd5f8b78afc5eae5a74e9c7553b321ed36de249fc0f2cddacd47c19` |
| `receipts/netns_asym_v2_receipt.json` | Synthetic `netns` (`tbf` + `netem`) | `38d80def574f430ff99c20aed489467320a508f5bb7219e7c81476f75cd011bd` |
| `receipts/netns_inverted_and_4modes_receipt.json` | Synthetic `netns` (18 joined + 36 ext.) | `941d4f963ac206a10604d42b4e3d6c20f695b560e820dc149602f5f6cf9427b0` |

```bash
# Regenerate all SVG + PNG figures directly from frozen receipts
python3 scripts/generate_figures.py

# Verify checksums, metadata, receipt-vs-prose consistency, and OPSEC hygiene
sha256sum -c SHA256SUMS
pytest -v
ruff check .
```

**AI-Assisted Drafting & Verification Disclosure:** This staged draft (`v1.0.0`), its figure-generation script, citation metadata, and consistency tests were prepared with AI engineering assistance strictly from read-only copies of `mcboyle/boylenet-usbc-net` (`b12ab0f7d6eb9852b3695fa8c1e6555a23572c42`) and `mcboyle/boylenet-multipath` (`9191eb05ee91747ef1234a475f3efaf2a2afd009`). No GPU, SSH, or live network probes were executed while assembling this publication bundle. **Verification scope of `tests/test_pub02_consistency.py`:** the suite programmatically cross-checks **every cell of Table 2 (all 4 v1 + all 12 v2 `nobackup` runs, including `usbc_blest_v1`, RPC p50/p95/p99, both `MPTcpExtMPTCPRetrans` and `TcpRetransSegs`, and sender CPU %), per-config run counts (`4` per config × `6` configs = `24`), backup-run ranges, bundled Root Cause A fields, receipt-derived ratios (`825.9–1,334.3×`, `1,581×`, `+26.5%`, `+40.7%`), and joined + referenced extended `netns` metrics** against the five bundled JSON receipts under `receipts/`, plus a local CFF 1.2.0 subset schema check, all 10 BibTeX citations, exact `SHA256SUMS` coverage, and `boylenet-bench opsec-check` (when available, alongside the always-on embedded regex OPSEC gate covering `.svg` files). Figures and derived ratios sourced solely from unbundled upstream documentation (`boylenet-usbc-net` `docs/benchmarks.md` / `docs/v7-tuning.md` — including `+140%`, `+54%`, `17.8×`, and `36.7%` — and unbundled Root Cause A triage notes such as `rcv_wnd = 43,592`, `len = 20,836`, `FIN-WAIT-2`) are checked for internal text presence and arithmetic consistency only (`COULD NOT LOOK` against raw upstream logs inside this bundle).

---

## References

- **`[@boylenet_usbc_net_2026]`** M. Boyle, *boylenet-usbc-net: High-Throughput Linux Kernel L3 Networking over USB-C / xHCI Debug Capability (`xhci_dbc`)*, Boylenet Labs, Dec. 2026. Commit `b12ab0f7d6eb9852b3695fa8c1e6555a23572c42` (`GPL-2.0-only`; `crc32c_ring_bench.c` is `MIT`). <https://github.com/mcboyle/boylenet-usbc-net>
- **`[@boylenet_multipath_2026]`** M. Boyle, *boylenet-multipath: Asymmetric USB-C + Ethernet MPTCP Scheduler (`usbc_blest`), eBPF Upgrader, and FRR OSPF+BFD Templates*, Boylenet Labs, Dec. 2026. Commit `9191eb05ee91747ef1234a475f3efaf2a2afd009` (`GPL-2.0-only`). <https://github.com/mcboyle/boylenet-multipath>
- **`[@boyle_pub02_usbc_multipath_2026]`** M. Boyle, *4.4 Gbps Bidirectional Over a Debug Port: In-Kernel USB-C `xhci_dbc` Networking, Heterogeneous MPTCP Scheduling (4.322 Gbps Combined), and a 0.002 Gbps Stall Investigation*, Technical Report (version `1.0.0`, local staged draft), Boylenet Labs, Dec. 2026.
- **`[@linux_bugzilla_222348]`** M. Boyle, *Linux Kernel Bugzilla #222348: `xhci_dbc` Permanent "failed to queue trbs" Wedge After 254 TRBs (Commit `7ee645963075`)*, Kernel.org Bugzilla, 2026. <https://bugzilla.kernel.org/show_bug.cgi?id=222348>
- **`[@xhci_spec_1_2]`** Intel Corporation, *eXtensible Host Controller Interface for Universal Serial Bus (xHCI), Revision 1.2 (Section 7.6.8.6: Debug Capability Control Register `DCCTRL`)*, 2019.
- **`[@rfc8684_mptcp]`** A. Ford, C. Raiciu, M. Handley, O. Bonaventure, and C. Paasch, *TCP Extensions for Multipath Operation with Multiple Addresses*, IETF RFC 8684, 2020. <https://www.rfc-editor.org/rfc/rfc8684>
- **`[@ferlin2016blest]`** S. Ferlin, Ö. Alay, O. Mehani, and R. Boreli, *BLEST: Blocking Estimation-Based MPTCP Scheduler for Heterogeneous Networks*, in *IFIP Networking Conference (IFIP Networking) and Workshops*, pp. 431–439, 2016.
- **`[@rfc1624_csum]`** A. Rijsinghani, *Computation of the Internet Checksum via Incremental Update*, IETF RFC 1624, 1994. <https://www.rfc-editor.org/rfc/rfc1624>
- **`[@mptcp_net_next_a7ba9265]`** MPTCP Upstream Contributors, *`multipath-tcp/mptcp_net-next` (`export` HEAD `a7ba9265ff`: `net/mptcp/protocol.c` lines 773–780 and 2445–2455 backlog cap and spool gate fix)*. <https://github.com/multipath-tcp/mptcp_net-next>
- **`[@hoiland2018xdp]`** T. Høiland-Jørgensen, J. D. Brouer, D. Borkmann, J. Fastabend, T. Herbert, D. Ahern, and D. Miller, *The eXpress Data Path: Fast Programmable Packet Processing in the Operating System Kernel*, in *Proceedings of the 14th International Conference on Emerging Networking EXperiments and Technologies (CoNEXT)*, pp. 54–66, 2018.
