"""Plot and summarise the ACORN SIFT1M reproduction.

Reads  results/search.csv, results/build.csv, results/meta.json
Writes figures/*.png and results/summary.md

Usage:  python scripts/analyze.py [results_dir] [figures_dir]
"""
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.image as mpimg
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
RES = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results"
FIG = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "figures"
FIG.mkdir(exist_ok=True)

# ---------------------------------------------------------------- paper numbers
# ACORN paper (Patel et al., SIGMOD 2024), arXiv 2403.04871: Table 3, 4, 5 (SIFT1M column)
PAPER_NDIS_08 = {"Oracle partition": 398.0, "ACORN-gamma": 611.0, "ACORN-1": 999.6, "HNSW post-filter": 1837.8}
PAPER_BUILD_S = {"HNSW": 11.3, "ACORN-gamma": 148.9, "ACORN-1": 8.6}
PAPER_SIZE_GB = {"Flat (raw vectors)": 0.51, "HNSW": 0.75, "ACORN-gamma": 0.98, "ACORN-1": 0.93}

# ---------------------------------------------------------------- style (dataviz reference palette, light)
INK, INK2, MUTED, GRID, AXIS, SURF = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"
STYLE = {  # colour follows the method, fixed order; oracle is a grey reference line as in the paper
    "ACORN-gamma": dict(color="#2a78d6", marker="o", ls="-", label="ACORN-γ"),
    "ACORN-1": dict(color="#eb6834", marker="s", ls="-", label="ACORN-1"),
    "HNSW post-filter": dict(color="#1baf7a", marker="^", ls="-", label="HNSW post-filter"),
    "Pre-filter": dict(color="#eda100", marker="P", ls="", label="Pre-filter"),
    "Oracle partition": dict(color=INK2, marker="", ls="--", label="Oracle partition"),
}
SERIES_ORDER = ["Oracle partition", "ACORN-gamma", "ACORN-1", "HNSW post-filter", "Pre-filter"]
NICE = {k: v["label"] for k, v in STYLE.items()} | {"HNSW": "HNSW", "Flat (raw vectors)": "Raw vectors"}
OURS_C, PAPER_C = "#2a78d6", "#eb6834"

plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans", "sans-serif"], "font.size": 10,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.facecolor": SURF, "figure.facecolor": SURF, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "axes.titlecolor": INK, "axes.titlesize": 11, "axes.titleweight": "bold",
})


# ---------------------------------------------------------------- load
def load_search():
    rows = defaultdict(list)  # (method, threads) -> [(efs, recall, qps, ndis)]
    with open(RES / "search.csv") as f:
        for r in csv.DictReader(f):
            rows[(r["method"], int(r["threads"]))].append(
                (int(r["efs"]), float(r["recall"]), float(r["qps_mean"]), float(r["ndis_per_query"])))
    for v in rows.values():
        v.sort()
    return rows


def load_build():
    out = {}
    with open(RES / "build.csv") as f:
        for r in csv.DictReader(f):
            out[r["method"]] = (float(r["build_seconds"]), int(r["total_bytes"]) / 1e9, int(r["build_threads"]))
    return out


S, B = load_search(), load_build()
META = json.loads((RES / "meta.json").read_text())
THREADS = sorted({t for _, t in S})


# ---------------------------------------------------------------- interpolation helpers
def at_recall(pts, target, field):
    """Interpolate `field` ('ndis' linear, 'qps' log) at the first point the curve reaches `target` recall.
    Returns (value, flag) where flag is '' (interpolated), '<=' (already above target at smallest efs),
    or None if the curve never reaches the target."""
    idx = {"qps": 2, "ndis": 3}[field]
    for i, p in enumerate(pts):
        if p[1] >= target:
            if i == 0:
                return p[idx], "<=" if field == "ndis" else ">="
            a, b = pts[i - 1], p
            t = (target - a[1]) / (b[1] - a[1]) if b[1] != a[1] else 1.0
            if field == "qps":
                return math.exp(math.log(a[idx]) + t * (math.log(b[idx]) - math.log(a[idx]))), ""
            return a[idx] + t * (b[idx] - a[idx]), ""
    return None, None


def fmt(v, flag="", nd=0):
    if v is None:
        return "not reached"
    s = f"{v:,.{nd}f}"
    return f"{flag} {s}".strip() if flag else s


# ---------------------------------------------------------------- Figure: recall vs QPS (Fig. 7a)
def recall_qps_panel(ax, T, title):
    for m in SERIES_ORDER:
        pts = S.get((m, T))
        if not pts:
            continue
        st = STYLE[m]
        q = [p[2] for p in pts]
        r = [p[1] for p in pts]
        if m == "Pre-filter":
            ax.plot(q, r, ls="", marker=st["marker"], ms=11, color=st["color"], mec=INK2, mew=0.8,
                    label=st["label"], zorder=5)
            ax.annotate(st["label"], (q[0], r[0]), xytext=(0, -16), textcoords="offset points",
                        ha="center", fontsize=8.5, color=INK2)
            continue
        ax.plot(q, r, ls=st["ls"], lw=2, color=st["color"], marker=st["marker"] or None, ms=4.5,
                mec=SURF, mew=0.8, label=st["label"], zorder=3)
    ax.set_xscale("log")
    ax.set_ylim(0.7, 1.005)
    ax.set_xlabel("QPS (log scale)")
    ax.set_ylabel("Recall@10")
    ax.set_title(title, loc="left")


def fig_recall_qps():
    n = len(THREADS)
    fig, axes = plt.subplots(1, n, figsize=(6.0 * n, 4.4), squeeze=False)
    for ax, T in zip(axes[0], sorted(THREADS, reverse=True)):
        recall_qps_panel(ax, T, f"SIFT1M, 12 labels — {T} search thread{'s' if T > 1 else ''}")
    h, lab = axes[0][0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("Recall@10 vs QPS (reproduction of ACORN Fig. 7a) — up and to the right is better",
                 x=0.01, ha="left", color=INK, fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0.07, 1, 0.97))
    fig.savefig(FIG / "fig7a_recall_vs_qps_sift1m.png", dpi=180)
    plt.close(fig)


def fig_side_by_side():
    paper_png = FIG / "paper_fig7a_sift1m.png"
    if not paper_png.exists():
        return
    T = max(THREADS)
    fig, (a0, a1) = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw=dict(width_ratios=[1, 1.05]))
    a0.imshow(mpimg.imread(paper_png))
    a0.axis("off")
    a0.set_title("Paper (Fig. 7a, AWS 96 vCPU)", loc="left")
    recall_qps_panel(a1, T, f"This reproduction ({T} threads, Ryzen 7 7840HS)")
    a1.legend(loc="lower left", fontsize=8.5)
    fig.text(0.01, 0.01, "Paper legend: blue = ACORN-γ, light blue = ACORN-1, grey dashed = oracle partition, "
             "orange line = HNSW post-filter, orange cross = pre-filter; other curves are NHQ, Filtered-DiskANN, Milvus "
             "(not reproduced).", fontsize=7.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(FIG / "fig7a_side_by_side_paper_vs_ours.png", dpi=180)
    plt.close(fig)


# ---------------------------------------------------------------- Figure: distance computations (Table 3)
def grouped_bars(ax, cats, ours, paper, fmt_v, ylabel, title):
    x = range(len(cats))
    w = 0.38
    for off, vals, c, lab in ((-w / 2 - 0.01, ours, OURS_C, "This reproduction"),
                              (w / 2 + 0.01, paper, PAPER_C, "Paper")):
        xs = [i + off for i in x]
        hv = [v if v is not None else 0 for v in vals]
        bars = ax.bar(xs, hv, width=w, color=c, label=lab, zorder=3, edgecolor=SURF, linewidth=1)
        for b_, v in zip(bars, vals):
            ax.annotate("n/a" if v is None else fmt_v(v), (b_.get_x() + b_.get_width() / 2, b_.get_height()),
                        xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8, color=INK2)
    ax.set_xticks(list(x))
    ax.set_xticklabels([NICE.get(c, c) for c in cats])
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left", fontsize=8.5)


def ndis_at_08():
    T = min(THREADS)
    out = {}
    for m in PAPER_NDIS_08:
        v, flag = at_recall(S.get((m, T), []), 0.8, "ndis")
        out[m] = (v, flag)
    return out


def fig_ndis():
    nd = ndis_at_08()
    cats = list(PAPER_NDIS_08)
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    grouped_bars(ax, cats, [nd[c][0] for c in cats], [PAPER_NDIS_08[c] for c in cats],
                 lambda v: f"{v:,.0f}", "Distance computations per query",
                 "Distance computations to reach Recall@10 = 0.8 (ACORN Table 3) — lower is better")
    bounded = [NICE[c] for c in cats if nd[c][1] == "<="]
    if bounded:
        fig.text(0.01, 0.01, f"{', '.join(bounded)}: upper bound — already above 0.8 recall at the smallest "
                 "search width (efs = 10 = k), so the true value is at most the bar shown.", fontsize=7.5, color=MUTED)
        fig.tight_layout(rect=(0, 0.04, 1, 1))
    else:
        fig.tight_layout()
    fig.savefig(FIG / "table3_distance_computations_at_recall_0.8.png", dpi=180)
    plt.close(fig)


# ---------------------------------------------------------------- Figure: build cost (Tables 4-5)
def fig_build():
    cats_t = ["HNSW", "ACORN-gamma", "ACORN-1", "Oracle partition"]
    cats_s = ["Flat (raw vectors)", "HNSW", "ACORN-gamma", "ACORN-1", "Oracle partition"]
    fig, (a0, a1) = plt.subplots(1, 2, figsize=(12, 4.2))
    grouped_bars(a0, cats_t, [B[c][0] if c in B else None for c in cats_t],
                 [PAPER_BUILD_S.get(c) for c in cats_t], lambda v: f"{v:,.1f}", "Seconds",
                 f"Build time (paper: 96 vCPU; ours: {B['HNSW'][2]} threads)")
    grouped_bars(a1, cats_s, [B[c][1] if c in B else None for c in cats_s],
                 [PAPER_SIZE_GB.get(c) for c in cats_s], lambda v: f"{v:.2f}", "GB (vectors + graph)",
                 "Index size (ACORN Table 5)")
    for ax in (a0, a1):
        ax.tick_params(axis="x", labelsize=8.5)
    fig.tight_layout()
    fig.savefig(FIG / "table4_5_build_time_and_size.png", dpi=180)
    plt.close(fig)


# ---------------------------------------------------------------- summary markdown
def summary():
    L = []
    L.append("# ACORN SIFT1M reproduction — results\n")
    L.append(f"N = {META['N']:,} base vectors, {META['nq']:,} queries, d = {META['d']}, "
             f"{META['labels']} labels (uniform), average query selectivity = {META['avg_query_selectivity']:.4f}. "
             f"M = {META['M']}, efc(HNSW) = {META['efc']}, γ = {META['gamma']}, Mβ = {META['M_beta']}, k = {META['k']}, "
             f"QPS averaged over {META['trials']} timed trials after one warm-up pass.\n")

    L.append("## Table 3 — distance computations per query to reach Recall@10 = 0.8\n")
    L.append("| Method | Ours | vs oracle | Paper | Paper vs oracle |")
    L.append("|---|---:|---:|---:|---:|")
    nd = ndis_at_08()
    o = nd["Oracle partition"][0]
    for m in PAPER_NDIS_08:
        v, flag = nd[m]
        rel = f"+{(v / o - 1) * 100:.1f}%" if (v and o and m != "Oracle partition") else "—"
        prel = f"+{(PAPER_NDIS_08[m] / PAPER_NDIS_08['Oracle partition'] - 1) * 100:.1f}%" if m != "Oracle partition" else "—"
        L.append(f"| {NICE[m]} | {fmt(v, flag, 1)} | {rel} | {PAPER_NDIS_08[m]:,.1f} | {prel} |")
    L.append("\n`<=` means the method was already above 0.8 recall at the smallest efSearch tested, so the true value is at most this.\n")

    L.append("## Tables 4–5 — build time and size\n")
    L.append("| Method | Our build (s) | Paper build (s) | Our size (GB) | Paper size (GB) |")
    L.append("|---|---:|---:|---:|---:|")
    for m in ["Flat (raw vectors)", "HNSW", "ACORN-gamma", "ACORN-1", "Oracle partition"]:
        if m not in B:
            continue
        bt = "—" if m.startswith("Flat") else f"{B[m][0]:,.1f}"
        pb = PAPER_BUILD_S.get(m)
        ps = PAPER_SIZE_GB.get(m)
        L.append(f"| {NICE[m]} | {bt} | {'—' if pb is None else f'{pb:,.1f}'} | {B[m][1]:.2f} | "
                 f"{'—' if ps is None else f'{ps:.2f}'} |")
    if "HNSW" in B and "ACORN-gamma" in B:
        L.append(f"\nACORN-γ / HNSW build-time ratio: ours {B['ACORN-gamma'][0] / B['HNSW'][0]:.1f}×, "
                 f"paper {148.9 / 11.3:.1f}×. Size ratio: ours {B['ACORN-gamma'][1] / B['HNSW'][1]:.2f}×, paper {0.98 / 0.75:.2f}×.\n")

    for T in sorted(THREADS, reverse=True):
        L.append(f"## Fig. 7a — QPS at fixed recall ({T} search thread{'s' if T > 1 else ''})\n")
        L.append("| Method | QPS @ 0.80 | QPS @ 0.90 | QPS @ 0.95 | max recall |")
        L.append("|---|---:|---:|---:|---:|")
        q = {}
        for m in SERIES_ORDER:
            pts = S.get((m, T))
            if not pts:
                continue
            cells = []
            for r in (0.8, 0.9, 0.95):
                v, fl = at_recall(pts, r, "qps")
                # only exact (interpolated) values feed the ratios below; bounds would mislead
                q[(m, r)] = v if (fl == "" or m == "Pre-filter") else None
                cells.append(fmt(v, "" if m == "Pre-filter" else (fl or "")))
            L.append(f"| {NICE[m]} | " + " | ".join(cells) + f" | {max(p[1] for p in pts):.4f} |")
        L.append("")
        pre = S.get(("Pre-filter", T), [(0, 0, None, 0)])[0][2]
        lines = []
        for r in (0.8, 0.9, 0.95):
            g, one, post, orc = (q.get((m, r)) for m in ("ACORN-gamma", "ACORN-1", "HNSW post-filter", "Oracle partition"))
            parts = []
            if g and one:
                parts.append(f"ACORN-γ / ACORN-1 = {g / one:.2f}×")
            if g and post:
                parts.append(f"ACORN-γ / post-filter = {g / post:.1f}×")
            if g and pre:
                parts.append(f"ACORN-γ / pre-filter = {g / pre:.1f}×")
            if g and orc:
                parts.append(f"oracle / ACORN-γ = {orc / g:.2f}×")
            if parts:
                lines.append(f"- Recall {r:.2f}: " + "; ".join(parts))
        L += lines + ["", "Ratios are computed only where both curves cross the recall target inside the efs sweep "
                      "(values marked `>=` are bounds and are left out).\n"]
    L.append("Paper claims to check: ACORN-1 is 1.5–5× slower than ACORN-γ; ACORN-γ needs +53.5% distance "
             "computations vs the oracle (post-filter +362%); ACORN-γ is far faster than pre-/post-filtering at high recall.\n")
    (RES / "summary.md").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    fig_recall_qps()
    fig_side_by_side()
    fig_ndis()
    fig_build()
    summary()
    sys.stdout.reconfigure(encoding="utf-8")
    print((RES / "summary.md").read_text(encoding="utf-8"))
