# plotting_utils.py
# Minimal, dependency-light plotting helpers for your pipeline.
# Uses only matplotlib/numpy/pandas.

from __future__ import annotations
import os
from typing import Dict, List, Tuple, Optional
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl

# ---- General helpers ----

def _ensure_outdir(outdir: str) -> None:
    os.makedirs(outdir, exist_ok=True)

def _chrom_order(chrom_series: pd.Series) -> List[str]:
    # Natural-ish ordering: chr1..chr22, chrX, chrY, others last
    uniq = list(pd.unique(chrom_series))
    def k(c):
        s = str(c).lower().replace("chr", "")
        if s == "x": return 23
        if s == "y": return 24
        try: return int(s)
        except: return 1000
    return sorted(uniq, key=k)

# ---- (1) Variant Δ Manhattan plot ----

def plot_variant_delta_manhattan(
    df: pd.DataFrame,
    outdir: str,
    title: str = "Variant Δ (alt−ref) Manhattan Plot",
    delta_col: str = "delta_score",
    chrom_col: str = "chrom",
    pos_col: str = "pos",
    point_size: float = 4.0,
    abs_sort: bool = False,
) -> str:
    """
    Expects df with columns:
      - chrom: chromosome label (e.g., 'chr1')
      - pos: genomic position (int)
      - delta_score: alt_score - ref_score (float, signed)
    Returns saved path to PNG.
    """
    _ensure_outdir(outdir)
    if any(c not in df.columns for c in [chrom_col, pos_col, delta_col]):
        raise ValueError(f"DataFrame must contain {chrom_col},{pos_col},{delta_col}")

    df = df[[chrom_col, pos_col, delta_col]].dropna().copy()
    if abs_sort:
        df = df.reindex(df[delta_col].abs().sort_values(ascending=False).index)

    chroms = _chrom_order(df[chrom_col])
    # Build cumulative base for each chromosome
    chrom_sizes = {c: df.loc[df[chrom_col] == c, pos_col].max() for c in chroms}
    offsets = {}
    cum = 0
    for c in chroms:
        offsets[c] = cum
        size = int(chrom_sizes[c]) if pd.notna(chrom_sizes[c]) else 0
        cum += size + 1_000_000  # small spacer

    df["x"] = df.apply(lambda r: r[pos_col] + offsets[r[chrom_col]], axis=1)

    # Tick positions: chromosome centers
    xticks, xticklabels = [], []
    for c in chroms:
        sub = df[df[chrom_col] == c]
        if len(sub):
            mid = (sub["x"].min() + sub["x"].max()) / 2
            xticks.append(mid)
            xticklabels.append(c)

    fig, ax = plt.subplots(figsize=(14, 4))
    # alternate colors per chromosome for readability
    colors = []
    for i, c in enumerate(chroms):
        color = "C0" if i % 2 == 0 else "C7"
        colors.append((c, color))
    color_map = dict(colors)
    ax.scatter(
        df["x"].values,
        df[delta_col].values,
        s=point_size,
        c=df[chrom_col].map(color_map),
        linewidths=0,
        alpha=0.7,
    )
    ax.axhline(0, color="k", linewidth=0.7, alpha=0.7)
    ax.set_xticks(xticks)
    ax.set_xticklabels(xticklabels, rotation=0, fontsize=8)
    ax.set_ylabel("Δ score (alt − ref)")
    ax.set_title(title)
    ax.margins(x=0.01)
    ax.grid(axis="y", linestyle=":", alpha=0.4)

    out_path = os.path.join(outdir, "variant_delta_manhattan.png")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path

# ---- (2) PWM utilities & grid ----

def plot_pwm_heatmap(
    pwm: np.ndarray,
    ax: Optional[mpl.axes.Axes] = None,
    title: Optional[str] = None,
    alphabet: Tuple[str, ...] = ("A", "C", "G", "T"),
) -> mpl.axes.Axes:
    """
    pwm: shape (4, L) in A,C,G,T row order (or any order if you change `alphabet`).
    Shows as 4 x L heatmap.
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 2))
    im = ax.imshow(pwm, aspect="auto", interpolation="nearest")
    ax.set_yticks(range(len(alphabet)))
    ax.set_yticklabels(alphabet)
    ax.set_xlabel("Position")
    if title:
        ax.set_title(title)
    plt.colorbar(im, ax=ax, fraction=0.02, pad=0.02)
    return ax

def information_content(pwm: np.ndarray, eps: float = 1e-9) -> float:
    """Total information content across positions (bits)."""
    # Normalize rows per column
    colsum = pwm.sum(axis=0, keepdims=True) + eps
    p = pwm / colsum
    # 2 bits max per column for A/C/G/T
    ic_per_col = 2.0 + np.sum(p * np.log2(p + eps), axis=0)
    return float(ic_per_col.sum())

def plot_filter_grid(
    pwms: List[np.ndarray],
    outdir: str,
    titles: Optional[List[str]] = None,
    top_n: int = 16,
    alphabet: Tuple[str, ...] = ("A", "C", "G", "T"),
) -> str:
    """
    pwms: list of (4, L) arrays in A,C,G,T order.
    Sorts by information content and draws a grid of top_n heatmaps.
    """
    _ensure_outdir(outdir)
    if not pwms:
        raise ValueError("No PWMs provided.")
    ics = [information_content(p) for p in pwms]
    order = np.argsort(ics)[::-1][:top_n]

    n = len(order)
    cols = 4
    rows = int(np.ceil(n / cols))

    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 2.2 * rows), squeeze=False)
    for idx, ax in enumerate(axes.flat):
        if idx >= n:
            ax.axis("off")
            continue
        i = order[idx]
        t = None
        if titles and i < len(titles):
            t = f"{titles[i]} (IC={ics[i]:.2f})"
        else:
            t = f"Filter {i} (IC={ics[i]:.2f})"
        plot_pwm_heatmap(pwms[i], ax=ax, title=t, alphabet=alphabet)
    fig.suptitle("Top learned filters (by information content)", y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.98])

    out_path = os.path.join(outdir, "filters_topN_grid.png")
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path

# ---- (3) Ref vs Alt motif-hit overlay ----

def plot_ref_alt_motif_hits(
    seq_len: int,
    ref_hits: List[Tuple[int, int]],
    alt_hits: List[Tuple[int, int]],
    outdir: str,
    title: str = "Motif hits: Ref vs Alt",
    motif_name: str = "motif",
) -> str:
    """
    Draws two horizontal tracks: ref (top) and alt (bottom).
    Each hit is a (start, end) tuple in 0-based half-open indexing.
    """
    _ensure_outdir(outdir)
    y_ref, y_alt = 1.0, 0.0

    fig, ax = plt.subplots(figsize=(12, 2.4))
    ax.hlines([y_ref, y_alt], xmin=0, xmax=seq_len, colors=["C0", "C3"], linewidth=2)
    ax.set_yticks([y_ref, y_alt])
    ax.set_yticklabels(["Ref", "Alt"])
    ax.set_xlim(0, seq_len)
    ax.set_xlabel("Sequence position (0-based)")

    for (s, e) in ref_hits:
        ax.add_patch(mpl.patches.Rectangle((s, y_ref - 0.1), e - s, 0.2, alpha=0.7, color="C0"))
    for (s, e) in alt_hits:
        ax.add_patch(mpl.patches.Rectangle((s, y_alt - 0.1), e - s, 0.2, alpha=0.7, color="C3"))

    ax.set_title(f"{title} — {motif_name}")
    ax.margins(x=0.01)
    out_path = os.path.join(outdir, f"{motif_name}_ref_alt_hits.png")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path
