"""Standalone V2 figure script for 39_J30_Magnetic_Nanofluid_Crossover/fig2."""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PAPER_DIR = Path(__file__).resolve().parents[2]
STUDIO_DIR = PAPER_DIR / "figures_studio"
OVERLEAF_DIR = PAPER_DIR / "overleaf_package"
RES_DIR = PAPER_DIR / "experiments" / "results"

V2_SHARED = PAPER_DIR.parent / "_SHARED_Q1_STUDIO_V2"
if str(V2_SHARED) not in sys.path:
    sys.path.insert(0, str(V2_SHARED))

from q1_figure_kit import OI, apply_style, export_figure, place_top_legend, style_axes  # noqa: E402


def read_csv(name: str):
    p = RES_DIR / name
    with p.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f)), p


ARM_STYLE = {
    "Bruggeman": {"label": "Symmetric Bruggeman", "color": OI["orange"], "marker": "D", "ls": "-"},
    "Maxwell_MoS2_first": {"label": r"Seq. Maxwell ($\mathrm{MoS}_2$-first)", "color": OI["blue"], "marker": "o", "ls": "--"},
    "Maxwell_Au_first": {"label": r"Seq. Maxwell (Au-first)", "color": OI["green"], "marker": "s", "ls": "-."},
}


# ---------------------------------------------------------------------------
# Figure 1: Hero Dependency TikZ Diagram (lmodern, >= 9.5 pt, --| orthogonal)
# ---------------------------------------------------------------------------


def build_fig2() -> None:
    apply_style("springer_snjnl", base_font=10.0, title_font=10.5, tick_font=9.5, legend_font=9.0)
    rows, src_p = read_csv("admissibility_matrix.csv")

    designs = ["D05", "D11", "D17", "D27"]
    m_vals = [1.5, 1.7, 1.9, 2.1, 2.3, 2.5]
    mat = np.zeros((len(designs), len(m_vals)), dtype=int)
    for r in rows:
        i = designs.index(r["design_id"])
        j = m_vals.index(float(r["M"]))
        mat[i, j] = int(r["admissible_count"])

    fig, (ax, ax_tot) = plt.subplots(
        1, 2, figsize=(6.8, 3.85), gridspec_kw={"width_ratios": [5.6, 1.75]}, constrained_layout=True
    )
    fig.set_constrained_layout_pads(w_pad=0.16, wspace=0.14)

    im = ax.imshow(mat, cmap="YlGnBu", vmin=0, vmax=7, aspect="auto")
    ax.set_xticks(range(len(m_vals)))
    ax.set_xticklabels([f"{m:.1f}" for m in m_vals], fontsize=9.5)
    ax.set_yticks(range(len(designs)))
    ax.set_yticklabels(designs, fontsize=9.8, fontweight="bold")
    ax.set_xlabel(r"Raw magnetic parameter $M$")
    ax.set_ylabel("Composition design")
    ax.set_title("Admissible closure arms per $(d, M)$ pair (146/168 total)")

    for i in range(len(designs)):
        for j in range(len(m_vals)):
            val = mat[i, j]
            col = "white" if val >= 6 else OI["black"]
            ax.text(j, i, f"{val}/7", ha="center", va="center", fontsize=9.5, fontweight="bold", color=col)

    # Right bar chart summarizing row totals out of 42
    totals = mat.sum(axis=1)
    y_pos = np.arange(len(designs))
    bar_cols = [OI["blue"], OI["blue"], OI["orange"], OI["green"]]
    bar_lbls = ["Low-M stiffness (D05, D11)", None, "Sign-crossing D17", "No crossing (D27)"]
    for yp, tot, bc, bl in zip(y_pos, totals, bar_cols, bar_lbls):
        ax_tot.barh(yp, tot, color=bc, height=0.58, edgecolor="white", lw=0.7, label=bl)
    ax_tot.set_yticks(y_pos)
    ax_tot.set_yticklabels([])
    ax_tot.invert_yaxis()
    ax_tot.set_xlim(0, 64)
    ax_tot.set_xlabel("Total / 42")
    ax_tot.set_title("Design total")
    for i, t in enumerate(totals):
        ax_tot.text(t + 1.8, i, f"{t}/42", ha="left", va="center", fontsize=9.2, color=OI["black"])
    style_axes(ax_tot, grid="major")

    cb = fig.colorbar(im, ax=ax, shrink=0.88, pad=0.03)
    cb.set_label("Admissible arms", fontsize=9.5, labelpad=6)
    cb.ax.tick_params(labelsize=9.0)
    place_top_legend(fig, handles=ax_tot.get_legend_handles_labels()[0], labels=ax_tot.get_legend_handles_labels()[1], ncol=3, y=0.90, fontsize=8.5, top_margin=0.80)

    export_figure(
        fig,
        STUDIO_DIR / "fig2",
        "fig2",
        overleaf_pdf=OVERLEAF_DIR / "fig2.pdf",
        source_csvs=[src_p],
        preset="springer_snjnl",
        dpi=600,
        notes="4x6 admissibility heatmap matching 146/168 accepted BVP cases.",
    )


if __name__ == "__main__":
    build_fig2()
