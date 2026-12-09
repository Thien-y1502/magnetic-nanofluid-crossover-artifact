"""Standalone V2 figure script for 39_J30_Magnetic_Nanofluid_Crossover/fig6."""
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

from q1_figure_kit import OI, apply_style, export_figure, ortho_callout, place_top_legend, style_axes  # noqa: E402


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


def build_fig6() -> None:
    apply_style("springer_snjnl", base_font=10.0, title_font=10.5, tick_font=9.5, legend_font=9.0)
    rows, src_p = read_csv("relative_spans.csv")
    fig, ax = plt.subplots(figsize=(6.4, 4.3), constrained_layout=True)

    d_colors = {"D05": OI["blue"], "D11": OI["orange"], "D17": OI["green"]}
    d_markers = {"D05": "o", "D11": "s", "D17": "D"}

    for r in rows:
        did = r["design_id"]
        y_raw = float(r["raw_rel_span_pct"])
        y_res = float(r["rescaled_rel_span_pct"])
        col = d_colors[did]
        mk = d_markers[did]
        ax.plot([0, 1], [y_raw, y_res], color=col, marker=mk, lw=2.3, ms=7.0, label=f"{did}: {y_raw:.2f}% to {y_res:.2f}%", zorder=4)
        ax.text(-0.04, y_raw, f"{did}: {y_raw:.2f}%", ha="right", va="center", fontsize=9.5, fontweight="bold", color=col)
        # Displace D05/D11/D17 right-side labels slightly in y if very close
        y_off = 0.0
        if did == "D17":
            y_off = -0.10
        elif did == "D05":
            y_off = 0.05
        ax.text(1.04, y_res + y_off, f"{did}: {y_res:.2f}%", ha="left", va="center", fontsize=9.5, fontweight="bold", color=col)

    ax.set_xticks([0, 1])
    ax.set_xticklabels([r"Raw spread ($S_{M,\mathrm{rel}}$)", r"Rescaled spread ($S_{\Lambda}$)"], fontsize=10.0, fontweight="bold")
    ax.set_xlim(-0.42, 1.44)
    ax.set_ylim(-0.15, 4.95)
    ax.set_ylabel("Closure range / within-design mean (%)")
    ax.set_title("Relative closure dispersion before and after magnetic rescaling")
    style_axes(ax, grid="major")
    fig.set_size_inches(6.6, 4.65)
    place_top_legend(fig, ncol=2, y=0.885, fontsize=9.0, top_margin=0.77)

    export_figure(
        fig,
        STUDIO_DIR / "fig6",
        "fig6",
        overleaf_pdf=OVERLEAF_DIR / "fig6.pdf",
        source_csvs=[src_p],
        preset="springer_snjnl",
        dpi=600,
        notes="Scale-matched slopegraph of relative closure spans (%).",
    )


# ---------------------------------------------------------------------------
# Figure 7: Secondary Thermal (Nu) & Solutal (Sh) Outputs at D17
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    build_fig6()
