"""Standalone V2 figure script for 39_J30_Magnetic_Nanofluid_Crossover/fig5."""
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

from q1_figure_kit import OI, add_clean_lateral_callout, apply_style, export_figure, place_top_legend, style_axes  # noqa: E402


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


def build_fig5() -> None:
    apply_style("springer_snjnl", base_font=10.0, title_font=10.5, tick_font=9.5, legend_font=9.0)
    rows, src_p = read_csv("scaling_curves_D17.csv")
    fig, axs = plt.subplots(1, 2, figsize=(6.8, 3.75), sharey=True, constrained_layout=True)

    for ax, pname, title_txt, xlab in zip(
        axs,
        ("Raw_M", "Rescaled_Lambda"),
        ("(a) Raw magnetic coordinate $M$", r"(b) Composite coordinate $\Lambda = M\sigma_r / \rho_r$"),
        (r"Raw magnetic parameter $M$", r"Composite coordinate $\Lambda$"),
    ):
        sub = [r for r in rows if r["panel"] == pname]
        for arm in ("Bruggeman", "Maxwell_MoS2_first", "Maxwell_Au_first"):
            pts = sorted([(float(r["coord_value"]), float(r["Cfrx"])) for r in sub if r["closure_arm"] == arm])
            st = ARM_STYLE[arm]
            ax.plot(
                [p[0] for p in pts],
                [p[1] for p in pts],
                color=st["color"],
                marker=st["marker"],
                ls=st["ls"],
                lw=1.9,
                ms=5.5,
                label=st["label"],
                zorder=4,
            )
        ax.axhline(0.0, color=OI["black"], lw=1.0, ls="--", zorder=2)
        ax.set_xlabel(xlab)
        ax.set_title(title_txt)
        style_axes(ax, grid="major")

    axs[0].set_ylabel(r"Streamwise wall shear $C_{frx}$")

    add_clean_lateral_callout(
        axs[1],
        text="Branch-matched collapse\nonto common curve",
        xy=(1.36, -0.14),
        xytext=(1.54, -3.45),
        color=OI["green"],
        side="right",
        ha="center",
        shrinkB=6.0,
        fontsize=8.8,
    )

    fig.set_size_inches(6.8, 3.75)
    place_top_legend(fig, ncol=3, y=0.89, fontsize=8.8, top_margin=0.81)

    export_figure(
        fig,
        STUDIO_DIR / "fig5",
        "fig5",
        overleaf_pdf=OVERLEAF_DIR / "fig5.pdf",
        source_csvs=[src_p],
        preset="springer_snjnl",
        dpi=600,
        notes="D17 curve collapse from raw M to rescaled Lambda coordinate.",
    )


# ---------------------------------------------------------------------------
# Figure 6: Relative Closure Dispersion Slopegraph (%)
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    build_fig5()
