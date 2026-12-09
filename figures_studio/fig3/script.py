"""Standalone V2 figure script for 39_J30_Magnetic_Nanofluid_Crossover/fig3."""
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


def build_fig3() -> None:
    apply_style("springer_snjnl", base_font=10.0, title_font=10.5, tick_font=9.5, legend_font=9.0)
    rows, src_p = read_csv("crossing_points.csv")
    designs = ["D05", "D11", "D17"]

    fig, axs = plt.subplots(1, 2, figsize=(8.0, 4.3), constrained_layout=True)

    for ax, col_key, title_txt, ylab, ylims in zip(
        axs,
        ("M_cross", "Lambda_cross"),
        ("(a) Raw magnetic crossing", "(b) Material-rescaled crossing"),
        (r"Interpolated threshold $\widehat{M}_{\mathrm{cross}}$", r"Rescaled threshold $\widehat{\Lambda}_{\mathrm{cross}}$"),
        ((1.94, 2.55), (1.345, 1.512)),
    ):
        for i, d in enumerate(designs):
            sub = [r for r in rows if r["design_id"] == d]
            brug = [float(r[col_key]) for r in sub if r["closure_arm"] == "Bruggeman"]
            seqs = [float(r[col_key]) for r in sub if r["closure_arm"].startswith("Maxwell")]
            offsets = np.linspace(-0.14, 0.14, len(seqs))
            ax.scatter(
                np.full(len(seqs), i) + offsets,
                seqs,
                c=OI["blue"],
                marker="o",
                s=46,
                edgecolors="white",
                lw=0.7,
                zorder=4,
                label="Seq. Maxwell (6 arms)" if i == 0 else None,
            )
            ax.scatter(
                [i - 0.19],
                brug,
                c=OI["orange"],
                marker="D",
                s=64,
                edgecolors="white",
                lw=0.8,
                zorder=5,
                label="Symmetric Bruggeman" if i == 0 else None,
            )

        ax.set_xticks(range(len(designs)))
        ax.set_xticklabels(designs, fontsize=9.8, fontweight="bold")
        ax.set_xlim(-0.55, 2.55)
        ax.set_ylim(ylims)
        ax.set_ylabel(ylab)
        ax.set_title(title_txt)
        style_axes(ax, grid="major")

    # Non-overlapping orthogonal callouts highlighting D17 raw spread vs Lambda collapse
    d17_sub = [r for r in rows if r["design_id"] == "D17"]
    d17_m_max = max(float(r["M_cross"]) for r in d17_sub)
    d17_l_mean = float(np.mean([float(r["Lambda_cross"]) for r in d17_sub]))

    ortho_callout(
        axs[0],
        "D17 raw span:\n0.0875 (4.36%)",
        xy=(1.81, d17_m_max),
        xytext=(0.75, 2.36),
        color=OI["orange"],
        mode="hv",
        fontsize=9.2,
    )
    ortho_callout(
        axs[1],
        "D17 rescaled span:\n0.15% (collapsed)",
        xy=(1.85, d17_l_mean),
        xytext=(0.72, 1.438),
        color=OI["green"],
        mode="hv",
        fontsize=9.2,
    )
    fig.set_size_inches(8.0, 4.45)
    fig.suptitle("Closure-specific shear-zero estimates on raw vs material-rescaled coordinates", y=0.985, fontsize=11.0, fontweight="bold")
    place_top_legend(fig, ncol=2, y=0.865, fontsize=9.0, top_margin=0.78)

    export_figure(
        fig,
        STUDIO_DIR / "fig3",
        "fig3",
        overleaf_pdf=OVERLEAF_DIR / "fig3.pdf",
        source_csvs=[src_p],
        preset="springer_snjnl",
        dpi=600,
        notes="Raw vs rescaled shear-zero estimates across 7 closures for D05, D11, D17.",
    )


# ---------------------------------------------------------------------------
# Figure 4: Streamwise Wall-Shear Trajectories vs Raw M (D17 & D11)
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    build_fig3()
