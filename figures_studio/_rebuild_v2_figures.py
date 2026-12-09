"""Rebuild all 7 figures for 39_J30_Magnetic_Nanofluid_Crossover using Q1 Studio V2."""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PAPER_DIR = Path(__file__).resolve().parents[1]
STUDIO_DIR = Path(__file__).resolve().parent
OVERLEAF_DIR = PAPER_DIR / "overleaf_package"
RES_DIR = PAPER_DIR / "experiments" / "results"

V2_SHARED = PAPER_DIR.parent / "_SHARED_Q1_STUDIO_V2"
if str(V2_SHARED) not in sys.path:
    sys.path.insert(0, str(V2_SHARED))

from q1_figure_kit import OI, apply_style, export_figure, ortho_callout, place_top_legend, style_axes  # noqa: E402
from compile_tikz import compile_tikz  # noqa: E402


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
def build_fig1() -> None:
    fig_dir = STUDIO_DIR / "fig1"
    fig_dir.mkdir(parents=True, exist_ok=True)
    tex_path = fig_dir / "fig1.tex"
    tex = r"""\documentclass[10pt,border=6pt]{standalone}
\usepackage[T1]{fontenc}
\usepackage{lmodern}
\usepackage{amsmath,amssymb}
\usepackage{xcolor}
\usepackage{tikz}
\usetikzlibrary{arrows.meta,positioning}

\definecolor{OIBlue}{HTML}{0072B2}
\definecolor{OIOrange}{HTML}{D55E00}
\definecolor{OIGreen}{HTML}{009E73}
\definecolor{OISlate}{HTML}{2C3E50}
\definecolor{OIBlueBg}{HTML}{EFF6FB}
\definecolor{OIOrangeBg}{HTML}{FDF2EB}
\definecolor{OIGreenBg}{HTML}{EEF8F4}
\definecolor{OISlateBg}{HTML}{F4F6F8}

\begin{document}
\fontsize{9.5}{11.5}\selectfont
\begin{tikzpicture}[
    >=Latex,
    box/.style={
        draw=#1, thick, rounded corners=3pt, fill=#1Bg,
        align=center, inner xsep=8pt, inner ysep=6pt,
        font=\fontsize{9.5}{11.5}\selectfont
    },
    plainbox/.style={
        draw=OISlate, thick, rounded corners=3pt, fill=white,
        align=center, inner xsep=8pt, inner ysep=6pt,
        font=\fontsize{9.5}{11.5}\selectfont
    },
    ortho/.style={->, thick, draw=#1}
]

% Tier 1: Composition & Closure Inputs
\node[box=OIBlue, minimum width=4.6cm, minimum height=1.25cm] (phi) at (0, 0) {
    \textbf{Composition Design $\boldsymbol\phi$}\\
    D05, D11, D17, D27 ($\phi_T = 0.06$)
};
\node[box=OISlate, minimum width=4.6cm, minimum height=1.25cm] (closure) at (6.4, 0) {
    \textbf{Effective-Property Closure $c$}\\
    $6$ Seq.\ Maxwell + $1$ Bruggeman
};

% Tier 2: Effective Property Node & Raw M
\node[plainbox, minimum width=5.6cm, minimum height=1.25cm] (props) at (3.2, -2.35) {
    \textbf{Effective Ratios}\\
    Invariant $(\rho_r, \mu_r)$, Closure-specific $(k_r, \sigma_r)$
};

\node[box=OIBlue, minimum width=4.1cm, minimum height=1.25cm] (mraw) at (-3.2, -4.85) {
    \textbf{Magnetic Sweep $M$}\\
    $\{1.5, 1.7, 1.9, 2.1, 2.3, 2.5\}$
};

% Tier 3: Composite Parameter & Momentum BVP
\node[box=OIOrange, minimum width=4.8cm, minimum height=1.25cm] (lam) at (3.2, -4.85) {
    \textbf{Composite Coordinate}\\
    $\Lambda = M \sigma_r / \rho_r = M q_{dc}$
};

\node[box=OISlate, minimum width=4.8cm, minimum height=1.25cm] (vel) at (9.6, -4.85) {
    \textbf{Closed Momentum BVP}\\
    $f, g$ on $\eta \in [0, 8]$ (independent of $k_r$)
};

% Tier 4: Shear-Zero Crossing & Downstream Thermal/Solutal BVP
\node[box=OIOrange, minimum width=4.8cm, minimum height=1.35cm] (root) at (3.2, -7.55) {
    \textbf{Wall-Shear Crossover}\\
    $C_{frx} = 0 \implies \widehat{M}_{\mathrm{cross}}, \widehat{\Lambda}_{\mathrm{cross}}$
};

\node[box=OIGreen, minimum width=4.8cm, minimum height=1.35cm] (heat) at (9.6, -7.55) {
    \textbf{Downstream Heat/Species BVP}\\
    $\theta, \chi$ ($\mathrm{Nu}, \mathrm{Sh}$ depend on $k_r$)
};

% Strictly orthogonal --| and |- connectors (zero diagonal lines!)
\draw[ortho=OIBlue] (phi.south) -- ++(0, -0.45) -| ([xshift=-1.1cm]props.north);
\draw[ortho=OISlate] (closure.south) -- ++(0, -0.45) -| ([xshift=1.1cm]props.north);

\draw[ortho=OISlate] (props.south) -- (lam.north);
\draw[ortho=OIBlue] (mraw.east) -- (lam.west);
\draw[ortho=OIOrange] (lam.east) -- (vel.west);

% Orthogonal k_r bypass into downstream Heat/Species BVP
\draw[ortho=OIGreen] (props.east) -- ++(7.15, 0) |- (heat.east);

% Orthogonal momentum outputs into Heat/Species BVP & cleanly down the center corridor to Shear Zero
\draw[ortho=OISlate] (vel.south) -- (heat.north);
\draw[ortho=OIOrange] ([yshift=-0.28cm]vel.west) -- ++(-0.80, 0) |- (root.east);

\end{tikzpicture}
\end{document}
"""
    tex_path.write_text(tex, encoding="utf-8")
    compile_tikz(
        tex_path,
        fig_dir,
        stem="fig1",
        overleaf_pdf=OVERLEAF_DIR / "fig1.pdf",
        dpi=600,
    )


# ---------------------------------------------------------------------------
# Figure 2: 4x6 Admissibility Heatmap + Design Totals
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
        1, 2, figsize=(7.6, 3.8), gridspec_kw={"width_ratios": [6.0, 1.45]}, constrained_layout=True
    )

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
    ax_tot.barh(y_pos, totals, color=bar_cols, height=0.58, edgecolor="white", lw=0.7)
    ax_tot.set_yticks(y_pos)
    ax_tot.set_yticklabels([])
    ax_tot.invert_yaxis()
    ax_tot.set_xlim(0, 56)
    ax_tot.set_xlabel("Total / 42")
    ax_tot.set_title("Design total")
    for i, t in enumerate(totals):
        ax_tot.text(t + 1.5, i, f"{t}/42", ha="left", va="center", fontsize=9.2, color=OI["black"])
    style_axes(ax_tot, grid="major")

    cb = fig.colorbar(im, ax=ax, shrink=0.88, pad=0.025)
    cb.set_label("Admissible arms", fontsize=9.5)
    cb.ax.tick_params(labelsize=9.0)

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


# ---------------------------------------------------------------------------
# Figure 3: Crossing Comparison (Raw M_cross vs Rescaled Lambda_cross)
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
def build_fig4() -> None:
    apply_style("springer_snjnl", base_font=10.0, title_font=10.5, tick_font=9.5, legend_font=9.0)
    rows, src_p = read_csv("shear_curves_M.csv")
    fig, axs = plt.subplots(1, 2, figsize=(8.0, 4.1), constrained_layout=True)

    for ax, did, title_txt in zip(axs, ("D17", "D11"), ("(a) Composition D17", "(b) Composition D11")):
        sub = [r for r in rows if r["panel"] == did]
        for arm in ("Bruggeman", "Maxwell_MoS2_first", "Maxwell_Au_first"):
            pts = sorted([(float(r["M"]), float(r["Cfrx"])) for r in sub if r["closure_arm"] == arm])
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
        ax.set_xlabel(r"Raw magnetic parameter $M$")
        ax.set_ylabel(r"Streamwise wall shear $C_{frx}$")
        ax.set_title(title_txt)
        ax.set_xlim(1.65, 2.55)
        style_axes(ax, grid="major")

    ortho_callout(
        axs[0],
        r"Sign crossing bracket near $M \approx 2.0$",
        xy=(2.08, 0.0),
        xytext=(2.20, -3.55),
        color=OI["orange"],
        mode="vh",
        fontsize=9.0,
    )
    fig.set_size_inches(8.0, 4.40)
    fig.suptitle("Streamwise wall-shear trajectories over admissible magnetic grid samples", y=0.985, fontsize=11.0, fontweight="bold")
    place_top_legend(fig, ncol=3, y=0.865, fontsize=9.0, top_margin=0.78)

    export_figure(
        fig,
        STUDIO_DIR / "fig4",
        "fig4",
        overleaf_pdf=OVERLEAF_DIR / "fig4.pdf",
        source_csvs=[src_p],
        preset="springer_snjnl",
        dpi=600,
        notes="D17 and D11 streamwise wall-shear curves across representative closure arms.",
    )


# ---------------------------------------------------------------------------
# Figure 5: D17 Shear Curves on Raw M vs Normalized Lambda
# ---------------------------------------------------------------------------
def build_fig5() -> None:
    apply_style("springer_snjnl", base_font=10.0, title_font=10.5, tick_font=9.5, legend_font=9.0)
    rows, src_p = read_csv("scaling_curves_D17.csv")
    fig, axs = plt.subplots(1, 2, figsize=(8.0, 4.1), sharey=True, constrained_layout=True)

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

    ortho_callout(
        axs[1],
        "Branch-matched collapse\nonto common curve",
        xy=(1.39, 0.0),
        xytext=(1.50, -3.45),
        color=OI["green"],
        mode="vh",
        fontsize=9.0,
    )

    fig.set_size_inches(8.0, 4.40)
    fig.suptitle(r"Composition D17 wall shear under coordinate rescaling ($\Lambda = M\sigma_r/\rho_r$)", y=0.985, fontsize=11.0, fontweight="bold")
    place_top_legend(fig, ncol=3, y=0.865, fontsize=9.0, top_margin=0.78)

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
def build_fig7() -> None:
    apply_style("springer_snjnl", base_font=10.0, title_font=10.5, tick_font=9.5, legend_font=9.0)
    rows, src_p = read_csv("thermal_outputs_D17.csv")
    fig, axs = plt.subplots(1, 2, figsize=(8.0, 4.1), constrained_layout=True)

    for ax, pname, title_txt, ylab in zip(
        axs,
        ("Nu_D17", "Sh_D17"),
        ("(a) Nusselt number at D17", "(b) Sherwood number at D17"),
        (r"Computed Nusselt output $\mathrm{Nu}$", r"Computed Sherwood output $\mathrm{Sh}$"),
    ):
        sub = [r for r in rows if r["panel"] == pname]
        for arm in ("Bruggeman", "Maxwell_MoS2_first", "Maxwell_Au_first"):
            pts = sorted([(float(r["M"]), float(r["output_value"])) for r in sub if r["closure_arm"] == arm])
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
        ax.set_xlabel(r"Raw magnetic parameter $M$")
        ax.set_ylabel(ylab)
        ax.set_title(title_txt)
        ax.set_xlim(1.45, 2.55)
        style_axes(ax, grid="major")

    ortho_callout(
        axs[0],
        r"$k_r$ separation persists",
        xy=(2.30, 1.906),
        xytext=(2.05, 1.845),
        color=OI["orange"],
        mode="hv",
        fontsize=9.2,
    )

    fig.set_size_inches(8.0, 4.40)
    fig.suptitle(r"Secondary heat and mass transport at D17 showing $k_r$-dependent separation", y=0.985, fontsize=11.0, fontweight="bold")
    place_top_legend(fig, ncol=3, y=0.865, fontsize=9.0, top_margin=0.78)

    export_figure(
        fig,
        STUDIO_DIR / "fig7",
        "fig7",
        overleaf_pdf=OVERLEAF_DIR / "fig7.pdf",
        source_csvs=[src_p],
        preset="springer_snjnl",
        dpi=600,
        notes="D17 Nu and Sh outputs vs M across representative closures.",
    )


def main() -> None:
    print("Building 39_J30 V2 figures (fig1..fig7)...")
    build_fig1()
    build_fig2()
    build_fig3()
    build_fig4()
    build_fig5()
    build_fig6()
    build_fig7()
    print("Done building 39_J30 figures.")


if __name__ == "__main__":
    main()
