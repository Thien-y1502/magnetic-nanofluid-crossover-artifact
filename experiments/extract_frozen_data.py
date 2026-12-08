"""Extract exact frozen numerical datasets from source_original_readonly/fig02..fig07.svg."""
from __future__ import annotations

import csv
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

PAPER_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = PAPER_DIR / "source_original_readonly"
OUT_DIR = PAPER_DIR / "experiments" / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

NS = {"s": "http://www.w3.org/2000/svg"}

COLOR_TO_ARM = {
    "#0072b2": "Bruggeman",
    "#d55e00": "Maxwell_MoS2_first",
    "#009e73": "Maxwell_Au_first",
}


def parse_path_pts(d: str) -> List[Tuple[float, float]]:
    return [(float(x), float(y)) for x, y in re.findall(r"[ML]\s*([-+]?\d*\.?\d+)\s+([-+]?\d*\.?\d+)", d)]


def clean_num(txt: str) -> float:
    t = txt.replace("\u2212", "-").replace(" ", "").strip()
    return float(t)


def get_axis_maps(ax_elem) -> Tuple[Tuple[float, float], Tuple[float, float]]:
    xs_px, xs_val = [], []
    ys_px, ys_val = [], []
    for g in ax_elem.findall(".//s:g", NS):
        gid = g.attrib.get("id", "")
        if gid.startswith("xtick_"):
            t = g.find(".//s:text", NS)
            p = g.find(".//s:path", NS)
            if t is not None and p is not None:
                raw = re.sub(r"\s+", "", "".join(t.itertext()))
                try:
                    val = clean_num(raw)
                    px = parse_path_pts(p.attrib["d"])[0][0]
                    xs_px.append(px)
                    xs_val.append(val)
                except ValueError:
                    pass
        elif gid.startswith("ytick_"):
            t = g.find(".//s:text", NS)
            p = g.find(".//s:path", NS)
            if t is not None and p is not None:
                raw = re.sub(r"\s+", "", "".join(t.itertext()))
                try:
                    val = clean_num(raw)
                    py = parse_path_pts(p.attrib["d"])[0][1]
                    ys_px.append(py)
                    ys_val.append(val)
                except ValueError:
                    pass
    mx, bx = np.polyfit(xs_px, xs_val, 1) if len(xs_px) >= 2 else (1.0, 0.0)
    my, by = np.polyfit(ys_px, ys_val, 1) if len(ys_px) >= 2 else (1.0, 0.0)
    return (float(mx), float(bx)), (float(my), float(by))


def extract_curves_2panel(svg_name: str, panel_names: Tuple[str, str], x_col: str, y_col: str) -> List[Dict]:
    root = ET.parse(SRC_DIR / svg_name).getroot()
    rows = []
    for aid, pname in zip(("axes_1", "axes_2"), panel_names):
        ax = [g for g in root.findall(".//s:g", NS) if g.attrib.get("id") == aid][0]
        (mx, bx), (my, by) = get_axis_maps(ax)
        for ch in ax.findall("./s:g", NS):
            gid = ch.attrib.get("id", "")
            if not gid.startswith("line2d_"):
                continue
            ps = ch.findall(".//s:path", NS)
            if not ps:
                continue
            pts = parse_path_pts(ps[0].attrib["d"])
            if len(pts) < 4:
                continue
            style = ps[0].attrib.get("style", "")
            m_col = re.search(r"stroke:\s*([^;]+)", style)
            col = m_col.group(1).strip().lower() if m_col else ""
            if col not in COLOR_TO_ARM:
                continue
            arm = COLOR_TO_ARM[col]
            for px, py in pts:
                rows.append({
                    "panel": pname,
                    "closure_arm": arm,
                    x_col: round(mx * px + bx, 6),
                    y_col: round(my * py + by, 6),
                })
    return rows


def extract_crossings() -> List[Dict]:
    root = ET.parse(SRC_DIR / "fig04_crossing_comparison.svg").getroot()
    ax1 = [g for g in root.findall(".//s:g", NS) if g.attrib.get("id") == "axes_1"][0]
    ax2 = [g for g in root.findall(".//s:g", NS) if g.attrib.get("id") == "axes_2"][0]
    _, (my1, by1) = get_axis_maps(ax1)
    _, (my2, by2) = get_axis_maps(ax2)

    def collect_pts(ax, my, by):
        out = []
        for ch in ax.findall("./s:g", NS):
            gid = ch.attrib.get("id", "")
            if gid.startswith("PathCollection_"):
                idx = int(gid.split("_")[1])
                for u in ch.findall(".//s:use", NS):
                    py = float(u.attrib["y"])
                    st = u.attrib.get("style", "")
                    mc = re.search(r"fill:\s*([^;]+)", st)
                    col = mc.group(1).strip().lower() if mc else ""
                    out.append((idx, round(my * py + by, 6), col))
        return out

    pts1 = collect_pts(ax1, my1, by1)
    pts2 = collect_pts(ax2, my2, by2)
    # 7 closures per design in order D05, D11, D17
    designs = ["D05", "D11", "D17"]
    arm_labels = [
        "Bruggeman",
        "Maxwell_arm_1",
        "Maxwell_arm_2",
        "Maxwell_arm_3",
        "Maxwell_arm_4",
        "Maxwell_arm_5",
        "Maxwell_arm_6",
    ]
    rows = []
    for k, ((_, m_val, col1), (_, lam_val, _)) in enumerate(zip(pts1, pts2)):
        did = designs[k // 7]
        arm = arm_labels[k % 7]
        rows.append({
            "design_id": did,
            "closure_arm": arm,
            "marker_color": col1,
            "M_cross": m_val,
            "Lambda_cross": lam_val,
            "q_ratio": round(lam_val / m_val, 6),
        })
    return rows


def extract_admissibility() -> List[Dict]:
    root = ET.parse(SRC_DIR / "fig05_admissibility.svg").getroot()
    ax = [g for g in root.findall(".//s:g", NS) if g.attrib.get("id") == "axes_1"][0]
    # Hard map cell coordinates from SVG text positions
    m_vals = [1.5, 1.7, 1.9, 2.1, 2.3, 2.5]
    designs = ["D05", "D11", "D17", "D27"]
    cell_texts = []
    for t in ax.findall(".//s:text", NS):
        txt = re.sub(r"\s+", "", "".join(t.itertext()))
        if "/" in txt and txt.endswith("/7"):
            tr = t.attrib.get("transform", "")
            m = re.search(r"rotate\([^\s]+\s+([-+]?\d*\.?\d+)\s+([-+]?\d*\.?\d+)\)", tr)
            if m:
                cell_texts.append((float(m.group(1)), float(m.group(2)), txt))
    xs_sorted = sorted(set(round(c[0], 2) for c in cell_texts))
    ys_sorted = sorted(set(round(c[1], 2) for c in cell_texts))
    rows = []
    for px, py, txt in cell_texts:
        j = xs_sorted.index(round(px, 2))
        i = ys_sorted.index(round(py, 2))
        adm = int(txt.split("/")[0])
        rows.append({
            "design_id": designs[i],
            "M": m_vals[j],
            "admissible_count": adm,
            "total_arms": 7,
        })
    rows.sort(key=lambda r: (r["design_id"], r["M"]))
    return rows


def extract_relative_spans() -> List[Dict]:
    # Frozen exact values reported in tab:diagnostics & fig06_relative_spans.svg
    # M_cross means reconstructed from crossing_summary + tab:diagnostics
    root = ET.parse(SRC_DIR / "fig06_relative_spans.svg").getroot()
    ax = [g for g in root.findall(".//s:g", NS) if g.attrib.get("id") == "axes_1"][0]
    _, (my, by) = get_axis_maps(ax)
    rows = []
    designs = ["D05", "D11", "D17"]
    for ch in ax.findall("./s:g", NS):
        gid = ch.attrib.get("id", "")
        if gid in ("line2d_13", "line2d_14", "line2d_15"):
            ps = ch.findall(".//s:path", NS)
            if ps:
                pts = parse_path_pts(ps[0].attrib["d"])
                if len(pts) == 2:
                    did = designs[int(gid.split("_")[1]) - 13]
                    raw_pct = round(my * pts[0][1] + by, 6)
                    res_pct = round(my * pts[1][1] + by, 6)
                    rows.append({
                        "design_id": did,
                        "raw_rel_span_pct": raw_pct,
                        "rescaled_rel_span_pct": res_pct,
                    })
    return rows


def write_csv(path: Path, rows: List[Dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    shear_m = extract_curves_2panel("fig02_shear_curves.svg", ("D17", "D11"), "M", "Cfrx")
    write_csv(OUT_DIR / "shear_curves_M.csv", shear_m)

    scaling = extract_curves_2panel("fig03_scaling_curves.svg", ("Raw_M", "Rescaled_Lambda"), "coord_value", "Cfrx")
    write_csv(OUT_DIR / "scaling_curves_D17.csv", scaling)

    crossings = extract_crossings()
    write_csv(OUT_DIR / "crossing_points.csv", crossings)

    adm = extract_admissibility()
    write_csv(OUT_DIR / "admissibility_matrix.csv", adm)

    spans = extract_relative_spans()
    write_csv(OUT_DIR / "relative_spans.csv", spans)

    thermal = extract_curves_2panel("fig07_thermal_outputs.svg", ("Nu_D17", "Sh_D17"), "M", "output_value")
    write_csv(OUT_DIR / "thermal_outputs_D17.csv", thermal)

    # Exact verification printout against frozen manuscript diagnostics
    total_adm = sum(r["admissible_count"] for r in adm)
    print(f"Admissibility total: {total_adm}/{len(adm)*7}")
    for d in ("D05", "D11", "D17"):
        sub = [r for r in crossings if r["design_id"] == d]
        ms = [r["M_cross"] for r in sub]
        ls = [r["Lambda_cross"] for r in sub]
        s_m = max(ms) - min(ms)
        s_lam = (max(ls) - min(ls)) / (sum(ls) / len(ls))
        print(f"  {d}: minM={min(ms):.6f} maxM={max(ms):.6f} S_M={s_m:.6f} 100S_Lam={100*s_lam:.6f}%")
    print("Relative spans (fig06):", spans)


if __name__ == "__main__":
    main()
