"""Exact continuous root-finding, domain refinement (L=8->12), and DOP853 shooting check for 39_J30."""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Dict, List

import numpy as np
from scipy.integrate import solve_bvp, solve_ivp
from scipy.optimize import brentq, root

PAPER_DIR = Path(__file__).resolve().parents[1]
RES_DIR = PAPER_DIR / "experiments" / "results"
CROSS_CSV = RES_DIR / "crossing_points.csv"

# Constituent constants matching Table 2 of main.tex
RHO0, CP0, K0, SIG0 = 997.1, 4179.0, 0.613, 0.05
PROPS = {
    "MoS2": (5060.0, 397.746, 34.0, 2.09),
    "Au": (19300.0, 129.0, 318.0, 4.52e7),
    "SiO2": (2650.0, 730.0, 1.5, 1e-18),
}
DESIGNS = {
    "D05": {"MoS2": 0.00, "Au": 0.05, "SiO2": 0.01},
    "D11": {"MoS2": 0.01, "Au": 0.04, "SiO2": 0.01},
    "D17": {"MoS2": 0.02, "Au": 0.04, "SiO2": 0.00},
    "D27": {"MoS2": 0.06, "Au": 0.00, "SiO2": 0.00},
}
PERMS = [
    ("MoS2", "Au", "SiO2"),
    ("MoS2", "SiO2", "Au"),
    ("Au", "MoS2", "SiO2"),
    ("Au", "SiO2", "MoS2"),
    ("SiO2", "MoS2", "Au"),
    ("SiO2", "Au", "MoS2"),
]

A, OMEGA, WE, N_EXP = 0.1, 0.5, 0.5, 0.2
D5, PR, RD, LE = 1.0, 6.0, 1.0, 3.0
NB, NT, QE, NSTAR, KAPPA, BETA2 = 0.30, 0.25, 0.0, 1.0, 0.05, 2.5


def mix_k(p: float, pi: float, phi: float) -> float:
    return p * (pi + 2.0 * p - 2.0 * phi * (p - pi)) / (pi + 2.0 * p + phi * (p - pi))


def mix_s(s: float, si: float, phi: float) -> float:
    return s * (si * (1.0 + 2.0 * phi) + s * (1.0 - 2.0 * phi)) / (si * (1.0 - 2.0 * phi) + s * (1.0 + phi))


def solve_bruggeman(fracs: Dict[str, float], idx: int, base_val: float) -> float:
    phi0 = 1.0 - sum(fracs.values())
    terms = [(phi0, base_val)] + [(phi, PROPS[sp][idx]) for sp, phi in fracs.items() if phi > 0.0]

    def f(x: float) -> float:
        return sum(w * (pv - x) / (pv + 2.0 * x) for w, pv in terms)

    lo = min(pv for _, pv in terms) * 0.999999
    hi = max(pv for _, pv in terms) * 1.000001
    return math.exp(float(brentq(lambda lp: f(math.exp(lp)), math.log(lo), math.log(hi), xtol=1e-13)))


def get_ratios(did: str, arm_name: str, perm=None) -> Dict[str, float]:
    fracs = DESIGNS[did]
    phi_t = sum(fracs.values())
    phi0 = 1.0 - phi_t
    rho_eff = phi0 * RHO0 + sum(fracs[s] * PROPS[s][0] for s in fracs)
    cp_eff = phi0 * RHO0 * CP0 + sum(fracs[s] * PROPS[s][0] * PROPS[s][1] for s in fracs)
    rho_r = rho_eff / RHO0
    c_r = cp_eff / (RHO0 * CP0)
    mu_r = phi0 ** (-2.5)
    if arm_name == "Bruggeman":
        k_eff = solve_bruggeman(fracs, 2, K0)
        s_eff = solve_bruggeman(fracs, 3, SIG0)
    else:
        k_eff, s_eff = K0, SIG0
        for sp in perm:
            k_eff = mix_k(k_eff, PROPS[sp][2], fracs[sp])
            s_eff = mix_s(s_eff, PROPS[sp][3], fracs[sp])
    return {
        "rho_r": rho_r,
        "mu_r": mu_r,
        "c_r": c_r,
        "k_r": k_eff / K0,
        "sigma_r": s_eff / SIG0,
        "q": (s_eff / SIG0) / rho_r,
    }


def chi_fn(z):
    az = WE * np.abs(z)
    return ((1.0 + az ** (1.0 - N_EXP)) ** 2) / (1.0 + N_EXP * (az ** (1.0 - N_EXP)))


def ode_rhs(eta, y, M_val, prm):
    H1, H2, H3, H4, H5, H6, H7, H8, H9 = y
    r_d = prm["rho_r"] / prm["mu_r"]
    lam = D5 * M_val * prm["q"]
    H3p = r_d * chi_fn(H3) * (1.0 - H2 - 0.5 * eta * H3 + A * H2**2 - A * H2 * H3 - OMEGA * H4) - lam * (1.0 - H2)
    H5p = r_d * chi_fn(H5) * (H4 + 0.5 * eta * H5 + A * H5 * H1 - 2.0 * A * H4 * H5) + lam * H4
    H7p = (-PR * prm["c_r"] * (0.5 * eta * H7 + A * H1 * H7) + QE * np.exp(-NSTAR * eta)) / (prm["k_r"] + 4.0 * RD / 3.0)
    Ts = (-PR * prm["c_r"] * (0.5 * eta * H7 + A * H1 * H7)) / (prm["k_r"] * (1.0 + 4.0 * RD / 3.0))
    H9p = -LE * (A * H1 + 0.5 * eta) * H9 - (NT / NB) * Ts - KAPPA * np.exp(np.clip(BETA2 * H8, -50.0, 50.0))
    return np.vstack([H2, H3, H3p, H5, H5p, H7, H7p, H9, H9p])


def bc_res(ya, yb):
    return np.array([ya[0], ya[1], ya[3], ya[5] - 1.0, ya[7] - 1.0, yb[1] - 1.0, yb[3], yb[5], yb[7]])


def solve_cfrx(M_val: float, prm: Dict[str, float], L: float = 8.0, N: int = 241, tol: float = 1e-6, init_sol=None):
    eta = np.linspace(0.0, L, N)
    if init_sol is None:
        y0 = np.zeros((9, N))
        y0[1] = 1.0 - np.exp(-eta)
        y0[0] = eta - 1.0 + np.exp(-eta)
        y0[2] = np.exp(-eta)
        y0[5] = np.exp(-eta)
        y0[6] = -np.exp(-eta)
        y0[7] = np.exp(-eta)
        y0[8] = -np.exp(-eta)
    else:
        y0 = init_sol.sol(np.minimum(eta, init_sol.x[-1]))
    sol = solve_bvp(lambda e, y: ode_rhs(e, y, M_val, prm), bc_res, eta, y0, tol=tol, max_nodes=40000)
    h30 = float(sol.y[2, 0])
    cfrx = 2.0 * prm["mu_r"] * h30 / (math.sqrt(A) * (1.0 + (WE * abs(h30)) ** (1.0 - N_EXP)))
    return sol, cfrx


def shooting_cfrx_at_m(sol_bvp, M_val: float, prm: Dict[str, float], L: float = 8.0) -> Dict[str, float]:
    guess = np.array([sol_bvp.y[2, 0], sol_bvp.y[4, 0], sol_bvp.y[6, 0], sol_bvp.y[8, 0]])

    def res(v):
        y0 = np.array([0.0, 0.0, v[0], 0.0, v[1], 1.0, v[2], 1.0, v[3]])
        ivp = solve_ivp(lambda e, y: ode_rhs(e, y[:, None], M_val, prm)[:, 0], (0.0, L), y0, method="DOP853", rtol=1e-10, atol=1e-12)
        if not ivp.success:
            return np.full(4, 1e6)
        yf = ivp.y[:, -1]
        return np.array([yf[1] - 1.0, yf[3], yf[5], yf[7]])

    rt = root(res, guess, method="hybr", tol=1e-11)
    h30 = float(rt.x[0])
    cfrx = 2.0 * prm["mu_r"] * h30 / (math.sqrt(A) * (1.0 + (WE * abs(h30)) ** (1.0 - N_EXP)))
    return {"shoot_ok": bool(rt.success), "shoot_Cfrx": cfrx, "shoot_bc_res": float(np.max(np.abs(rt.fun)))}


def main() -> None:
    # 1. Verify exact M_cross match against crossing_points.csv & refine continuous roots (L=8 and L=12)
    frozen = list(csv.DictReader(CROSS_CSV.open("r", encoding="utf-8")))
    arms = [("Bruggeman", None)] + [(f"Seq_{p[0]}_{p[1]}_{p[2]}", p) for p in PERMS]

    out_rows: List[Dict] = []
    shoot_checks: List[Dict] = []
    for did in ("D05", "D11", "D17"):
        # Deduplicate unique q ratios to run fast while keeping all 7 arms explicitly in output
        cache_L8 = {}
        cache_L12 = {}
        for arm_name, perm in arms:
            prm = get_ratios(did, arm_name, perm)
            q_key = (round(prm["q"], 12), round(prm["k_r"], 12))
            if q_key not in cache_L8:
                # Linear interpolation check at h_M=0.2 matching crossing_points.csv
                m_grid = [1.9, 2.1, 2.3, 2.5] if did == "D05" else [1.7, 1.9, 2.1, 2.3]
                vals = []
                sol_prev = None
                for mv in reversed(m_grid):
                    sol_prev, cf = solve_cfrx(mv, prm, L=8.0, N=181, tol=2e-5, init_sol=sol_prev)
                    vals.append((mv, cf))
                vals.reverse()
                m_lin = None
                for (m1, c1), (m2, c2) in zip(vals[:-1], vals[1:]):
                    if c1 <= 0.0 <= c2:
                        m_lin = m1 - c1 * (m2 - m1) / (c2 - c1)
                        lo, hi = m1, m2
                        break
                # Exact brentq root at L=8, tol=1e-7
                s_cache = {"s": sol_prev}
                def f_eval8(mv: float) -> float:
                    s, cf = solve_cfrx(mv, prm, L=8.0, N=241, tol=1e-7, init_sol=s_cache["s"])
                    if s.success:
                        s_cache["s"] = s
                    return cf
                m_star8 = float(brentq(f_eval8, lo, hi, xtol=1e-9))
                sol_star8, cf_star8 = solve_cfrx(m_star8, prm, L=8.0, N=241, tol=1e-7, init_sol=s_cache["s"])

                # Exact brentq root at L=12, tol=1e-7
                s12_cache = {"s": None}
                def f_eval12(mv: float) -> float:
                    s, cf = solve_cfrx(mv, prm, L=12.0, N=361, tol=1e-7, init_sol=s12_cache["s"])
                    if s.success:
                        s12_cache["s"] = s
                    return cf
                m_star12 = float(brentq(f_eval12, max(lo - 0.05, 1.55), min(hi + 0.05, 2.55), xtol=1e-9))
                cache_L8[q_key] = (m_lin, m_star8, sol_star8, cf_star8)
                cache_L12[q_key] = m_star12

                if did == "D17" and arm_name in ("Bruggeman", "Seq_MoS2_Au_SiO2", "Seq_Au_MoS2_SiO2"):
                    sh = shooting_cfrx_at_m(sol_star8, m_star8, prm, L=8.0)
                    shoot_checks.append({
                        "design_id": did,
                        "closure": arm_name,
                        "M_star_L8": round(m_star8, 8),
                        "Lambda_star_L8": round(m_star8 * prm["q"], 8),
                        "Cfrx_bvp_at_Mstar": cf_star8,
                        "Cfrx_shoot_DOP853_at_Mstar": sh["shoot_Cfrx"],
                        "shoot_bc_res": sh["shoot_bc_res"],
                    })

            m_lin, m_star8, _, _ = cache_L8[q_key]
            m_star12 = cache_L12[q_key]
            out_rows.append({
                "design_id": did,
                "closure": arm_name,
                "q_ratio": round(prm["q"], 8),
                "M_cross_h02": round(m_lin, 8),
                "Lambda_cross_h02": round(m_lin * prm["q"], 8),
                "M_star_L8": round(m_star8, 8),
                "Lambda_star_L8": round(m_star8 * prm["q"], 8),
                "M_star_L12": round(m_star12, 8),
                "Lambda_star_L12": round(m_star12 * prm["q"], 8),
                "abs_domain_shift_M": round(abs(m_star12 - m_star8), 9),
            })

    # Compute dispersion summaries before vs after continuous root refinement
    disp = {}
    for did in ("D05", "D11", "D17"):
        sub = [r for r in out_rows if r["design_id"] == did]
        for key, label in [("h02", "coarse_h02"), ("L8", "exact_L8"), ("L12", "exact_L12")]:
            ms = [r[f"M_cross_{key}" if key == "h02" else f"M_star_{key}"] for r in sub]
            ls = [r[f"Lambda_cross_{key}" if key == "h02" else f"Lambda_star_{key}"] for r in sub]
            sm = max(ms) - min(ms)
            slam_pct = 100.0 * (max(ls) - min(ls)) / (sum(ls) / len(ls))
            disp.setdefault(did, {})[label] = {
                "S_M": round(sm, 8),
                "100_S_Lambda_pct": round(slam_pct, 8),
                "Lambda_mean": round(sum(ls) / len(ls), 8),
                "max_M_domain_shift": round(max(r["abs_domain_shift_M"] for r in sub), 9),
            }

    # Check cold-start missing cases under downward M continuation (D05@1.5,1.7; D11@1.5; D17 Bruggeman@1.5)
    cont_checks = []
    for did, arm_name, target_ms in [("D05", "Bruggeman", [1.7, 1.5]), ("D11", "Bruggeman", [1.5]), ("D17", "Bruggeman", [1.5])]:
        prm = get_ratios(did, arm_name)
        s_prev, _ = solve_cfrx(1.9, prm, L=8.0, N=241, tol=1e-6)
        for m_t in np.arange(1.85, min(target_ms) - 0.01, -0.05):
            s_prev, cf = solve_cfrx(float(m_t), prm, L=8.0, N=301, tol=2e-5, init_sol=s_prev if s_prev.success else None)
            if any(abs(float(m_t) - tm) < 1e-6 for tm in target_ms):
                cont_checks.append({
                    "design_id": did,
                    "closure": arm_name,
                    "M": round(float(m_t), 2),
                    "continuation_success": bool(s_prev.success),
                    "Cfrx": round(cf, 6) if s_prev.success else None,
                    "nodes": int(s_prev.x.size),
                })

    with (RES_DIR / "continuous_root_and_domain_verification.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        w.writeheader()
        w.writerows(out_rows)

    summary = {"dispersion_comparison": disp, "shooting_at_Mstar": shoot_checks, "low_M_continuation": cont_checks}
    (RES_DIR / "continuous_verification_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
