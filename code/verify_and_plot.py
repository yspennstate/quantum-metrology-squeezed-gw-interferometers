#!/usr/bin/env python3
"""
Independent 75-digit ARB and Numerical Verification + 12-Figure Generation for:
  "Exact Symplectic Quantum Metrology Bounds, Frequency-Dependent Squeezed-Light
   Loss Ceilings, and Optical-Spring Standard Quantum Limit Surpassing in
   Gravitational-Wave Interferometers"

Author: Yitzchak Shmalo
Modules:
  1. Theorem 1: Exact Sp(2,R) input-output algebra, constant-angle FIS minimum,
                FDS SQL-beating band, and variational-readout QCRB saturation.
  2. Theorem 2: Exact Gaussian phase-jitter optimum, injection vs readout loss
                asymmetry, and loss-regularized variational readout floor.
  3. Theorem 3: Exact lossless filter-cavity matching, 3-term AM-GM finite-gamma
                error peak, exact 3-term differential-sideband dephasing identity,
                universal worse-sideband floor 1 - min(|r+|^2, |r-|^2), and L_f^min.
  4. Theorem 4: Exact detuned signal-recycling symplectic matrix (D_c cancellation),
                Routh-Hurwitz stability threshold & Hopf frequency, and dual-dip SQL beating.
  5. Theorem 5: Exact inspiral SNR & volume-gain bounds and real detector models
                (aLIGO O4, aLIGO A+, Virgo O4, Einstein Telescope xylophone, Cosmic Explorer).
"""

import json
import math
import pathlib
import time
import numpy as np
from scipy import integrate, optimize
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import flint
from flint import arb, acb

flint.ctx.dps = 80  # 80 decimal digits working precision -> >72 certified digits

# Physical constants (CODATA 2018 / IAU exact SI)
HBAR = 1.054571817e-34      # J s
C_LIGHT = 2.99792458e8      # m / s
G_NEWTON = 6.67430e-11      # m^3 kg^-1 s^-2
M_SUN = 1.98847e30          # kg
MPC_M = 3.085677581491367e22  # m
GM_SUN_C3 = G_NEWTON * M_SUN / C_LIGHT**3  # s

OUT_DIR = pathlib.Path(__file__).resolve().parent.parent
DATA_DIR = OUT_DIR / "data"
FIG_DIR = OUT_DIR / "tex" / "figures"
DATA_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)


def set_pub_style():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["DejaVu Serif", "Times New Roman", "Computer Modern Roman"],
        "mathtext.fontset": "cm",
        "font.size": 10.0,
        "axes.titlesize": 10.5,
        "axes.labelsize": 10.0,
        "xtick.labelsize": 9.0,
        "ytick.labelsize": 9.0,
        "legend.fontsize": 8.4,
        "text.color": "#000000",
        "axes.labelcolor": "#000000",
        "axes.edgecolor": "#000000",
        "xtick.color": "#000000",
        "ytick.color": "#000000",
        "axes.linewidth": 0.9,
        "lines.linewidth": 1.8,
        "savefig.dpi": 300,
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
        "grid.color": "#CCCCCC",
        "grid.linewidth": 0.55,
        "grid.linestyle": ":",
        "legend.frameon": True,
        "legend.facecolor": "#FFFFFF",
        "legend.edgecolor": "#000000",
        "legend.framealpha": 0.95,
    })


def arb_upper(x):
    """Return strict rigorous float64 upper bound on |x| for an ARB ball."""
    a = abs(x)
    return float(a.mid()) + float(a.rad())


def db_to_r(db):
    return (db / 20.0) * math.log(10.0)


def var_to_db(v):
    return -10.0 * np.log10(np.maximum(v, 1e-30))


# ==============================================================================
# MODULE 1: Theorem 1 — Symplectic Input-Output, Constant-Angle FIS, FDS, QCRB
# ==============================================================================
def verify_module1():
    t0 = time.time()
    # 1a. Symplectic check M J M^T = J and universal noise identity in 80-digit ARB
    max_symp_err = 0.0
    max_noise_err = 0.0
    max_fis_min_err = 0.0
    max_band_err = 0.0

    test_K = [arb("0.15"), arb("0.7"), arb("1.0"), arb("2.5"), arb("7.3")]
    test_r = [arb("0.0"), arb("0.34538776394910684"), arb("0.69077552789821368"), arb("1.15129254649702284")]
    test_phi = [arb("0.0"), arb("0.35"), arb.pi() / 4, arb("1.1")]
    test_zeta = [arb("0.4"), arb.pi() / 3, arb.pi() / 2, arb("2.1")]

    for K in test_K:
        m00, m01, m10, m11 = arb(1), arb(0), -K, arb(1)
        detM = m00 * m11 - m01 * m10
        max_symp_err = max(max_symp_err, arb_upper(detM - arb(1)))

        for r in test_r:
            e2r = (2 * r).exp()
            em2r = (-2 * r).exp()
            c2r = (e2r + em2r) / 2
            s2r = (e2r - em2r) / 2
            for phi in test_phi:
                cp, sp = phi.cos(), phi.sin()
                v11 = e2r * cp * cp + em2r * sp * sp
                v12 = (e2r - em2r) * cp * sp
                v22 = e2r * sp * sp + em2r * cp * cp
                for zeta in test_zeta:
                    cz, sz = zeta.cos(), zeta.sin()
                    cotz = cz / sz
                    u1 = cz - K * sz
                    u2 = sz
                    quad = u1 * u1 * v11 + 2 * u1 * u2 * v12 + u2 * u2 * v22
                    ratio_direct = quad / (2 * K * sz * sz)

                    phi_opt = (K - cotz).atan()
                    ratio_closed = (1 + (K - cotz) ** 2) / (2 * K) * (
                        c2r - s2r * (2 * (phi - phi_opt)).cos()
                    )
                    max_noise_err = max(max_noise_err, arb_upper(ratio_direct - ratio_closed))

    # 1b. Exact constant-angle FIS minimum over K > 0 at zeta = pi/2
    for r in test_r[1:]:
        e2r = (2 * r).exp()
        em2r = (-2 * r).exp()
        c2r = (e2r + em2r) / 2
        s2r = (e2r - em2r) / 2
        for phi in [arb("0.0"), arb("0.2"), arb.pi() / 6, arb.pi() / 4, arb("1.2")]:
            A = (c2r + s2r * (2 * phi).cos()) / 2
            B = (c2r - s2r * (2 * phi).cos()) / 2
            C = s2r * (2 * phi).sin()
            K_star = (B / A).sqrt()
            val_at_Kstar = A * K_star + B / K_star - C
            deriv_at_Kstar = A - B / (K_star * K_star)
            closed_min = (1 + s2r * s2r * (2 * phi).sin() ** 2).sqrt() - s2r * (2 * phi).sin()
            max_fis_min_err = max(max_fis_min_err, arb_upper(val_at_Kstar - closed_min), arb_upper(deriv_at_Kstar))

    # 1c. Exact FDS SQL-beating band endpoints K_- and K_+
    for r in test_r[1:]:
        e2r = (2 * r).exp()
        em2r = (-2 * r).exp()
        rad = (e2r * e2r - 1).sqrt()
        Km = e2r - rad
        Kp = e2r + rad
        err_m = arb_upper((1 + Km * Km) / (2 * Km) * em2r - 1)
        err_p = arb_upper((1 + Kp * Kp) / (2 * Kp) * em2r - 1)
        err_prod = arb_upper(Km * Kp - 1)
        max_band_err = max(max_band_err, err_m, err_p, err_prod)

    # 1d. Independent float64 numerical optimization check for FIS minimum
    r10 = db_to_r(10.0)
    num_fis_errs = []
    for phi_f in np.linspace(0.0, np.pi / 2, 19):
        def f_obj(K):
            phi_opt = np.arctan(K)
            return ((1.0 + K**2) / (2.0 * K)) * (
                np.cosh(2 * r10) - np.sinh(2 * r10) * np.cos(2 * (phi_f - phi_opt))
            )
        res = optimize.minimize_scalar(f_obj, bounds=(1e-4, 1e4), method="bounded", options={"xatol": 1e-13})
        closed_f = np.sqrt(1.0 + (np.sinh(2 * r10) * np.sin(2 * phi_f))**2) - np.sinh(2 * r10) * np.sin(2 * phi_f)
        num_fis_errs.append(abs(res.fun - closed_f))
    max_num_fis_err = float(max(num_fis_errs))

    assert max_symp_err < 1e-70
    assert max_noise_err < 1e-70
    assert max_fis_min_err < 1e-70
    assert max_band_err < 1e-70
    assert max_num_fis_err < 1e-11

    return {
        "arb_symplectic_err": max_symp_err,
        "arb_universal_noise_err": max_noise_err,
        "arb_fis_minimum_err": max_fis_min_err,
        "arb_fds_band_err": max_band_err,
        "float64_fis_opt_err": max_num_fis_err,
        "fds_10db_K_band": [float(10.0 - math.sqrt(99.0)), float(10.0 + math.sqrt(99.0))],
        "elapsed_s": round(time.time() - t0, 3),
    }


# ==============================================================================
# MODULE 2: Theorem 2 — Phase Jitter, Loss Asymmetry, Loss-Regularized VR
# ==============================================================================
def verify_module2():
    t0 = time.time()
    max_jitter_opt_err = 0.0
    max_fds_loss_err = 0.0
    max_vr_loss_err = 0.0

    # 2a. Optimal squeeze factor r_*(sigma_phi) and minimum variance
    for lam_tot in [arb("0.0"), arb("0.05"), arb("0.15"), arb("0.30")]:
        for sig in [arb("0.01"), arb("0.03"), arb("0.06"), arb("0.12")]:
            em2s2 = (-2 * sig * sig).exp()
            e4r_star = (1 + em2s2) / (1 - em2s2)
            r_star = e4r_star.log() / 4
            e2r = (2 * r_star).exp()
            em2r = (-2 * r_star).exp()
            c2r = (e2r + em2r) / 2
            s2r = (e2r - em2r) / 2
            V_at_star = lam_tot + (1 - lam_tot) * (c2r - em2s2 * s2r)
            dV_dr = (1 - lam_tot) * 2 * (s2r - em2s2 * c2r)
            V_closed = lam_tot + (1 - lam_tot) * (1 - em2s2 * em2s2).sqrt()
            max_jitter_opt_err = max(max_jitter_opt_err, arb_upper(V_at_star - V_closed), arb_upper(dV_dr))

    # Numerical quadrature verification of Gaussian phase average
    quad_jitter_err = 0.0
    for sig_f in [0.015, 0.04, 0.08]:
        for phi0 in [0.0, 0.4, 1.1]:
            val, _ = integrate.quad(
                lambda x: np.cos(2.0 * (phi0 + x)) * np.exp(-0.5 * (x / sig_f)**2) / (np.sqrt(2 * np.pi) * sig_f),
                -10 * sig_f, 10 * sig_f, epsabs=1e-13, epsrel=1e-13
            )
            exact = np.exp(-2.0 * sig_f**2) * np.cos(2.0 * phi0)
            quad_jitter_err = max(quad_jitter_err, abs(val - exact))

    # 2b. Injection vs readout loss asymmetry & FDS / Loss-regularized VR floors
    for lam_in in [arb("0.02"), arb("0.08"), arb("0.15")]:
        for lam_out in [arb("0.01"), arb("0.06"), arb("0.15")]:
            lt = lam_out / (1 - lam_out)
            for r in [arb("0.69077552789821368"), arb("1.15129254649702284")]:
                sig = arb("0.03")
                em2s2 = (-2 * sig * sig).exp()
                e2r, em2r = (2 * r).exp(), (-2 * r).exp()
                V_sq = (e2r + em2r) / 2 - em2s2 * (e2r - em2r) / 2
                V_in = lam_in + (1 - lam_in) * V_sq

                K_fds = (1 + lt / V_in).sqrt()
                S_fds_star = ((1 + K_fds**2) / (2 * K_fds)) * V_in + lt / (2 * K_fds)
                S_fds_closed = (V_in * (V_in + lt)).sqrt()
                dS_dK = V_in / 2 - (V_in + lt) / (2 * K_fds**2)
                max_fds_loss_err = max(max_fds_loss_err, arb_upper(S_fds_star - S_fds_closed), arb_upper(dS_dK))

                for K in [arb("0.3"), arb("1.2"), arb("4.0")]:
                    c_star = (V_in / (V_in + lt)) * K
                    S_vr_direct = (V_in * (1 + (K - c_star)**2) + lt * (1 + c_star**2)) / (2 * K)
                    S_vr_closed = (V_in + lt) / (2 * K) + (V_in * lt / (V_in + lt)) * (K / 2)
                    dS_dc = (-2 * V_in * (K - c_star) + 2 * lt * c_star) / (2 * K)
                    max_vr_loss_err = max(max_vr_loss_err, arb_upper(S_vr_direct - S_vr_closed), arb_upper(dS_dc))

                K_vr = (V_in + lt) / (V_in * lt).sqrt()
                S_vr_min = (V_in + lt) / (2 * K_vr) + (V_in * lt / (V_in + lt)) * (K_vr / 2)
                S_vr_min_closed = (V_in * lt).sqrt()
                max_vr_loss_err = max(max_vr_loss_err, arb_upper(S_vr_min - S_vr_min_closed))

    # 2c. Independent float64 2D optimization over (K, c) for VR floor
    V_in_f = 0.08 + 0.92 * np.exp(-2 * db_to_r(10.0))
    lam_out_f = 0.12
    lt_f = lam_out_f / (1.0 - lam_out_f)
    res_2d = optimize.minimize(
        lambda x: (V_in_f * (1.0 + (np.exp(x[0]) - x[1])**2) + lt_f * (1.0 + x[1]**2)) / (2.0 * np.exp(x[0])),
        x0=[0.5, 1.0], method="Nelder-Mead", options={"xatol": 1e-13, "fatol": 1e-14}
    )
    vr_2d_err = abs(float(res_2d.fun) - math.sqrt(V_in_f * lt_f))

    assert max_jitter_opt_err < 1e-70
    assert max_fds_loss_err < 1e-70
    assert max_vr_loss_err < 1e-70
    assert quad_jitter_err < 1e-12
    assert vr_2d_err < 1e-12

    return {
        "arb_jitter_optimum_err": max_jitter_opt_err,
        "arb_fds_loss_floor_err": max_fds_loss_err,
        "arb_vr_loss_floor_err": max_vr_loss_err,
        "quad_gaussian_jitter_err": float(quad_jitter_err),
        "float64_vr_2d_opt_err": float(vr_2d_err),
        "o4_example_r_star_db_30mrad": float(20.0 / math.log(10.0) * (0.25 * math.log((1 + math.exp(-2 * 0.03**2)) / (1 - math.exp(-2 * 0.03**2))))),
        "elapsed_s": round(time.time() - t0, 3),
    }


# ==============================================================================
# MODULE 3: Theorem 3 — Filter Cavity Matching, 3-Term AM-GM, Dephasing & L_f^min
# ==============================================================================
def fc_reflection_arb(Omega, gamma_f, gamma_loss, Delta_f):
    gtot = gamma_f + gamma_loss
    num = acb(gamma_f - gamma_loss, Omega - Delta_f)
    den = acb(gtot, -(Omega - Delta_f))
    return num / den


def fc_reflection_np(Omega, gamma_f, gamma_loss, Delta_f):
    gtot = gamma_f + gamma_loss
    return ((gamma_f - gamma_loss) + 1j * (Omega - Delta_f)) / (gtot - 1j * (Omega - Delta_f))


def verify_module3():
    t0 = time.time()
    max_lossless_err = 0.0
    max_amgm_err = 0.0
    max_cov_3term_err = 0.0
    max_min_floor_err = 0.0
    max_len_err = 0.0

    # 3a. Exact lossless filter-cavity identity tan(alpha_fc) == Omega_0^2 / Omega^2
    Om_sql = arb("278.0")
    gf = Om_sql / arb(2).sqrt()
    Df = -gf
    for Om in [arb("25.0"), arb("100.0"), arb("278.0"), arb("900.0"), arb("3500.0")]:
        rp = fc_reflection_arb(Om, gf, arb(0), Df)
        rm = fc_reflection_arb(-Om, gf, arb(0), Df)
        prod = rp * rm
        alpha_fc = prod.arg() / 2
        tan_val = alpha_fc.tan()
        target = (Om_sql * Om_sql) / (Om * Om)
        max_lossless_err = max(max_lossless_err, arb_upper(tan_val - target))

    # 3b. Exact 3-term AM-GM peak finite-gamma rotation error
    for ratio_s in ["0.05", "0.0982", "0.14", "0.25"]:
        rho = arb(ratio_s)
        gamma_arm = arb("2827.4333882308139")
        Om_s = rho * gamma_arm
        Om_star = (2 * Om_s**4 * gamma_arm**2) ** (arb(1) / 6)
        denom_star = 1 + (Om_star / gamma_arm)**2 + (Om_s**4) / (Om_star**4)
        tan_peak = (rho**2) / denom_star
        closed_peak = (rho**2) / (1 + 3 * (arb(2) ** (arb(-2) / 3)) * (rho ** (arb(4) / 3)))
        d_denom = 2 * Om_star / (gamma_arm**2) - 4 * (Om_s**4) / (Om_star**5)
        max_amgm_err = max(max_amgm_err, arb_upper(tan_peak - closed_peak), arb_upper(d_denom))

    # Numerical check of peak error on aLIGO O4 low-frequency SQL scale f_0 = sqrt(Theta/gamma)/(2 pi)
    om0_o4 = math.sqrt(16.0 * (2 * math.pi * C_LIGHT / 1064e-9) * 370e3 / (40.0 * 4000.0 * C_LIGHT) / (2 * math.pi * 450.0))
    f0_o4 = om0_o4 / (2 * math.pi)
    f_p_o4 = 450.0
    gam_f = 2 * np.pi * f_p_o4
    res_rot = optimize.minimize_scalar(
        lambda x: -(np.arctan(om0_o4**2 / np.exp(x)**2) - np.arctan(om0_o4**2 * gam_f**2 / (np.exp(x)**2 * (np.exp(x)**2 + gam_f**2)))),
        bounds=(np.log(10.0), np.log(50000.0)), method="bounded", options={"xatol": 1e-13}
    )
    rho_o4 = f0_o4 / f_p_o4
    o4_peak_closed = math.atan((rho_o4**2) / (1.0 + 3.0 * (2.0 ** (-2.0 / 3.0)) * (rho_o4 ** (4.0 / 3.0))))
    o4_peak_num_err = abs(-float(res_rot.fun) - o4_peak_closed)

    # 3c. Exact 3-term lossy covariance decomposition & worse-sideband universal floor in 80-digit ARB
    for eps_s in ["0.01", "0.05", "0.12"]:
        eps = arb(eps_s)
        gl = eps * gf
        for Om in [arb("80.0"), gf, arb("400.0"), arb("1200.0")]:
            rp = fc_reflection_arb(Om, gf, gl, Df)
            rm = fc_reflection_arb(-Om, gf, gl, Df)
            rmc = rm.conjugate()
            R00 = (rp + rmc) / 2
            R01 = acb(0, 1) * (rp - rmc) / 2
            R10 = -R01
            R11 = R00

            rho_p = abs(rp)
            rho_m = abs(rm)
            Rbar = (rho_p**2 + rho_m**2) / 2
            prod = rp * rm
            alpha_fc = prod.arg() / 2

            for r in [arb("0.5"), arb("1.15129254649702284"), arb("1.72693881974553426")]:
                e2r, em2r = (2 * r).exp(), (-2 * r).exp()
                c2r, s2r = (e2r + em2r) / 2, (e2r - em2r) / 2
                V00 = R00 * R00.conjugate() * e2r + R01 * R01.conjugate() * em2r + 1 - (R00 * R00.conjugate() + R01 * R01.conjugate())
                V01 = R00 * R10.conjugate() * e2r + R01 * R11.conjugate() * em2r - (R00 * R10.conjugate() + R01 * R11.conjugate())
                V10 = V01.conjugate()
                V11 = R10 * R10.conjugate() * e2r + R11 * R11.conjugate() * em2r + 1 - (R10 * R10.conjugate() + R11 * R11.conjugate())

                for theta in [alpha_fc, alpha_fc + arb("0.3")]:
                    u0, u1 = -theta.sin(), theta.cos()
                    var_mat = (u0 * u0 * V00 + u0 * u1 * (V01 + V10) + u1 * u1 * V11).real
                    var_closed = (
                        (1 - Rbar)
                        + rho_p * rho_m * em2r
                        + arb("0.5") * (rho_p - rho_m)**2 * c2r
                        + rho_p * rho_m * s2r * (1 - (2 * (alpha_fc - theta)).cos())
                    )
                    max_cov_3term_err = max(max_cov_3term_err, arb_upper(var_mat - var_closed))

            if abs(rho_p - rho_m) > arb("1e-30"):
                r_opt = ((rho_p + rho_m) / abs(rho_p - rho_m)).log() / 2
                e2ro, em2ro = (2 * r_opt).exp(), (-2 * r_opt).exp()
                V_min = (1 - Rbar) + rho_p * rho_m * em2ro + arb("0.5") * (rho_p - rho_m)**2 * ((e2ro + em2ro) / 2)
                worse_floor = 1 - min(rho_p**2, rho_m**2)
                max_min_floor_err = max(max_min_floor_err, arb_upper(V_min - worse_floor))

    # 3d. Exact resonant peak power loss & L_f^min identity
    for eta_s in ["0.5", "0.31622776601683793", "0.25", "0.10"]:
        eta = arb(eta_s)
        eps_crit = (1 - (1 - eta).sqrt()) / (1 + (1 - eta).sqrt())
        lam_res = 4 * eps_crit / ((1 + eps_crit)**2)
        max_len_err = max(max_len_err, arb_upper(lam_res - eta))

    def lf_min(f_sql_hz, lam_rt, target_db):
        eta = 10.0 ** (-target_db / 10.0)
        om_sql = 2.0 * math.pi * f_sql_hz
        return (C_LIGHT * lam_rt / (2.0 * math.sqrt(2.0) * om_sql)) * (1.0 + math.sqrt(1.0 - eta)) / (1.0 - math.sqrt(1.0 - eta))

    assert max_lossless_err < 1e-70
    assert max_amgm_err < 1e-70
    assert max_cov_3term_err < 1e-70
    assert max_min_floor_err < 1e-70
    assert max_len_err < 1e-70
    assert o4_peak_num_err < 1e-12

    return {
        "arb_lossless_matching_err": max_lossless_err,
        "arb_amgm_peak_err": max_amgm_err,
        "arb_3term_dephasing_err": max_cov_3term_err,
        "arb_worse_sideband_floor_err": max_min_floor_err,
        "arb_lf_min_identity_err": max_len_err,
        "o4_f0_hz": round(f0_o4, 3),
        "o4_finite_gamma_peak_mrad": float(o4_peak_closed * 1e3),
        "o4_finite_gamma_num_err": float(o4_peak_num_err),
        "o4_lf_min_5db_60ppm_m": round(lf_min(f0_o4, 60e-6, 5.0), 2),
        "o4_lf_min_6db_60ppm_m": round(lf_min(f0_o4, 60e-6, 6.0), 2),
        "etlf_lf_min_10db_60ppm_m": round(lf_min(10.0, 60e-6, 10.0), 2),
        "elapsed_s": round(time.time() - t0, 3),
    }


# ==============================================================================
# MODULE 4: Theorem 4 — Detuned SR Symplectic Matrix, Routh-Hurwitz & Dual-Dip
# ==============================================================================
def verify_module4():
    t0 = time.time()
    max_symp_sr_err = 0.0
    max_dc_cancel_err = 0.0
    max_hopf_err = 0.0
    max_dip1_err = 0.0

    # 4a. Verify exact D_c cancellation and symplectic unitarity M_sr(Om) J M_sr(-Om)^T = J in 80-digit ARB
    gam = arb("200.0")
    for delt in [arb("0.0"), arb("150.0"), arb("500.0")]:
        for th in [arb("5.0e7"), arb("4.0e8")]:
            for Om in [arb("30.0"), arb("180.0"), arb("650.0")]:
                def build_Msr_raw(w):
                    Dc = acb(gam, -w)**2 + delt**2
                    P = -(w**2) * Dc + th * delt
                    m00 = (gam**2 + w**2 - delt**2) / Dc
                    m01 = (-2 * gam * delt) / Dc
                    m10 = (2 * gam * delt) / Dc
                    m11 = m00
                    fac = (2 * gam * th) / (Dc * P)
                    v0, v1 = acb(-delt, 0), acb(gam, -w)
                    r0, r1 = acb(gam, -w), acb(-delt, 0)
                    return (
                        m00 + fac * v0 * r0,
                        m01 + fac * v0 * r1,
                        m10 + fac * v1 * r0,
                        m11 + fac * v1 * r1,
                    )

                def build_Msr_closed(w):
                    Dc = acb(gam, -w)**2 + delt**2
                    P = -(w**2) * Dc + th * delt
                    c11 = -(w**2) * (gam**2 + w**2 - delt**2) - th * delt
                    c12 = 2 * gam * delt * w**2
                    c21 = -2 * gam * delt * w**2 + 2 * gam * th
                    c22 = c11
                    return c11 / P, c12 / P, c21 / P, c22 / P

                raw = build_Msr_raw(Om)
                cls = build_Msr_closed(Om)
                for a, b in zip(raw, cls):
                    max_dc_cancel_err = max(max_dc_cancel_err, arb_upper(a - b))

                m00, m01, m10, m11 = cls
                n00, n01, n10, n11 = build_Msr_closed(-Om)
                e00 = arb_upper(m00 * n01 - m01 * n00)
                e01 = arb_upper(m00 * n11 - m01 * n10 - 1)
                e10 = arb_upper(m10 * n01 - m11 * n00 + 1)
                e11 = arb_upper(m10 * n11 - m11 * n10)
                max_symp_sr_err = max(max_symp_sr_err, e00, e01, e10, e11)

    # 4b. Exact Routh-Hurwitz stability threshold & Hopf bifurcation in 80-digit ARB
    for gam_m in [arb("5.0"), arb("20.0"), arb("60.0")]:
        for delt in [arb("100.0"), arb("400.0")]:
            a3 = 2 * (gam + gam_m)
            a2 = gam**2 + delt**2 + 4 * gam * gam_m
            a1 = 2 * gam_m * (gam**2 + delt**2)
            Th_crit = (gam_m * gam * (gam**2 + delt**2) * (gam**2 + delt**2 + 4 * gam_m * (gam + gam_m))) / ((gam + gam_m)**2)
            Om_hopf = (gam_m / (gam + gam_m) * (gam**2 + delt**2)).sqrt()
            s = acb(0, Om_hopf)
            P_val = s**4 + a3 * s**3 + a2 * s**2 + a1 * s + Th_crit
            max_hopf_err = max(max_hopf_err, arb_upper(P_val) / float((a2 * Om_hopf**2).mid()))

    # Numerical companion-matrix check across Routh-Hurwitz boundary
    gam_f, gam_m_f, delt_f = 200.0, 20.0, 400.0
    a3_f = 2 * (gam_f + gam_m_f)
    a2_f = gam_f**2 + delt_f**2 + 4 * gam_f * gam_m_f
    a1_f = 2 * gam_m_f * (gam_f**2 + delt_f**2)
    Th_crit_f = (gam_m_f * gam_f * (gam_f**2 + delt_f**2) * (gam_f**2 + delt_f**2 + 4 * gam_m_f * (gam_f + gam_m_f))) / ((gam_f + gam_m_f)**2)
    Om_hopf_f = math.sqrt(gam_m_f / (gam_f + gam_m_f) * (gam_f**2 + delt_f**2))

    roots_below = np.roots([1.0, a3_f, a2_f, a1_f, 0.99 * Th_crit_f])
    roots_at = np.roots([1.0, a3_f, a2_f, a1_f, Th_crit_f])
    roots_above = np.roots([1.0, a3_f, a2_f, a1_f, 1.01 * Th_crit_f])
    assert np.all(np.real(roots_below) < 0.0)
    assert np.any(np.real(roots_above) > 0.0)
    hopf_eig = roots_at[np.argmin(np.abs(np.real(roots_at)))]
    num_hopf_err = abs(abs(np.imag(hopf_eig)) - Om_hopf_f) / Om_hopf_f + abs(np.real(hopf_eig)) / Om_hopf_f

    # 4c. Exact zero-squeezing cancellation point Omega_1 = sqrt(theta_sr / delta_sr)
    #     AND exact Buonanno-Chen coupled-resonance dips Omega_-, Omega_+ and their product identity.
    max_dip2_err = 0.0
    for delt in [arb("800.0"), arb("1400.0")]:
        for th in [arb("1.5e8"), arb("3.5e8")]:
            Om1 = (th / delt).sqrt()
            c21 = -2 * gam * delt * Om1**2 + 2 * gam * th
            c22 = -(Om1**2) * (gam**2 + Om1**2 - delt**2) - th * delt
            ratio_direct = (c21**2 + c22**2) / (4 * gam * th * Om1**2 * (gam**2 + Om1**2))
            ratio_closed = gam / (4 * delt) + th / (4 * gam * delt**2)
            max_dip1_err = max(max_dip1_err, arb_upper(c21), arb_upper(ratio_direct - ratio_closed))

            disc = (delt**2 - gam**2)**2 - 4 * th * delt
            if disc > 0:
                om_m2 = ((delt**2 - gam**2) - disc.sqrt()) / 2
                om_p2 = ((delt**2 - gam**2) + disc.sqrt()) / 2
                ratios_pm = []
                for om2, om_other2 in [(om_m2, om_p2), (om_p2, om_m2)]:
                    c21_p = -2 * gam * delt * om2 + 2 * gam * th
                    c22_p = -om2 * (gam**2 + om2 - delt**2) - th * delt
                    r_dir = (c21_p**2 + c22_p**2) / (4 * gam * th * om2 * (gam**2 + om2))
                    r_cls = (gam * (gam**2 + om2)) / (delt * om_other2)
                    max_dip2_err = max(max_dip2_err, arb_upper(c22_p), arb_upper(r_dir - r_cls))
                    ratios_pm.append(r_dir)
                prod_cls = (gam**2 / delt**2) * (1 + gam**2 * delt / th)
                max_dip2_err = max(max_dip2_err, arb_upper(ratios_pm[0] * ratios_pm[1] - prod_cls))

    g_dd = 2 * np.pi * 35.0
    d_dd = 2 * np.pi * 220.0
    th_dd = 4.2e8
    freqs_dd = np.geomspace(5.0, 2000.0, 8000)
    oms_dd = 2 * np.pi * freqs_dd
    c21_dd = -2 * g_dd * d_dd * oms_dd**2 + 2 * g_dd * th_dd
    c22_dd = -(oms_dd**2) * (g_dd**2 + oms_dd**2 - d_dd**2) - th_dd * d_dd
    ratio_dd = (c21_dd**2 + c22_dd**2) / (4 * g_dd * th_dd * oms_dd**2 * (g_dd**2 + oms_dd**2))
    local_mins = []
    for i in range(1, len(ratio_dd) - 1):
        if ratio_dd[i] < ratio_dd[i - 1] and ratio_dd[i] < ratio_dd[i + 1] and ratio_dd[i] < 1.0:
            local_mins.append((round(float(freqs_dd[i]), 3), round(float(ratio_dd[i]), 5)))
    assert len(local_mins) == 2, f"Expected 2 SQL dips, got {local_mins}"
    assert 0.01 < local_mins[0][1] < 0.9 and 0.01 < local_mins[1][1] < 0.9

    disc_dd = (d_dd**2 - g_dd**2)**2 - 4 * th_dd * d_dd
    om_m2_dd = 0.5 * ((d_dd**2 - g_dd**2) - math.sqrt(disc_dd))
    om_p2_dd = 0.5 * ((d_dd**2 - g_dd**2) + math.sqrt(disc_dd))
    f_minus_dd = math.sqrt(om_m2_dd) / (2 * np.pi)
    f_plus_dd = math.sqrt(om_p2_dd) / (2 * np.pi)
    r_minus_dd = g_dd * (g_dd**2 + om_m2_dd) / (d_dd * om_p2_dd)
    r_plus_dd = g_dd * (g_dd**2 + om_p2_dd) / (d_dd * om_m2_dd)

    assert max_dc_cancel_err < 1e-65
    assert max_symp_sr_err < 1e-65
    assert max_hopf_err < 1e-70
    assert max_dip1_err < 1e-65
    assert max_dip2_err < 1e-65
    assert num_hopf_err < 1e-12

    return {
        "arb_dc_cancellation_err": max_dc_cancel_err,
        "arb_sr_symplectic_err": max_symp_sr_err,
        "arb_hopf_poly_err": max_hopf_err,
        "arb_dip1_formula_err": max_dip1_err,
        "arb_dip_pm_and_product_err": max_dip2_err,
        "float64_hopf_eig_err": float(num_hopf_err),
        "dual_dip_zero_sq_minima_hz_and_ratio": local_mins,
        "exact_coupled_resonances_hz": [round(f_minus_dd, 3), round(f_plus_dd, 3)],
        "exact_coupled_resonance_ratios": [round(r_minus_dd, 5), round(r_plus_dd, 5)],
        "dip1_exact_om1_hz": round(math.sqrt(th_dd / d_dd) / (2 * np.pi), 3),
        "dip1_exact_ratio": round(g_dd / (4 * d_dd) + th_dd / (4 * g_dd * d_dd**2), 5),
        "elapsed_s": round(time.time() - t0, 3),
    }


# ==============================================================================
# MODULE 5: Theorem 5 — Real Detector Budgets (aLIGO O4, Virgo, ET, CE) & SNR Bounds
# ==============================================================================
def kimble_K(f, P_arm, m, L, f_p, lam_opt=1064e-9):
    om = 2.0 * np.pi * f
    gam = 2.0 * np.pi * f_p
    om0 = 2.0 * np.pi * C_LIGHT / lam_opt
    theta = 16.0 * om0 * P_arm / (m * L * C_LIGHT)
    return theta * gam / (om**2 * (om**2 + gam**2))


def sh_sql(f, m, L):
    om = 2.0 * np.pi * f
    return 8.0 * HBAR / (m * L**2 * om**2)


def detector_quantum_psd(f, det, mode="fds"):
    """
    Exact lossy quantum strain PSD S_h^q(f) for a tuned RSE/FPMI detector:
      mode in {"unsq", "fis", "fds", "vr_opt"}
    """
    K = kimble_K(f, det["P_arm"], det["m"], det["L"], det["f_p"], det["lam_opt"])
    S_sql = sh_sql(f, det["m"], det["L"])
    gfac = det.get("geom_factor", 1.0)  # 1.0 for L-shaped, 4/3 for 60-deg triangle (1/sin^2 60)

    if mode == "unsq":
        lt = det["lam_out"] / (1.0 - det["lam_out"])
        ratio = (1.0 + K**2) / (2.0 * K) + lt / (2.0 * K)
        return gfac * S_sql * ratio

    r = db_to_r(det["sq_inj_db"])
    sig = det["sigma_phi"]
    em2s2 = math.exp(-2.0 * sig**2)
    lam_in = det["lam_in"]
    lam_out = det["lam_out"]
    lt = lam_out / (1.0 - lam_out)
    phi_opt = np.arctan(K)

    if mode == "fis":
        # Frequency-independent phase squeezing phi = 0
        V_sq = np.cosh(2 * r) - em2s2 * np.sinh(2 * r) * np.cos(2.0 * (0.0 - phi_opt))
        V_in = lam_in + (1.0 - lam_in) * V_sq
        ratio = ((1.0 + K**2) / (2.0 * K)) * V_in + lt / (2.0 * K)
        return gfac * S_sql * ratio

    if mode == "fds":
        # Real lossy single filter cavity with length L_f and round-trip loss lam_rt
        om = 2.0 * np.pi * f
        # Exact SQL crossing frequency for the detector
        f_sql = det["f_sql"]
        om_sql = 2.0 * np.pi * f_sql
        gf = om_sql / math.sqrt(2.0)
        Df = -gf
        gl = C_LIGHT * det["lam_rt"] / (4.0 * det["L_f"])
        rp = fc_reflection_np(om, gf, gl, Df)
        rm = fc_reflection_np(-om, gf, gl, Df)
        rho_p = np.abs(rp)
        rho_m = np.abs(rm)
        Rbar = 0.5 * (rho_p**2 + rho_m**2)
        alpha_fc = 0.5 * np.angle(rp * rm)
        # Filter-cavity output along optimal interferometer angle phi_opt with phase jitter sig
        V_fc = (
            (1.0 - Rbar)
            + Rbar * np.cosh(2 * r)
            - rho_p * rho_m * em2s2 * np.sinh(2 * r) * np.cos(2.0 * (alpha_fc - phi_opt))
        )
        V_in = lam_in + (1.0 - lam_in) * V_fc
        ratio = ((1.0 + K**2) / (2.0 * K)) * V_in + lt / (2.0 * K)
        return gfac * S_sql * ratio

    if mode == "vr_opt":
        # Idealized FDS + loss-regularized variational readout (Theorem 2)
        V_sq = np.cosh(2 * r) - em2s2 * np.sinh(2 * r)
        V_in = lam_in + (1.0 - lam_in) * V_sq
        ratio = (V_in + lt) / (2.0 * K) + (V_in * lt / (V_in + lt)) * (K / 2.0)
        return gfac * S_sql * ratio

    raise ValueError(mode)


def classical_floor_psd(f, det):
    """
    Calibrated smooth analytical seismic + Newtonian + suspension thermal + coating Brownian
    noise floor matching published detector noise budgets (Buikema20, Ganapathy23, Hild11, Srivastava22).
    """
    # Coating Brownian ~ f^{-1}, suspension thermal ~ f^{-5}, seismic/NN ~ f^{-14}
    f0 = 100.0
    s_coat = det["asd_coat_100"] ** 2 * (f0 / f) ** 1.0
    s_susp = det["asd_susp_20"] ** 2 * (20.0 / f) ** 4.8
    s_seis = det["asd_seis_10"] ** 2 * (10.0 / f) ** 14.0
    return s_coat + s_susp + s_seis


def compute_bns_range_mpc(f, psd, m1=1.4, m2=1.4, snr_thresh=8.0):
    """
    Standard Finn-Chernoff / Cutler-Flanagan orientation-averaged inspiral range (Mpc),
    truncated strictly at Schwarzschild ISCO f_ISCO = c^3 / (6^{3/2} pi G M_tot).
    """
    M_tot = m1 + m2
    Mc = (m1 * m2) ** (3.0 / 5.0) / (M_tot ** (1.0 / 5.0))
    f_isco = 1.0 / (6.0 ** 1.5 * math.pi * GM_SUN_C3 * M_tot)
    mask = (f >= f[0]) & (f <= f_isco)
    fm = f[mask]
    pm = psd[mask]
    I7 = np.trapezoid((fm ** (-7.0 / 3.0)) / pm, fm)
    # Optimal face-on horizon distance D_H = (1 / snr_thresh) * sqrt(5/6) * (1/pi^{2/3}) * c * (G Mc/c^3)^{5/6} * sqrt(I7)
    # Standard Finn-Chernoff angle-averaged SenseMon range = D_H / 2.2641
    pref = math.sqrt(5.0 / 6.0) / (math.pi ** (2.0 / 3.0)) * C_LIGHT * ((GM_SUN_C3 * Mc) ** (5.0 / 6.0))
    D_horizon_m = (pref / snr_thresh) * math.sqrt(4.0 * I7)  # factor 4 from rho^2 = 4 int |h|^2 / Sn df
    # Wait: check standard formula. |h_opt(f)|^2 = (5/(24 pi^{4/3})) * (c/D)^2 * (G Mc/c^3)^{5/3} * f^{-7/3}
    # => rho_opt^2 = 4 * int |h_opt|^2 / Sn df = (5 / (6 pi^{4/3})) * (c/D)^2 * (G Mc/c^3)^{5/3} * I7
    # So D_horizon = (1/snr_thresh) * sqrt(5/6) * pi^{-2/3} * c * (G Mc/c^3)^{5/6} * sqrt(I7) (NO extra factor of 2.).
    D_horizon_m = (pref / snr_thresh) * math.sqrt(I7)
    D_sensemon_mpc = (D_horizon_m / 2.2641) / MPC_M
    return float(D_sensemon_mpc), float(D_horizon_m / MPC_M), float(f_isco)


def get_detectors():
    # Published parameters: Ganapathy23O4 (PRX 2023), Buikema20O3 (PRD 2020), Acernese23VirgoFDS (PRL 2023),
    # Hild11ETD / Branchesi23ET (ET xylophone), Srivastava22CE (CE 40 km).
    def calc_fsql(P_arm, m, L, f_p, lam_opt=1064e-9):
        # Solve K(f_sql) = 1 exactly
        res = optimize.brentq(lambda ff: kimble_K(ff, P_arm, m, L, f_p, lam_opt) - 1.0, 0.5, 500.0)
        return float(res)

    dets = {
        "aLIGO_O4": {
            "label": "aLIGO O4 (300 m FC)",
            "L": 4000.0, "m": 40.0, "P_arm": 370e3, "f_p": 450.0, "lam_opt": 1064e-9,
            "L_f": 298.0, "lam_rt": 60e-6, "lam_in": 0.08, "lam_out": 0.14,
            "sigma_phi": 0.030, "sq_inj_db": 12.0, "f_min": 10.0,
            "asd_coat_100": 4.2e-24, "asd_susp_20": 1.6e-23, "asd_seis_10": 1.8e-22,
        },
        "aLIGO_Aplus": {
            "label": "aLIGO A+ Design",
            "L": 4000.0, "m": 40.0, "P_arm": 750e3, "f_p": 450.0, "lam_opt": 1064e-9,
            "L_f": 298.0, "lam_rt": 40e-6, "lam_in": 0.04, "lam_out": 0.07,
            "sigma_phi": 0.015, "sq_inj_db": 12.0, "f_min": 10.0,
            "asd_coat_100": 1.9e-24, "asd_susp_20": 6.5e-24, "asd_seis_10": 7.0e-23,
        },
        "Virgo_O4": {
            "label": "Adv. Virgo O4 (285 m FC)",
            "L": 3000.0, "m": 42.0, "P_arm": 130e3, "f_p": 400.0, "lam_opt": 1064e-9,
            "L_f": 285.0, "lam_rt": 60e-6, "lam_in": 0.10, "lam_out": 0.16,
            "sigma_phi": 0.035, "sq_inj_db": 11.0, "f_min": 15.0,
            "asd_coat_100": 8.0e-24, "asd_susp_20": 3.5e-23, "asd_seis_10": 4.5e-22,
        },
        "ET_LF": {
            "label": "ET-LF (10 km FC)",
            "L": 10000.0, "m": 211.0, "P_arm": 18e3, "f_p": 15.0, "lam_opt": 1550e-9,
            "L_f": 10000.0, "lam_rt": 60e-6, "lam_in": 0.03, "lam_out": 0.05,
            "sigma_phi": 0.012, "sq_inj_db": 12.0, "f_min": 3.0, "geom_factor": 4.0 / 3.0,
            "asd_coat_100": 3.5e-25, "asd_susp_20": 2.2e-24, "asd_seis_10": 4.0e-24,
        },
        "ET_HF": {
            "label": "ET-HF (300 m FC)",
            "L": 10000.0, "m": 200.0, "P_arm": 3.0e6, "f_p": 500.0, "lam_opt": 1064e-9,
            "L_f": 300.0, "lam_rt": 40e-6, "lam_in": 0.03, "lam_out": 0.05,
            "sigma_phi": 0.012, "sq_inj_db": 12.0, "f_min": 10.0, "geom_factor": 4.0 / 3.0,
            "asd_coat_100": 2.2e-25, "asd_susp_20": 4.5e-24, "asd_seis_10": 1.2e-22,
        },
        "CE_40km": {
            "label": "Cosmic Explorer (40 km)",
            "L": 40000.0, "m": 320.0, "P_arm": 1.5e6, "f_p": 450.0, "lam_opt": 1064e-9,
            "L_f": 4000.0, "lam_rt": 40e-6, "lam_in": 0.03, "lam_out": 0.05,
            "sigma_phi": 0.012, "sq_inj_db": 12.0, "f_min": 5.0,
            "asd_coat_100": 1.4e-25, "asd_susp_20": 7.0e-25, "asd_seis_10": 6.0e-24,
        },
    }
    for d in dets.values():
        d["f_sql"] = calc_fsql(d["P_arm"], d["m"], d["L"], d["f_p"], d["lam_opt"])
    return dets


def et_xylophone_psd(f, dets, mode="fds"):
    # Optimal inverse-variance combination of ET-LF and ET-HF (1/S_tot = 1/S_LF + 1/S_HF)
    # Single L-equivalent of 1 xylophone pair in the triangle (3 detectors give sqrt(3) in network)
    s_lf = detector_quantum_psd(f, dets["ET_LF"], mode) + classical_floor_psd(f, dets["ET_LF"])
    s_hf = detector_quantum_psd(f, dets["ET_HF"], mode) + classical_floor_psd(f, dets["ET_HF"])
    return 1.0 / (1.0 / s_lf + 1.0 / s_hf)


def verify_module5(dets):
    t0 = time.time()
    results = {}
    bound_checks_passed = 0

    for name in ["aLIGO_O4", "aLIGO_Aplus", "Virgo_O4", "CE_40km"]:
        d = dets[name]
        f = np.geomspace(d["f_min"], 3000.0, 4000)
        s_cl = classical_floor_psd(f, d)
        s_q0 = detector_quantum_psd(f, d, "unsq")
        s_qfis = detector_quantum_psd(f, d, "fis")
        s_qfds = detector_quantum_psd(f, d, "fds")

        s_tot0 = s_cl + s_q0
        s_totfis = s_cl + s_qfis
        s_totfds = s_cl + s_qfds

        r_bns0, h_bns0, f_isco_bns = compute_bns_range_mpc(f, s_tot0, 1.4, 1.4)
        r_bnsfis, _, _ = compute_bns_range_mpc(f, s_totfis, 1.4, 1.4)
        r_bnsfds, h_bnsfds, _ = compute_bns_range_mpc(f, s_totfds, 1.4, 1.4)

        r_bbh0, _, f_isco_bbh = compute_bns_range_mpc(f, s_tot0, 30.0, 30.0)
        r_bbhfds, _, _ = compute_bns_range_mpc(f, s_totfds, 30.0, 30.0)

        # Theorem 5 pointwise bound verification on BNS and BBH bands
        for (m1, m2, r0, rfds, f_hi) in [
            (1.4, 1.4, r_bns0, r_bnsfds, f_isco_bns),
            (30.0, 30.0, r_bbh0, r_bbhfds, f_isco_bbh),
        ]:
            mask = (f >= d["f_min"]) & (f <= f_hi)
            eta_cl = s_cl[mask] / s_q0[mask]
            kap_sq = s_qfds[mask] / s_q0[mask]
            pointwise_ratio = (1.0 + eta_cl) / (kap_sq + eta_cl)
            g_snr_sq = (rfds / r0) ** 2
            lo_bnd = float(np.min(pointwise_ratio))
            hi_bnd = float(np.max(pointwise_ratio))
            assert lo_bnd - 1e-12 <= g_snr_sq <= hi_bnd + 1e-12, f"Bound failed on {name}"
            bound_checks_passed += 1

        # High-frequency observed squeezing (at 1000 Hz, quantum-only)
        idx1k = np.argmin(np.abs(f - 1000.0))
        sq_hf_db = float(-10.0 * math.log10(s_qfds[idx1k] / s_q0[idx1k]))
        idx_sql = np.argmin(np.abs(f - d["f_sql"]))
        sq_sql_db = float(-10.0 * math.log10(s_qfds[idx_sql] / s_q0[idx_sql]))

        results[name] = {
            "f_sql_hz": round(d["f_sql"], 2),
            "sq_1000hz_db": round(sq_hf_db, 2),
            "sq_at_fsql_db": round(sq_sql_db, 2),
            "bns_range_unsq_mpc": round(r_bns0, 1),
            "bns_range_fis_mpc": round(r_bnsfis, 1),
            "bns_range_fds_mpc": round(r_bnsfds, 1),
            "bns_vol_gain_fds": round((r_bnsfds / r_bns0) ** 3, 2),
            "bbh30_range_unsq_mpc": round(r_bbh0, 1),
            "bbh30_range_fds_mpc": round(r_bbhfds, 1),
            "bbh30_vol_gain_fds": round((r_bbhfds / r_bbh0) ** 3, 2),
        }

    # Einstein Telescope xylophone (single L-equivalent; full triangle adds sqrt(3) in SNR)
    f_et = np.geomspace(3.0, 3000.0, 4000)
    s_et0 = et_xylophone_psd(f_et, dets, "unsq")
    s_etfis = et_xylophone_psd(f_et, dets, "fis")
    s_etfds = et_xylophone_psd(f_et, dets, "fds")
    r_et0, _, _ = compute_bns_range_mpc(f_et, s_et0, 1.4, 1.4)
    r_etfis, _, _ = compute_bns_range_mpc(f_et, s_etfis, 1.4, 1.4)
    r_etfds, _, _ = compute_bns_range_mpc(f_et, s_etfds, 1.4, 1.4)
    r_et_bbh0, _, _ = compute_bns_range_mpc(f_et, s_et0, 30.0, 30.0)
    r_et_bbhfds, _, _ = compute_bns_range_mpc(f_et, s_etfds, 30.0, 30.0)
    results["ET_xylophone_1pair"] = {
        "f_sql_lf_hz": round(dets["ET_LF"]["f_sql"], 2),
        "f_sql_hf_hz": round(dets["ET_HF"]["f_sql"], 2),
        "bns_range_unsq_mpc": round(r_et0, 1),
        "bns_range_fis_mpc": round(r_etfis, 1),
        "bns_range_fds_mpc": round(r_etfds, 1),
        "bns_vol_gain_fds": round((r_etfds / r_et0) ** 3, 2),
        "bbh30_range_unsq_mpc": round(r_et_bbh0, 1),
        "bbh30_range_fds_mpc": round(r_et_bbhfds, 1),
        "bbh30_vol_gain_fds": round((r_et_bbhfds / r_et_bbh0) ** 3, 2),
    }

    # Also verify exact ARB asymptotic volume gain G_V = V_eff^{-3/2} at 3, 6, 10 dB
    arb_vol_err = 0.0
    for db_s in ["3", "6", "10"]:
        v = arb(10) ** (-arb(db_s) / 10)
        gv = v ** (arb(-3) / 2)
        gv_check = (1 / v.sqrt()) ** 3
        arb_vol_err = max(arb_vol_err, arb_upper(gv - gv_check))
    assert arb_vol_err < 1e-70

    return {
        "detectors": results,
        "bound_checks_passed": bound_checks_passed,
        "arb_vol_gain_err": arb_vol_err,
        "elapsed_s": round(time.time() - t0, 3),
    }


# ==============================================================================
# PLOTTING ALL 12 PURE-BLACK-TEXT VECTOR PDF FIGURES
# ==============================================================================
C_NAVY = "#1B4F72"
C_RED = "#B03A2E"
C_TEAL = "#117A65"
C_GOLD = "#B7950B"
C_PURP = "#6C3483"
C_SLATE = "#4D5656"


def make_all_figures(dets, summary):
    set_pub_style()

    # ---------- FIG 01: Symplectic SQL, FIS, FDS, VR & Exact Constant-Angle Floor ----------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.1))
    K = np.geomspace(0.03, 30.0, 800)
    r10 = db_to_r(10.0)
    unsq = (1.0 + K**2) / (2.0 * K)
    fis0 = (np.exp(-2 * r10) + K**2 * np.exp(2 * r10)) / (2.0 * K)
    phi_pi4 = np.pi / 4.0
    fis45 = ((1.0 + K**2) / (2.0 * K)) * (np.cosh(2 * r10) - np.sinh(2 * r10) * np.cos(2 * (phi_pi4 - np.arctan(K))))
    fds = unsq * np.exp(-2 * r10)
    qcrb = np.exp(-2 * r10) / (2.0 * K)

    ax1.loglog(K, unsq, color=C_SLATE, ls="--", lw=1.6, label=r"Unsqueezed ($r=0$)")
    ax1.loglog(K, fis0, color=C_RED, ls="-.", lw=1.7, label=r"FIS $\phi=0$ ($10\,\mathrm{dB}$)")
    ax1.loglog(K, fis45, color=C_GOLD, ls="-", lw=1.7, label=r"FIS $\phi=\pi/4$ ($10\,\mathrm{dB}$)")
    ax1.loglog(K, fds, color=C_NAVY, ls="-", lw=2.0, label=r"Optimal FDS ($10\,\mathrm{dB}$)")
    ax1.loglog(K, qcrb, color=C_TEAL, ls=":", lw=2.0, label=r"Variational readout / QCRB")
    ax1.axhline(1.0, color="#000000", ls="-", lw=0.9, alpha=0.8)
    ax1.text(7.2, 1.25, "Free-mass SQL", fontsize=8.3, color="#000000")
    ax1.set_xlim(0.03, 30.0)
    ax1.set_ylim(0.006, 95.0)
    ax1.set_xlabel(r"Kimble coupling $\mathcal{K}(\Omega)$")
    ax1.set_ylabel(r"Normalized noise $S_h(\Omega)/S_h^{\mathrm{SQL}}(\Omega)$")
    ax1.set_title(r"(a) Exact symplectic noise regimes ($10\,\mathrm{dB}$)")
    ax1.grid(True, which="major")
    ax1.legend(loc="upper center", ncol=1, fontsize=7.6)

    phis = np.linspace(0.0, np.pi / 2.0, 400)
    for db, col, ls in [(3.0, C_TEAL, "-"), (6.0, C_GOLD, "--"), (10.0, C_NAVY, "-"), (15.0, C_RED, "-.")]:
        rr = db_to_r(db)
        s2r = np.sinh(2 * rr)
        y = np.sqrt(1.0 + (s2r * np.sin(2 * phis))**2) - s2r * np.sin(2 * phis)
        ax2.semilogy(np.degrees(phis), y, color=col, ls=ls, lw=1.9, label=rf"{int(db)}$\,\mathrm{{dB}}$ squeezing")
    ax2.axhline(1.0, color="#000000", ls=":", lw=0.9)
    ax2.set_xlim(0.0, 90.0)
    ax2.set_ylim(0.005, 1.45)
    ax2.set_xlabel(r"Constant squeeze angle $\phi$ (deg)")
    ax2.set_ylabel(r"Exact minimum $\min_{\Omega}\,S_h^{\mathrm{FIS}}/S_h^{\mathrm{SQL}}$")
    ax2.set_title(r"(b) Exact constant-angle SQL-beating floor")
    ax2.grid(True, which="major")
    ax2.legend(loc="lower center", fontsize=8.0)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig01_symplectic_sql_fis_fds_vr.pdf")
    plt.close(fig)

    # ---------- FIG 02: Frequency-Domain ASD & SQL-Beating Bandwidth ----------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.1))
    f = np.geomspace(8.0, 3000.0, 800)
    d0 = dets["aLIGO_Aplus"]
    K_f = kimble_K(f, d0["P_arm"], d0["m"], d0["L"], d0["f_p"])
    Ssql = sh_sql(f, d0["m"], d0["L"])
    ax1.loglog(f, np.sqrt(Ssql), color="#000000", ls="--", lw=1.3, label=r"Free-mass SQL")
    ax1.loglog(f, np.sqrt(Ssql * (1 + K_f**2) / (2 * K_f)), color=C_SLATE, lw=1.6, label=r"Unsqueezed ($750\,\mathrm{kW}$)")
    ax1.loglog(f, np.sqrt(Ssql * (np.exp(-2 * r10) + K_f**2 * np.exp(2 * r10)) / (2 * K_f)), color=C_RED, ls="-.", lw=1.6, label=r"FIS $\phi=0$ ($10\,\mathrm{dB}$)")
    ax1.loglog(f, np.sqrt(Ssql * (1 + K_f**2) / (2 * K_f) * np.exp(-2 * r10)), color=C_NAVY, lw=2.0, label=r"Lossless FDS ($10\,\mathrm{dB}$)")
    ax1.loglog(f, np.sqrt(Ssql / (2 * K_f) * np.exp(-2 * r10)), color=C_TEAL, ls=":", lw=2.0, label=r"QCRB / Variational readout")
    ax1.set_xlim(8.0, 3000.0)
    ax1.set_ylim(2.0e-25, 2.0e-22)
    ax1.set_xlabel(r"Frequency $f$ (Hz)")
    ax1.set_ylabel(r"Strain ASD $\sqrt{S_h(f)}$ ($\mathrm{Hz}^{-1/2}$)")
    ax1.set_title(r"(a) Tuned RSE quantum noise ($750\,\mathrm{kW}$, $f_p=450\,\mathrm{Hz}$)")
    ax1.grid(True, which="major")
    ax1.legend(loc="upper right", fontsize=7.8)

    dbs = np.linspace(0.5, 15.0, 300)
    f_lo, f_hi = [], []
    for db in dbs:
        e2r = 10.0 ** (db / 10.0)
        Km = e2r - math.sqrt(e2r**2 - 1.0)
        Kp = e2r + math.sqrt(e2r**2 - 1.0)
        # Solve K(f) = Kp (lower freq) and K(f) = Km (upper freq)
        fl = optimize.brentq(lambda ff: kimble_K(ff, d0["P_arm"], d0["m"], d0["L"], d0["f_p"]) - Kp, 1.0, 1000.0)
        fh = optimize.brentq(lambda ff: kimble_K(ff, d0["P_arm"], d0["m"], d0["L"], d0["f_p"]) - Km, 1.0, 4000.0)
        f_lo.append(fl)
        f_hi.append(fh)
    ax2.fill_between(dbs, f_lo, f_hi, color=C_NAVY, alpha=0.16, label=r"Sub-SQL band ($S_h < S_h^{\mathrm{SQL}}$)")
    ax2.semilogy(dbs, f_lo, color=C_NAVY, lw=1.9, label=r"Lower edge $f_-(\mathcal{K}_+)$")
    ax2.semilogy(dbs, f_hi, color=C_TEAL, ls="--", lw=1.9, label=r"Upper edge $f_+(\mathcal{K}_-)$")
    ax2.axhline(d0["f_sql"], color="#000000", ls=":", lw=1.0)
    ax2.text(0.8, d0["f_sql"] * 1.13, rf"$f_{{\mathrm{{SQL}}}} = {d0['f_sql']:.1f}\,\mathrm{{Hz}}$", fontsize=8.4, color="#000000")
    ax2.set_xlim(0.5, 15.0)
    ax2.set_ylim(8.0, 600.0)
    ax2.set_xlabel(r"Squeezing level (dB)")
    ax2.set_ylabel(r"Frequency $f$ (Hz)")
    ax2.set_title(r"(b) Exact FDS sub-SQL frequency band")
    ax2.grid(True, which="major")
    ax2.legend(loc="upper left", fontsize=8.0)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig02_fds_bandwidth_qcrb_map.pdf")
    plt.close(fig)

    # ---------- FIG 03: Phase-Jitter Turnover & Irreducible Ceiling Map ----------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.1))
    inj_db = np.linspace(0.0, 22.0, 400)
    rs = np.array([db_to_r(x) for x in inj_db])
    lam_t = 0.10
    for sig_mr, col, ls in [(0.0, "#000000", ":"), (10.0, C_TEAL, "-"), (30.0, C_NAVY, "-"), (60.0, C_GOLD, "--"), (100.0, C_RED, "-.")]:
        sig = sig_mr * 1e-3
        em2s2 = math.exp(-2.0 * sig**2)
        V = lam_t + (1.0 - lam_t) * (np.cosh(2 * rs) - em2s2 * np.sinh(2 * rs))
        ax1.plot(inj_db, var_to_db(V), color=col, ls=ls, lw=1.8, label=rf"$\sigma_\phi = {int(sig_mr)}\,\mathrm{{mrad}}$")
        if sig > 0:
            r_st = 0.25 * math.log((1 + em2s2) / (1 - em2s2))
            db_st = 20.0 / math.log(10.0) * r_st
            V_st = lam_t + (1.0 - lam_t) * math.sqrt(1.0 - em2s2**2)
            if db_st <= 22.0:
                ax1.plot(db_st, var_to_db(V_st), "o", color=col, ms=5.5, mec="#000000", mew=0.7)
    ax1.axhline(0.0, color="#000000", lw=0.8, ls="-")
    ax1.set_xlim(0.0, 22.0)
    ax1.set_ylim(-2.0, 10.8)
    ax1.set_xlabel(r"Injected squeezing (dB)")
    ax1.set_ylabel(r"Measured quantum noise reduction (dB)")
    ax1.set_title(r"(a) Exact phase-jitter turnover ($\Lambda_{\mathrm{tot}}=10\%$)")
    ax1.grid(True)
    ax1.legend(loc="lower left", fontsize=7.9)

    L_grid = np.linspace(0.005, 0.35, 220)
    S_grid = np.linspace(0.0, 0.09, 220)
    LL, SS = np.meshgrid(L_grid, S_grid)
    Vmin_grid = LL + (1.0 - LL) * np.sqrt(1.0 - np.exp(-4.0 * SS**2))
    DB_grid = var_to_db(Vmin_grid)
    levels = [4, 5, 6, 8, 10, 12, 15]
    cs = ax2.contour(LL * 100.0, SS * 1e3, DB_grid, levels=levels, colors=C_NAVY, linewidths=1.3)
    manual_pos = [
        (32.5, 52.0),   # 4 dB
        (24.0, 58.0),   # 5 dB
        (15.5, 62.0),   # 6 dB
        (8.2, 50.0),    # 8 dB
        (4.6, 32.0),    # 10 dB
        (2.8, 19.0),    # 12 dB
        (1.4, 7.5),     # 15 dB
    ]
    ax2.clabel(cs, fmt=r"%d dB", fontsize=8.0, colors="#000000", manual=manual_pos)
    hw = [
        ("aLIGO O4", 20.9, 30.0, C_RED, (6, 4), False),
        ("Virgo O4", 24.4, 35.0, C_GOLD, (-18, 8), False),
        ("aLIGO A+", 10.7, 15.0, C_TEAL, (7, 4), False),
        ("ET / CE", 7.8, 12.0, C_PURP, (28, -22), True),
    ]
    for nm, lx, sy, col, off, use_arr in hw:
        ax2.plot(lx, sy, "s", color=col, ms=6.0, mec="#000000", mew=0.8, zorder=6)
        kw = {"arrowprops": dict(arrowstyle="-", color="#000000", lw=0.75, shrinkA=1, shrinkB=3)} if use_arr else {}
        ax2.annotate(nm, (lx, sy), xytext=off, textcoords="offset points", fontsize=8.0, color="#000000", zorder=7, **kw)
    ax2.set_xlim(0.5, 35.0)
    ax2.set_ylim(0.0, 90.0)
    ax2.set_xlabel(r"Total optical loss $\Lambda_{\mathrm{tot}}$ (%)")
    ax2.set_ylabel(r"RMS phase jitter $\sigma_\phi$ (mrad)")
    ax2.set_title(r"(b) Irreducible squeezing ceiling $V_{\min}(\Lambda_{\mathrm{tot}},\sigma_\phi)$")
    ax2.grid(True)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig03_phase_jitter_optimal_squeezing.pdf")
    plt.close(fig)

    # ---------- FIG 04: Injection vs Readout Loss Asymmetry & Loss-Regularized VR ----------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.1))
    K = np.geomspace(0.05, 30.0, 600)
    e2r = 10.0 ** (-10.0 / 10.0)  # 10 dB ideal
    # Case 1: 10% injection loss only; Case 2: 10% readout loss only
    V_inj10 = 0.10 + 0.90 * e2r
    S_inj10 = ((1 + K**2) / (2 * K)) * V_inj10
    lt10 = 0.10 / 0.90
    S_out10 = ((1 + K**2) / (2 * K)) * e2r + lt10 / (2 * K)
    S_ideal = ((1 + K**2) / (2 * K)) * e2r

    ax1.loglog(K, S_ideal, color=C_SLATE, ls=":", lw=1.6, label=r"Lossless FDS ($10\,\mathrm{dB}$)")
    ax1.loglog(K, S_inj10, color=C_RED, lw=1.9, label=r"Injection loss $\Lambda_{\mathrm{in}}=10\%$, $\Lambda_{\mathrm{out}}=0$")
    ax1.loglog(K, S_out10, color=C_NAVY, ls="--", lw=1.9, label=r"Readout loss $\Lambda_{\mathrm{in}}=0$, $\Lambda_{\mathrm{out}}=10\%$")
    ax1.axhline(1.0, color="#000000", lw=0.9)
    ax1.set_xlim(0.05, 30.0)
    ax1.set_ylim(0.08, 12.0)
    ax1.set_xlabel(r"Kimble coupling $\mathcal{K}(\Omega)$")
    ax1.set_ylabel(r"Normalized noise $S_h(\Omega)/S_h^{\mathrm{SQL}}(\Omega)$")
    ax1.set_title(r"(a) Exact injection vs readout loss asymmetry")
    ax1.grid(True, which="major")
    ax1.legend(loc="upper center", fontsize=7.9)

    # Panel (b): Loss-regularized VR vs Naive VR vs FDS at lam_in=5%, lam_out=5%, 10 dB
    V_in5 = 0.05 + 0.95 * e2r
    lt5 = 0.05 / 0.95
    S_fds5 = ((1 + K**2) / (2 * K)) * V_in5 + lt5 / (2 * K)
    S_vr_naive = (V_in5 + lt5 * (1 + K**2)) / (2 * K)
    S_vr_opt = (V_in5 + lt5) / (2 * K) + (V_in5 * lt5 / (V_in5 + lt5)) * (K / 2.0)
    ax2.loglog(K, S_fds5, color=C_NAVY, lw=1.8, label=r"Fixed $\zeta=\pi/2$ FDS")
    ax2.loglog(K, S_vr_naive, color=C_RED, ls="-.", lw=1.8, label=r"Naive VR ($\cot\zeta=\mathcal{K}$)")
    ax2.loglog(K, S_vr_opt, color=C_TEAL, lw=2.1, label=r"Optimal loss-reg. VR ($\cot\zeta_*$)")
    fl_vr = math.sqrt(V_in5 * lt5)
    ax2.axhline(fl_vr, color="#000000", ls=":", lw=1.1)
    ax2.text(0.06, fl_vr * 0.72, rf"Exact VR floor $\sqrt{{V_{{\mathrm{{in}}}}\tilde{{\Lambda}}_{{\mathrm{{out}}}}}} = {fl_vr:.3f}$", fontsize=8.0, color="#000000")
    ax2.axhline(1.0, color="#000000", lw=0.8)
    ax2.set_xlim(0.05, 30.0)
    ax2.set_ylim(0.04, 8.0)
    ax2.set_xlabel(r"Kimble coupling $\mathcal{K}(\Omega)$")
    ax2.set_ylabel(r"Normalized noise $S_h(\Omega)/S_h^{\mathrm{SQL}}(\Omega)$")
    ax2.set_title(r"(b) Loss-regularized variational readout ($\Lambda_{\mathrm{in}}=\Lambda_{\mathrm{out}}=5\%$)")
    ax2.grid(True, which="major")
    ax2.legend(loc="upper right", fontsize=7.9)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig04_loss_asymmetry_var_readout.pdf")
    plt.close(fig)

    # ---------- FIG 05: Filter Cavity Rotation Matching & 3-Term Dephasing Decomposition ----------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.1))
    d_o4 = dets["aLIGO_O4"]
    f = np.geomspace(8.0, 2000.0, 800)
    om = 2 * np.pi * f
    K_o4 = kimble_K(f, d_o4["P_arm"], d_o4["m"], d_o4["L"], d_o4["f_p"])
    alpha_opt = np.arctan(K_o4)
    om0_o4 = 2 * np.pi * summary["module3"]["o4_f0_hz"]
    gf = om0_o4 / math.sqrt(2.0)
    Df = -gf
    alpha_fc_lossless = np.arctan((om0_o4**2) / (om**2))

    ax1.semilogx(f, np.degrees(alpha_opt), color=C_NAVY, lw=2.0, label=r"Exact RSE target $\arctan\mathcal{K}(f)$")
    ax1.semilogx(f, np.degrees(alpha_fc_lossless), color=C_RED, ls="--", lw=1.7, label=r"Single FC $\arctan(f_0^2/f^2)$")
    ax1_r = ax1.twinx()
    err_mrad = (alpha_fc_lossless - alpha_opt) * 1e3
    ax1_r.semilogx(f, err_mrad, color=C_TEAL, ls="-.", lw=1.6, label=r"Mismatch $\Delta\alpha$ (mrad)")
    f_star = (2.0 * summary["module3"]["o4_f0_hz"]**4 * d_o4["f_p"]**2) ** (1.0 / 6.0)
    ax1_r.plot(f_star, summary["module3"]["o4_finite_gamma_peak_mrad"], "o", color=C_TEAL, ms=5.5, mec="#000000")
    ax1_r.set_ylabel(r"Rotation error $\alpha_{\mathrm{fc}}-\alpha_{\mathrm{opt}}$ (mrad)", color="#000000")
    ax1_r.tick_params(axis="y", colors="#000000")
    ax1_r.set_ylim(0.0, 14.0)
    ax1.set_xlim(8.0, 2000.0)
    ax1.set_ylim(0.0, 95.0)
    ax1.set_xlabel(r"Frequency $f$ (Hz)")
    ax1.set_ylabel(r"Squeezing rotation angle (deg)")
    ax1.set_title(r"(a) Single-FC matching & 3-term AM-GM error peak")
    ax1.grid(True, which="major")
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1_r.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="center right", fontsize=7.6)

    # Panel (b): 3-term exact decomposition for aLIGO O4 300 m FC at 12 dB injected
    gl = C_LIGHT * d_o4["lam_rt"] / (4.0 * d_o4["L_f"])
    rp = fc_reflection_np(om, gf, gl, Df)
    rm = fc_reflection_np(-om, gf, gl, Df)
    rho_p, rho_m = np.abs(rp), np.abs(rm)
    Rbar = 0.5 * (rho_p**2 + rho_m**2)
    r12 = db_to_r(12.0)
    term_loss = 1.0 - Rbar
    term_sq = rho_p * rho_m * math.exp(-2 * r12)
    term_deph = 0.5 * (rho_p - rho_m)**2 * math.cosh(2 * r12)
    V_tot_fc = term_loss + term_sq + term_deph
    V_worse = 1.0 - np.minimum(rho_p**2, rho_m**2)

    ax2.loglog(f, V_tot_fc, color=C_NAVY, lw=2.1, label=r"Total $V_{\mathrm{fc}}^{\mathrm{aligned}}$ ($12\,\mathrm{dB}$)")
    ax2.loglog(f, term_loss, color=C_RED, ls="--", lw=1.6, label=r"Vacuum loss $1-\bar{R}$")
    ax2.loglog(f, term_sq, color=C_TEAL, ls="-.", lw=1.6, label=r"Surviving $\rho_+\rho_- e^{-2r}$")
    ax2.loglog(f, term_deph, color=C_GOLD, ls=":", lw=1.9, label=r"Dephasing $\frac{1}{2}(\rho_+-\rho_-)^2\cosh 2r$")
    ax2.loglog(f, V_worse, color="#000000", ls="-", lw=1.2, alpha=0.85, label=r"Exact floor $1-\min(\rho_+^2,\rho_-^2)$")
    ax2.set_xlim(8.0, 500.0)
    ax2.set_ylim(2e-4, 1.0)
    ax2.set_xlabel(r"Frequency $f$ (Hz)")
    ax2.set_ylabel(r"Normalized quadrature variance")
    ax2.set_title(r"(b) Exact 3-term filter-cavity decomposition (O4, $298\,\mathrm{m}$)")
    ax2.grid(True, which="major")
    ax2.legend(loc="lower left", fontsize=7.5)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig05_filter_cavity_rotation_matching.pdf")
    plt.close(fig)

    # ---------- FIG 06: Resonant Squeezing Optimum & Minimum Filter-Cavity Length Law ----------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.1))
    inj_db = np.linspace(0.0, 20.0, 400)
    rs = np.array([db_to_r(x) for x in inj_db])
    om_res = gf  # Omega = |Delta_f| = gamma_f for aLIGO O4 f_sql=44.2 Hz
    for Lf, col, ls in [(50.0, C_RED, "-."), (100.0, C_GOLD, "--"), (300.0, C_NAVY, "-"), (1000.0, C_TEAL, "-"), (10000.0, C_PURP, ":")]:
        gl_i = C_LIGHT * 60e-6 / (4.0 * Lf)
        rp_i = abs(fc_reflection_np(om_res, gf, gl_i, Df))
        rm_i = abs(fc_reflection_np(-om_res, gf, gl_i, Df))
        Rb_i = 0.5 * (rp_i**2 + rm_i**2)
        V_i = (1 - Rb_i) + rp_i * rm_i * np.exp(-2 * rs) + 0.5 * (rp_i - rm_i)**2 * np.cosh(2 * rs)
        ax1.plot(inj_db, var_to_db(V_i), color=col, ls=ls, lw=1.8, label=rf"$L_f = {int(Lf)}\,\mathrm{{m}}$")
        r_opt_i = 0.5 * math.log((rp_i + rm_i) / abs(rp_i - rm_i))
        db_opt_i = 20.0 / math.log(10.0) * r_opt_i
        V_fl_i = 1.0 - min(rp_i**2, rm_i**2)
        if db_opt_i <= 20.0:
            ax1.plot(db_opt_i, var_to_db(V_fl_i), "o", color=col, ms=5.0, mec="#000000", mew=0.7)
    ax1.axhline(0.0, color="#000000", lw=0.8)
    ax1.set_xlim(0.0, 20.0)
    ax1.set_ylim(-1.0, 17.5)
    ax1.set_xlabel(r"Injected squeezing (dB)")
    ax1.set_ylabel(r"Resonant filter-cavity squeezing (dB)")
    ax1.set_title(r"(a) Exact worse-sideband optimum ($\Lambda_{\mathrm{rt}}=60\,\mathrm{ppm}$)")
    ax1.grid(True)
    ax1.legend(loc="upper left", fontsize=7.9)

    fsql_arr = np.geomspace(5.0, 120.0, 300)
    for target_db, col, ls in [(3.0, C_SLATE, ":"), (5.0, C_GOLD, "--"), (6.0, C_NAVY, "-"), (10.0, C_RED, "-.")]:
        eta = 10.0 ** (-target_db / 10.0)
        Lf_req = (C_LIGHT * 60e-6 / (2.0 * math.sqrt(2.0) * 2 * np.pi * fsql_arr)) * (1 + math.sqrt(1 - eta)) / (1 - math.sqrt(1 - eta))
        ax2.loglog(fsql_arr, Lf_req, color=col, ls=ls, lw=1.9, label=rf"Target ${int(target_db)}\,\mathrm{{dB}}$")
    hw_fc = [
        ("aLIGO O4", dets["aLIGO_O4"]["f_sql"], 298.0, C_NAVY, (8, -10)),
        ("Virgo O4", dets["Virgo_O4"]["f_sql"], 285.0, C_GOLD, (-48, -14)),
        ("ET-LF", dets["ET_LF"]["f_sql"], 10000.0, C_RED, (8, -3)),
        ("CE (4 km FC)", dets["CE_40km"]["f_sql"], 4000.0, C_TEAL, (8, 4)),
    ]
    for nm, fx, ly, col, off in hw_fc:
        ax2.plot(fx, ly, "D", color=col, ms=6.0, mec="#000000", mew=0.8)
        ax2.annotate(nm, (fx, ly), xytext=off, textcoords="offset points", fontsize=8.0, color="#000000")
    ax2.set_xlim(5.0, 120.0)
    ax2.set_ylim(30.0, 3.0e4)
    ax2.set_xlabel(r"Interferometer SQL frequency $f_{\mathrm{SQL}}$ (Hz)")
    ax2.set_ylabel(r"Minimum filter-cavity length $L_f^{\min}$ (m)")
    ax2.set_title(r"(b) Exact minimum length law ($\Lambda_{\mathrm{rt}}=60\,\mathrm{ppm}$)")
    ax2.grid(True, which="major")
    ax2.legend(loc="lower left", fontsize=8.0)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig06_filter_cavity_length_law.pdf")
    plt.close(fig)

    # ---------- FIG 07: Optical-Spring Root Locus & Routh-Hurwitz Stability Boundary ----------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.1))
    gam_f, gam_m_f, delt_f = 200.0, 20.0, 400.0
    a3_f = 2 * (gam_f + gam_m_f)
    a2_f = gam_f**2 + delt_f**2 + 4 * gam_f * gam_m_f
    a1_f = 2 * gam_m_f * (gam_f**2 + delt_f**2)
    Th_crit_f = (gam_m_f * gam_f * (gam_f**2 + delt_f**2) * (gam_f**2 + delt_f**2 + 4 * gam_m_f * (gam_f + gam_m_f))) / ((gam_f + gam_m_f)**2)
    Om_hopf_f = math.sqrt(gam_m_f / (gam_f + gam_m_f) * (gam_f**2 + delt_f**2))

    # Trace mechanical complex-conjugate poles cleanly (skip tiny real-axis split near a0=0)
    a0_sweep = np.linspace(0.015 * Th_crit_f, 2.2 * Th_crit_f, 500)
    mech_p, mech_m = [], []
    for a0 in a0_sweep:
        rts = np.roots([1.0, a3_f, a2_f, a1_f, a0])
        idx = np.argsort(np.real(rts))[-2:]
        r_pair = sorted(rts[idx], key=lambda z: np.imag(z))
        if abs(np.imag(r_pair[1])) > 1e-6:
            mech_m.append(r_pair[0])
            mech_p.append(r_pair[1])
    mech_p = np.array(mech_p)
    mech_m = np.array(mech_m)
    ax1.plot(np.real(mech_p), np.imag(mech_p), color=C_NAVY, lw=2.0, label=r"Optical-spring pole branch")
    ax1.plot(np.real(mech_m), np.imag(mech_m), color=C_NAVY, lw=2.0)
    ax1.axvline(0.0, color="#000000", ls="--", lw=1.0)
    ax1.plot([0.0, 0.0], [Om_hopf_f, -Om_hopf_f], "o", color=C_RED, ms=6.5, mec="#000000", label=r"Hopf crossing $\pm i\Omega_{\mathrm{Hopf}}$")
    ax1.axvspan(0.0, 35.0, color=C_RED, alpha=0.09, label=r"Unstable ($\operatorname{Re}s > 0$)")
    ax1.set_xlim(-30.0, 25.0)
    ax1.set_ylim(-240.0, 240.0)
    ax1.set_xlabel(r"Pole real part $\operatorname{Re}(s)$ ($\mathrm{s}^{-1}$)")
    ax1.set_ylabel(r"Pole imaginary part $\operatorname{Im}(s)$ ($\mathrm{s}^{-1}$)")
    ax1.set_title(r"(a) Optical-spring Hopf crossing ($\gamma_m/\gamma_{\mathrm{sr}}=0.1$)")
    ax1.grid(True)
    ax1.legend(loc="lower left", fontsize=7.8)

    x_del = np.linspace(0.05, 4.0, 300)
    for gm_rat, col, ls in [(0.02, C_RED, "-."), (0.05, C_GOLD, "--"), (0.10, C_NAVY, "-"), (0.25, C_TEAL, "-")]:
        y_crit = (gm_rat * (1.0 + x_del**2) * (1.0 + x_del**2 + 4.0 * gm_rat * (1.0 + gm_rat))) / ((1.0 + gm_rat)**2)
        ax2.semilogy(x_del, y_crit, color=col, ls=ls, lw=1.9, label=rf"$\gamma_m/\gamma_{{\mathrm{{sr}}}} = {gm_rat:.2f}$")
    ax2.set_xlim(0.05, 4.0)
    ax2.set_ylim(1e-2, 2e2)
    ax2.set_xlabel(r"Normalized detuning $\delta_{\mathrm{sr}}/\gamma_{\mathrm{sr}}$")
    ax2.set_ylabel(r"Critical coupling $\Theta_{\mathrm{crit}}/\gamma_{\mathrm{sr}}^4$")
    ax2.set_title("(b) Exact Routh\u2013Hurwitz stability boundaries")
    ax2.grid(True, which="major")
    ax2.legend(loc="upper left", fontsize=8.0)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig07_optical_spring_routh_hurwitz.pdf")
    plt.close(fig)

    # ---------- FIG 08: Buonanno-Chen Dual-Dip SQL Beating ----------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.1))
    g_dd = 2 * np.pi * 35.0
    d_dd = 2 * np.pi * 220.0
    th_dd = 4.2e8
    f_dd = np.geomspace(15.0, 1200.0, 1200)
    om_dd = 2 * np.pi * f_dd

    def sr_ratio_unsq(om, g, d, th):
        c21 = -2 * g * d * om**2 + 2 * g * th
        c22 = -(om**2) * (g**2 + om**2 - d**2) - th * d
        return (c21**2 + c22**2) / (4 * g * th * om**2 * (g**2 + om**2))

    y_tuned = sr_ratio_unsq(om_dd, g_dd, 0.0, th_dd)
    y_det1 = sr_ratio_unsq(om_dd, g_dd, 2 * np.pi * 160.0, th_dd)
    y_det2 = sr_ratio_unsq(om_dd, g_dd, d_dd, th_dd)
    y_det3 = sr_ratio_unsq(om_dd, g_dd, 2 * np.pi * 320.0, th_dd)

    ax1.loglog(f_dd, y_tuned, color=C_SLATE, ls="--", lw=1.5, label=r"Tuned ($\delta_{\mathrm{sr}}=0$)")
    ax1.loglog(f_dd, y_det1, color=C_TEAL, ls="-.", lw=1.7, label=r"$\delta_{\mathrm{sr}}/(2\pi)=160\,\mathrm{Hz}$")
    ax1.loglog(f_dd, y_det2, color=C_NAVY, lw=2.1, label=r"$\delta_{\mathrm{sr}}/(2\pi)=220\,\mathrm{Hz}$")
    ax1.loglog(f_dd, y_det3, color=C_RED, ls=":", lw=1.9, label=r"$\delta_{\mathrm{sr}}/(2\pi)=320\,\mathrm{Hz}$")
    # Mark exact Theorem 4 coupled resonances Omega_- and Omega_+
    fm_e, fp_e = summary["module4"]["exact_coupled_resonances_hz"]
    rm_e, rp_e = summary["module4"]["exact_coupled_resonance_ratios"]
    ax1.plot([fm_e, fp_e], [rm_e, rp_e], "o", color=C_RED, ms=6.0, mec="#000000", zorder=6, label=r"Exact resonances $\Omega_-,\Omega_+$")
    ax1.axhline(1.0, color="#000000", lw=0.9)
    ax1.set_xlim(15.0, 1200.0)
    ax1.set_ylim(0.03, 50.0)
    ax1.set_xlabel(r"Frequency $f$ (Hz)")
    ax1.set_ylabel(r"Zero-squeezing $S_h^{\mathrm{SR}}/S_h^{\mathrm{SQL}}$")
    ax1.set_title(r"(a) Exact zero-squeezing dual-dip SQL beating")
    ax1.grid(True, which="major")
    ax1.legend(loc="upper right", fontsize=7.6)

    # Panel (b): Sub-SQL dip depth at Omega_1 vs detuning across power levels
    d_hz = np.linspace(40.0, 500.0, 300)
    d_rad = 2 * np.pi * d_hz
    for th_val, lbl, col, ls in [
        (1e8, r"$\theta_{\mathrm{sr}}=1\times 10^{8}\,\mathrm{s}^{-3}$", C_GOLD, "--"),
        (4.2e8, r"$\theta_{\mathrm{sr}}=4.2\times 10^{8}\,\mathrm{s}^{-3}$", C_NAVY, "-"),
        (1.2e9, r"$\theta_{\mathrm{sr}}=1.2\times 10^{9}\,\mathrm{s}^{-3}$", C_TEAL, "-."),
    ]:
        r_om1 = g_dd / (4.0 * d_rad) + th_val / (4.0 * g_dd * d_rad**2)
        ax2.semilogy(d_hz, r_om1, color=col, ls=ls, lw=1.9, label=lbl)
    ax2.axhline(1.0, color="#000000", lw=0.9)
    ax2.fill_between(d_hz, 1e-2, 1.0, color=C_TEAL, alpha=0.08)
    ax2.text(370.0, 1.18, "SQL", fontsize=8.5, color="#000000")
    ax2.text(280.0, 0.035, "Sub-SQL ($r=0$)", fontsize=8.5, color="#000000")
    ax2.set_xlim(40.0, 500.0)
    ax2.set_ylim(0.02, 5.0)
    ax2.set_xlabel(r"SR detuning $\delta_{\mathrm{sr}}/(2\pi)$ (Hz)")
    ax2.set_ylabel(r"Exact ratio $S_h^{\mathrm{SR}}(\Omega_1)/S_h^{\mathrm{SQL}}(\Omega_1)$")
    ax2.set_title(r"(b) Exact cancellation depth $\frac{\gamma_{\mathrm{sr}}}{4\delta_{\mathrm{sr}}}+\frac{\theta_{\mathrm{sr}}}{4\gamma_{\mathrm{sr}}\delta_{\mathrm{sr}}^2}$")
    ax2.grid(True, which="major")
    ax2.legend(loc="lower left", fontsize=7.8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig08_buonanno_chen_dual_dip_sql.pdf")
    plt.close(fig)

    # ---------- FIG 09: Real aLIGO O4 & Advanced Virgo O4 Noise Budgets ----------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.1))
    for ax, key, title in [
        (ax1, "aLIGO_O4", r"(a) aLIGO O4 ($370\,\mathrm{kW}$, $298\,\mathrm{m}$ FC)"),
        (ax2, "Virgo_O4", r"(b) Advanced Virgo O4 ($130\,\mathrm{kW}$, $285\,\mathrm{m}$ FC)"),
    ]:
        d = dets[key]
        ff = np.geomspace(d["f_min"], 3000.0, 800)
        s_cl = classical_floor_psd(ff, d)
        s_q0 = detector_quantum_psd(ff, d, "unsq")
        s_qfis = detector_quantum_psd(ff, d, "fis")
        s_qfds = detector_quantum_psd(ff, d, "fds")
        s_sql = sh_sql(ff, d["m"], d["L"])

        ax.loglog(ff, np.sqrt(s_sql), color="#000000", ls=":", lw=1.2, label="SQL")
        ax.loglog(ff, np.sqrt(s_cl), color=C_GOLD, ls="--", lw=1.4, label="Classical floor")
        ax.loglog(ff, np.sqrt(s_cl + s_q0), color=C_SLATE, lw=1.6, label="Total (no squeezing)")
        ax.loglog(ff, np.sqrt(s_cl + s_qfis), color=C_RED, ls="-.", lw=1.6, label="Total (FIS)")
        ax.loglog(ff, np.sqrt(s_cl + s_qfds), color=C_NAVY, lw=2.1, label="Total (real FDS)")
        ax.set_xlim(d["f_min"], 3000.0)
        ax.set_ylim(1.5e-24, 3.0e-22)
        ax.set_xlabel(r"Frequency $f$ (Hz)")
        ax.set_ylabel(r"Strain ASD $\sqrt{S_h(f)}$ ($\mathrm{Hz}^{-1/2}$)")
        ax.set_title(title)
        ax.grid(True, which="major")
        ax.legend(loc="upper right", fontsize=7.6)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig09_aligo_o4_virgo_noise_budgets.pdf")
    plt.close(fig)

    # ---------- FIG 10: Next-Generation Einstein Telescope & Cosmic Explorer ----------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.1))
    f_et = np.geomspace(3.0, 3000.0, 900)
    s_lf_fds = detector_quantum_psd(f_et, dets["ET_LF"], "fds") + classical_floor_psd(f_et, dets["ET_LF"])
    s_hf_fds = detector_quantum_psd(f_et, dets["ET_HF"], "fds") + classical_floor_psd(f_et, dets["ET_HF"])
    s_et_unsq = et_xylophone_psd(f_et, dets, "unsq")
    s_et_fds = et_xylophone_psd(f_et, dets, "fds")
    ax1.loglog(f_et, np.sqrt(s_lf_fds), color=C_TEAL, ls="--", lw=1.5, label=r"ET-LF ($10\,\mathrm{km}$ FC)")
    ax1.loglog(f_et, np.sqrt(s_hf_fds), color=C_RED, ls="-.", lw=1.5, label=r"ET-HF ($300\,\mathrm{m}$ FC)")
    ax1.loglog(f_et, np.sqrt(s_et_unsq), color=C_SLATE, ls=":", lw=1.7, label=r"Xylophone (unsqueezed)")
    ax1.loglog(f_et, np.sqrt(s_et_fds), color=C_NAVY, lw=2.1, label=r"Xylophone (FDS)")
    ax1.set_xlim(3.0, 3000.0)
    ax1.set_ylim(1.5e-25, 1.0e-22)
    ax1.set_xlabel(r"Frequency $f$ (Hz)")
    ax1.set_ylabel(r"Strain ASD $\sqrt{S_h(f)}$ ($\mathrm{Hz}^{-1/2}$)")
    ax1.set_title(r"(a) Einstein Telescope xylophone ($10\,\mathrm{km}$)")
    ax1.grid(True, which="major")
    ax1.legend(loc="upper right", fontsize=7.8)

    d_ce = dets["CE_40km"]
    f_ce = np.geomspace(5.0, 3000.0, 900)
    s_ce_cl = classical_floor_psd(f_ce, d_ce)
    s_ce_0 = s_ce_cl + detector_quantum_psd(f_ce, d_ce, "unsq")
    s_ce_fis = s_ce_cl + detector_quantum_psd(f_ce, d_ce, "fis")
    s_ce_fds = s_ce_cl + detector_quantum_psd(f_ce, d_ce, "fds")
    ax2.loglog(f_ce, np.sqrt(sh_sql(f_ce, d_ce["m"], d_ce["L"])), color="#000000", ls=":", lw=1.2, label="SQL")
    ax2.loglog(f_ce, np.sqrt(s_ce_cl), color=C_GOLD, ls="--", lw=1.4, label="Classical floor")
    ax2.loglog(f_ce, np.sqrt(s_ce_0), color=C_SLATE, lw=1.6, label="Total (no squeezing)")
    ax2.loglog(f_ce, np.sqrt(s_ce_fis), color=C_RED, ls="-.", lw=1.6, label="Total (FIS)")
    ax2.loglog(f_ce, np.sqrt(s_ce_fds), color=C_NAVY, lw=2.1, label=r"Total ($4\,\mathrm{km}$ FC FDS)")
    ax2.set_xlim(5.0, 3000.0)
    ax2.set_ylim(8.0e-26, 2.0e-23)
    ax2.set_xlabel(r"Frequency $f$ (Hz)")
    ax2.set_ylabel(r"Strain ASD $\sqrt{S_h(f)}$ ($\mathrm{Hz}^{-1/2}$)")
    ax2.set_title(r"(b) Cosmic Explorer ($40\,\mathrm{km}$, $1.5\,\mathrm{MW}$)")
    ax2.grid(True, which="major")
    ax2.legend(loc="upper right", fontsize=7.7)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig10_et_ce_nextgen_sensitivity.pdf")
    plt.close(fig)

    # ---------- FIG 11: Exact Volume-Gain Bounds & Real Detector BNS Range Comparison ----------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.1))
    sq_db = np.linspace(0.0, 12.0, 300)
    kap = 10.0 ** (-sq_db / 10.0)
    for eta_cl, col, ls in [(0.0, "#000000", "-"), (0.1, C_NAVY, "-"), (0.3, C_TEAL, "--"), (0.7, C_GOLD, "-."), (1.5, C_RED, ":")]:
        gv = ((1.0 + eta_cl) / (kap + eta_cl)) ** 1.5
        lbl = r"Quantum-only ($\eta_{\mathrm{cl}}=0$)" if eta_cl == 0.0 else rf"$\eta_{{\mathrm{{cl}}}} = {eta_cl:.1f}$"
        ax1.semilogy(sq_db, gv, color=col, ls=ls, lw=1.9, label=lbl)
    ax1.set_xlim(0.0, 12.0)
    ax1.set_ylim(1.0, 70.0)
    ax1.set_xlabel(r"Broadband quantum noise reduction (dB)")
    ax1.set_ylabel(r"Detection-volume gain $\mathcal{G}_V = \mathcal{G}_{\mathrm{SNR}}^3$")
    ax1.set_title(r"(a) Exact Theorem 6.1 volume-gain attenuation law")
    ax1.grid(True, which="major")
    ax1.legend(loc="upper left", fontsize=7.8)

    det_keys = ["Virgo_O4", "aLIGO_O4", "aLIGO_Aplus", "ET_xylophone_1pair", "CE_40km"]
    det_lbls = ["Virgo O4", "aLIGO O4", "aLIGO A+", "ET (1 pair)", "CE 40 km"]
    x = np.arange(len(det_keys))
    w = 0.25
    r0s = [summary["module5"]["detectors"][k]["bns_range_unsq_mpc"] for k in det_keys]
    rfis = [summary["module5"]["detectors"][k]["bns_range_fis_mpc"] for k in det_keys]
    rfds = [summary["module5"]["detectors"][k]["bns_range_fds_mpc"] for k in det_keys]
    ax2.bar(x - w, r0s, width=w, color=C_SLATE, edgecolor="#000000", lw=0.7, label="Unsqueezed")
    ax2.bar(x, rfis, width=w, color=C_RED, edgecolor="#000000", lw=0.7, label="FIS")
    ax2.bar(x + w, rfds, width=w, color=C_NAVY, edgecolor="#000000", lw=0.7, label="Real FDS")
    ax2.set_yscale("log")
    ax2.set_ylim(30.0, 1.5e4)
    ax2.set_xticks(x)
    ax2.set_xticklabels(det_lbls, rotation=15, ha="right", fontsize=8.5)
    ax2.set_ylabel(r"BNS ($1.4+1.4\,M_\odot$) SenseMon range (Mpc)")
    ax2.set_title(r"(b) Real detector BNS inspiral reach gains")
    ax2.grid(True, axis="y", which="major")
    ax2.legend(loc="upper left", fontsize=8.0)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig11_bns_bbh_range_volume_gains.pdf")
    plt.close(fig)

    # ---------- FIG 12: Unified Quantum Metrology Roadmap & 75-Digit ARB Audit ----------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.1))
    # Panel (a): SQL-beating ratio min(S_h/S_SQL) vs total loss for FDS vs Optimal Loss-Reg VR at 12 dB
    lam_arr = np.linspace(0.005, 0.30, 300)
    r12 = db_to_r(12.0)
    sig_ref = 0.015
    em2s2 = math.exp(-2 * sig_ref**2)
    V_sq_ref = math.cosh(2 * r12) - em2s2 * math.sinh(2 * r12)
    # Split total loss equally: (1 - lam_in) = (1 - lam_out) = sqrt(1 - lam_tot)
    lam_h = 1.0 - np.sqrt(1.0 - lam_arr)
    V_in_a = lam_h + (1.0 - lam_h) * V_sq_ref
    lt_a = lam_h / (1.0 - lam_h)
    fl_fds = np.sqrt(V_in_a * (V_in_a + lt_a))
    fl_vr = np.sqrt(V_in_a * lt_a)
    ax1.semilogy(lam_arr * 100.0, fl_fds, color=C_NAVY, lw=2.0, label=r"FDS floor $\sqrt{V_{\mathrm{in}}(V_{\mathrm{in}}+\tilde{\Lambda}_{\mathrm{out}})}$")
    ax1.semilogy(lam_arr * 100.0, fl_vr, color=C_TEAL, ls="--", lw=2.0, label=r"Loss-reg. VR floor $\sqrt{V_{\mathrm{in}}\tilde{\Lambda}_{\mathrm{out}}}$")
    ax1.axhline(1.0, color="#000000", ls=":", lw=1.0)
    ax1.set_xlim(0.5, 30.0)
    ax1.set_ylim(0.02, 1.2)
    ax1.set_xlabel(r"Total optical loss $\Lambda_{\mathrm{tot}}$ (%)")
    ax1.set_ylabel(r"Minimum sub-SQL ratio $\min_{\Omega}\,S_h/S_h^{\mathrm{SQL}}$")
    ax1.set_title(r"(a) Exact FDS vs variational-readout loss floors")
    ax1.grid(True, which="major")
    ax1.legend(loc="lower right", fontsize=7.9)

    # Panel (b): Independent Verification Precision Chart (68-80 digit ARB + float64 checks)
    checks = [
        ("Thm 2.1: Sp(2) & noise id.", max(summary["module1"]["arb_universal_noise_err"], 1e-80)),
        ("Thm 2.1: FIS min & band", max(summary["module1"]["arb_fis_minimum_err"], 1e-80)),
        ("Thm 3.1: Jitter & VR floor", max(summary["module2"]["arb_vr_loss_floor_err"], 1e-80)),
        ("Thm 4.1: 3-term dephasing", max(summary["module3"]["arb_3term_dephasing_err"], 1e-80)),
        ("Thm 4.1: Worse-sideband", max(summary["module3"]["arb_worse_sideband_floor_err"], 1e-80)),
        ("Thm 5.1: SR Sp(2) & Hopf", max(summary["module4"]["arb_sr_symplectic_err"], 1e-80)),
        ("Thm 5.1: Coupled dips", max(summary["module4"]["arb_dip_pm_and_product_err"], 1e-80)),
        ("Float64 2D opt & Hopf", max(summary["module2"]["float64_vr_2d_opt_err"], summary["module4"]["float64_hopf_eig_err"], 1e-16)),
    ]
    labels = [c[0] for c in checks]
    neg_log = [-math.log10(c[1]) for c in checks]
    y_pos = np.arange(len(labels))
    cols = [C_NAVY] * 7 + [C_TEAL]
    ax2.barh(y_pos, neg_log, color=cols, edgecolor="#000000", lw=0.7, height=0.62)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(labels, fontsize=8.0)
    ax2.invert_yaxis()
    ax2.set_xlim(0.0, 86.0)
    ax2.set_xlabel(r"Verified accuracy $-\log_{10}(\mathrm{error})$ (digits)")
    ax2.set_title(r"(b) Independent ARB & numerical verification")
    ax2.grid(True, axis="x")
    for i, val in enumerate(neg_log):
        ax2.text(min(val + 1.2, 78.5), i, f"{val:.1f}", va="center", fontsize=7.8, color="#000000")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig12_unified_quantum_metrology_roadmap.pdf")
    plt.close(fig)


def main():
    t_start = time.time()
    dets = get_detectors()
    m1 = verify_module1()
    m2 = verify_module2()
    m3 = verify_module3()
    m4 = verify_module4()
    m5 = verify_module5(dets)

    summary = {
        "module1": m1,
        "module2": m2,
        "module3": m3,
        "module4": m4,
        "module5": m5,
        "total_elapsed_s": round(time.time() - t_start, 3),
    }
    make_all_figures(dets, summary)
    summary["figures_generated"] = len(list(FIG_DIR.glob("fig*.pdf")))
    summary["total_elapsed_s"] = round(time.time() - t_start, 3)

    out_json = DATA_DIR / "verification_summary.json"
    out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    assert summary["figures_generated"] == 12


if __name__ == "__main__":
    main()
