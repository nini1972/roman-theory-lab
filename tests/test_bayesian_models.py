"""Unit and mathematical-identity tests for Roman Bayesian model comparisons."""

from __future__ import annotations

import math

import numpy as np
from scipy import integrate

from roman_theory_lab.bayesian_models import (
    compare_cosmic_web_topology_models,
    cpl_distance_modulus,
    cpl_e_of_z,
    exact_gaussian_cpl_ln_b10,
    scan_microlensing_pbh_lightcurves,
)


def test_cpl_bayes_factor_matches_savage_dickey_and_2d_quadrature() -> None:
    mean = np.array([-0.827, -0.75])
    s0, s1, rho = 0.063, 0.27, -0.85
    cov = np.array([[s0 * s0, rho * s0 * s1], [rho * s0 * s1, s1 * s1]])
    prior_sigmas = (0.5, 1.5)
    null_pt = np.array([-1.0, 0.0])

    res = exact_gaussian_cpl_ln_b10(mean, cov, null_point=null_pt, prior_sigmas=prior_sigmas)
    assert abs(res["ln_b10"] - res["ln_b10_savage_dickey"]) < 1e-12

    cov_inv = np.linalg.inv(cov)
    d0 = null_pt - mean
    ln_like_0 = -0.5 * float(d0 @ cov_inv @ d0)
    sp0, sp1 = prior_sigmas

    def integrand(wa: float, w0: float) -> float:
        d = np.array([w0 - mean[0], wa - mean[1]])
        ln_l = -0.5 * float(d @ cov_inv @ d)
        ln_pi = -0.5 * (((w0 - null_pt[0]) / sp0) ** 2 + ((wa - null_pt[1]) / sp1) ** 2) - math.log(2.0 * math.pi * sp0 * sp1)
        return math.exp(ln_l - ln_like_0 + ln_pi)

    b10_quad, _ = integrate.dblquad(
        integrand,
        -1.0 - 8.0 * sp0,
        -1.0 + 8.0 * sp0,
        lambda _w0: -8.0 * sp1,
        lambda _w0: 8.0 * sp1,
        epsabs=1e-9,
        epsrel=1e-9,
    )
    ln_b10_quad = math.log(b10_quad)
    assert abs(res["ln_b10"] - ln_b10_quad) < 1e-5, f"Analytic {res['ln_b10']} vs quad {ln_b10_quad}"


def test_cpl_reduces_identically_to_flat_lcdm() -> None:
    zs = np.array([0.0, 0.25, 0.7, 1.4, 2.2])
    om = 0.3153
    e_cpl = cpl_e_of_z(zs, omega_m=om, w0=-1.0, wa=0.0)
    e_lcdm = np.sqrt(om * (1.0 + zs) ** 3 + (1.0 - om))
    assert np.allclose(e_cpl, e_lcdm, atol=1e-14, rtol=1e-14)

    mu_cpl = cpl_distance_modulus(np.array([0.5, 1.0, 1.8]), omega_m=om, w0=-1.0, wa=0.0)
    assert np.all(np.diff(mu_cpl) > 0)
    assert 41.0 < mu_cpl[0] < 43.0


def test_cosmic_web_topology_bayes_factor_penalizes_naive_bbox() -> None:
    res = compare_cosmic_web_topology_models(n_realizations=16, k_nn=8, seed=42)
    assert res["n_points"] == 600
    assert math.isfinite(res["ln_b_lcdm_vs_poisson"])
    assert math.isfinite(res["ln_b_lcdm_vs_naive_bbox"])
    # Naive unmasked bbox should be decisively worse than OpenUniverse2024 LCDM
    assert res["ln_b_lcdm_vs_naive_bbox"] > 10.0


def test_microlensing_pbh_null_and_injection_recovery() -> None:
    res = scan_microlensing_pbh_lightcurves(inject_star="star_06", inject_tE_s=900.0, inject_u0=0.35)
    assert res["n_stars"] == 8
    inj = res["injection_recovery"]
    assert inj["ln_b10_bic_approx"] > 25.0, f"PBH injection failed gate: ln B_10={inj['ln_b10_bic_approx']}"
    assert inj["best_fit"]["tE_s"] == 900.0
    assert abs(inj["best_fit"]["u0"] - 0.35) <= 0.15
