"""The Resonance Cartographer v2 — Science Campaigns RC-1 & RC-2.

- **Campaign RC-1 (Sec. 7):** Exact 2D/3D Delaunay Alpha-Complex persistent homology
  (Betti-0, Betti-1, Betti-2, Euler characteristic) and normalized Laplacian spectral
  comparison of Roman cosmic-web catalogs against `OpenUniverse2024` LCDM, footprint-
  matched Poisson nulls, modular neural connectomes, and despiked scalp EEG graphs.
- **Campaign RC-2 (Sec. 3.1-3.2):** 3-model Bayesian tournament testing the canonical
  Landauer informational stress-energy tensor T_munu^Phi non-phantom wedge
  `D_Phi = {(w0, wa) : w0 >= -1 and w0 + z_max/(1+z_max)*wa >= -1}` against
  Lambda-CDM and unrestricted phantom-crossing CPL using exact 2D quadrature.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy import integrate, optimize
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from scipy.stats import ks_2samp, wasserstein_distance

from .bayesian_models import (
    DESI_2024_CONSTRAINTS,
    _cov2,
    _ensure_world_c_on_path,
    _fetch_openuniverse_snana_redshifts,
    compute_roman_hltds_fisher,
    jeffreys_scale_label,
)


def generate_modular_neural_point_cloud(
    n_points: int = 600,
    dim: int = 2,
    n_modules: int = 12,
    axon_bridge_frac: float = 0.18,
    seed: int = 42,
) -> np.ndarray:
    """Generates a spatial modular cortical-connectome point cloud (Gaussian minicolumns
    linked by filamentary inter-module axonal bridges) for homology benchmarking.
    """
    n = int(n_points)
    d = int(dim)
    if d not in (2, 3):
        raise ValueError(f"dim must be 2 or 3, got {d}")
    rng = np.random.default_rng(seed)

    # Place module hubs inside a normalized ball/cube with mild separation
    hubs = rng.uniform(-100.0, 100.0, size=(int(n_modules), d))
    n_bridge = max(1, int(round(n * float(axon_bridge_frac))))
    n_mod_pts = n - n_bridge

    # Assign somatic/minicolumn points around hubs
    hub_ids = rng.integers(0, int(n_modules), size=n_mod_pts)
    mod_pts = hubs[hub_ids] + rng.normal(0.0, 14.0, size=(n_mod_pts, d))

    # Build sparse ring + random shortcut axonal bridge segments connecting modules
    pairs: List[Tuple[int, int]] = [(i, (i + 1) % int(n_modules)) for i in range(int(n_modules))]
    extra = max(2, int(n_modules) // 2)
    for _ in range(extra):
        a, b = int(rng.integers(0, n_modules)), int(rng.integers(0, n_modules))
        if a != b:
            pairs.append((a, b))

    bridge_pts = np.empty((n_bridge, d), dtype=np.float64)
    for i in range(n_bridge):
        a, b = pairs[int(rng.integers(0, len(pairs)))]
        t = float(rng.uniform(0.08, 0.92))
        bridge_pts[i] = (1.0 - t) * hubs[a] + t * hubs[b] + rng.normal(0.0, 3.5, size=d)

    return np.vstack([mod_pts, bridge_pts])


def _knn_normalized_laplacian_evals(points: np.ndarray, k: int = 8) -> np.ndarray:
    pts = np.asarray(points, dtype=np.float64)
    n = len(pts)
    k_eff = max(2, min(int(k), n - 2))
    _, idxs = cKDTree(pts).query(pts, k=k_eff + 1)
    rows = np.repeat(np.arange(n), k_eff)
    cols = idxs[:, 1:].ravel()
    A = csr_matrix((np.ones_like(rows, dtype=np.float64), (rows, cols)), shape=(n, n))
    A = ((A + A.T) > 0).astype(np.float64)
    n_comp, labels = connected_components(A, directed=False)
    if n_comp > 1:
        giant = int(np.argmax(np.bincount(labels)))
        keep = np.where(labels == giant)[0]
        A = A[keep][:, keep]
    deg = np.asarray(A.sum(axis=1)).ravel()
    inv_sqrt = np.where(deg > 0, 1.0 / np.sqrt(deg), 0.0)
    Ad = A.toarray()
    L = np.eye(len(deg)) - (inv_sqrt[:, None] * Ad * inv_sqrt[None, :])
    return np.linalg.eigvalsh(0.5 * (L + L.T))


def _predictive_gauss_d(x: np.ndarray, samples: np.ndarray) -> Dict[str, Any]:
    mu = np.mean(samples, axis=0)
    cov = np.cov(samples, rowvar=False, ddof=1)
    d_dim = len(x)
    reg = 1e-8 * np.maximum(np.diag(cov), 1e-4)
    cov_reg = cov + np.diag(reg)
    diff = x - mu
    chi2 = float(diff @ np.linalg.solve(cov_reg, diff))
    _, logdet = np.linalg.slogdet(cov_reg)
    log_p = -0.5 * (d_dim * math.log(2.0 * math.pi) + logdet + chi2)
    return {
        "mean": mu.tolist(),
        "std": np.sqrt(np.diag(cov_reg)).tolist(),
        "cov": cov_reg.tolist(),
        "chi2": chi2,
        "log_predictive": float(log_p),
    }


def _summarize_curve_ensemble(curves_list: List[np.ndarray]) -> Dict[str, List[float]]:
    arr = np.vstack(curves_list)
    return {
        "mean": np.mean(arr, axis=0).tolist(),
        "std": np.std(arr, axis=0, ddof=1).tolist() if len(arr) > 1 else np.zeros(arr.shape[1]).tolist(),
    }


def run_campaign_rc1_cosmic_neural_homology(
    n_realizations: int = 24,
    n_realizations_3d: int = 16,
    n_steps: int = 45,
    k_nn: int = 8,
    seed: int = 42,
) -> Dict[str, Any]:
    """Runs Campaign RC-1: 2D & 3D Alpha-Complex (b0, b1, b2, chi) & Laplacian spectrum
    comparison of Roman cosmic-web catalogs vs. LCDM, Poisson, and neural connectomes.
    """
    wc = _ensure_world_c_on_path()
    if wc is None:
        raise FileNotFoundError("Could not locate world_c/colony_lib for Campaign RC-1.")

    from colony_lib.datasets import load_neural_eeg, load_roman_cosmic_web, sample_roman_footprint_null
    from colony_lib.morphospace import alpha_complex_filtration
    from colony_lib.network_topology import eeg_10_20_topology, laplacian_spectrum

    radii = np.linspace(0.05, 3.5, int(n_steps))

    # --- 2D Sky Campaign (HLWAS 1086, N=600) ---
    cw2_pts = np.asarray(load_roman_cosmic_web(source="hlwas_1086").point_cloud, dtype=np.float64)
    obs2_h = alpha_complex_filtration(cw2_pts, radii=radii, normalize_scale=True)
    obs2_evals = _knn_normalized_laplacian_evals(cw2_pts, k=k_nn)
    obs2_lam1 = float(obs2_evals[1]) if len(obs2_evals) > 1 else float("nan")
    x_obs2 = np.array([obs2_h["auc_b0_norm"], obs2_h["auc_b1_norm"], obs2_lam1], dtype=np.float64)

    # Empirical despiked 14-ch scalp EEG functional correlation graph + physical 10-20 graph
    eeg_ds = load_neural_eeg(despike=True)
    eeg_mat = eeg_ds.signal_matrix()
    corr = np.abs(np.corrcoef(eeg_mat.T))
    np.fill_diagonal(corr, 0.0)
    eeg_evals_func, _ = laplacian_spectrum(corr, normalized=True)
    eeg_evals_phys, _ = laplacian_spectrum(eeg_10_20_topology(), normalized=True)

    models_2d: Dict[str, Any] = {}
    for mname in ("openuniverse_lcdm", "masked_poisson", "modular_neural_connectome"):
        feats = np.empty((int(n_realizations), 3), dtype=np.float64)
        b0_c, b1_c, chi_c = [], [], []
        spec_ks, spec_w1 = [], []
        for j in range(int(n_realizations)):
            if mname == "modular_neural_connectome":
                pts_j = generate_modular_neural_point_cloud(len(cw2_pts), dim=2, seed=seed + j)
            else:
                pts_j = sample_roman_footprint_null(n_points=len(cw2_pts), kind=mname, seed=seed + j, dim=2)
            hj = alpha_complex_filtration(pts_j, radii=radii, normalize_scale=True)
            evj = _knn_normalized_laplacian_evals(pts_j, k=k_nn)
            lam1j = float(evj[1]) if len(evj) > 1 else float("nan")
            feats[j] = [hj["auc_b0_norm"], hj["auc_b1_norm"], lam1j]
            b0_c.append(hj["betti_0"] / len(cw2_pts))
            b1_c.append(hj["betti_1"] / len(cw2_pts))
            chi_c.append(hj["euler_char"] / len(cw2_pts))
            spec_ks.append(float(ks_2samp(obs2_evals, evj).statistic))
            spec_w1.append(float(wasserstein_distance(obs2_evals, evj)))

        pred = _predictive_gauss_d(x_obs2, feats)
        models_2d[mname] = {
            **pred,
            "mean_spectral_ks": float(np.mean(spec_ks)),
            "mean_spectral_w1": float(np.mean(spec_w1)),
            "curves_norm": {
                "betti_0": _summarize_curve_ensemble(b0_c),
                "betti_1": _summarize_curve_ensemble(b1_c),
                "euler_char": _summarize_curve_ensemble(chi_c),
            },
        }

    ln_b_2d_lcdm_poisson = models_2d["openuniverse_lcdm"]["log_predictive"] - models_2d["masked_poisson"]["log_predictive"]
    ln_b_2d_lcdm_neural = models_2d["openuniverse_lcdm"]["log_predictive"] - models_2d["modular_neural_connectome"]["log_predictive"]

    # --- 3D Comoving Campaign (OpenUniverse2024 LCDM, N=1,200) ---
    cw3_pts = np.asarray(load_roman_cosmic_web(source="openuniverse_lcdm_3d").point_cloud, dtype=np.float64)
    obs3_h = alpha_complex_filtration(cw3_pts, radii=radii, normalize_scale=True)
    lo3, hi3 = cw3_pts.min(axis=0), cw3_pts.max(axis=0)
    rng3 = np.random.default_rng(seed + 100)

    models_3d: Dict[str, Any] = {}
    for mname in ("uniform_poisson_3d", "modular_neural_3d"):
        b1_c, b2_c, chi_c = [], [], []
        auc_b1_l, auc_b2_l, pk_b1_l, pk_b2_l = [], [], [], []
        for j in range(int(n_realizations_3d)):
            if mname == "uniform_poisson_3d":
                pts3_j = rng3.uniform(lo3, hi3, size=(len(cw3_pts), 3))
            else:
                pts3_j = generate_modular_neural_point_cloud(len(cw3_pts), dim=3, n_modules=16, seed=seed + 200 + j)
            hj = alpha_complex_filtration(pts3_j, radii=radii, normalize_scale=True)
            b1_c.append(hj["betti_1"] / len(cw3_pts))
            b2_c.append(hj["betti_2"] / len(cw3_pts))
            chi_c.append(hj["euler_char"] / len(cw3_pts))
            auc_b1_l.append(hj["auc_b1_norm"])
            auc_b2_l.append(hj["auc_b2_norm"])
            pk_b1_l.append(hj["peak_b1"])
            pk_b2_l.append(hj["peak_b2"])
        models_3d[mname] = {
            "auc_b1_mean": float(np.mean(auc_b1_l)),
            "auc_b1_std": float(np.std(auc_b1_l, ddof=1)) if len(auc_b1_l) > 1 else 0.0,
            "auc_b2_mean": float(np.mean(auc_b2_l)),
            "auc_b2_std": float(np.std(auc_b2_l, ddof=1)) if len(auc_b2_l) > 1 else 0.0,
            "peak_b1_mean": float(np.mean(pk_b1_l)),
            "peak_b2_mean": float(np.mean(pk_b2_l)),
            "curves_norm": {
                "betti_1": _summarize_curve_ensemble(b1_c),
                "betti_2": _summarize_curve_ensemble(b2_c),
                "euler_char": _summarize_curve_ensemble(chi_c),
            },
        }

    return {
        "radii_norm": radii.tolist(),
        "n_realizations_2d": int(n_realizations),
        "n_realizations_3d": int(n_realizations_3d),
        "k_nn": int(k_nn),
        "sky_2d": {
            "n_points": int(len(cw2_pts)),
            "observed": {
                "auc_b0_norm": obs2_h["auc_b0_norm"],
                "auc_b1_norm": obs2_h["auc_b1_norm"],
                "peak_b1": obs2_h["peak_b1"],
                "lambda1_norm": obs2_lam1,
                "median_nn_arcsec": obs2_h["median_nn_scale"],
                "betti_0_norm": (obs2_h["betti_0"] / len(cw2_pts)).tolist(),
                "betti_1_norm": (obs2_h["betti_1"] / len(cw2_pts)).tolist(),
                "euler_char_norm": (obs2_h["euler_char"] / len(cw2_pts)).tolist(),
            },
            "eeg_spectral_comparison": {
                "ks_hlwas_vs_eeg_func": float(ks_2samp(obs2_evals, eeg_evals_func).statistic),
                "w1_hlwas_vs_eeg_func": float(wasserstein_distance(obs2_evals, eeg_evals_func)),
                "ks_hlwas_vs_eeg_10_20": float(ks_2samp(obs2_evals, eeg_evals_phys).statistic),
                "w1_hlwas_vs_eeg_10_20": float(wasserstein_distance(obs2_evals, eeg_evals_phys)),
            },
            "models": models_2d,
            "ln_b_lcdm_vs_poisson": float(ln_b_2d_lcdm_poisson),
            "jeffreys_lcdm_vs_poisson": jeffreys_scale_label(ln_b_2d_lcdm_poisson),
            "ln_b_lcdm_vs_neural_connectome": float(ln_b_2d_lcdm_neural),
            "jeffreys_lcdm_vs_neural_connectome": jeffreys_scale_label(ln_b_2d_lcdm_neural),
        },
        "comoving_3d": {
            "n_points": int(len(cw3_pts)),
            "observed": {
                "auc_b0_norm": obs3_h["auc_b0_norm"],
                "auc_b1_norm": obs3_h["auc_b1_norm"],
                "auc_b2_norm": obs3_h["auc_b2_norm"],
                "peak_b1": obs3_h["peak_b1"],
                "peak_b2": obs3_h["peak_b2"],
                "median_nn_mpc": obs3_h["median_nn_scale"],
                "betti_1_norm": (obs3_h["betti_1"] / len(cw3_pts)).tolist(),
                "betti_2_norm": (obs3_h["betti_2"] / len(cw3_pts)).tolist(),
                "euler_char_norm": (obs3_h["euler_char"] / len(cw3_pts)).tolist(),
            },
            "models": models_3d,
        },
    }


def evaluate_nonphantom_wedge_tournament(
    mean: np.ndarray,
    cov: np.ndarray,
    prior_sigmas: Tuple[float, float] = (0.5, 1.5),
    z_max: float = 2.5,
) -> Dict[str, Any]:
    """Exact 2D quadrature tournament comparing:
      - M_0: Flat Lambda-CDM at (-1, 0)
      - M_Phi: Canonical Landauer scalar non-phantom wedge
               D_Phi = {(w0, wa) : w0 >= -1 and w0 + z_max/(1+z_max)*wa >= -1}
      - M_CPL: Unrestricted CPL (w0, wa)
    Prior on M_CPL is N((-1, 0), diag(prior_sigmas^2)); M_Phi truncates and renormalizes
    that exact prior strictly onto D_Phi.
    """
    m = np.asarray(mean, dtype=np.float64)
    sig = np.asarray(cov, dtype=np.float64)
    sig_inv = np.linalg.inv(sig)
    theta0 = np.array([-1.0, 0.0], dtype=np.float64)
    sp0, sp1 = float(prior_sigmas[0]), float(prior_sigmas[1])
    alpha_z = float(z_max) / (1.0 + float(z_max))
    slope_bound = -1.0 / alpha_z  # wa >= slope_bound * (w0 + 1)

    def chi2(th: np.ndarray) -> float:
        d = th - m
        return float(d @ sig_inv @ d)

    def grad_chi2(th: np.ndarray) -> np.ndarray:
        return 2.0 * (sig_inv @ (th - m))

    chi2_0 = chi2(theta0)

    # Exact constrained minimum over convex wedge D_Phi:
    # check unconstrained optimum, both boundary rays, vertex, and SLSQP.
    cands: List[np.ndarray] = [theta0]
    if m[0] >= -1.0 and (m[0] + alpha_z * m[1]) >= -1.0:
        cands.append(m.copy())

    # Ray 1: w0 = -1, wa >= 0
    # Minimize quadratic in wa at fixed w0=-1
    du0 = -1.0 - m[0]
    wa_ray1 = max(0.0, m[1] - (sig_inv[0, 1] / sig_inv[1, 1]) * du0)
    cands.append(np.array([-1.0, wa_ray1], dtype=np.float64))

    # Ray 2: w0 + alpha_z * wa = -1, w0 >= -1  (i.e. t = w0 + 1 >= 0, wa = -t/alpha_z)
    v_ray2 = np.array([1.0, -1.0 / alpha_z], dtype=np.float64)
    t_star = float(-(v_ray2 @ sig_inv @ (theta0 - m)) / max(float(v_ray2 @ sig_inv @ v_ray2), 1e-18))
    cands.append(theta0 + max(0.0, t_star) * v_ray2)

    constraints = [
        {"type": "ineq", "fun": lambda th: th[0] + 1.0, "jac": lambda _th: np.array([1.0, 0.0])},
        {"type": "ineq", "fun": lambda th: th[0] + alpha_z * th[1] + 1.0, "jac": lambda _th: np.array([1.0, alpha_z])},
    ]
    opt = optimize.minimize(chi2, cands[-1], jac=grad_chi2, method="SLSQP", constraints=constraints, options={"ftol": 1e-12})
    if opt.success and opt.x[0] >= -1.0 - 1e-9 and (opt.x[0] + alpha_z * opt.x[1]) >= -1.0 - 1e-9:
        cands.append(opt.x)

    best_phi = min(cands, key=chi2)
    chi2_phi_min = chi2(best_phi)

    # Prior wedge probability mass P(theta in D_Phi | M_CPL)
    def prior_density(wa: float, w0: float) -> float:
        return math.exp(-0.5 * (((w0 + 1.0) / sp0) ** 2 + (wa / sp1) ** 2)) / (2.0 * math.pi * sp0 * sp1)

    w0_hi = -1.0 + 7.0 * sp0
    wa_hi = 7.0 * sp1
    wedge_prior_mass, _ = integrate.dblquad(
        prior_density,
        -1.0,
        w0_hi,
        lambda w0: max(-7.0 * sp1, slope_bound * (w0 + 1.0)),
        lambda _w0: wa_hi,
        epsabs=1e-9,
        epsrel=1e-9,
    )

    # Stabilized likelihood ratios relative to max(L_0, L_max) = L(m) = 1
    def l_ratio_times_prior(wa: float, w0: float) -> float:
        d0 = w0 - m[0]
        d1 = wa - m[1]
        q = float(sig_inv[0, 0] * d0 * d0 + 2.0 * sig_inv[0, 1] * d0 * d1 + sig_inv[1, 1] * d1 * d1)
        if q > 120.0:
            return 0.0
        lp = -0.5 * (((w0 + 1.0) / sp0) ** 2 + (wa / sp1) ** 2)
        if lp < -80.0:
            return 0.0
        return math.exp(-0.5 * q + lp) / (2.0 * math.pi * sp0 * sp1)

    # Tight bounding box around posterior + prior overlap for high-precision quadrature
    sx = math.sqrt(max(float(sig[0, 0]), 1e-12))
    sy = math.sqrt(max(float(sig[1, 1]), 1e-12))
    q_w0_lo = max(-1.0 - 7.0 * sp0, m[0] - 8.0 * sx)
    q_w0_hi = min(-1.0 + 7.0 * sp0, m[0] + 8.0 * sx)
    q_wa_lo = max(-7.0 * sp1, m[1] - 8.0 * sy)
    q_wa_hi = min(7.0 * sp1, m[1] + 8.0 * sy)

    z_cpl_rel, _ = integrate.dblquad(
        l_ratio_times_prior,
        q_w0_lo,
        q_w0_hi,
        lambda _w0: q_wa_lo,
        lambda _w0: q_wa_hi,
        epsabs=1e-11,
        epsrel=1e-9,
    )

    if q_w0_hi > -1.0:
        phi_w0_lo = max(-1.0, q_w0_lo)
        z_phi_unnorm_rel, _ = integrate.dblquad(
            l_ratio_times_prior,
            phi_w0_lo,
            q_w0_hi,
            lambda w0: max(q_wa_lo, slope_bound * (w0 + 1.0)),
            lambda _w0: q_wa_hi,
            epsabs=1e-11,
            epsrel=1e-9,
        )
    else:
        z_phi_unnorm_rel = 0.0

    # Handle ultra-far phantom peaks where quadrature relative to L(m) underflows
    ln_z0_rel = -0.5 * chi2_0
    ln_z_cpl_rel = math.log(max(z_cpl_rel, 1e-300))
    ln_z_phi_rel = math.log(max(z_phi_unnorm_rel / max(wedge_prior_mass, 1e-300), 1e-300))

    ln_b_cpl_0 = ln_z_cpl_rel - ln_z0_rel
    ln_b_phi_0 = ln_z_phi_rel - ln_z0_rel
    ln_b_cpl_phi = ln_z_cpl_rel - ln_z_phi_rel
    post_prob_nonphantom = float(z_phi_unnorm_rel / max(z_cpl_rel, 1e-300))

    return {
        "mean_w0_wa": [float(m[0]), float(m[1])],
        "z_max": float(z_max),
        "wedge_prior_mass": float(wedge_prior_mass),
        "chi2_lcdm": float(chi2_0),
        "chi2_phi_min": float(chi2_phi_min),
        "best_phi_w0_wa": [float(best_phi[0]), float(best_phi[1])],
        "delta_chi2_phi_vs_lcdm": float(chi2_0 - chi2_phi_min),
        "delta_chi2_cpl_vs_phi": float(chi2_phi_min),
        "delta_chi2_cpl_vs_lcdm": float(chi2_0),
        "ln_b_phi_vs_lcdm": float(ln_b_phi_0),
        "ln_b_cpl_vs_phi": float(ln_b_cpl_phi),
        "ln_b_cpl_vs_lcdm": float(ln_b_cpl_0),
        "posterior_prob_nonphantom": float(np.clip(post_prob_nonphantom, 0.0, 1.0)),
        "jeffreys_phi_vs_lcdm": jeffreys_scale_label(ln_b_phi_0),
        "jeffreys_cpl_vs_phi": jeffreys_scale_label(ln_b_cpl_phi),
    }


def run_campaign_rc2_informational_stress_energy(
    prior_sigmas: Tuple[float, float] = (0.5, 1.5),
    z_max: float = 2.5,
    use_live_irsa: bool = True,
) -> Dict[str, Any]:
    """Runs Campaign RC-2: tests Landauer non-phantom T_munu^Phi wedge against
    Lambda-CDM and unrestricted CPL on DESI 2024 + Joint Roman HLTDS forecasts.
    """
    current_data: Dict[str, Any] = {}
    for name, c in DESI_2024_CONSTRAINTS.items():
        mean = np.array([c["w0_mean"], c["wa_mean"]], dtype=np.float64)
        cov = _cov2(c["w0_sigma"], c["wa_sigma"], c["rho"])
        current_data[name] = {
            **evaluate_nonphantom_wedge_tournament(mean, cov, prior_sigmas=prior_sigmas, z_max=z_max),
            "cov_2x2": cov.tolist(),
        }

    # Joint Roman HLTDS + DESI BAO+CMB precision matrix
    if use_live_irsa:
        z_sne, z_source, z_meta = _fetch_openuniverse_snana_redshifts()
    else:
        from .bayesian_models import _FALLBACK_HLTDS_COUNTS, _FALLBACK_HLTDS_Z_BINS
        z_sne = np.repeat(_FALLBACK_HLTDS_Z_BINS, _FALLBACK_HLTDS_COUNTS.astype(int))
        z_source = "offline_fallback_bins"
        z_meta = {"live_irsa_fetch": False, "rows_selected_ia": int(len(z_sne))}

    fisher = compute_roman_hltds_fisher(z_sne)
    f_roman = np.linalg.inv(np.asarray(fisher["cov_w0_wa"], dtype=np.float64))
    pp = DESI_2024_CONSTRAINTS["DESI_2024_PantheonPlus"]
    f_desi = np.linalg.inv(_cov2(pp["w0_sigma"], pp["wa_sigma"], pp["rho"]))
    cov_joint = np.linalg.inv(f_desi + f_roman)
    sig_w0_j = math.sqrt(float(cov_joint[0, 0]))
    sig_wa_j = math.sqrt(float(cov_joint[1, 1]))
    fom_joint = 1.0 / math.sqrt(max(float(np.linalg.det(cov_joint)), 1e-30))

    scenarios = {
        "fiducial_lcdm": np.array([-1.0, 0.0], dtype=np.float64),
        "fiducial_landauer_thawing": np.array([-0.88, -0.15], dtype=np.float64),
        "fiducial_phantom_crossing_rg": np.array([-0.78, -0.90], dtype=np.float64),
    }
    forecasts: Dict[str, Any] = {}
    for sname, fid in scenarios.items():
        forecasts[sname] = evaluate_nonphantom_wedge_tournament(fid, cov_joint, prior_sigmas=prior_sigmas, z_max=z_max)

    return {
        "prior_sigmas_w0_wa": list(prior_sigmas),
        "z_max": float(z_max),
        "roman_hltds_source": z_source,
        "roman_hltds_meta": z_meta,
        "roman_hltds_fisher": fisher,
        "joint_cov_2x2": cov_joint.tolist(),
        "joint_sigma_w0": float(sig_w0_j),
        "joint_sigma_wa": float(sig_wa_j),
        "joint_detf_fom": float(fom_joint),
        "current_desi_2024": current_data,
        "roman_2027_joint_forecasts": forecasts,
    }


# ---------------------------------------------------------------------------
# Campaign RC-3: Holographic Acceleration Scale a0 = c*H0/6 (Weak Lensing)
# ---------------------------------------------------------------------------

_H0_KM_S_MPC = 67.36
_OMEGA_M = 0.3153
_C_KM_S = 299792.458
_C_M_S = 299792458.0
_G_SI = 6.67430e-11
_G_MPC_MSUN_KMS2 = 4.300917270e-9
_MSUN_KG = 1.98847e30
_MPC_M = 3.0856775814913673e22
_PC_M = 3.0856775814913673e16
_H0_SI = _H0_KM_S_MPC * 1000.0 / _MPC_M
A0_HOLO_M_S2 = _C_M_S * _H0_SI / 6.0  # c * H0 / 6 ≈ 1.0907e-10 m/s^2
OPENUNIVERSE_GALAXY_KEY = "openuniverse2024/roman/preview/roman_rubin_cats_v1.1.2_faint/galaxy_10307.parquet"

# Deterministic offline fallback profile (verified live IRSA R_iso=2.0 Mpc, delete-1 lens JK)
_FALLBACK_RC3_GGL: Dict[str, Any] = {
    "source": "offline_fallback_ou2024",
    "live_irsa_fetch": False,
    "n_lenses_total": 3353,
    "n_lenses_isolated": 202,
    "n_sources": 777609,
    "mean_z_lens": 0.3770,
    "mean_log10_stellar_mass": 11.1110,
    "patch_area_deg2": 6.7568,
    "r_iso_mpc": 2.0,
    "n_jk_samples": 202,
    "hartlap_factor": 0.9652,
    "r_mpc": [0.457, 0.598, 0.782, 1.023, 1.337, 1.749],
    "ds_t_msun_pc2": [12.850, 10.035, 7.141, 3.744, 0.690, -0.878],
    "ds_t_err_jk": [1.459, 1.368, 1.269, 1.033, 0.935, 0.862],
    "ds_x_msun_pc2": [-0.388, 0.140, 0.023, -0.285, -0.050, 0.145],
    "ds_x_err_jk": [0.950, 0.850, 0.750, 0.650, 0.600, 0.550],
}


def _comoving_distance_mpc_grid(z: np.ndarray) -> np.ndarray:
    z_grid = np.linspace(0.0, 3.0, 1001)
    ez = np.sqrt(_OMEGA_M * (1.0 + z_grid) ** 3 + (1.0 - _OMEGA_M))
    chi_grid = np.zeros_like(z_grid)
    chi_grid[1:] = np.cumsum(0.5 * (1.0 / ez[:-1] + 1.0 / ez[1:]) * np.diff(z_grid)) * (_C_KM_S / _H0_KM_S_MPC)
    return np.interp(z, z_grid, chi_grid)


def holographic_excess_surface_density_msun_pc2(
    r_mpc: np.ndarray | float,
    m_star_msun: float,
    a0_m_s2: Optional[float] = None,
) -> np.ndarray:
    """Analytical holographic / emergent-gravity DeltaSigma(R) in M_sun / pc^2.

    Combines the baryonic stellar point-mass term M_*/(pi R^2) with the
    isothermal deep-acceleration tail (1/4) * sqrt(M_* a_0 / G) / R.
    """
    r = np.asarray(r_mpc, dtype=np.float64)
    a0 = float(A0_HOLO_M_S2 if a0_m_s2 is None else a0_m_s2)
    m_star = float(m_star_msun)
    ds_bary = m_star / (np.pi * (r * 1.0e6) ** 2)
    ds_iso_si = 0.25 * math.sqrt(max(m_star * _MSUN_KG * a0 / _G_SI, 0.0)) / (r * _MPC_M)
    ds_iso = ds_iso_si * (_PC_M ** 2) / _MSUN_KG
    return ds_bary + ds_iso


def nfw_excess_surface_density_msun_pc2(
    r_mpc: np.ndarray | float,
    m200c_msun: float,
    z_lens: float,
    c200: Optional[float] = None,
    m_star_msun: float = 0.0,
) -> np.ndarray:
    """Exact Wright & Brainerd (2000, ApJ 534, 34) NFW DeltaSigma(R) in M_sun / pc^2.

    Uses the Dutton & Maccio (2014) concentration-mass relation when `c200` is None.
    """
    r = np.asarray(r_mpc, dtype=np.float64)
    h = _H0_KM_S_MPC / 100.0
    m200 = float(m200c_msun)
    z = float(z_lens)
    hz = _H0_KM_S_MPC * math.sqrt(_OMEGA_M * (1.0 + z) ** 3 + (1.0 - _OMEGA_M))
    rho_crit = (3.0 * hz * hz) / (8.0 * math.pi * _G_MPC_MSUN_KMS2)  # M_sun / Mpc^3
    r200 = (3.0 * m200 / (4.0 * math.pi * 200.0 * rho_crit)) ** (1.0 / 3.0)

    if c200 is None:
        log_c = 0.905 - 0.101 * math.log10(max(m200 / (1.0e12 / h), 1e-12)) - 0.52 * math.log10(1.0 + z)
        c = max(1.5, 10.0 ** log_c)
    else:
        c = float(c200)

    r_s = r200 / c
    delta_c = (200.0 / 3.0) * (c ** 3) / (math.log(1.0 + c) - c / (1.0 + c))
    amp = r_s * delta_c * rho_crit * 1.0e-12  # M_sun / pc^2

    x = np.asarray(r / r_s, dtype=np.float64)
    scalar = x.ndim == 0
    x_arr = np.atleast_1d(x)
    g = np.empty_like(x_arr)

    m_lt = x_arr < (1.0 - 1.0e-4)
    m_gt = x_arr > (1.0 + 1.0e-4)
    m_eq = ~(m_lt | m_gt)

    if np.any(m_lt):
        xl = x_arr[m_lt]
        s = np.sqrt(1.0 - xl * xl)
        art = np.arctanh(np.sqrt((1.0 - xl) / (1.0 + xl)))
        sig = (2.0 / (1.0 - xl * xl)) * ((2.0 / s) * art - 1.0)
        sig_bar = (4.0 / (xl * xl)) * ((2.0 / s) * art + np.log(xl / 2.0))
        g[m_lt] = sig_bar - sig

    if np.any(m_gt):
        xg = x_arr[m_gt]
        s = np.sqrt(xg * xg - 1.0)
        at = np.arctan(np.sqrt((xg - 1.0) / (xg + 1.0)))
        sig = (2.0 / (xg * xg - 1.0)) * (1.0 - (2.0 / s) * at)
        sig_bar = (4.0 / (xg * xg)) * ((2.0 / s) * at + np.log(xg / 2.0))
        g[m_gt] = sig_bar - sig

    if np.any(m_eq):
        g[m_eq] = (10.0 / 3.0) - 4.0 * math.log(2.0)

    out = amp * g
    if m_star_msun > 0.0:
        out = out + float(m_star_msun) / (np.pi * (np.atleast_1d(r) * 1.0e6) ** 2)
    return float(out[0]) if scalar else out


def _commissioning_hlwas_bmode_audit(n_perm: int = 200, seed: int = 42) -> Dict[str, Any]:
    """Tier A: Single-detector HLWAS 1086 L4 shape & B-mode null audit."""
    wc = _ensure_world_c_on_path()
    if wc is None:
        return {"status": "SKIPPED", "reason": "world_c not found"}

    from colony_lib.datasets import load_roman_cosmic_web

    df = load_roman_cosmic_web(source="hlwas_1086", as_dataframe=True)
    x = df["x_arcsec"].to_numpy(dtype=np.float64)
    y = df["y_arcsec"].to_numpy(dtype=np.float64)
    mag = df["kron_abmag"].to_numpy(dtype=np.float64)
    ell = df["ellipticity"].to_numpy(dtype=np.float64)
    ori_deg = df["orientation_deg"].to_numpy(dtype=np.float64)

    mag_cut = float(np.quantile(mag, 0.15))
    lens_idx = np.flatnonzero(mag <= mag_cut)
    src_idx = np.flatnonzero(mag > mag_cut)

    bins = np.geomspace(15.0, 240.0, 6)
    centers = np.sqrt(bins[:-1] * bins[1:])
    n_bins = len(centers)

    # Precompute pair geometry & bin index once for fast orientation permutation
    pair_b, pair_s, pair_c2, pair_s2 = [], [], [], []
    for li in lens_idx:
        dx = x[src_idx] - x[li]
        dy = y[src_idx] - y[li]
        sep = np.hypot(dx, dy)
        bi = np.digitize(sep, bins) - 1
        m = (bi >= 0) & (bi < n_bins)
        if np.any(m):
            phi = np.arctan2(dy[m], dx[m])
            pair_b.append(bi[m])
            pair_s.append(src_idx[m])
            pair_c2.append(np.cos(2.0 * phi))
            pair_s2.append(np.sin(2.0 * phi))

    pb = np.concatenate(pair_b)
    ps = np.concatenate(pair_s)
    pc2 = np.concatenate(pair_c2)
    ps2 = np.concatenate(pair_s2)
    counts = np.bincount(pb, minlength=n_bins).astype(np.float64)
    valid = counts > 0

    def _binned_et_ex(orient_rad: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        e1 = ell * np.cos(2.0 * orient_rad)
        e2 = ell * np.sin(2.0 * orient_rad)
        et = -(e1[ps] * pc2 + e2[ps] * ps2)
        ex = -(-e1[ps] * ps2 + e2[ps] * pc2)
        mt = np.bincount(pb, weights=et, minlength=n_bins) / np.maximum(counts, 1.0)
        mx = np.bincount(pb, weights=ex, minlength=n_bins) / np.maximum(counts, 1.0)
        return mt, mx

    obs_rad = np.deg2rad(ori_deg)
    et_obs, ex_obs = _binned_et_ex(obs_rad)

    rng = np.random.default_rng(seed)
    perm_et = np.empty((int(n_perm), n_bins), dtype=np.float64)
    perm_ex = np.empty((int(n_perm), n_bins), dtype=np.float64)
    for p in range(int(n_perm)):
        shuffled = obs_rad.copy()
        shuffled[src_idx] = rng.permutation(shuffled[src_idx])
        perm_et[p], perm_ex[p] = _binned_et_ex(shuffled)

    var_t = np.maximum(np.var(perm_et, axis=0, ddof=1), 1e-12)
    var_x = np.maximum(np.var(perm_ex, axis=0, ddof=1), 1e-12)
    chi2_t_obs = float(np.sum((et_obs[valid] ** 2) / var_t[valid]))
    chi2_x_obs = float(np.sum((ex_obs[valid] ** 2) / var_x[valid]))
    chi2_t_perm = np.sum((perm_et[:, valid] ** 2) / var_t[None, valid], axis=1)
    chi2_x_perm = np.sum((perm_ex[:, valid] ** 2) / var_x[None, valid], axis=1)
    p_t = float((np.sum(chi2_t_perm >= chi2_t_obs) + 1) / (int(n_perm) + 1))
    p_x = float((np.sum(chi2_x_perm >= chi2_x_obs) + 1) / (int(n_perm) + 1))

    return {
        "status": "OK",
        "n_lenses_bright15": int(len(lens_idx)),
        "n_sources_faint85": int(len(src_idx)),
        "n_pairs": int(len(pb)),
        "n_perm": int(n_perm),
        "theta_arcsec": centers.tolist(),
        "e_t_mean": et_obs.tolist(),
        "e_t_err": np.sqrt(var_t).tolist(),
        "e_x_mean": ex_obs.tolist(),
        "e_x_err": np.sqrt(var_x).tolist(),
        "chi2_t": chi2_t_obs,
        "p_value_t": p_t,
        "chi2_x_bmode": chi2_x_obs,
        "p_value_x_bmode": p_x,
        "dof": int(np.sum(valid)),
    }


def _fetch_and_stack_ou2024_ggl() -> Dict[str, Any]:
    """Tier B data loader: live IRSA OpenUniverse2024 isolated-lens DeltaSigma(R)."""
    import fsspec
    import pyarrow.parquet as pq
    from .archive_streamer import IRSA_BASE

    url = f"{IRSA_BASE}/{OPENUNIVERSE_GALAXY_KEY}"
    cols = ["ra", "dec", "redshift", "shear1", "shear2", "um_source_galaxy_obs_sm"]
    with fsspec.open(url, "rb") as fh:
        tbl = pq.ParquetFile(fh).read_row_group(0, columns=cols)

    ra = tbl["ra"].to_numpy()
    dec = tbl["dec"].to_numpy()
    z = tbl["redshift"].to_numpy()
    g1 = tbl["shear1"].to_numpy()
    g2 = tbl["shear2"].to_numpy()
    sm = tbl["um_source_galaxy_obs_sm"].to_numpy()

    def _sph_xyz(ra_deg: np.ndarray, dec_deg: np.ndarray) -> np.ndarray:
        rr, dd = np.deg2rad(ra_deg), np.deg2rad(dec_deg)
        cd = np.cos(dd)
        return np.column_stack([cd * np.cos(rr), cd * np.sin(rr), np.sin(dd)])

    # Isolated central lens selection (Brouwer et al. 2021 criterion: no more massive neighbor within R<R_iso, |dz|<0.05)
    r_iso_mpc = 2.0
    cand_mask = (z >= 0.22) & (z <= 0.48) & (sm >= 3.0e10) & (sm <= 2.5e11) & np.isfinite(ra) & np.isfinite(dec)
    nbr_mask = (z >= 0.17) & (z <= 0.53) & (sm > 3.0e10) & np.isfinite(ra) & np.isfinite(dec)
    cand_idx = np.flatnonzero(cand_mask)
    nbr_idx = np.flatnonzero(nbr_mask)
    xyz_nbr = _sph_xyz(ra[nbr_idx], dec[nbr_idx])
    xyz_cand = _sph_xyz(ra[cand_idx], dec[cand_idx])
    da_cand = _comoving_distance_mpc_grid(z[cand_idx]) / (1.0 + z[cand_idx])
    tree_nbr = cKDTree(xyz_nbr)

    z_nbr = z[nbr_idx]
    sm_nbr = sm[nbr_idx]
    iso_flag = np.ones(len(cand_idx), dtype=bool)
    for i, ci in enumerate(cand_idx):
        chord = 2.0 * math.sin(0.5 * (r_iso_mpc / max(da_cand[i], 1e-6)))
        for j in tree_nbr.query_ball_point(xyz_cand[i], r=chord):
            ni = nbr_idx[j]
            if ni != ci and abs(z_nbr[j] - z[ci]) < 0.05 and sm_nbr[j] > sm[ci]:
                iso_flag[i] = False
                break

    lens_idx = cand_idx[iso_flag]
    src_mask = (z >= 0.65) & (z <= 2.20) & np.isfinite(g1) & np.isfinite(g2) & np.isfinite(ra) & np.isfinite(dec)
    src_idx = np.flatnonzero(src_mask)

    ra_l, dec_l, z_l, sm_l = ra[lens_idx], dec[lens_idx], z[lens_idx], sm[lens_idx]
    ra_s, dec_s, z_s, g1_s, g2_s = ra[src_idx], dec[src_idx], z[src_idx], g1[src_idx], g2[src_idx]

    chi_l = _comoving_distance_mpc_grid(z_l)
    da_l = chi_l / (1.0 + z_l)
    chi_s = _comoving_distance_mpc_grid(z_s)
    xyz_l = _sph_xyz(ra_l, dec_l)
    xyz_s = _sph_xyz(ra_s, dec_s)
    tree_s = cKDTree(xyz_s)

    pref_sig_crit = (_C_KM_S ** 2) / (4.0 * math.pi * _G_MPC_MSUN_KMS2) / 1.0e12  # M_sun/pc^2 * Mpc
    r_edges = np.geomspace(0.40, r_iso_mpc, 7)
    r_centers = np.sqrt(r_edges[:-1] * r_edges[1:])
    n_bins = len(r_centers)
    n_l = len(ra_l)

    w_lt = np.zeros((n_l, n_bins), dtype=np.float64)
    dt_num = np.zeros((n_l, n_bins), dtype=np.float64)
    dx_num = np.zeros((n_l, n_bins), dtype=np.float64)

    for i in range(n_l):
        chord_max = 2.0 * math.sin(0.5 * (r_edges[-1] / max(da_l[i], 1e-6)))
        js = tree_s.query_ball_point(xyz_l[i], r=chord_max)
        if not js:
            continue
        js = np.asarray(js, dtype=np.int64)
        bg = chi_s[js] > (chi_l[i] + 150.0)
        if not np.any(bg):
            continue
        js = js[bg]
        cos_dl = math.cos(math.radians(dec_l[i]))
        dx_west = -(((ra_s[js] - ra_l[i] + 180.0) % 360.0) - 180.0) * cos_dl
        dy_north = dec_s[js] - dec_l[i]
        r_mpc = np.deg2rad(np.hypot(dx_west, dy_north)) * da_l[i]
        bi = np.digitize(r_mpc, r_edges) - 1
        val = (bi >= 0) & (bi < n_bins)
        if not np.any(val):
            continue
        js, dx_west, dy_north, bi = js[val], dx_west[val], dy_north[val], bi[val]
        phi = np.arctan2(dy_north, dx_west)
        c2, s2 = np.cos(2.0 * phi), np.sin(2.0 * phi)
        gt = -(g1_s[js] * c2 + g2_s[js] * s2)
        gx = -(-g1_s[js] * s2 + g2_s[js] * c2)
        sig_crit = pref_sig_crit * (1.0 + z_l[i]) * chi_s[js] / (chi_l[i] * (chi_s[js] - chi_l[i]))
        w = 1.0 / (sig_crit ** 2)
        np.add.at(w_lt[i], bi, w)
        np.add.at(dt_num[i], bi, w * sig_crit * gt)
        np.add.at(dx_num[i], bi, w * sig_crit * gx)

    w_tot = w_lt.sum(axis=0)
    ds_t = dt_num.sum(axis=0) / w_tot
    ds_x = dx_num.sum(axis=0) / w_tot

    # Delete-1 lens jackknife across all isolated lenses + Hartlap unbiased precision factor
    w_leave = np.maximum(w_tot[None, :] - w_lt, 1e-30)
    jk_t = (dt_num.sum(axis=0)[None, :] - dt_num) / w_leave
    jk_x = (dx_num.sum(axis=0)[None, :] - dx_num) / w_leave
    cov_jk = ((n_l - 1.0) / n_l) * ((jk_t - jk_t.mean(axis=0)).T @ (jk_t - jk_t.mean(axis=0)))
    cov_jk_x = ((n_l - 1.0) / n_l) * ((jk_x - jk_x.mean(axis=0)).T @ (jk_x - jk_x.mean(axis=0)))
    cov_jk = cov_jk + np.diag(1.0e-6 * np.maximum(np.diag(cov_jk), 1e-6))
    cov_jk_x = cov_jk_x + np.diag(1.0e-6 * np.maximum(np.diag(cov_jk_x), 1e-6))
    hartlap = float(max(0.1, (n_l - n_bins - 2.0) / max(n_l - 1.0, 1.0)))

    d_ra = (float(np.max(ra)) - float(np.min(ra))) * math.cos(math.radians(float(np.median(dec))))
    d_dec = float(np.max(dec)) - float(np.min(dec))
    patch_area = max(d_ra * d_dec, 1.0)

    return {
        "source": "live_irsa_openuniverse2024_galaxy_10307",
        "live_irsa_fetch": True,
        "n_lenses_total": int(len(cand_idx)),
        "n_lenses_isolated": int(len(lens_idx)),
        "n_sources": int(len(src_idx)),
        "mean_z_lens": float(np.mean(z_l)),
        "mean_log10_stellar_mass": float(np.mean(np.log10(sm_l))),
        "patch_area_deg2": float(patch_area),
        "r_iso_mpc": r_iso_mpc,
        "n_jk_samples": int(n_l),
        "hartlap_factor": hartlap,
        "r_mpc": r_centers.tolist(),
        "r_edges_mpc": r_edges.tolist(),
        "ds_t_msun_pc2": ds_t.tolist(),
        "ds_t_err_jk": np.sqrt(np.diag(cov_jk)).tolist(),
        "cov_jk_t": cov_jk.tolist(),
        "ds_x_msun_pc2": ds_x.tolist(),
        "ds_x_err_jk": np.sqrt(np.diag(cov_jk_x)).tolist(),
        "cov_jk_x": cov_jk_x.tolist(),
    }


def run_campaign_rc3_holographic_weak_lensing(
    use_live_irsa: bool = True,
    n_perm_commissioning: int = 200,
    seed: int = 42,
) -> Dict[str, Any]:
    """Runs Campaign RC-3: Holographic Acceleration Scale a0 = c*H0/6 via weak-lensing
    excess surface mass density DeltaSigma(R) on OpenUniverse2024 isolated lenses plus
    commissioning HLWAS 1086 L4 B-mode systematics audit and 2027 HLWAS area forecast.
    """
    comm = _commissioning_hlwas_bmode_audit(n_perm=n_perm_commissioning, seed=seed)

    ggl: Dict[str, Any]
    if use_live_irsa:
        try:
            ggl = _fetch_and_stack_ou2024_ggl()
        except Exception as exc:
            ggl = dict(_FALLBACK_RC3_GGL)
            ggl["fallback_reason"] = f"{type(exc).__name__}: {exc}"
    else:
        ggl = dict(_FALLBACK_RC3_GGL)

    r_mpc = np.asarray(ggl["r_mpc"], dtype=np.float64)
    ds_t = np.asarray(ggl["ds_t_msun_pc2"], dtype=np.float64)
    ds_x = np.asarray(ggl["ds_x_msun_pc2"], dtype=np.float64)
    if "cov_jk_t" in ggl:
        cov_t = np.asarray(ggl["cov_jk_t"], dtype=np.float64)
        cov_x = np.asarray(ggl["cov_jk_x"], dtype=np.float64)
        hartlap = float(ggl.get("hartlap_factor", 1.0))
    else:
        cov_t = np.diag(np.asarray(ggl["ds_t_err_jk"], dtype=np.float64) ** 2)
        cov_x = np.diag(np.asarray(ggl["ds_x_err_jk"], dtype=np.float64) ** 2)
        hartlap = 1.0

    m_star = 10.0 ** float(ggl["mean_log10_stellar_mass"])
    z_l = float(ggl["mean_z_lens"])
    inv_cov_t = hartlap * np.linalg.inv(cov_t)
    inv_cov_x = hartlap * np.linalg.inv(cov_x)

    chi2_bmode = float(ds_x @ inv_cov_x @ ds_x)

    # Model 1: Fixed holographic acceleration a0 = c*H0/6 (0 free halo parameters)
    ds_holo = holographic_excess_surface_density_msun_pc2(r_mpc, m_star, a0_m_s2=A0_HOLO_M_S2)
    diff_h = ds_t - ds_holo
    chi2_holo = float(diff_h @ inv_cov_t @ diff_h)
    ln_z_holo_rel = -0.5 * chi2_holo

    # Model 2: Free-a0 holographic profile marginalized over log10(a0/a0_holo) ~ N(0, 0.5^2)
    def _logl_free_a0(u: float) -> float:
        mod = holographic_excess_surface_density_msun_pc2(r_mpc, m_star, a0_m_s2=A0_HOLO_M_S2 * (10.0 ** u))
        d = ds_t - mod
        return -0.5 * float(d @ inv_cov_t @ d)

    u_grid = np.linspace(-1.5, 1.5, 121)
    ll_u = np.array([_logl_free_a0(float(u)) for u in u_grid])
    u_best = float(u_grid[int(np.argmax(ll_u))])
    opt_u = optimize.minimize_scalar(lambda u: -_logl_free_a0(u), bounds=(u_best - 0.15, u_best + 0.15), method="bounded")
    u_hat = float(opt_u.x) if opt_u.success else u_best
    a0_best_si = float(A0_HOLO_M_S2 * (10.0 ** u_hat))
    chi2_holo_free = float(-2.0 * _logl_free_a0(u_hat))
    ll_u_max = float(max(np.max(ll_u), -0.5 * chi2_holo_free))
    z_a0, _ = integrate.quad(
        lambda u: math.exp(_logl_free_a0(u) - ll_u_max) * math.exp(-0.5 * (u / 0.5) ** 2) / (math.sqrt(2.0 * math.pi) * 0.5),
        -2.5,
        2.5,
        epsabs=1e-9,
        epsrel=1e-7,
    )
    ln_z_holo_free = ll_u_max + math.log(max(z_a0, 1e-300))

    # Model 3: Standard LCDM NFW + baryonic point mass marginalized over log10(M200c/Msun) ~ N(12.25, 0.60^2)
    def _logl_nfw(lm: float) -> float:
        mod = nfw_excess_surface_density_msun_pc2(r_mpc, 10.0 ** lm, z_lens=z_l, m_star_msun=m_star)
        d = ds_t - mod
        return -0.5 * float(d @ inv_cov_t @ d)

    lm_grid = np.linspace(10.8, 14.2, 137)
    ll_lm = np.array([_logl_nfw(float(lm)) for lm in lm_grid])
    lm_best = float(lm_grid[int(np.argmax(ll_lm))])
    opt_lm = optimize.minimize_scalar(lambda lm: -_logl_nfw(lm), bounds=(max(10.8, lm_best - 0.15), min(14.2, lm_best + 0.15)), method="bounded")
    lm_hat = float(opt_lm.x) if opt_lm.success else lm_best
    chi2_nfw = float(-2.0 * _logl_nfw(lm_hat))
    ds_nfw_best = nfw_excess_surface_density_msun_pc2(r_mpc, 10.0 ** lm_hat, z_lens=z_l, m_star_msun=m_star)
    ll_lm_max = float(max(np.max(ll_lm), -0.5 * chi2_nfw))
    z_nfw, _ = integrate.quad(
        lambda lm: math.exp(_logl_nfw(lm) - ll_lm_max) * math.exp(-0.5 * ((lm - 12.25) / 0.60) ** 2) / (math.sqrt(2.0 * math.pi) * 0.60),
        10.8,
        14.2,
        epsabs=1e-9,
        epsrel=1e-7,
    )
    ln_z_nfw = ll_lm_max + math.log(max(z_nfw, 1e-300))

    ln_b_nfw_vs_holo = float(ln_z_nfw - ln_z_holo_rel)
    ln_b_nfw_vs_holo_free = float(ln_z_nfw - ln_z_holo_free)

    # Roman 2027 HLWAS survey-area shape-noise forecast (n_eff=35/arcmin^2, sigma_e=0.26/sqrt(2))
    r_edges = np.asarray(ggl.get("r_edges_mpc", np.geomspace(0.40, 2.00, 7)), dtype=np.float64)
    da_l_mpc = float(_comoving_distance_mpc_grid(np.array([z_l]))[0] / (1.0 + z_l))
    chi_l = float(_comoving_distance_mpc_grid(np.array([z_l]))[0])
    chi_s_eff = float(_comoving_distance_mpc_grid(np.array([1.15]))[0])
    pref_sc = (_C_KM_S ** 2) / (4.0 * math.pi * _G_MPC_MSUN_KMS2) / 1.0e12
    sig_crit_eff = pref_sc * (1.0 + z_l) * chi_s_eff / (chi_l * (chi_s_eff - chi_l))
    annulus_arcmin2 = np.pi * (np.rad2deg(r_edges[1:] / da_l_mpc) * 60.0) ** 2 - np.pi * (np.rad2deg(r_edges[:-1] / da_l_mpc) * 60.0) ** 2
    n_lens_per_deg2 = float(ggl["n_lenses_isolated"]) / max(float(ggl["patch_area_deg2"]), 1.0)
    sigma_gamma = 0.26 / math.sqrt(2.0)
    n_eff_arcmin2 = 35.0
    delta_prof = ds_nfw_best - ds_holo

    area_forecasts: List[Dict[str, Any]] = []
    for area_deg2 in (5.0, 50.0, 500.0, 2000.0):
        n_l_surv = n_lens_per_deg2 * area_deg2
        n_pairs_bin = n_l_surv * annulus_arcmin2 * n_eff_arcmin2
        sigma_ds_bin = sig_crit_eff * sigma_gamma / np.sqrt(np.maximum(n_pairs_bin, 1.0))
        exp_dchi2 = float(np.sum((delta_prof / sigma_ds_bin) ** 2))
        # Laplace/Occam approx for 1-param NFW vs 0-param fixed holographic a0
        # Assume posterior precision scales with area relative to observed
        exp_ln_b = 0.5 * exp_dchi2 - 1.5
        area_forecasts.append({
            "area_deg2": float(area_deg2),
            "expected_n_isolated_lenses": int(round(n_l_surv)),
            "expected_delta_chi2_nfw_vs_holo": exp_dchi2,
            "expected_ln_b_nfw_vs_holo": float(exp_ln_b),
            "jeffreys": jeffreys_scale_label(exp_ln_b),
            "outer_bin_sigma_msun_pc2": float(sigma_ds_bin[-1]),
        })

    return {
        "a0_holo_m_s2": float(A0_HOLO_M_S2),
        "h0_km_s_mpc": float(_H0_KM_S_MPC),
        "commissioning_hlwas_bmode": comm,
        "ou2024_isolated_ggl": {
            "source": ggl["source"],
            "live_irsa_fetch": bool(ggl.get("live_irsa_fetch", False)),
            "n_lenses_total": int(ggl["n_lenses_total"]),
            "n_lenses_isolated": int(ggl["n_lenses_isolated"]),
            "n_sources": int(ggl["n_sources"]),
            "mean_z_lens": z_l,
            "mean_log10_stellar_mass": float(ggl["mean_log10_stellar_mass"]),
            "patch_area_deg2": float(ggl["patch_area_deg2"]),
            "r_iso_mpc": float(ggl.get("r_iso_mpc", 2.0)),
            "hartlap_factor": float(ggl.get("hartlap_factor", 1.0)),
            "r_mpc": r_mpc.tolist(),
            "ds_t_msun_pc2": ds_t.tolist(),
            "ds_t_err_jk": np.sqrt(np.diag(cov_t)).tolist(),
            "ds_x_msun_pc2": ds_x.tolist(),
            "ds_x_err_jk": np.sqrt(np.diag(cov_x)).tolist(),
            "chi2_bmode": chi2_bmode,
            "dof": int(len(r_mpc)),
            "ds_holo_fixed_msun_pc2": ds_holo.tolist(),
            "ds_nfw_best_msun_pc2": ds_nfw_best.tolist(),
            "chi2_holo_fixed": chi2_holo,
            "chi2_holo_free_a0": chi2_holo_free,
            "best_a0_m_s2": a0_best_si,
            "best_a0_ratio_to_holo": float(a0_best_si / A0_HOLO_M_S2),
            "chi2_nfw_best": chi2_nfw,
            "best_log10_m200c": lm_hat,
            "ln_b_nfw_vs_holo_fixed": ln_b_nfw_vs_holo,
            "ln_b_nfw_vs_holo_free_a0": ln_b_nfw_vs_holo_free,
            "jeffreys_nfw_vs_holo_fixed": jeffreys_scale_label(ln_b_nfw_vs_holo),
            "jeffreys_nfw_vs_holo_free_a0": jeffreys_scale_label(ln_b_nfw_vs_holo_free),
        },
        "roman_2027_hlwas_area_forecasts": area_forecasts,
    }
