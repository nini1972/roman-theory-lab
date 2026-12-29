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
