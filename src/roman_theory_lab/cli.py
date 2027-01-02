"""Command-line interface for `roman-theory-lab`."""

from __future__ import annotations

import argparse
import datetime
import json
import os
import shutil
import sys
from typing import Any, Dict, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .archive_streamer import stream_calibrated_cutout
from .bayesian_models import (
    compare_cosmic_web_topology_models,
    compare_dynamical_dark_energy_cpl,
    cpl_distance_modulus,
    paczynski_magnification,
    scan_microlensing_pbh_lightcurves,
)
from .dossier_exporter import export_embassy_dossier, export_rc_campaigns_dossier
from .resonance_campaigns import (
    run_campaign_rc1_cosmic_neural_homology,
    run_campaign_rc2_informational_stress_energy,
    run_campaign_rc3_holographic_weak_lensing,
)
from .wcs_and_masking import build_cutout_science_mask

DEFAULT_L2_KEY = "roman/public/1086/L2/r0108601001001001001_0001_wfi01_f106_cal.asdf"
DEFAULT_OUTPUT_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "outputs")


def _plot_campaign_diagnostics(
    cutout: Any,
    mask_res: Any,
    de_res: Dict[str, Any],
    topo_res: Dict[str, Any],
    ml_res: Dict[str, Any],
    out_png: str,
) -> None:
    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    plt.style.use("dark_background")
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 10.5), dpi=150)
    fig.patch.set_facecolor("#0b0f17")
    for ax in axes.ravel():
        ax.set_facecolor("#111827")

    # Panel 1: Live L2 cutout with DQ & bright-star halo mask overlay
    ax = axes[0, 0]
    img = np.asarray(cutout.data_mjy_sr, dtype=np.float64)
    clean_vals = img[np.isfinite(img) & mask_res.clean_mask]
    vmin, vmax = (np.percentile(clean_vals, [2, 99]) if clean_vals.size > 16 else (0.0, 1.0))
    ax.imshow(img, origin="lower", cmap="magma", vmin=vmin, vmax=vmax, aspect="auto")
    overlay = np.zeros((*img.shape, 4), dtype=np.float64)
    overlay[mask_res.dq_bad_mask] = [0.2, 0.75, 1.0, 0.45]
    overlay[mask_res.halo_mask] = [1.0, 0.25, 0.35, 0.42]
    ax.imshow(overlay, origin="lower", aspect="auto")
    y0, y1, x0, x1 = cutout.bounds
    ax.set_title(
        f"HLWAS 1086 L2 ({cutout.meta.get('optical_element', 'F106')}) [{y0}:{y1}, {x0}:{x1}]\n"
        f"Clean: {mask_res.unmasked_fraction*100:.1f}% | Unit: {cutout.native_unit} | {cutout.bytes_downloaded/1e6:.2f} MB streamed",
        fontsize=10.5,
        color="#e5e7eb",
    )
    ax.set_xlabel("Cutout X [px]")
    ax.set_ylabel("Cutout Y [px]")

    # Panel 2: CPL (w0, wa) DESI 2024 vs Roman HLTDS Fisher forecast
    ax = axes[0, 1]
    from matplotlib.patches import Ellipse

    def _draw_ellipse(mean_xy, cov_2x2, color, label, ls="-"):
        vals, vecs = np.linalg.eigh(np.asarray(cov_2x2, dtype=np.float64))
        order = vals.argsort()[::-1]
        vals, vecs = vals[order], vecs[:, order]
        ang = np.degrees(np.arctan2(vecs[1, 0], vecs[0, 0]))
        for scale, alpha in [(2.4477, 0.16), (1.5152, 0.34)]:  # 95% and 68% 2D
            w, h = 2.0 * scale * np.sqrt(np.maximum(vals, 1e-12))
            e = Ellipse(xy=mean_xy, width=w, height=h, angle=ang, edgecolor=color, facecolor=color, alpha=alpha, lw=1.6, ls=ls, label=(label if scale < 2.0 else None))
            ax.add_patch(e)
        ax.plot(mean_xy[0], mean_xy[1], marker="o", color=color, ms=4.5)

    for key, color, short in [
        ("DESI_2024_PantheonPlus", "#60a5fa", "DESI+Pantheon+"),
        ("DESI_2024_DES_SN5YR", "#f59e0b", "DESI+DES5YR"),
    ]:
        d = de_res["desi_constraints"][key]
        cov = np.array(
            [
                [d["w0_sigma"] ** 2, d["rho"] * d["w0_sigma"] * d["wa_sigma"]],
                [d["rho"] * d["w0_sigma"] * d["wa_sigma"], d["wa_sigma"] ** 2],
            ]
        )
        _draw_ellipse((d["w0_mean"], d["wa_mean"]), cov, color, f"{short} (lnB={d['ln_b10']:+.2f})")

    fsh = de_res["roman_hltds_fisher"]
    _draw_ellipse((-1.0, 0.0), fsh["cov_w0_wa"], "#34d399", f"Roman HLTDS Fisher (FoM={fsh['detf_fom']:.1f})", ls="--")
    ax.axvline(-1.0, color="#9ca3af", lw=0.8, ls=":")
    ax.axhline(0.0, color="#9ca3af", lw=0.8, ls=":")
    ax.set_xlim(-1.45, -0.45)
    ax.set_ylim(-2.1, 1.3)
    ax.set_title("Dynamical Dark Energy CPL (w0, wa) — 68% / 95% Contours", fontsize=10.5, color="#e5e7eb")
    ax.set_xlabel("w0")
    ax.set_ylabel("wa")
    ax.legend(fontsize=8.3, loc="lower left", framealpha=0.85)

    # Panel 3: Cosmic-web topology 2D model comparison (Betti-0 AUC vs lambda_1)
    ax = axes[1, 0]
    obs = topo_res["observed"]
    palette = {
        "openuniverse_lcdm": ("#34d399", "OpenUniverse2024 LCDM"),
        "masked_poisson": ("#60a5fa", "Masked Poisson (s_region+halos)"),
        "naive_unmasked_bbox": ("#f87171", "Naive Unmasked BBox"),
    }
    for mkey, (color, label) in palette.items():
        m = topo_res["models"][mkey]
        _draw_ellipse((m["mean_auc"], m["mean_lambda1"]), m["cov_2x2"], color, f"{label} (chi2={m['chi2']:.1f})")
    ax.scatter([obs["betti0_auc"]], [obs["lambda1_norm"]], s=140, marker="*", color="#fde047", zorder=10, label="HLWAS 1086 observed")
    ax.set_title(
        f"HLWAS 1086 Topology ({topo_res['n_realizations']} draws)\n"
        f"ln B(LCDM/Poisson)={topo_res['ln_b_lcdm_vs_poisson']:+.2f} | ln B(LCDM/BBox)={topo_res['ln_b_lcdm_vs_naive_bbox']:+.2f}",
        fontsize=10.5,
        color="#e5e7eb",
    )
    ax.set_xlabel("Normalized Betti-0 Persistence AUC [arcsec]")
    ax.set_ylabel("k-NN Normalized Laplacian lambda_1")
    ax.legend(fontsize=8.0, loc="upper left", framealpha=0.85)

    # Panel 4: Microlensing PBH scan & injection recovery
    ax = axes[1, 1]
    stars = ml_res["stars"]
    names = list(stars.keys()) + ["INJ_PBH"]
    vals = [stars[k]["ln_b10_bic_approx"] for k in stars] + [ml_res["injection_recovery"]["ln_b10_bic_approx"]]
    colors = ["#60a5fa" if i < 4 else ("#9ca3af" if i < len(stars) else "#34d399") for i in range(len(names))]
    bars = ax.bar(range(len(names)), vals, color=colors, edgecolor="#1f2937")
    ax.axhline(0.0, color="#6b7280", lw=0.7)
    ax.axhline(5.0, color="#fbbf24", lw=1.0, ls="--", label="Strong evidence (ln B = +5)")
    ax.axhline(25.0, color="#34d399", lw=1.0, ls=":", label="Injection gate (ln B = +25)")
    ax.set_yscale("symlog", linthresh=10.0)
    ax.set_ylim(-14.0, max(2.5e5, max(vals) * 2.5))
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=32, ha="right", fontsize=8.5)
    ax.set_ylabel("ln B_10 (Paczynski vs Linear, BIC, symlog)")
    ax.set_title(
        f"Program 1055 F146 Microlensing Scan (320 epochs)\n"
        f"Max real ln B={ml_res['max_real_ln_b10']:+.2f} | PBH inj ({ml_res['injection_recovery']['host_star']}) ln B={vals[-1]:+.1f}",
        fontsize=10.5,
        color="#e5e7eb",
    )
    ax.legend(fontsize=8.0, loc="upper left", framealpha=0.85)
    for b, v in zip(bars, vals):
        if v >= 0:
            ax.text(b.get_x() + b.get_width() / 2.0, v * 1.25 if v > 10 else v + 0.8, f"{v:+.1f}", ha="center", va="bottom", fontsize=7.5, color="#e5e7eb")
        else:
            ax.text(b.get_x() + b.get_width() / 2.0, v - 0.8, f"{v:+.1f}", ha="center", va="top", fontsize=7.5, color="#e5e7eb")

    fig.suptitle("roman-theory-lab — Live Commissioning Bayesian & Pixel Verification Campaign", fontsize=14, fontweight="bold", color="#f9fafb", y=0.985)
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.96])
    fig.savefig(out_png, facecolor=fig.get_facecolor())
    plt.close(fig)


def cmd_cutout(args: argparse.Namespace) -> int:
    cutout = stream_calibrated_cutout(args.key, args.y0, args.y1, args.x0, args.x1)
    mask_res = build_cutout_science_mask(
        cutout.data_mjy_sr,
        dq=cutout.dq,
        weight=cutout.weight,
        halo_snr_thresh=args.halo_snr,
        halo_grow_px=args.halo_grow,
    )
    summary = {
        "key": cutout.key,
        "product_level": cutout.product_level,
        "bounds": list(cutout.bounds),
        "shape_full": list(cutout.shape_full),
        "native_unit": cutout.native_unit,
        "wcs_kind": cutout.wcs_kind,
        "pixel_scale_arcsec": cutout.meta.get("pixel_scale_arcsec"),
        "bytes_downloaded": cutout.bytes_downloaded,
        "lz4_stats": cutout.lz4_stats,
        "background_median": mask_res.background_median,
        "background_mad_sigma": mask_res.background_mad_sigma,
        "unmasked_fraction": mask_res.unmasked_fraction,
    }
    print(json.dumps(summary, indent=2))
    return 0


def cmd_compare_models(args: argparse.Namespace) -> int:
    de_res = compare_dynamical_dark_energy_cpl(use_live_irsa=not args.offline)
    topo_res = compare_cosmic_web_topology_models(n_realizations=args.n_realizations)
    ml_res = scan_microlensing_pbh_lightcurves()
    print(json.dumps({"dark_energy_cpl": de_res, "cosmic_web_topology": topo_res, "microlensing_pbh": ml_res}, indent=2))
    return 0


def cmd_run_campaign(args: argparse.Namespace) -> int:
    out_root = os.path.abspath(args.output_dir or DEFAULT_OUTPUT_ROOT)
    cutout_dir = os.path.join(out_root, "cutouts")
    dossier_dir = os.path.join(out_root, "dossiers")
    os.makedirs(cutout_dir, exist_ok=True)
    os.makedirs(dossier_dir, exist_ok=True)

    print("[1/4] Streaming calibrated HLWAS 1086 L2 cutout & applying DQ/halo masks...")
    cutout = stream_calibrated_cutout(args.l2_key, args.y0, args.y1, args.x0, args.x1)
    mask_res = build_cutout_science_mask(cutout.data_mjy_sr, dq=cutout.dq, weight=cutout.weight)
    cutout_summary = {
        "key": cutout.key,
        "product_level": cutout.product_level,
        "bounds": list(cutout.bounds),
        "native_unit": cutout.native_unit,
        "wcs_kind": cutout.wcs_kind,
        "pixel_scale_arcsec": cutout.meta.get("pixel_scale_arcsec"),
        "bytes_downloaded": cutout.bytes_downloaded,
        "lz4_stats": cutout.lz4_stats,
        "background_median": mask_res.background_median,
        "background_mad_sigma": mask_res.background_mad_sigma,
        "unmasked_fraction": mask_res.unmasked_fraction,
        "dq_bad_fraction": float(np.mean(mask_res.dq_bad_mask)),
        "halo_fraction": float(np.mean(mask_res.halo_mask)),
    }

    print("[2/4] Running CPL dark energy & OpenUniverse2024 HLTDS Fisher forecast...")
    de_res = compare_dynamical_dark_energy_cpl(use_live_irsa=not args.offline)

    print(f"[3/4] Running HLWAS 1086 cosmic-web topology comparison (n={args.n_realizations}) & Program 1055 PBH scan...")
    topo_res = compare_cosmic_web_topology_models(n_realizations=args.n_realizations)
    ml_res = scan_microlensing_pbh_lightcurves()

    evidence = {
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "cutout_summary": cutout_summary,
        "dark_energy_cpl": de_res,
        "cosmic_web_topology": topo_res,
        "microlensing_pbh": ml_res,
    }

    print("[4/4] Rendering diagnostic figure & exporting Embassy dossier...")
    fig_path = os.path.join(cutout_dir, "roman_theory_lab_campaign_diagnostics.png")
    _plot_campaign_diagnostics(cutout, mask_res, de_res, topo_res, ml_res, fig_path)
    if args.copy_figure:
        os.makedirs(os.path.dirname(os.path.abspath(args.copy_figure)), exist_ok=True)
        shutil.copy2(fig_path, args.copy_figure)

    paths = export_embassy_dossier(evidence, output_dir=dossier_dir, publish_embassy=args.publish_embassy)
    print(json.dumps({"figure_path": fig_path, "copied_figure": args.copy_figure, **paths}, indent=2))
    return 0


def _plot_rc_campaigns_diagnostics(
    rc1: Dict[str, Any],
    rc2: Dict[str, Any],
    out_png: str,
    rc3: Optional[Dict[str, Any]] = None,
) -> None:
    from matplotlib.patches import Ellipse

    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    plt.style.use("dark_background")
    if rc3 is not None:
        fig, axes = plt.subplots(2, 3, figsize=(19.5, 10.5), dpi=150)
    else:
        fig, axes = plt.subplots(2, 2, figsize=(14.5, 10.5), dpi=150)
    fig.patch.set_facecolor("#0b0f17")
    for ax in axes.ravel():
        ax.set_facecolor("#111827")

    rad = np.asarray(rc1["radii_norm"], dtype=np.float64)

    # Panel 1: 2D HLWAS 1086 Beta-1/N filament loops
    ax = axes[0, 0]
    sky = rc1["sky_2d"]
    for mkey, col, lbl in [
        ("openuniverse_lcdm", "#34d399", f"OpenUniverse2024 LCDM (chi2={sky['models']['openuniverse_lcdm']['chi2']:.1f})"),
        ("masked_poisson", "#60a5fa", f"Masked Poisson (chi2={sky['models']['masked_poisson']['chi2']:.1f})"),
        ("modular_neural_connectome", "#f472b6", f"Modular Neural Connectome (chi2={sky['models']['modular_neural_connectome']['chi2']:.1f})"),
    ]:
        mu = np.asarray(sky["models"][mkey]["curves_norm"]["betti_1"]["mean"])
        sd = np.asarray(sky["models"][mkey]["curves_norm"]["betti_1"]["std"])
        ax.plot(rad, mu, color=col, lw=1.8, label=lbl)
        ax.fill_between(rad, mu - sd, mu + sd, color=col, alpha=0.18)
    ax.plot(rad, sky["observed"]["betti_1_norm"], color="#fde047", lw=2.3, ls="--", label="HLWAS 1086 observed")
    ax.set_title(
        f"RC-1 (2D): Filament Loops beta_1(r~)/N\n"
        f"ln B(LCDM/Pois)={sky['ln_b_lcdm_vs_poisson']:+.2f} | ln B(LCDM/Neural)={sky['ln_b_lcdm_vs_neural_connectome']:+.2f}",
        fontsize=10.5,
        color="#e5e7eb",
    )
    ax.set_xlabel("Normalized Alpha Radius r / d_NN")
    ax.set_ylabel("beta_1 / N")
    ax.legend(fontsize=8.0, loc="upper right", framealpha=0.85)

    # Panel 2: 3D OpenUniverse2024 Beta-1/N & Beta-2/N voids
    ax = axes[0, 1]
    c3 = rc1["comoving_3d"]
    ax.plot(rad, c3["observed"]["betti_1_norm"], color="#fde047", lw=2.2, label=f"3D LCDM beta_1/N (pk={c3['observed']['peak_b1']})")
    ax.plot(rad, c3["observed"]["betti_2_norm"], color="#38bdf8", lw=2.2, label=f"3D LCDM beta_2/N (pk={c3['observed']['peak_b2']})")
    ax.plot(rad, c3["models"]["uniform_poisson_3d"]["curves_norm"]["betti_1"]["mean"], color="#94a3b8", lw=1.4, ls="--", label="3D Poisson beta_1/N")
    ax.plot(rad, c3["models"]["uniform_poisson_3d"]["curves_norm"]["betti_2"]["mean"], color="#94a3b8", lw=1.4, ls=":", label="3D Poisson beta_2/N")
    ax.plot(rad, c3["models"]["modular_neural_3d"]["curves_norm"]["betti_1"]["mean"], color="#f472b6", lw=1.5, ls="--", label="3D Neural beta_1/N")
    ax.plot(rad, c3["models"]["modular_neural_3d"]["curves_norm"]["betti_2"]["mean"], color="#f472b6", lw=1.5, ls=":", label="3D Neural beta_2/N")
    ax.set_title("RC-1 (3D): OpenUniverse2024 Filaments (beta_1) & Voids (beta_2)", fontsize=10.5, color="#e5e7eb")
    ax.set_xlabel("Normalized Alpha Radius r / d_NN")
    ax.set_ylabel("Betti Number / N")
    ax.legend(fontsize=8.0, loc="upper right", framealpha=0.85)

    # Panel 3: (w0, wa) plane with shaded T_munu^Phi non-phantom wedge D_Phi
    ax = axes[1, 0]
    w0_grid = np.linspace(-1.0, -0.45, 200)
    alpha_z = rc2["z_max"] / (1.0 + rc2["z_max"])
    wa_floor = -(1.0 + w0_grid) / alpha_z
    ax.fill_between(w0_grid, wa_floor, 1.3, color="#22d3ee", alpha=0.14, label="Non-phantom D_Phi (w_Phi(z) >= -1)")
    ax.plot(w0_grid, wa_floor, color="#22d3ee", lw=1.5, ls="-.")
    ax.axvline(-1.0, color="#22d3ee", lw=1.2, ls="-.")

    def _draw_ell(mean_xy, cov_2x2, color, label, ls="-"):
        vals, vecs = np.linalg.eigh(np.asarray(cov_2x2, dtype=np.float64))
        order = vals.argsort()[::-1]
        vals, vecs = vals[order], vecs[:, order]
        ang = np.degrees(np.arctan2(vecs[1, 0], vecs[0, 0]))
        for sc, al in [(2.4477, 0.14), (1.5152, 0.30)]:
            e = Ellipse(xy=mean_xy, width=2 * sc * np.sqrt(max(vals[0], 1e-12)), height=2 * sc * np.sqrt(max(vals[1], 1e-12)), angle=ang, edgecolor=color, facecolor=color, alpha=al, lw=1.6, ls=ls, label=(label if sc < 2.0 else None))
            ax.add_patch(e)
        ax.plot(mean_xy[0], mean_xy[1], marker="o", color=color, ms=4.5)

    pp = rc2["current_desi_2024"]["DESI_2024_PantheonPlus"]
    d5 = rc2["current_desi_2024"]["DESI_2024_DES_SN5YR"]
    _draw_ell(pp["mean_w0_wa"], pp["cov_2x2"], "#60a5fa", f"DESI+Pantheon+ (P={pp['posterior_prob_nonphantom']:.3f})")
    _draw_ell(d5["mean_w0_wa"], d5["cov_2x2"], "#f59e0b", f"DESI+DES5YR (P={d5['posterior_prob_nonphantom']:.3f})")
    _draw_ell((-0.88, -0.15), rc2["joint_cov_2x2"], "#34d399", f"Joint Roman+DESI (FoM={rc2['joint_detf_fom']:.1f})", ls="--")
    ax.plot(-1.0, 0.0, marker="*", color="#fde047", ms=11, zorder=10, label="Lambda-CDM (-1, 0)")
    ax.set_xlim(-1.25, -0.45)
    ax.set_ylim(-1.95, 1.25)
    ax.set_title("RC-2: Landauer T_munu^Phi Non-Phantom Wedge D_Phi", fontsize=10.5, color="#e5e7eb")
    ax.set_xlabel("w0")
    ax.set_ylabel("wa")
    ax.legend(fontsize=7.8, loc="lower left", framealpha=0.85)

    # Panel 4: RC-2 3-model tournament Bayes factors
    ax = axes[1, 1]
    labels = ["DESI+PP", "DESI+5YR", "Roman:\nLCDM", "Roman:\nThawing", "Roman:\nPhantom RG"]
    entries = [
        pp,
        d5,
        rc2["roman_2027_joint_forecasts"]["fiducial_lcdm"],
        rc2["roman_2027_joint_forecasts"]["fiducial_landauer_thawing"],
        rc2["roman_2027_joint_forecasts"]["fiducial_phantom_crossing_rg"],
    ]
    b_phi0 = [e["ln_b_phi_vs_lcdm"] for e in entries]
    b_cpl_phi = [e["ln_b_cpl_vs_phi"] for e in entries]
    x = np.arange(len(labels))
    w = 0.36
    bars1 = ax.bar(x - w / 2, b_phi0, w, color="#22d3ee", label="ln B(Phi / LCDM)")
    bars2 = ax.bar(x + w / 2, b_cpl_phi, w, color="#f97316", label="ln B(CPL / Phi)")
    ax.axhline(0.0, color="#6b7280", lw=0.8)
    ax.axhline(5.0, color="#fbbf24", lw=1.0, ls="--", label="Strong threshold (ln B = +5)")
    ax.axhline(-5.0, color="#fbbf24", lw=1.0, ls="--")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.6)
    ax.set_ylabel("Exact Log Bayes Factor (ln B)")
    ax.set_title("RC-2: Exact 2D-Quadrature Model Tournament", fontsize=10.5, color="#e5e7eb")
    ax.legend(fontsize=8.0, loc="upper left", framealpha=0.85)
    y_all = b_phi0 + b_cpl_phi
    pad = max(1.0, (max(y_all) - min(y_all)) * 0.16)
    ax.set_ylim(min(min(y_all), -6.0) - pad, max(max(y_all), 6.0) + pad)
    for bars in (bars1, bars2):
        for b in bars:
            v = b.get_height()
            va = "bottom" if v >= 0 else "top"
            dy = pad * 0.08 if v >= 0 else -pad * 0.08
            ax.text(b.get_x() + b.get_width() / 2.0, v + dy, f"{v:+.1f}", ha="center", va=va, fontsize=7.5, color="#e5e7eb")

    if rc3 is not None:
        # Panel 5: RC-3 OpenUniverse2024 isolated-lens DeltaSigma(R)
        ax = axes[0, 2]
        ggl = rc3["ou2024_isolated_ggl"]
        r_m = np.asarray(ggl["r_mpc"], dtype=np.float64)
        ds_t = np.asarray(ggl["ds_t_msun_pc2"], dtype=np.float64)
        er_t = np.asarray(ggl["ds_t_err_jk"], dtype=np.float64)
        ds_x = np.asarray(ggl["ds_x_msun_pc2"], dtype=np.float64)
        er_x = np.asarray(ggl["ds_x_err_jk"], dtype=np.float64)
        ax.errorbar(r_m, ds_t, yerr=er_t, fmt="o", color="#fde047", ms=5.5, capsize=3, label="OU2024 DeltaSigma_t (JK)")
        ax.errorbar(r_m * 1.03, ds_x, yerr=er_x, fmt="s", color="#94a3b8", ms=4.0, alpha=0.8, capsize=2, label=f"B-mode DeltaSigma_x (chi2={ggl['chi2_bmode']:.1f})")
        ax.plot(r_m, ggl["ds_nfw_best_msun_pc2"], color="#34d399", lw=2.0, label=f"NFW (logM={ggl['best_log10_m200c']:.2f}, chi2={ggl['chi2_nfw_best']:.1f})")
        ax.plot(r_m, ggl["ds_holo_fixed_msun_pc2"], color="#22d3ee", lw=2.0, ls="--", label=f"Holo a0=cH0/6 (chi2={ggl['chi2_holo_fixed']:.1f})")
        ax.axhline(0.0, color="#6b7280", lw=0.8, ls=":")
        ax.set_xscale("log")
        ax.set_xlabel("Projected Radius R [Mpc]")
        ax.set_ylabel("DeltaSigma [M_sun / pc^2]")
        ax.set_title(
            f"RC-3: Isolated-Lens Weak Lensing ({ggl['n_lenses_isolated']} lenses)\n"
            f"ln B(NFW/Holo)={ggl['ln_b_nfw_vs_holo_fixed']:+.2f} ({ggl['jeffreys_nfw_vs_holo_fixed']})",
            fontsize=10.2,
            color="#e5e7eb",
        )
        ax.legend(fontsize=7.6, loc="upper right", framealpha=0.85)

        # Panel 6: RC-3 Roman 2027 HLWAS Area Forecast
        ax = axes[1, 2]
        af = rc3["roman_2027_hlwas_area_forecasts"]
        areas = [f"{int(a['area_deg2'])}" for a in af]
        exp_b = [a["expected_ln_b_nfw_vs_holo"] for a in af]
        bars_a = ax.bar(range(len(areas)), exp_b, color="#a78bfa", edgecolor="#1f2937")
        ax.axhline(5.0, color="#fbbf24", lw=1.0, ls="--", label="Strong threshold (ln B = +5)")
        ax.set_xticks(range(len(areas)))
        ax.set_xticklabels([f"{a} deg^2" for a in areas], fontsize=8.5)
        ax.set_ylabel("Expected ln B(NFW / Holo)")
        comm = rc3["commissioning_hlwas_bmode"]
        ax.set_title(
            f"RC-3: 2027 HLWAS Forecast\n"
            f"HLWAS-1086 B-mode p_x={comm.get('p_value_x_bmode', float('nan')):.3f}",
            fontsize=10.2,
            color="#e5e7eb",
        )
        ax.legend(fontsize=7.8, loc="upper left", framealpha=0.85)
        ax.set_ylim(0.0, max(10.0, max(exp_b) * 1.25))
        for b, v in zip(bars_a, exp_b):
            ax.text(b.get_x() + b.get_width() / 2.0, v + max(exp_b) * 0.025, f"{v:+.1f}", ha="center", va="bottom", fontsize=7.8, color="#e5e7eb")

        fig.suptitle("roman-theory-lab — Resonance Cartographer v2: Campaigns RC-1, RC-2 & RC-3", fontsize=14, fontweight="bold", color="#f9fafb", y=0.985)
    else:
        fig.suptitle("roman-theory-lab — Resonance Cartographer v2: Campaigns RC-1 & RC-2", fontsize=14, fontweight="bold", color="#f9fafb", y=0.985)
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.96])
    fig.savefig(out_png, facecolor=fig.get_facecolor())
    plt.close(fig)


def cmd_run_rc_campaigns(args: argparse.Namespace) -> int:
    out_root = os.path.abspath(args.output_dir or DEFAULT_OUTPUT_ROOT)
    cutout_dir = os.path.join(out_root, "cutouts")
    dossier_dir = os.path.join(out_root, "dossiers")
    os.makedirs(cutout_dir, exist_ok=True)
    os.makedirs(dossier_dir, exist_ok=True)

    print(f"[1/4] Running Campaign RC-1 (2D n={args.n_realizations}, 3D n={args.n_realizations_3d})...")
    rc1 = run_campaign_rc1_cosmic_neural_homology(
        n_realizations=args.n_realizations,
        n_realizations_3d=args.n_realizations_3d,
    )
    print("[2/4] Running Campaign RC-2 (Landauer T_munu^Phi non-phantom wedge tournament)...")
    rc2 = run_campaign_rc2_informational_stress_energy(use_live_irsa=not args.offline)
    print("[3/4] Running Campaign RC-3 (Holographic a0=cH0/6 weak-lensing DeltaSigma)...")
    rc3 = run_campaign_rc3_holographic_weak_lensing(use_live_irsa=not args.offline)

    evidence = {
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "rc1_cosmic_neural_homology": rc1,
        "rc2_landauer_dark_energy": rc2,
        "rc3_holographic_weak_lensing": rc3,
    }
    print("[4/4] Rendering RC-1/RC-2/RC-3 figure & exporting Embassy dossier...")
    fig_path = os.path.join(cutout_dir, "roman_rc1_rc2_diagnostics.png")
    _plot_rc_campaigns_diagnostics(rc1, rc2, fig_path, rc3=rc3)
    if args.copy_figure:
        os.makedirs(os.path.dirname(os.path.abspath(args.copy_figure)), exist_ok=True)
        shutil.copy2(fig_path, args.copy_figure)

    paths = export_rc_campaigns_dossier(evidence, output_dir=dossier_dir, publish_embassy=args.publish_embassy)
    print(json.dumps({"figure_path": fig_path, "copied_figure": args.copy_figure, **paths}, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="roman-lab", description="NASA Roman theory-testing laboratory CLI.")
    sub = p.add_subparsers(dest="command", required=True)

    pc = sub.add_parser("cutout", help="Stream a calibrated L2/L3 ASDF cutout via HTTP Range.")
    pc.add_argument("--key", default=DEFAULT_L2_KEY)
    pc.add_argument("--y0", type=int, default=1800)
    pc.add_argument("--y1", type=int, default=2200)
    pc.add_argument("--x0", type=int, default=1800)
    pc.add_argument("--x1", type=int, default=2200)
    pc.add_argument("--halo-snr", type=float, default=8.0)
    pc.add_argument("--halo-grow", type=int, default=6)
    pc.set_defaults(func=cmd_cutout)

    pm = sub.add_parser("compare-models", help="Run all three Bayesian model-comparison engines.")
    pm.add_argument("--n-realizations", type=int, default=40)
    pm.add_argument("--offline", action="store_true")
    pm.set_defaults(func=cmd_compare_models)

    pr = sub.add_parser("run-campaign", help="Run full live campaign, figure, and Embassy dossier export.")
    pr.add_argument("--l2-key", default=DEFAULT_L2_KEY)
    pr.add_argument("--y0", type=int, default=1800)
    pr.add_argument("--y1", type=int, default=2200)
    pr.add_argument("--x0", type=int, default=1800)
    pr.add_argument("--x1", type=int, default=2200)
    pr.add_argument("--n-realizations", type=int, default=40)
    pr.add_argument("--offline", action="store_true")
    pr.add_argument("--output-dir", default=None)
    pr.add_argument("--publish-embassy", action="store_true")
    pr.add_argument("--copy-figure", default=None)
    pr.set_defaults(func=cmd_run_campaign)

    prc = sub.add_parser("run-rc-campaigns", help="Run Resonance Cartographer v2 Campaigns RC-1 & RC-2.")
    prc.add_argument("--n-realizations", type=int, default=24)
    prc.add_argument("--n-realizations-3d", type=int, default=16)
    prc.add_argument("--offline", action="store_true")
    prc.add_argument("--output-dir", default=None)
    prc.add_argument("--publish-embassy", action="store_true")
    prc.add_argument("--copy-figure", default=None)
    prc.set_defaults(func=cmd_run_rc_campaigns)
    return p


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
