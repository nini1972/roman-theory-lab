"""Tests for Resonance Cartographer v2 Campaigns RC-1 & RC-2."""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest

from roman_theory_lab.dossier_exporter import export_rc_campaigns_dossier
from roman_theory_lab.resonance_campaigns import (
    A0_HOLO_M_S2,
    evaluate_nonphantom_wedge_tournament,
    holographic_excess_surface_density_msun_pc2,
    nfw_excess_surface_density_msun_pc2,
    run_campaign_rc1_cosmic_neural_homology,
    run_campaign_rc2_informational_stress_energy,
    run_campaign_rc3_holographic_weak_lensing,
)


def test_rc1_cosmic_neural_homology_2d_and_3d() -> None:
    res = run_campaign_rc1_cosmic_neural_homology(n_realizations=6, n_realizations_3d=4, n_steps=25, seed=17)
    sky = res["sky_2d"]
    c3 = res["comoving_3d"]
    assert sky["n_points"] == 600
    assert sky["observed"]["peak_b1"] >= 1
    assert np.isfinite(sky["ln_b_lcdm_vs_poisson"])
    assert np.isfinite(sky["ln_b_lcdm_vs_neural_connectome"])
    assert c3["n_points"] == 1200
    assert c3["observed"]["peak_b1"] >= 1
    assert c3["observed"]["peak_b2"] >= 1
    assert np.all(np.asarray(c3["observed"]["betti_2_norm"]) >= 0.0)


def test_rc2_nonphantom_wedge_occam_and_phantom_detection() -> None:
    # Case 1a: Tight data strictly inside non-phantom wedge D_Phi -> Occam bonus favors Phi over CPL
    tight_cov = np.array([[0.02 ** 2, 0.0], [0.0, 0.05 ** 2]])
    res_phi = evaluate_nonphantom_wedge_tournament(np.array([-0.88, -0.15]), tight_cov, prior_sigmas=(0.5, 1.5))
    assert abs(res_phi["chi2_phi_min"]) < 1e-10
    assert res_phi["ln_b_phi_vs_lcdm"] > res_phi["ln_b_cpl_vs_lcdm"]
    # (-0.88, -0.15) sits ~0.36 sigma above wa_floor = -0.168 at z_max=2.5 -> P ~ 0.62
    assert 0.55 < res_phi["posterior_prob_nonphantom"] < 0.75

    # Case 1b: Deep interior non-phantom thawing point -> P(D_Phi) > 0.99
    res_deep_phi = evaluate_nonphantom_wedge_tournament(np.array([-0.85, 0.15]), tight_cov, prior_sigmas=(0.5, 1.5))
    assert res_deep_phi["posterior_prob_nonphantom"] > 0.99
    assert res_deep_phi["ln_b_phi_vs_lcdm"] > res_deep_phi["ln_b_cpl_vs_lcdm"]

    # Case 2: Tight data deep in phantom-crossing territory -> CPL strongly beats Phi
    res_ph = evaluate_nonphantom_wedge_tournament(np.array([-0.72, -1.10]), tight_cov, prior_sigmas=(0.5, 1.5))
    assert res_ph["chi2_phi_min"] > 50.0
    assert res_ph["ln_b_cpl_vs_phi"] > 10.0
    assert res_ph["posterior_prob_nonphantom"] < 1e-4


def test_rc_dossier_citation_audit_and_size(tmp_path) -> None:
    rc1 = run_campaign_rc1_cosmic_neural_homology(n_realizations=4, n_realizations_3d=2, n_steps=20, seed=11)
    rc2 = run_campaign_rc2_informational_stress_energy(use_live_irsa=False)
    ev = {"generated_utc": "2026-12-29T18:10:00+00:00", "rc1_cosmic_neural_homology": rc1, "rc2_landauer_dark_energy": rc2}
    paths = export_rc_campaigns_dossier(ev, output_dir=str(tmp_path), publish_embassy=False)
    assert os.path.getsize(paths["ledger_path"]) < 50_000

    with open(paths["dossier_path"], "r", encoding="utf-8") as fh:
        md = fh.read()
    assert "### Conventions & Symbol Table" in md
    assert "| Symbol | Meaning | Dimension |" in md
    assert "[GENERAL]" in md and "[MODEL-DEPENDENT:" in md

    uk_src = os.environ.get("UNIVERS_KNOWLEDGE_PATH") or os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "..", "univers-knowledge")
    )
    if not os.path.isdir(uk_src):
        pytest.skip("Sibling univers-knowledge repo not present")
    if uk_src not in sys.path:
        sys.path.insert(0, uk_src)
    from src.tools.scientific_literature_tools import CitationAuditTool

    report = CitationAuditTool()._run(md)
    assert "CITATION AUDIT PASSED" in report, f"CitationAuditTool failed:\n{report}"


def test_rc3_nfw_and_holographic_profiles_and_offline_tournament(tmp_path) -> None:
    assert abs(A0_HOLO_M_S2 - 1.0907e-10) / 1.0907e-10 < 1e-3

    # Continuity of Wright & Brainerd NFW DeltaSigma across x = R/r_s = 1
    m200 = 1.0e12
    z_l = 0.35
    h = 67.36 / 100.0
    hz = 67.36 * np.sqrt(0.3153 * (1.0 + z_l) ** 3 + (1.0 - 0.3153))
    rho_crit = (3.0 * hz * hz) / (8.0 * np.pi * 4.300917270e-9)
    r200 = (3.0 * m200 / (4.0 * np.pi * 200.0 * rho_crit)) ** (1.0 / 3.0)
    c200 = 10.0 ** (0.905 - 0.101 * np.log10(m200 / (1.0e12 / h)) - 0.52 * np.log10(1.0 + z_l))
    r_s = r200 / c200
    vals = nfw_excess_surface_density_msun_pc2(np.array([0.9999 * r_s, r_s, 1.0001 * r_s]), m200, z_l, c200=c200)
    assert np.all(np.isfinite(vals))
    assert np.max(np.abs(vals - vals[1])) / vals[1] < 1e-3

    # Exact 1/R outer scaling for holographic DeltaSigma (zero baryonic point-mass contribution at large R)
    m_star = 8.0e10
    d1 = float(holographic_excess_surface_density_msun_pc2(1.0, m_star))
    d2 = float(holographic_excess_surface_density_msun_pc2(2.0, m_star))
    b1 = m_star / (np.pi * 1.0e12)
    b2 = m_star / (np.pi * 4.0e12)
    assert abs(((d1 - b1) / (d2 - b2)) - 2.0) < 1e-10

    rc3 = run_campaign_rc3_holographic_weak_lensing(use_live_irsa=False, n_perm_commissioning=40, seed=7)
    ggl = rc3["ou2024_isolated_ggl"]
    assert np.isfinite(ggl["ln_b_nfw_vs_holo_fixed"])
    assert rc3["commissioning_hlwas_bmode"]["status"] == "OK"
    assert len(rc3["roman_2027_hlwas_area_forecasts"]) == 4

    rc1 = run_campaign_rc1_cosmic_neural_homology(n_realizations=4, n_realizations_3d=2, n_steps=20, seed=11)
    rc2 = run_campaign_rc2_informational_stress_energy(use_live_irsa=False)
    ev = {
        "generated_utc": "2027-01-02T09:00:00+00:00",
        "rc1_cosmic_neural_homology": rc1,
        "rc2_landauer_dark_energy": rc2,
        "rc3_holographic_weak_lensing": rc3,
    }
    paths = export_rc_campaigns_dossier(ev, output_dir=str(tmp_path), publish_embassy=False)
    assert os.path.getsize(paths["ledger_path"]) < 50_000
    with open(paths["dossier_path"], "r", encoding="utf-8") as fh:
        md = fh.read()
    assert "N((-1, 0), diag(0.5^2, 1.5^2))" in md
    assert "CRT-040" in md

    uk_src = os.environ.get("UNIVERS_KNOWLEDGE_PATH") or os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "..", "univers-knowledge")
    )
    if not os.path.isdir(uk_src):
        pytest.skip("Sibling univers-knowledge repo not present")
    if uk_src not in sys.path:
        sys.path.insert(0, uk_src)
    from src.tools.scientific_literature_tools import CitationAuditTool

    report = CitationAuditTool()._run(md)
    assert "CITATION AUDIT PASSED" in report, f"CitationAuditTool failed:\n{report}"
