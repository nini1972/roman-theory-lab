"""Tests for Resonance Cartographer v2 Campaigns RC-1 & RC-2."""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest

from roman_theory_lab.dossier_exporter import export_rc_campaigns_dossier
from roman_theory_lab.resonance_campaigns import (
    evaluate_nonphantom_wedge_tournament,
    run_campaign_rc1_cosmic_neural_homology,
    run_campaign_rc2_informational_stress_energy,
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
