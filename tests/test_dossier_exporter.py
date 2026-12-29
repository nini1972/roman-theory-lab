"""Contract tests for Embassy dossier formatting and live CitationAuditTool compliance."""

from __future__ import annotations

import json
import os
import sys

import pytest

from roman_theory_lab.dossier_exporter import export_embassy_dossier


def _sample_evidence() -> dict:
    return {
        "generated_utc": "2026-12-29T16:30:00+00:00",
        "cutout_summary": {"unmasked_fraction": 0.91},
        "dark_energy_cpl": {
            "prior_sigmas_w0_wa": [0.5, 1.5],
            "desi_constraints": {
                "DESI_2024_PantheonPlus": {
                    "w0_mean": -0.827,
                    "wa_mean": -0.75,
                    "rho": -0.85,
                    "delta_chi2": 8.0,
                    "ln_b10": 1.2,
                    "jeffreys": "Weak",
                },
                "DESI_2024_DES_SN5YR": {
                    "w0_mean": -0.727,
                    "wa_mean": -1.05,
                    "rho": -0.85,
                    "delta_chi2": 16.0,
                    "ln_b10": 4.9,
                    "jeffreys": "Moderate",
                },
            },
            "roman_hltds_fisher": {"n_sne": 12000, "detf_fom": 150.0, "rho_w0_wa": -0.89},
            "roman_expected_ln_b10_under_desi_fiducial": {
                "DESI_2024_PantheonPlus": 6.5,
                "DESI_2024_DES_SN5YR": 12.0,
            },
        },
        "cosmic_web_topology": {
            "n_points": 600,
            "n_realizations": 40,
            "k_nn": 8,
            "observed": {"betti0_auc": 10.816, "lambda1_norm": 0.0037},
            "models": {"openuniverse_lcdm": {"corr_auc_lambda1": -0.15}},
            "ln_b_lcdm_vs_poisson": 3.5,
            "jeffreys_lcdm_vs_poisson": "Moderate",
            "ln_b_lcdm_vs_naive_bbox": 120.0,
            "jeffreys_lcdm_vs_naive_bbox": "Strong",
            "delta_chi2_poisson_minus_lcdm": 7.0,
            "delta_chi2_bbox_minus_lcdm": 240.0,
        },
        "microlensing_pbh": {
            "n_stars": 8,
            "baseline_s": 28039.0,
            "max_real_ln_b10": 1.5,
            "injection_recovery": {
                "host_star": "star_06",
                "injected_tE_s": 900.0,
                "injected_u0": 0.35,
                "delta_chi2": 80000.0,
                "ln_b10_bic_approx": 40000.0,
                "jeffreys": "Strong",
                "best_fit": {"tE_s": 900.0, "u0": 0.35},
            },
        },
    }


def test_dossier_contract_and_citation_audit(tmp_path) -> None:
    paths = export_embassy_dossier(_sample_evidence(), output_dir=str(tmp_path), publish_embassy=False)
    assert os.path.getsize(paths["ledger_path"]) < 250_000
    with open(paths["ledger_path"], "r", encoding="utf-8") as fh:
        loaded = json.load(fh)
    assert "dark_energy_cpl" in loaded

    with open(paths["dossier_path"], "r", encoding="utf-8") as fh:
        md = fh.read()
    assert "### Conventions & Symbol Table" in md
    assert "| Symbol | Meaning | Dimension |" in md
    assert "### Validity Domain & Claim Scope" in md
    assert "[GENERAL]" in md
    assert "[MODEL-DEPENDENT:" in md

    uk_src = os.environ.get("UNIVERS_KNOWLEDGE_PATH") or os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "..", "univers-knowledge")
    )
    if not os.path.isdir(uk_src):
        pytest.skip("Sibling univers-knowledge repo not present")
    if uk_src not in sys.path:
        sys.path.insert(0, uk_src)
    from src.tools.scientific_literature_tools import CitationAuditTool

    audit_report = CitationAuditTool()._run(md)
    assert "CITATION AUDIT PASSED" in audit_report, f"CitationAuditTool failed:\n{audit_report}"
