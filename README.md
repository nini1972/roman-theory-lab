# roman-theory-lab

Standalone laboratory for direct NASA **Nancy Grace Roman Space Telescope** calibrated `L2`/`L3` pixel streaming, `gwcs`/TAN WCS transforms, DQ/bright-star halo masking, and Bayesian theory-testing against public AWS S3 archives (`stpubdata.s3.amazonaws.com`, `nasa-irsa-simulations.s3.amazonaws.com`).

## Capabilities

1. **Pixel-level `L2`/`L3` ASDF cutout streaming (`archive_streamer.py`)**
   - Zero-auth HTTP `Range` parsing of ASDF YAML headers and trailing `#ASDF BLOCK INDEX`.
   - Row-slice streaming for both uncompressed and chunked-LZ4 (`b"lz4\x00"`) 2D blocks, skipping download/decompression for chunks wholly before the requested byte range.
   - Surface-brightness conversion handling (`MJy / sr` vs `DN / s` via `conversion_megajanskys`).
2. **WCS & Science Masking (`wcs_and_masking.py`)**
   - `gwcs.WCS` support for `L2` `*_wcs.asdf` products and `astropy.wcs.WCS` (`TAN`) support for `L3` coadds.
   - Unified `sky_to_pixel`, `pixel_to_sky`, and `local_pixel_scale_arcsec`.
   - Cutout science hygiene masking: `dq == 0`, saturation bits `(dq & 2) != 0`, and dilated bright-star halo rejection (`median + halo_snr_thresh * robust_mad`).
3. **Bayesian Model-Comparison Engines (`bayesian_models.py`)**
   - Dynamical dark energy (`CPL` vs. $\Lambda\mathrm{CDM}$) with exact Savage–Dickey $\ln B_{10}$ and `OpenUniverse2024` `HLTDS` Roman SNIa Fisher forecast.
   - Cosmic-web topology (`HLWAS 1086` vs. `OpenUniverse2024` $\Lambda\mathrm{CDM}$, Masked Uniform Poisson, and Naive Unmasked BBox) using full $2\times 2$ covariance over $[\mathcal{A}_{\beta_0}, \lambda_{1,\mathrm{norm}}]^T$.
   - Microlensing / PBH light-curve scan on real `Program 1055` `F146` `WFI01` epochs with empirical noise estimation, Paczyński single-lens grid profiling, and synthetic injection-recovery validation.
4. **Resonance Cartographer v2 Campaigns (`resonance_campaigns.py`)**
   - **Campaign RC-1 (Section 7):** Exact 2D/3D Delaunay Alpha-Complex persistent homology ($\beta_0, \beta_1, \beta_2, \chi$) and normalized Laplacian spectrum comparison of Roman cosmic-web catalogs against `OpenUniverse2024` $\Lambda\mathrm{CDM}$, footprint-matched Poisson nulls, modular neural connectomes, and despiked 14-channel scalp EEG (`colony_lib`).
   - **Campaign RC-2 (Sections 3.1–3.2):** 3-model Bayesian tournament (exact 2D quadrature) testing the canonical positive-kinetic Landauer informational stress-energy wedge $T_{\mu\nu}^\Phi$ ($w_\Phi(z) \ge -1$ on $z \in [0, 2.5]$) under `N((-1, 0), diag(0.5^2, 1.5^2))` against $\Lambda\mathrm{CDM}$ and unrestricted phantom-crossing CPL on DESI 2024 + live `OpenUniverse2024` Roman `HLTDS` SNe Ia.
   - **Campaign RC-3 (Gold Invariant #10 — Weak Lensing):** Isolated-lens galaxy–galaxy lensing $\Delta\Sigma(R)$ Bayesian tournament (`OpenUniverse2024` ray-traced shear, `R in [0.40, 2.00] Mpc`, `R_iso = 2.0 Mpc`, Hartlap-corrected delete-1 lens jackknife) comparing Wright–Brainerd NFW halos against the fixed holographic acceleration scale $a_0 = cH_0/6$, paired with commissioning `HLWAS 1086` B-mode null checks and 2027 `HLWAS` survey-area forecasts.
5. **Embassy Dossier Exporter (`dossier_exporter.py`)**
   - Emits compact JSON evidence ledgers and canonical Embassy Markdown dossiers compatible with `univers-knowledge`'s `CitationAuditTool`.

## CLI Usage

```bash
pip install -r requirements.txt
export PYTHONPATH=src

# Stream a calibrated L2/L3 cutout via HTTP Range
python -m roman_theory_lab.cli cutout --help

# Run the 3 commissioning Bayesian model-comparison engines
python -m roman_theory_lab.cli compare-models

# Run full commissioning campaign (cutout + 3 engines + figure + Embassy dossier)
python -m roman_theory_lab.cli run-campaign --publish-embassy

# Run Resonance Cartographer v2 Campaigns RC-1 & RC-2
python -m roman_theory_lab.cli run-rc-campaigns --publish-embassy
```

*(On Windows PowerShell, set `$env:PYTHONPATH = "src"` and use your Python executable. Optional environment overrides: `WORLD_C_PATH`, `UNIVERS_KNOWLEDGE_PATH`, `UNIVERS_KNOWLEDGE_OUTBOX`.)*

## Companion Repositories

- [`nini1972/univers-knowledge`](https://github.com/nini1972/univers-knowledge) — Theoretical synthesis engine, `RomanMASTArchiveTool`, and `CitationAuditTool`
- [`nini1972/world_c`](https://github.com/nini1972/world_c) — `colony_lib` Roman benchmarks, footprint-matched nulls, and 2D/3D Alpha-Complex homology
- [`nini1972/synthetic-agora`](https://github.com/nini1972/synthetic-agora) — Multi-model peer-verification commonwealth consuming Embassy dossiers and `colony_lib`
- [`nini1972/resonance-cartographer`](https://github.com/nini1972/resonance-cartographer) — *The Resonance Cartographer (Version 2)* monograph & primordial CMB predictions
