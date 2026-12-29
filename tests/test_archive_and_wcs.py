"""Live integration tests for remote ASDF Range streaming, gwcs, and science masking."""

from __future__ import annotations

import math

import numpy as np

from roman_theory_lab.archive_streamer import (
    STPUB_BASE,
    inspect_remote_asdf_layout,
    open_roman_model,
    stream_asdf_2d_row_slice,
    stream_calibrated_cutout,
)
from roman_theory_lab.wcs_and_masking import (
    build_cutout_science_mask,
    load_roman_wcs,
    local_pixel_scale_arcsec,
    pixel_to_sky,
    sky_to_pixel,
)

L2_1086_KEY = "roman/public/1086/L2/r0108601001001001001_0001_wfi01_f106_cal.asdf"
L2_1086_WCS_KEY = "roman/public/1086/L2/r0108601001001001001_0001_wfi01_f106_wcs.asdf"
L3_1006_KEY = "roman/public/1006/L3/r01006_p_v01001001001001_082m68x28y41_f213_coadd.asdf"


def test_l2_gwcs_roundtrip_sub_milliarcsec() -> None:
    wcs = load_roman_wcs(f"{STPUB_BASE}/{L2_1086_WCS_KEY}")
    x_in = np.array([512.0, 2044.0, 3500.0])
    y_in = np.array([600.0, 2044.0, 3400.0])
    ra, dec = pixel_to_sky(wcs, x_in, y_in)
    x_rt, y_rt = sky_to_pixel(wcs, ra, dec)
    ra_rt, dec_rt = pixel_to_sky(wcs, x_rt, y_rt)

    cos_dec = np.cos(np.radians(dec))
    sep_arcsec = np.hypot((ra_rt - ra) * cos_dec, dec_rt - dec) * 3600.0
    assert np.all(sep_arcsec < 1e-4), f"Round-trip sky error exceeded 1e-4 arcsec: {sep_arcsec}"

    scale = local_pixel_scale_arcsec(wcs, 2044.0, 2044.0)
    assert 0.09 < scale < 0.13, f"Unexpected Roman WFI native pixel scale: {scale} arcsec/px"


def test_l3_1006_streamed_lz4_slice_matches_roman_datamodels_bit_exact() -> None:
    layout = inspect_remote_asdf_layout(L3_1006_KEY)
    assert layout.product_level == "L3"
    assert "data" in layout.arrays

    streamed, stats = stream_asdf_2d_row_slice(layout, "data", 2400, 2600, 2350, 2650)
    assert streamed.shape == (200, 300)
    assert stats["compressed"] == 1
    assert stats["lz4_chunks_decompressed"] >= 1

    model = open_roman_model(f"{STPUB_BASE}/{L3_1006_KEY}")
    try:
        ref = np.asarray(model.data[2400:2600, 2350:2650])
    finally:
        model.close()

    assert streamed.dtype == ref.dtype
    assert np.array_equal(streamed, ref, equal_nan=True), (
        f"Streamed LZ4 slice differed from roman_datamodels.open() "
        f"(max abs diff = {np.nanmax(np.abs(streamed - ref))})"
    )


def test_l2_1086_calibrated_cutout_and_science_mask() -> None:
    cutout = stream_calibrated_cutout(L2_1086_KEY, 1900, 2150, 1900, 2150)
    assert cutout.product_level == "L2"
    assert cutout.data.shape == (250, 250)
    assert cutout.data_mjy_sr.shape == (250, 250)
    assert cutout.dq is not None
    assert cutout.err is not None
    assert cutout.wcs_kind == "gwcs"
    assert cutout.native_unit in ("MJy/sr", "DN/s")
    assert cutout.bytes_downloaded < 25 * 1024 * 1024  # Strictly far below the 208 MB full L2 file

    mask_res = build_cutout_science_mask(cutout.data_mjy_sr, dq=cutout.dq, halo_snr_thresh=8.0, halo_grow_px=6)
    assert mask_res.clean_mask.shape == (250, 250)
    assert math.isfinite(mask_res.background_median)
    assert math.isfinite(mask_res.background_mad_sigma) and mask_res.background_mad_sigma > 0
    assert 0.1 < mask_res.unmasked_fraction <= 1.0
