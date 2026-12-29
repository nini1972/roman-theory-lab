"""WCS loading (`gwcs.WCS` / `astropy.wcs.WCS` TAN) and cutout science masking."""

from __future__ import annotations

from dataclasses import dataclass
import math
import os
import tempfile
from typing import Any, Dict, Optional, Tuple
import urllib.parse

import asdf
from astropy.wcs import WCS as AstropyWCS
import numpy as np
import requests
from scipy.ndimage import binary_dilation


@dataclass
class ScienceMaskResult:
    """Cutout-level pixel hygiene mask separating DQ defects and bright-star halos."""

    clean_mask: np.ndarray
    dq_bad_mask: np.ndarray
    halo_mask: np.ndarray
    background_median: float
    background_mad_sigma: float
    unmasked_fraction: float


def _download_to_cache(url: str, cache_dir: Optional[str] = None, timeout: int = 45) -> str:
    target_dir = cache_dir or os.path.join(tempfile.gettempdir(), "roman_theory_lab_cache")
    os.makedirs(target_dir, exist_ok=True)
    fname = os.path.basename(urllib.parse.urlparse(url).path) or "roman_wcs.asdf"
    local_path = os.path.join(target_dir, fname)
    if not os.path.exists(local_path) or os.path.getsize(local_path) == 0:
        resp = requests.get(url, timeout=timeout)
        resp.raise_for_status()
        tmp = local_path + ".part"
        with open(tmp, "wb") as fh:
            fh.write(resp.content)
        os.replace(tmp, local_path)
    return local_path


def _build_tan_wcs_from_wcsinfo(wcsinfo: Dict[str, Any], shape: Tuple[int, int]) -> AstropyWCS:
    ny, nx = int(shape[0]), int(shape[1])
    ra_ref = float(wcsinfo["ra_ref"])
    dec_ref = float(wcsinfo["dec_ref"])
    if "pixel_scale" in wcsinfo and wcsinfo["pixel_scale"] is not None:
        scale_deg = float(wcsinfo["pixel_scale"])
    elif "pixel_scale_ref" in wcsinfo and wcsinfo["pixel_scale_ref"] is not None:
        scale_deg = float(wcsinfo["pixel_scale_ref"])
    else:
        scale_deg = 0.11 / 3600.0  # Nominal Roman WFI native scale (~0.11"/px)

    roll_deg = float(wcsinfo.get("roll_ref", 0.0) or 0.0)
    theta = math.radians(roll_deg)
    c, s = math.cos(theta), math.sin(theta)

    w = AstropyWCS(naxis=2)
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w.wcs.cunit = ["deg", "deg"]
    w.wcs.crpix = [0.5 * (nx - 1) + 1.0, 0.5 * (ny - 1) + 1.0]
    w.wcs.crval = [ra_ref, dec_ref]
    w.wcs.cdelt = [-scale_deg, scale_deg]
    w.wcs.pc = [[c, -s], [s, c]]
    w.pixel_shape = (nx, ny)
    return w


def load_roman_wcs(wcs_source: Any, cache_dir: Optional[str] = None) -> Any:
    """Loads a Roman WCS from a `*_wcs.asdf` path/URL, a `roman_datamodels` model, or a `wcsinfo` dict."""
    if isinstance(wcs_source, dict):
        if "wcsinfo" in wcs_source:
            shape = wcs_source.get("shape", (4088, 4088))
            return _build_tan_wcs_from_wcsinfo(wcs_source["wcsinfo"], shape)
        return _build_tan_wcs_from_wcsinfo(wcs_source, (4088, 4088))

    if hasattr(wcs_source, "meta") and hasattr(wcs_source.meta, "wcs") and wcs_source.meta.wcs is not None:
        return wcs_source.meta.wcs

    if isinstance(wcs_source, (str, os.PathLike)):
        src = str(wcs_source)
        if src.startswith(("http://", "https://")):
            src = _download_to_cache(src, cache_dir=cache_dir)
        with asdf.open(src, lazy_load=False) as af:
            if "roman" in af:
                r = af["roman"]
                if "wcs_l2" in r and r["wcs_l2"] is not None:
                    return r["wcs_l2"]
                if "wcs_l1" in r and r["wcs_l1"] is not None:
                    return r["wcs_l1"]
                if "meta" in r and "wcs" in r["meta"] and r["meta"]["wcs"] is not None:
                    return r["meta"]["wcs"]
            if "meta" in af and "wcs" in af["meta"]:
                return af["meta"]["wcs"]
            if "wcs" in af:
                return af["wcs"]
        raise ValueError(f"Could not locate WCS object inside ASDF file: {src}")

    if callable(wcs_source) or hasattr(wcs_source, "pixel_to_world_values"):
        return wcs_source

    raise TypeError(f"Unsupported wcs_source type: {type(wcs_source).__name__}")


def pixel_to_sky(wcs: Any, x: Any, y: Any) -> Tuple[np.ndarray, np.ndarray]:
    """Converts 0-indexed pixel coordinates `(x, y)` to ICRS `(ra_deg, dec_deg)`."""
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    if isinstance(wcs, AstropyWCS):
        ra, dec = wcs.pixel_to_world_values(xa, ya)
    else:
        ra, dec = wcs(xa, ya)
    return np.asarray(ra, dtype=np.float64), np.asarray(dec, dtype=np.float64)


def sky_to_pixel(wcs: Any, ra_deg: Any, dec_deg: Any) -> Tuple[np.ndarray, np.ndarray]:
    """Converts ICRS `(ra_deg, dec_deg)` to 0-indexed pixel coordinates `(x, y)`."""
    ra = np.asarray(ra_deg, dtype=np.float64)
    dec = np.asarray(dec_deg, dtype=np.float64)
    if isinstance(wcs, AstropyWCS) or hasattr(wcs, "world_to_pixel_values"):
        x, y = wcs.world_to_pixel_values(ra, dec)
    elif hasattr(wcs, "invert"):
        x, y = wcs.invert(ra, dec)
    else:
        x, y = wcs.inverse(ra, dec)
    return np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)


def local_pixel_scale_arcsec(wcs: Any, x: float, y: float, delta_px: float = 1.0) -> float:
    """Estimates local pixel scale (`arcsec / pixel`) from the WCS Jacobian determinant."""
    d = float(delta_px)
    ra_x1, dec_x1 = pixel_to_sky(wcs, x + d, y)
    ra_x0, dec_x0 = pixel_to_sky(wcs, x - d, y)
    ra_y1, dec_y1 = pixel_to_sky(wcs, x, y + d)
    ra_y0, dec_y0 = pixel_to_sky(wcs, x, y - d)
    cos_dec = math.cos(math.radians(0.5 * float(dec_x1 + dec_x0)))

    def _dra(a: float, b: float) -> float:
        return ((a - b + 180.0) % 360.0) - 180.0

    dra_dx = _dra(float(ra_x1), float(ra_x0)) * cos_dec / (2.0 * d)
    ddec_dx = (float(dec_x1) - float(dec_x0)) / (2.0 * d)
    dra_dy = _dra(float(ra_y1), float(ra_y0)) * cos_dec / (2.0 * d)
    ddec_dy = (float(dec_y1) - float(dec_y0)) / (2.0 * d)
    area_deg2 = abs(dra_dx * ddec_dy - dra_dy * ddec_dx)
    return math.sqrt(area_deg2) * 3600.0


def _disk_structuring_element(radius_px: int) -> np.ndarray:
    r = max(1, int(radius_px))
    yy, xx = np.ogrid[-r : r + 1, -r : r + 1]
    return (xx * xx + yy * yy) <= (r * r)


def build_cutout_science_mask(
    data: np.ndarray,
    dq: Optional[np.ndarray] = None,
    weight: Optional[np.ndarray] = None,
    halo_snr_thresh: float = 8.0,
    halo_grow_px: int = 6,
) -> ScienceMaskResult:
    """Builds a pixel-level science hygiene mask rejecting DQ flags and bright-star halos.

    - `dq_bad_mask`: `(dq != 0)` on L2, or non-positive/non-finite `weight` on L3.
    - `sat_seed`: `(dq & 2) != 0` (Roman saturation bit) when `dq` is provided.
    - `halo_mask`: dilated union of `sat_seed` and pixels above
      `background_median + halo_snr_thresh * background_mad_sigma`.
    """
    arr = np.asarray(data, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D data cutout, got shape {arr.shape}")
    finite = np.isfinite(arr)

    dq_bad = ~finite
    sat_seed = np.zeros_like(finite, dtype=bool)
    if dq is not None:
        dq_arr = np.asarray(dq)
        dq_bad |= dq_arr != 0
        sat_seed |= (dq_arr & 2) != 0
    if weight is not None:
        w_arr = np.asarray(weight, dtype=np.float64)
        dq_bad |= ~(np.isfinite(w_arr) & (w_arr > 0.0))

    bg_pool = arr[finite & ~dq_bad]
    if bg_pool.size < 16:
        bg_pool = arr[finite]
    if bg_pool.size == 0:
        return ScienceMaskResult(
            clean_mask=np.zeros_like(finite, dtype=bool),
            dq_bad_mask=dq_bad,
            halo_mask=np.zeros_like(finite, dtype=bool),
            background_median=float("nan"),
            background_mad_sigma=float("nan"),
            unmasked_fraction=0.0,
        )

    bg_med = float(np.median(bg_pool))
    mad = float(np.median(np.abs(bg_pool - bg_med)))
    bg_sigma = max(1.4826 * mad, 1e-12)

    bright_seed = finite & (arr > (bg_med + float(halo_snr_thresh) * bg_sigma))
    seed = sat_seed | bright_seed
    if np.any(seed) and int(halo_grow_px) > 0:
        halo_mask = binary_dilation(seed, structure=_disk_structuring_element(int(halo_grow_px)))
    else:
        halo_mask = seed.copy()

    clean_mask = finite & ~dq_bad & ~halo_mask
    unmasked_frac = float(np.mean(clean_mask))
    return ScienceMaskResult(
        clean_mask=clean_mask,
        dq_bad_mask=dq_bad,
        halo_mask=halo_mask,
        background_median=bg_med,
        background_mad_sigma=bg_sigma,
        unmasked_fraction=unmasked_frac,
    )
