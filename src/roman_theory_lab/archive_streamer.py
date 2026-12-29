"""Zero-auth HTTP Range streaming for NASA Roman L2/L3 ASDF pixel cutouts.

Supports both uncompressed and chunked-LZ4 (`b"lz4\\x00"`) ASDF binary blocks
by reading only the YAML header, trailing `#ASDF BLOCK INDEX`, and the minimal
byte ranges overlapping the requested 2D row slice.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import os
import re
import struct
import tempfile
from typing import Any, Dict, List, Optional, Tuple
import urllib.parse
import urllib.request

import lz4.block
import numpy as np
import requests
import yaml

STPUB_BASE = "https://stpubdata.s3.amazonaws.com"
IRSA_BASE = "https://nasa-irsa-simulations.s3.amazonaws.com"

_DTYPE_MAP: Dict[str, str] = {
    "float16": "<f2",
    "float32": "<f4",
    "float64": "<f8",
    "int8": "i1",
    "int16": "<i2",
    "int32": "<i4",
    "int64": "<i8",
    "uint8": "u1",
    "uint16": "<u2",
    "uint32": "<u4",
    "uint64": "<u8",
    "bool8": "?",
}

_BLOCK_MAGIC = b"\xd3BLK"
_SMALL_COMPRESSED_BLOCK_BYTES = 8 * 1024 * 1024  # Single Range fetch below 8 MB


class _ASDFTagTolerantLoader(yaml.SafeLoader):
    """YAML loader that parses ASDF trees without failing on custom STScI tags."""


def _construct_unknown_mapping_or_value(loader: yaml.Loader, tag_suffix: str, node: yaml.Node) -> Any:
    if isinstance(node, yaml.MappingNode):
        return loader.construct_mapping(node, deep=True)
    if isinstance(node, yaml.SequenceNode):
        return loader.construct_sequence(node, deep=True)
    return loader.construct_scalar(node)


_ASDFTagTolerantLoader.add_multi_constructor("!", _construct_unknown_mapping_or_value)
_ASDFTagTolerantLoader.add_multi_constructor("tag:", _construct_unknown_mapping_or_value)
_ASDFTagTolerantLoader.add_multi_constructor("asdf:", _construct_unknown_mapping_or_value)
_ASDFTagTolerantLoader.add_constructor(None, lambda loader, node: _construct_unknown_mapping_or_value(loader, node.tag, node))


def _resolve_url(url_or_key: str, base_url: str = STPUB_BASE) -> str:
    if url_or_key.startswith(("http://", "https://")):
        return url_or_key
    return f"{base_url.rstrip('/')}/{url_or_key.lstrip('/')}"


def _derive_key(url_or_key: str) -> str:
    if url_or_key.startswith(("http://", "https://")):
        return urllib.parse.urlparse(url_or_key).path.lstrip("/")
    return url_or_key.lstrip("/")


def _http_range(url: str, start: int, end_inclusive: int, session: Optional[requests.Session] = None, timeout: int = 30) -> bytes:
    headers = {"Range": f"bytes={start}-{end_inclusive}"}
    getter = session.get if session is not None else requests.get
    resp = getter(url, headers=headers, timeout=timeout)
    if resp.status_code not in (200, 206):
        resp.raise_for_status()
    data = resp.content
    if resp.status_code == 200 and start > 0:
        return data[start : end_inclusive + 1]
    return data


def _http_head_size(url: str, session: Optional[requests.Session] = None, timeout: int = 20) -> int:
    header_fn = session.head if session is not None else requests.head
    resp = header_fn(url, timeout=timeout, allow_redirects=True)
    resp.raise_for_status()
    return int(resp.headers["Content-Length"])


@dataclass
class ASDFArrayInfo:
    """Descriptor for a top-level ndarray inside an ASDF file."""

    name: str
    source: int
    datatype: str
    byteorder: str
    shape: Tuple[int, ...]

    @property
    def numpy_dtype(self) -> np.dtype:
        base = np.dtype(_DTYPE_MAP.get(self.datatype, self.datatype))
        if self.byteorder == "big":
            return base.newbyteorder(">")
        if self.byteorder == "little":
            return base.newbyteorder("<")
        return base


@dataclass
class RemoteASDFLayout:
    """Parsed YAML header and `#ASDF BLOCK INDEX` offsets for a remote ASDF file."""

    url: str
    key: str
    file_size: int
    yaml_end_byte: int
    block_offsets: List[int]
    arrays: Dict[str, ASDFArrayInfo]
    meta: Dict[str, Any]
    product_level: str


@dataclass
class CalibratedCutout:
    """Calibrated Roman L2/L3 2D cutout with metadata, WCS, and byte-level stats."""

    url: str
    key: str
    product_level: str
    shape_full: Tuple[int, int]
    bounds: Tuple[int, int, int, int]  # (y0, y1, x0, x1)
    data: np.ndarray
    data_mjy_sr: np.ndarray
    native_unit: str
    conversion_megajanskys: Optional[float]
    err: Optional[np.ndarray]
    dq: Optional[np.ndarray]
    weight: Optional[np.ndarray]
    wcs: Any
    wcs_kind: str
    meta: Dict[str, Any] = field(default_factory=dict)
    bytes_downloaded: int = 0
    lz4_stats: Dict[str, int] = field(default_factory=dict)


def open_roman_model(url_or_path: str, cache_dir: Optional[str] = None, timeout: int = 90) -> Any:
    """Opens a local or remote Roman ASDF product with `roman_datamodels.open`."""
    import roman_datamodels as rdm

    if not url_or_path.startswith(("http://", "https://")):
        return rdm.open(url_or_path)

    target_dir = cache_dir or os.path.join(tempfile.gettempdir(), "roman_theory_lab_cache")
    os.makedirs(target_dir, exist_ok=True)
    fname = os.path.basename(urllib.parse.urlparse(url_or_path).path) or "roman_product.asdf"
    local_path = os.path.join(target_dir, fname)
    if not os.path.exists(local_path) or os.path.getsize(local_path) == 0:
        resp = requests.get(url_or_path, stream=True, timeout=timeout)
        resp.raise_for_status()
        tmp_path = local_path + ".part"
        with open(tmp_path, "wb") as fh:
            for chunk in resp.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    fh.write(chunk)
        os.replace(tmp_path, local_path)
    return rdm.open(local_path)


def _extract_array_infos(roman_tree: Dict[str, Any]) -> Dict[str, ASDFArrayInfo]:
    arrays: Dict[str, ASDFArrayInfo] = {}
    for name in ("data", "dq", "err", "weight", "var_poisson", "var_rnoise", "context"):
        node = roman_tree.get(name)
        if not isinstance(node, dict):
            continue
        if "source" not in node or "shape" not in node or "datatype" not in node:
            continue
        src = node["source"]
        if not isinstance(src, int):
            continue
        shape = tuple(int(s) for s in node["shape"])
        arrays[name] = ASDFArrayInfo(
            name=name,
            source=src,
            datatype=str(node["datatype"]),
            byteorder=str(node.get("byteorder", "little")),
            shape=shape,
        )
    return arrays


def _parse_block_index(tail_bytes: bytes) -> List[int]:
    tail_text = tail_bytes.decode("ascii", errors="replace")
    marker = "#ASDF BLOCK INDEX"
    pos = tail_text.rfind(marker)
    if pos == -1:
        raise ValueError("Remote ASDF file does not contain a trailing '#ASDF BLOCK INDEX'.")
    body = tail_text[pos:]
    lines = body.splitlines()
    if len(lines) < 2:
        raise ValueError("Malformed '#ASDF BLOCK INDEX' in remote ASDF file.")
    yaml_body = "\n".join(lines[1:]).split("...", 1)[0]
    parsed = yaml.safe_load(yaml_body)
    if not isinstance(parsed, list) or not all(isinstance(x, int) for x in parsed):
        raise ValueError("Unexpected '#ASDF BLOCK INDEX' payload.")
    return parsed


def inspect_remote_asdf_layout(
    url_or_key: str,
    base_url: str = STPUB_BASE,
    header_bytes: int = 262144,
    tail_bytes: int = 16384,
    session: Optional[requests.Session] = None,
) -> RemoteASDFLayout:
    """Fetches and parses a remote Roman ASDF file's YAML header and block index."""
    url = _resolve_url(url_or_key, base_url=base_url)
    key = _derive_key(url_or_key)
    own_session = session is None
    sess = session or requests.Session()
    try:
        file_size = _http_head_size(url, session=sess)
        head_end = min(file_size - 1, header_bytes - 1)
        head_raw = _http_range(url, 0, head_end, session=sess)

        # Find end of YAML document marker "\n..."
        end_marker = b"\n..."
        yaml_end_idx = head_raw.find(end_marker)
        if yaml_end_idx == -1 and head_end < file_size - 1:
            # Expand once up to 1 MB for unusually verbose histories
            exp_end = min(file_size - 1, 1024 * 1024 - 1)
            head_raw = _http_range(url, 0, exp_end, session=sess)
            yaml_end_idx = head_raw.find(end_marker)
        if yaml_end_idx == -1:
            raise ValueError(f"Could not locate YAML end marker '...' in first {len(head_raw)} bytes of {key}.")

        yaml_text = head_raw[:yaml_end_idx].decode("utf-8", errors="replace")
        # Start at first document separator "---" after %YAML header
        doc_start = yaml_text.find("\n---")
        if doc_start != -1:
            yaml_body = yaml_text[doc_start + 1 :]
        else:
            yaml_body = yaml_text
        # Ignore internal YAML anchors safely; PyYAML resolves local aliases automatically
        tree = yaml.load(yaml_body, Loader=_ASDFTagTolerantLoader)
        if not isinstance(tree, dict):
            raise ValueError(f"Unexpected ASDF YAML root type: {type(tree).__name__}")
        roman_tree = tree.get("roman", tree)
        if not isinstance(roman_tree, dict):
            roman_tree = tree

        arrays = _extract_array_infos(roman_tree)
        meta = roman_tree.get("meta", {})
        if not isinstance(meta, dict):
            meta = {}

        tail_start = max(0, file_size - tail_bytes)
        tail_raw = _http_range(url, tail_start, file_size - 1, session=sess)
        block_offsets = _parse_block_index(tail_raw)

        product_level = "L3" if ("/L3/" in key or key.endswith("_coadd.asdf")) else "L2"
        return RemoteASDFLayout(
            url=url,
            key=key,
            file_size=file_size,
            yaml_end_byte=yaml_end_idx + len(end_marker),
            block_offsets=block_offsets,
            arrays=arrays,
            meta=meta,
            product_level=product_level,
        )
    finally:
        if own_session:
            sess.close()


def _parse_block_header(hdr_bytes: bytes) -> Tuple[int, bytes, int, int, int, int]:
    """Returns `(header_size, compression, alloc_size, used_size, data_size, payload_rel_offset)`."""
    if len(hdr_bytes) < 38:
        raise ValueError(f"ASDF block header too short: {len(hdr_bytes)} bytes")
    magic, header_size = struct.unpack(">4sH", hdr_bytes[:6])
    if magic != _BLOCK_MAGIC:
        raise ValueError(f"Invalid ASDF block magic: {magic!r}")
    _flags, comp, alloc_sz, used_sz, data_sz = struct.unpack(">I4sQQQ", hdr_bytes[6:38])
    return header_size, comp, alloc_sz, used_sz, data_sz, 6 + header_size


def stream_asdf_2d_row_slice(
    layout: RemoteASDFLayout,
    array_name: str,
    row_start: int,
    row_stop: int,
    col_start: Optional[int] = None,
    col_stop: Optional[int] = None,
    session: Optional[requests.Session] = None,
) -> Tuple[np.ndarray, Dict[str, int]]:
    """Streams a 2D row slice (and optional column crop) from a remote ASDF array block.

    For chunked LZ4 (`b"lz4\\x00"`) blocks larger than 8 MB compressed, skips
    downloading/decompressing chunks wholly before `byte_lo` and stops once
    `byte_hi` is covered. Returns `(array_2d, stats_dict)`.
    """
    if array_name not in layout.arrays:
        raise KeyError(f"Array '{array_name}' not found in {layout.key}. Available: {sorted(layout.arrays)}")
    info = layout.arrays[array_name]
    if len(info.shape) != 2:
        raise ValueError(f"Expected 2D array for '{array_name}', got shape {info.shape}")
    nrows, ncols = info.shape
    r0 = max(0, int(row_start))
    r1 = min(nrows, int(row_stop))
    c0 = 0 if col_start is None else max(0, int(col_start))
    c1 = ncols if col_stop is None else min(ncols, int(col_stop))
    if r0 >= r1 or c0 >= c1:
        raise ValueError(f"Empty slice requested: [{r0}:{r1}, {c0}:{c1}] for shape {info.shape}")

    if info.source >= len(layout.block_offsets):
        raise IndexError(f"Block source index {info.source} out of range ({len(layout.block_offsets)} blocks)")
    block_off = layout.block_offsets[info.source]
    dtype = info.numpy_dtype
    itemsize = dtype.itemsize
    row_bytes = ncols * itemsize
    byte_lo = r0 * row_bytes
    byte_hi = r1 * row_bytes

    own_session = session is None
    sess = session or requests.Session()
    bytes_dl = 0
    stats: Dict[str, int] = {
        "bytes_downloaded": 0,
        "lz4_chunks_total_seen": 0,
        "lz4_chunks_decompressed": 0,
        "lz4_chunks_skipped": 0,
        "compressed": 0,
    }
    try:
        bh = _http_range(layout.url, block_off, block_off + 63, session=sess)
        bytes_dl += len(bh)
        _hsz, comp, _alloc_sz, used_sz, data_sz, payload_rel = _parse_block_header(bh)
        payload_start = block_off + payload_rel
        expected_total = nrows * row_bytes
        if data_sz < expected_total:
            raise ValueError(f"Block data_size {data_sz} < expected {expected_total} for '{array_name}'")

        if comp == b"\x00\x00\x00\x00":
            raw = _http_range(layout.url, payload_start + byte_lo, payload_start + byte_hi - 1, session=sess)
            bytes_dl += len(raw)
            arr = np.frombuffer(raw, dtype=dtype).reshape((r1 - r0, ncols))
            out = np.ascontiguousarray(arr[:, c0:c1])
            stats["bytes_downloaded"] = bytes_dl
            return out, stats

        if comp != b"lz4\x00":
            raise NotImplementedError(f"Unsupported ASDF block compression {comp!r} on '{array_name}'")

        stats["compressed"] = 1
        out_buf = bytearray(byte_hi - byte_lo)
        out_mv = memoryview(out_buf)

        if used_sz <= _SMALL_COMPRESSED_BLOCK_BYTES:
            # Single Range fetch is faster than per-chunk round-trips for small blocks
            payload = _http_range(layout.url, payload_start, payload_start + used_sz - 1, session=sess)
            bytes_dl += len(payload)
            p_pos = 0
            u_pos = 0
            while p_pos + 4 <= len(payload) and u_pos < byte_hi:
                (comp_len,) = struct.unpack(">I", payload[p_pos : p_pos + 4])
                p_pos += 4
                if p_pos + comp_len > len(payload):
                    raise ValueError(f"Truncated LZ4 chunk in '{array_name}' at payload offset {p_pos}")
                chunk_bytes = payload[p_pos : p_pos + comp_len]
                p_pos += comp_len
                if comp_len < 4:
                    raise ValueError(f"Invalid LZ4 chunk length {comp_len} in '{array_name}'")
                (chunk_uncomp_len,) = struct.unpack("<I", chunk_bytes[:4])
                stats["lz4_chunks_total_seen"] += 1
                chunk_end = u_pos + chunk_uncomp_len
                if chunk_end <= byte_lo:
                    stats["lz4_chunks_skipped"] += 1
                    u_pos = chunk_end
                    continue
                decomp = lz4.block.decompress(chunk_bytes)
                stats["lz4_chunks_decompressed"] += 1
                ov_lo = max(byte_lo, u_pos)
                ov_hi = min(byte_hi, u_pos + len(decomp))
                out_mv[ov_lo - byte_lo : ov_hi - byte_lo] = decomp[ov_lo - u_pos : ov_hi - u_pos]
                u_pos += len(decomp)
        else:
            # Large compressed block (e.g. L2 67 MB): peek 8-byte chunk header to skip irrelevant chunks
            p_pos = 0
            u_pos = 0
            while p_pos + 8 <= used_sz and u_pos < byte_hi:
                hdr8 = _http_range(layout.url, payload_start + p_pos, payload_start + p_pos + 7, session=sess)
                bytes_dl += len(hdr8)
                (comp_len,) = struct.unpack(">I", hdr8[:4])
                (chunk_uncomp_len,) = struct.unpack("<I", hdr8[4:8])
                stats["lz4_chunks_total_seen"] += 1
                chunk_end = u_pos + chunk_uncomp_len
                if chunk_end <= byte_lo:
                    stats["lz4_chunks_skipped"] += 1
                    p_pos += 4 + comp_len
                    u_pos = chunk_end
                    continue
                chunk_bytes = _http_range(
                    layout.url,
                    payload_start + p_pos + 4,
                    payload_start + p_pos + 4 + comp_len - 1,
                    session=sess,
                )
                bytes_dl += len(chunk_bytes)
                decomp = lz4.block.decompress(chunk_bytes)
                stats["lz4_chunks_decompressed"] += 1
                ov_lo = max(byte_lo, u_pos)
                ov_hi = min(byte_hi, u_pos + len(decomp))
                out_mv[ov_lo - byte_lo : ov_hi - byte_lo] = decomp[ov_lo - u_pos : ov_hi - u_pos]
                p_pos += 4 + comp_len
                u_pos += len(decomp)

        arr = np.frombuffer(out_buf, dtype=dtype).reshape((r1 - r0, ncols))
        out = np.ascontiguousarray(arr[:, c0:c1])
        stats["bytes_downloaded"] = bytes_dl
        return out, stats
    finally:
        if own_session:
            sess.close()


def _infer_sibling_wcs_key(l2_key: str) -> Optional[str]:
    if l2_key.endswith("_cal.asdf"):
        return l2_key[:-9] + "_wcs.asdf"
    return None


def stream_calibrated_cutout(
    url_or_key: str,
    y0: int,
    y1: int,
    x0: int,
    x1: int,
    base_url: str = STPUB_BASE,
    wcs_key: Optional[str] = None,
    include_aux: bool = True,
) -> CalibratedCutout:
    """Streams a calibrated L2 or L3 Roman cutout with WCS and surface-brightness conversion."""
    from .wcs_and_masking import load_roman_wcs, local_pixel_scale_arcsec

    sess = requests.Session()
    try:
        layout = inspect_remote_asdf_layout(url_or_key, base_url=base_url, session=sess)
        if "data" not in layout.arrays:
            raise ValueError(f"No 'data' array found in {layout.key}")
        ny, nx = layout.arrays["data"].shape
        by0, by1 = max(0, int(y0)), min(ny, int(y1))
        bx0, bx1 = max(0, int(x0)), min(nx, int(x1))

        data, data_stats = stream_asdf_2d_row_slice(layout, "data", by0, by1, bx0, bx1, session=sess)
        total_bytes = data_stats["bytes_downloaded"]

        err: Optional[np.ndarray] = None
        dq: Optional[np.ndarray] = None
        weight: Optional[np.ndarray] = None
        if include_aux:
            if "err" in layout.arrays:
                err_raw, s = stream_asdf_2d_row_slice(layout, "err", by0, by1, bx0, bx1, session=sess)
                err = err_raw.astype(np.float32, copy=False)
                total_bytes += s["bytes_downloaded"]
            if "dq" in layout.arrays:
                dq, s = stream_asdf_2d_row_slice(layout, "dq", by0, by1, bx0, bx1, session=sess)
                total_bytes += s["bytes_downloaded"]
            if "weight" in layout.arrays:
                weight, s = stream_asdf_2d_row_slice(layout, "weight", by0, by1, bx0, bx1, session=sess)
                total_bytes += s["bytes_downloaded"]

        phot = layout.meta.get("photometry", {}) if isinstance(layout.meta.get("photometry"), dict) else {}
        cal_step = layout.meta.get("cal_step", {}) if isinstance(layout.meta.get("cal_step"), dict) else {}
        conv_mjy = phot.get("conversion_megajanskys")
        conv_val = float(conv_mjy) if isinstance(conv_mjy, (int, float)) else None
        photom_status = str(cal_step.get("photom", "UNKNOWN"))

        # Calibrated Roman WFI L2/L3 images with photom==COMPLETE are stored in MJy/sr.
        if photom_status.upper() == "COMPLETE" or layout.product_level == "L3":
            native_unit = "MJy/sr"
            data_mjy_sr = data.astype(np.float32, copy=False)
        elif conv_val is not None and np.isfinite(conv_val):
            native_unit = "DN/s"
            data_mjy_sr = (data.astype(np.float64) * conv_val).astype(np.float32)
        else:
            native_unit = "UNKNOWN"
            data_mjy_sr = data.astype(np.float32, copy=False)

        # Load WCS: prefer sibling *_wcs.asdf for L2; TAN wcsinfo for L3
        wcs_obj = None
        wcs_kind = "none"
        target_wcs_key = wcs_key or (_infer_sibling_wcs_key(layout.key) if layout.product_level == "L2" else None)
        if target_wcs_key:
            try:
                wcs_url = _resolve_url(target_wcs_key, base_url=base_url)
                wcs_obj = load_roman_wcs(wcs_url)
                wcs_kind = "gwcs"
            except Exception:
                wcs_obj = None
        if wcs_obj is None:
            wcsinfo = layout.meta.get("wcsinfo")
            if isinstance(wcsinfo, dict):
                try:
                    wcs_obj = load_roman_wcs({"wcsinfo": wcsinfo, "shape": (ny, nx)})
                    wcs_kind = "tan"
                except Exception:
                    wcs_obj = None

        px_scale = None
        if wcs_obj is not None:
            try:
                px_scale = local_pixel_scale_arcsec(wcs_obj, 0.5 * (bx0 + bx1), 0.5 * (by0 + by1))
            except Exception:
                px_scale = None

        inst = layout.meta.get("instrument", {}) if isinstance(layout.meta.get("instrument"), dict) else {}
        obs = layout.meta.get("observation", {}) if isinstance(layout.meta.get("observation"), dict) else {}
        wcsinfo_d = layout.meta.get("wcsinfo", {}) if isinstance(layout.meta.get("wcsinfo"), dict) else {}
        meta_summary = {
            "program": obs.get("program"),
            "optical_element": inst.get("optical_element"),
            "detector": inst.get("detector"),
            "s_region": wcsinfo_d.get("s_region"),
            "photom_status": photom_status,
            "pixel_scale_arcsec": px_scale,
            "wcs_key": target_wcs_key,
        }
        return CalibratedCutout(
            url=layout.url,
            key=layout.key,
            product_level=layout.product_level,
            shape_full=(ny, nx),
            bounds=(by0, by1, bx0, bx1),
            data=data,
            data_mjy_sr=data_mjy_sr,
            native_unit=native_unit,
            conversion_megajanskys=conv_val,
            err=err,
            dq=dq,
            weight=weight,
            wcs=wcs_obj,
            wcs_kind=wcs_kind,
            meta=meta_summary,
            bytes_downloaded=total_bytes,
            lz4_stats=data_stats,
        )
    finally:
        sess.close()


def fetch_remote_bytes(url: str, timeout: int = 30) -> bytes:
    """Simple helper using urllib for tiny public files."""
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return resp.read()
