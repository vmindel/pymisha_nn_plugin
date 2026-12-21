"""Multi-track input windows for track-input models, and the chromosome size table.

Sequence input needs nothing from here: pymisha hands a model its base codes, and
``pm.gseq_onehot(windows, pad=True)`` one-hot encodes windows placed by hand.
"""

from __future__ import annotations

import threading
from typing import Any, Sequence

import numpy as np
import pandas as pd

_CHROM_SIZE_LOCK = threading.RLock()
_CHROM_SIZE_CACHE: tuple[str, dict[str, int]] | None = None


def _fast_groot_key(pm: Any) -> str:
    """Return active genome root key (including FASTA and DB generation counter)
    without triggering disk I/O when possible."""
    shared = getattr(pm, "_shared", None)
    if shared is None:
        try:
            from pymisha import _shared as shared  # type: ignore[assignment]
        except Exception:
            shared = None
    if shared is not None:
        groot = getattr(shared, "_GROOT", None)
        if groot is not None:
            fasta = getattr(shared, "_FASTA", None) or ""
            db_gen = getattr(shared, "_DB_GEN", 0)
            return f"{groot}|{fasta}|{db_gen}"
    info = pm.gdb_info()
    return str(info.get("path", "")) if isinstance(info, dict) else str(info)


def get_chrom_sizes(pm: Any) -> dict[str, int]:
    """Return {chrom: length} for the active pymisha database, cached per groot
    without re-parsing ``chrom_sizes.txt`` on cache hits."""
    global _CHROM_SIZE_CACHE
    db_path = _fast_groot_key(pm)
    with _CHROM_SIZE_LOCK:
        if _CHROM_SIZE_CACHE is not None and _CHROM_SIZE_CACHE[0] == db_path:
            return _CHROM_SIZE_CACHE[1]
    all_iv = pm.gintervals_all()
    sizes = dict(
        zip(
            all_iv["chrom"].astype(str).tolist(),
            all_iv["end"].astype(np.int64).tolist(),
            strict=True,
        )
    )
    with _CHROM_SIZE_LOCK:
        _CHROM_SIZE_CACHE = (db_path, sizes)
    return sizes


def invalidate_chrom_size_cache() -> None:
    """Clear the cached chromosome size table (e.g. after switching genomes)."""
    global _CHROM_SIZE_CACHE
    with _CHROM_SIZE_LOCK:
        _CHROM_SIZE_CACHE = None


def extract_track_windows_tensor(
    pm: Any,
    tracks: Sequence[str],
    chroms: np.ndarray,
    win_starts: np.ndarray,
    window: int,
    *,
    binsize: int,
    fill_nan: float = 0.0,
    chrom_sizes: dict[str, int] | None = None,
) -> np.ndarray:
    """Extract multi-track input windows as (N, C, L_bins) float32 tensor.

    Windows inside their chromosome go through ``pm.gextract_matrix``. It refuses a
    window that runs past a chromosome end, so a batch with such a window is read bin
    by bin in one ``pm.gextract`` call and the bins outside are ``fill_nan``.
    """
    n = len(chroms)
    c = len(tracks)
    if window % binsize != 0:
        raise ValueError(
            f"Track-input window ({window}) must be divisible by binsize ({binsize})"
        )
    l_bins = window // binsize
    if n == 0:
        return np.zeros((0, c, l_bins), dtype=np.float32)

    chroms_str = np.asarray(chroms, dtype=object)
    ws = np.asarray(win_starts, dtype=np.int64)
    we = ws + int(window)
    sizes = chrom_sizes if chrom_sizes is not None else get_chrom_sizes(pm)
    clens = np.fromiter(
        (sizes[str(ch)] for ch in chroms_str), dtype=np.int64, count=n
    )
    all_in_bounds = bool(np.all((ws >= 0) & (we <= clens)))

    def _track_exprs(tlist: Sequence[str], fill: float) -> list[str]:
        if np.isnan(fill):
            return list(tlist)
        return [f"np.where(np.isnan({t}), {float(fill)!r}, {t})" for t in tlist]

    if all_in_bounds:
        req_df = pd.DataFrame({"chrom": chroms_str, "start": ws, "end": we})
        exprs = _track_exprs(tracks, fill_nan)
        arr = pm.gextract_matrix(exprs, req_df, iterator=binsize)
        # gextract_matrix returns (N, L) for 1 track or (N, L, C) for >1 tracks
        if arr.ndim == 2:
            arr = arr[:, :, np.newaxis]
        return np.transpose(arr.astype(np.float32, copy=False), (0, 2, 1)).copy()

    # A window past a chromosome end: build the bins explicitly, anchored to each
    # window's start (A13), and extract the ones inside the chromosome.
    offsets = np.arange(l_bins, dtype=np.int64) * binsize
    bin_starts = ws[:, None] + offsets[None, :]  # (N, L_bins)
    bin_ends = bin_starts + binsize
    bin_chroms = np.repeat(chroms_str, l_bins)
    bin_clens = np.repeat(clens, l_bins)
    flat_s = bin_starts.ravel()
    flat_e = bin_ends.ravel()

    valid = (flat_s >= 0) & (flat_e <= bin_clens)
    out = np.full((n * l_bins, c), fill_nan, dtype=np.float32)
    v_idx = np.flatnonzero(valid)

    if len(v_idx) > 0:
        query_df = pd.DataFrame(
            {
                "chrom": bin_chroms[v_idx],
                "start": flat_s[v_idx],
                "end": flat_e[v_idx],
            }
        )
        exprs = _track_exprs(tracks, fill_nan)
        colnames = [f"c{i}" for i in range(c)]
        res = pm.gextract(
            exprs,
            intervals=query_df,
            iterator=query_df,
            colnames=colnames,
            progress=False,
        )
        if res is not None and len(res) > 0:
            # Recover input row order via intervalID (A14)
            res = res.sort_values("intervalID")
            row_ids = res["intervalID"].to_numpy(dtype=np.int64) - 1
            vals = res[colnames].to_numpy(dtype=np.float32, copy=False)
            out[v_idx[row_ids]] = vals

    # Reshape (N * L_bins, C) -> (N, L_bins, C) -> (N, C, L_bins)
    return np.transpose(out.reshape(n, l_bins, c), (0, 2, 1)).copy()
