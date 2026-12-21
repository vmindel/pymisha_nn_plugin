"""Write model virtual tracks to disk as pymisha Dense or Sparse tracks.

``gtrack_create_from_model`` picks one of three routes from its arguments:

- **Native**: the whole genome, at the model's own bin size, NaN fill, plain heads of one
  sequence runner. ``pm.gtrack_create_from_model`` scores the genome in one pass of the
  model and writes the tracks.
- **Dense**: any other Dense request (``intervals=``, another ``binsize``, a ``defval``,
  track-input models, heads of several runners, shifted or edited virtual tracks).
  ``pm.gextract`` per chromosome, written through ``pm.gtrack_writer``.
- **Sparse** (``sparse=True``): ``pm.gtrack_create_sparse`` under temporary names, then a
  swap into the destination names with rollback.

pymisha's writer stages, locks and rolls back the two Dense routes. Before any inference
the destinations are checked here: a name of an intervals set is refused, and so is
replacing a track that belongs to another database than the one written to.
"""

from __future__ import annotations

import contextlib
import hashlib
import math
import os
import re
import tempfile
import uuid
import warnings
from typing import Any, Iterator, Mapping, Sequence

import numpy as np
import pandas as pd

from .engine import ModelRunner

try:
    import fcntl
except ImportError:  # pragma: no cover (Windows)
    fcntl = None  # type: ignore[assignment]

_TRACK_NAME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]*(?:\.[A-Za-z0-9_]+)*$")


def _validate_out_track_name(name: Any) -> str:
    if not isinstance(name, str) or not name or not _TRACK_NAME_RE.match(name):
        raise ValueError(
            f"Invalid output track name {name!r}: must start with a letter and "
            "contain dot-separated segments of letters, digits, and underscores."
        )
    return name


def _validate_attrs(attrs: Mapping[str, Any] | None) -> dict[str, str]:
    if attrs is None:
        return {}
    if not isinstance(attrs, Mapping):
        raise TypeError(f"attrs must be a mapping of str -> str, got {type(attrs).__name__}")
    out: dict[str, str] = {}
    for k, v in attrs.items():
        if not isinstance(k, str) or not k:
            raise ValueError(f"attrs keys must be non-empty strings, got {k!r}")
        if "\x00" in k:
            raise ValueError(f"attrs key must not contain NUL bytes: {k!r}")
        sval = "" if v is None else str(v)
        if "\x00" in sval:
            raise ValueError(f"attrs value for {k!r} must not contain NUL bytes")
        out[k] = sval
    return out


def _build_writer_attrs(
    out_names: Sequence[str], per_track_attrs: Sequence[dict[str, str]]
) -> dict[str, dict[str, str]]:
    """Invert per-track attribute dicts into ``gtrack_writer``'s ``{attr: {track: val}}`` form."""
    by_attr: dict[str, dict[str, str]] = {}
    for out_name, track_attrs in zip(out_names, per_track_attrs, strict=True):
        for k, v in track_attrs.items():
            if v:
                by_attr.setdefault(k, {})[out_name] = v
    return by_attr


def _resolve_target_root(pm: Any) -> str:
    """Return the normalized filesystem root where newly created tracks are written."""
    try:
        from pymisha import tracks as pm_tracks

        if hasattr(pm_tracks, "_target_root"):
            root = pm_tracks._target_root()
            if root:
                return os.path.realpath(str(root))
    except Exception:
        pass
    try:
        from pymisha import _shared

        uroot = getattr(_shared, "_UROOT", None)
        groot = getattr(_shared, "_GROOT", None)
        if uroot:
            return os.path.realpath(str(uroot))
        if groot:
            return os.path.realpath(str(groot))
    except Exception:
        pass
    info = pm.gdb_info()
    path = info.get("path", "") if isinstance(info, dict) else str(info)
    return os.path.realpath(str(path)) if path else ""


def _resolve_track_owner(pm: Any, track_name: str, fallback_root: str) -> str:
    """Return the normalized DB root that currently owns *track_name*."""
    owner = pm.gtrack_dataset(track_name)
    return os.path.realpath(str(owner)) if owner else fallback_root


def _check_destinations(
    pm: Any,
    out_names: Sequence[str],
    *,
    overwrite: bool,
    target_root: str,
    phase: str,
) -> None:
    """Verify destination names do not clash with intervals, forbidden overwrites, or other DBs."""
    for out_name in out_names:
        if pm.gintervals_exists(out_name):
            raise ValueError(
                f"Cannot write track '{out_name}': an intervals set with the same name already exists."
            )
        if pm.gtrack_exists(out_name):
            owner_root = _resolve_track_owner(pm, out_name, target_root)
            if target_root and owner_root and owner_root != target_root:
                raise ValueError(
                    f"Refusing to overwrite track '{out_name}' owned by database '{owner_root}' "
                    f"while target writable database is '{target_root}' (would remove or move "
                    f"the track out of its original database). Choose a different track name "
                    f"or initialize '{owner_root}' directly."
                )
            if not overwrite:
                if phase == "publish":
                    raise FileExistsError(
                        f"Track '{out_name}' appeared while materializing; refusing to replace "
                        "because overwrite=False."
                    )
                raise ValueError(
                    f"Track '{out_name}' already exists; pass overwrite=True to replace it."
                )


@contextlib.contextmanager
def _db_publish_lock(target_root: str) -> Iterator[None]:
    """Serialize track publication for *target_root* without placing files inside the DB."""
    if fcntl is None or not target_root:
        yield
        return
    digest = hashlib.blake2b(target_root.encode("utf-8"), digest_size=12).hexdigest()
    lock_path = os.path.join(tempfile.gettempdir(), f"pymisha_nn_publish_{digest}.lock")
    fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)


def _build_provenance_attrs(
    pm: Any,
    vt_name: str,
    user_attrs: dict[str, str],
    *,
    target_root: str,
) -> dict[str, str]:
    """Assemble per-track provenance metadata (user_attrs take precedence)."""
    prov: dict[str, str] = {"pymisha_nn.vtrack": str(vt_name)}
    try:
        from pymisha import _shared

        groot = getattr(_shared, "_GROOT", None)
        if groot:
            prov["pymisha_nn.db"] = str(groot)
        elif target_root:
            prov["pymisha_nn.db"] = target_root

        info = pm.gvtrack_info(vt_name)
        src = info.get("src")
        runner = getattr(src, "runner", src)   # a function source made by gvtrack_create_model
        if isinstance(runner, ModelRunner):
            prov["pymisha_nn.head"] = str(info.get("head_name") or info.get("head") or getattr(src, "head", ""))
            prov["pymisha_nn.func"] = str(info.get("func") or "avg")
            if info.get("stride") is not None:
                prov["pymisha_nn.stride"] = str(info["stride"])
            prov["pymisha_nn.runner"] = type(runner).__name__
            ckpt = getattr(runner, "checkpoint_path", None)
            if ckpt:
                prov["pymisha_nn.checkpoint"] = str(ckpt)
    except Exception:
        pass
    merged = {k: v for k, v in prov.items() if v}
    merged.update(user_attrs)
    return merged


def _cleanup_tracks(pm: Any, names: Sequence[str]) -> list[str]:
    failed: list[str] = []
    for name in names:
        try:
            if pm.gtrack_exists(name):
                pm.gtrack_rm(name, force=True)
        except Exception:
            failed.append(name)
    return failed


def _publish_staged_tracks(
    pm: Any,
    tmp_tracks: Sequence[str],
    out_names: Sequence[str],
    per_track_attrs: Sequence[dict[str, str]],
    *,
    overwrite: bool,
    target_root: str,
) -> None:
    """Attach attributes on staged tracks, then atomically swap into *out_names* with rollback."""
    # Stage and validate all attributes on temporary tracks BEFORE touching any destination.
    for tmp_name, track_attrs in zip(tmp_tracks, per_track_attrs, strict=True):
        for k, v in track_attrs.items():
            if v:
                pm.gtrack_attr_set(tmp_name, k, v)

    with _db_publish_lock(target_root):
        _check_destinations(
            pm, out_names, overwrite=overwrite, target_root=target_root, phase="publish"
        )

        bak_token = f"pmnn_bak_{os.getpid()}_{uuid.uuid4().hex[:8]}_"
        backups: list[tuple[str, str]] = []  # (backup_name, orig_out_name)
        moved: list[str] = []
        try:
            for i, (tmp_name, out_name) in enumerate(zip(tmp_tracks, out_names, strict=True)):
                if pm.gtrack_exists(out_name):
                    bak_name = f"{bak_token}{i}"
                    pm.gtrack_mv(out_name, bak_name)
                    backups.append((bak_name, out_name))
                if "." in out_name:
                    pm.gtrack_create_dirs(out_name.rsplit(".", 1)[0])
                pm.gtrack_mv(tmp_name, out_name)
                moved.append(out_name)
        except BaseException:
            # Roll back already-moved tracks and restore every backup.
            for out_name in reversed(moved):
                try:
                    if pm.gtrack_exists(out_name):
                        pm.gtrack_rm(out_name, force=True)
                except Exception as rm_exc:
                    warnings.warn(
                        f"gtrack_create_from_model rollback could not remove newly placed "
                        f"track '{out_name}': {rm_exc}",
                        RuntimeWarning,
                        stacklevel=2,
                    )
            unrestored: list[tuple[str, str, Exception]] = []
            for bak_name, orig_name in reversed(backups):
                try:
                    if pm.gtrack_exists(bak_name):
                        pm.gtrack_mv(bak_name, orig_name)
                except Exception as mv_exc:
                    unrestored.append((bak_name, orig_name, mv_exc))
            if unrestored:
                details = "; ".join(
                    f"'{orig}' left at backup '{bak}' ({exc})" for bak, orig, exc in unrestored
                )
                warnings.warn(
                    f"gtrack_create_from_model rollback could not restore backup track(s): {details}",
                    RuntimeWarning,
                    stacklevel=2,
                )
            raise
        else:
            leftover_baks = _cleanup_tracks(pm, [bak for bak, _ in backups])
            if leftover_baks:
                warnings.warn(
                    f"gtrack_create_from_model succeeded but could not remove temporary "
                    f"backup track(s): {leftover_baks}",
                    RuntimeWarning,
                    stacklevel=2,
                )


# Functions that give a bin of the model's own size its one value, so that the native
# route's bins are the ones gextract returns for the virtual track.
_ONE_BIN_FUNCS = frozenset({"avg", "max", "min", "first", "last"})


class _HeadsAsTracks:
    """A view of a runner whose heads carry the output track names.

    ``pm.gtrack_create_from_model`` names each track after its head; through this view it
    writes the destination names as they were given."""

    def __init__(self, runner: ModelRunner, head_of: Mapping[str, str], stride: int | None) -> None:
        self._runner = runner
        self._head_of = dict(head_of)
        self.seq_len = runner.seq_len
        self.bin_size = runner.bin_size
        self.batch_size = runner.batch_size
        self.stride = stride
        self.track_names = list(self._head_of)

    def score(self, codes: np.ndarray, heads: Sequence[str] | None = None) -> Any:
        names = self.track_names if heads is None else list(heads)
        return self._runner.score(codes, heads=[self._head_of[n] for n in names])


def _native_plan(
    pm: Any, vt_list: Sequence[str], binsize: int
) -> tuple[ModelRunner, list[str], int | None] | None:
    """``(runner, heads, stride)`` when the virtual tracks are plain heads of one sequence
    runner read at its own bin size, which ``pm.gtrack_create_from_model`` writes with the
    values ``gextract`` gives; None when any of them needs the gextract route."""
    runner: ModelRunner | None = None
    stride: int | None = None
    heads: list[str] = []
    for vt in vt_list:
        try:
            info = pm.gvtrack_info(vt)
        except Exception:
            return None     # not a virtual track: gextract reports it
        src = info.get("src")
        if info.get("kind") != "model" or not isinstance(src, ModelRunner):
            return None
        if str(info.get("func") or "avg").lower() not in _ONE_BIN_FUNCS:
            return None
        if info.get("sshift") or info.get("eshift"):
            return None
        if info.get("filter") is not None or info.get("edits") is not None:
            return None
        if runner is None:
            runner, stride = src, info.get("stride")
        elif src is not runner or info.get("stride") != stride:
            return None
        heads.append(str(info.get("head")))
    if runner is None or binsize != runner.bin_size or len(set(heads)) != len(heads):
        return None
    return runner, heads, stride


def _chrom_scopes(pm: Any, scope: pd.DataFrame) -> list[tuple[str, pd.DataFrame]]:
    """The scope as sorted, disjoint intervals, one frame per chromosome."""
    if len(scope) == 0:
        return []
    canon = pm.gintervals_canonic(scope[["chrom", "start", "end"]].reset_index(drop=True))
    if canon is None or len(canon) == 0:
        return []
    canon = canon.loc[canon["end"] > canon["start"], ["chrom", "start", "end"]]
    return [
        (str(chrom), sub.reset_index(drop=True))
        for chrom, sub in canon.groupby("chrom", sort=False, observed=True)
    ]


def _bin_chunks(iv: pd.DataFrame, binsize: int, max_bins: int) -> Iterator[pd.DataFrame]:
    """Pieces of one chromosome's sorted, disjoint intervals of at most *max_bins* bins each.

    An interval is cut only on a multiple of *binsize*, so the pieces give gextract the
    iterator bins the whole interval gives it."""
    chrom = iv["chrom"].iloc[0]
    starts: list[int] = []
    ends: list[int] = []
    n = 0

    def piece() -> pd.DataFrame:
        return pd.DataFrame({
            "chrom": [chrom] * len(starts),
            "start": np.asarray(starts, dtype=np.int64),
            "end": np.asarray(ends, dtype=np.int64),
        })

    for s, e in zip(iv["start"].tolist(), iv["end"].tolist(), strict=True):
        s, e = int(s), int(e)
        while s < e:
            first_bin = s // binsize
            cut = min(e, (first_bin + max_bins - n) * binsize)
            starts.append(s)
            ends.append(cut)
            n += -(-cut // binsize) - first_bin
            s = cut
            if n >= max_bins:
                yield piece()
                starts, ends, n = [], [], 0
    if starts:
        yield piece()


def _with_defval(
    starts: np.ndarray, ends: np.ndarray, vals: np.ndarray, size: int, binsize: int, defval: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The rows of one chromosome plus a row of *defval* for every bin none of them touches."""
    covered = np.zeros(-(-size // binsize), dtype=bool)
    covered[starts // binsize] = True       # a row lies in one bin: the iterator is the bin
    free = np.flatnonzero(~covered).astype(np.int64) * binsize
    starts = np.concatenate([starts, free])
    ends = np.concatenate([ends, np.minimum(free + binsize, size)])
    vals = np.concatenate([vals, np.full((len(free), vals.shape[1]), defval, dtype=np.float32)])
    order = np.argsort(starts, kind="stable")
    return starts[order], ends[order], vals[order]


def _write_dense(
    pm: Any,
    out_names: Sequence[str],
    vt_list: Sequence[str],
    scope: pd.DataFrame,
    *,
    binsize: int,
    defval: float,
    description: str,
    overwrite: bool,
    attrs: dict[str, dict[str, str]],
    max_bins: int,
    target_root: str,
) -> None:
    """gextract the virtual tracks chromosome by chromosome into ``pm.gtrack_writer``.

    One chromosome of values is held at a time. Bins outside the scope are NaN, or *defval*
    when it is a number."""
    colnames = [f"c{i}" for i in range(len(vt_list))]
    chrom_scopes = dict(_chrom_scopes(pm, scope))
    if not chrom_scopes:
        raise RuntimeError("No intervals were produced while materializing model track(s)")
    genome = pm.gintervals_all()
    sizes = dict(zip(genome["chrom"].astype(str), genome["end"].astype(np.int64), strict=True))
    fill = not math.isnan(defval)
    n_written = 0
    with pm.gtrack_writer(
        list(out_names), binsize=binsize, description=description, overwrite=overwrite, attrs=attrs
    ) as writer:
        for chrom in sizes if fill else chrom_scopes:
            parts = []
            for chunk in _bin_chunks(chrom_scopes[chrom], binsize, max_bins) if chrom in chrom_scopes else ():
                res = pm.gextract(
                    list(vt_list), intervals=chunk, iterator=binsize, colnames=colnames, progress=False
                )
                if res is not None and len(res) > 0:
                    parts.append(res)
            n_written += sum(len(res) for res in parts)
            starts = np.concatenate([r["start"].to_numpy(dtype=np.int64) for r in parts] or [np.empty(0, np.int64)])
            ends = np.concatenate([r["end"].to_numpy(dtype=np.int64) for r in parts] or [np.empty(0, np.int64)])
            vals = np.concatenate(
                [r[colnames].to_numpy(dtype=np.float32) for r in parts]
                or [np.empty((0, len(colnames)), np.float32)]
            )
            if fill:
                starts, ends, vals = _with_defval(starts, ends, vals, int(sizes[chrom]), binsize, defval)
            if len(starts):
                writer.write(chrom, starts, ends, vals)
        if n_written == 0:
            raise RuntimeError("No intervals were produced while materializing model track(s)")
        # a destination that appeared during inference: checked again before the writer publishes
        _check_destinations(pm, out_names, overwrite=overwrite, target_root=target_root, phase="publish")


def _write_sparse(
    pm: Any,
    out_names: Sequence[str],
    vt_list: Sequence[str],
    scope: pd.DataFrame,
    *,
    description: str,
    overwrite: bool,
    per_track_attrs: Sequence[dict[str, str]],
    target_root: str,
) -> None:
    """One value per scope interval, staged as Sparse tracks under temporary names and then
    swapped into *out_names*; no destination is touched before every track is staged."""
    colnames = [f"c{i}" for i in range(len(vt_list))]
    parts: list[pd.DataFrame] = []
    for _chrom, sub_iv in scope.groupby("chrom", sort=False, observed=True):
        sub_iv = sub_iv[["chrom", "start", "end"]].reset_index(drop=True)
        res = pm.gextract(
            list(vt_list), intervals=sub_iv, iterator=sub_iv, colnames=colnames, progress=False
        )
        if res is not None and len(res) > 0:
            parts.append(res[["chrom", "start", "end", *colnames]])
    if not parts:
        raise RuntimeError("No intervals were produced while materializing model track(s)")
    full_df = pd.concat(parts, ignore_index=True)

    token = f"pmnn_tmp_{os.getpid()}_{uuid.uuid4().hex[:8]}_"
    tmp_tracks = [f"{token}{col}" for col in colnames]
    try:
        for tmp_name, col in zip(tmp_tracks, colnames, strict=True):
            pm.gtrack_create_sparse(
                tmp_name,
                description=description,
                intervals=full_df[["chrom", "start", "end"]],
                values=full_df[col].to_numpy(dtype=np.float64, copy=False),
            )
        _publish_staged_tracks(
            pm, tmp_tracks, out_names, per_track_attrs, overwrite=overwrite, target_root=target_root
        )
    except BaseException:
        _cleanup_tracks(pm, tmp_tracks)
        raise


def gtrack_create_from_model(
    tracks: str | Mapping[str, str],
    vtracks: str | Sequence[str] | None = None,
    *,
    description: str = "CNN model prediction track",
    intervals: pd.DataFrame | str | None = None,
    binsize: int = 20,
    sparse: bool = False,
    defval: float = float("nan"),
    overwrite: bool = False,
    attrs: dict[str, str] | None = None,
    max_rows_per_shard: int = 2_000_000,
) -> list[str]:
    """Evaluate model vtrack(s) and materialize them into the active pymisha DB.

    Parameters
    ----------
    tracks : str or dict[str, str]
        Either a single output track name (paired with ``vtracks="vt_name"``), OR
        a mapping ``{out_track_name: vtrack_name}`` to materialize multiple heads
        in ONE shared GPU forward pass.
    vtracks : str or sequence of str, optional
        Required when *tracks* is a single string.
    description : str
        Track description saved into track metadata.
    intervals : DataFrame or str, optional
        Genomic scope to score (default: the whole genome).
    binsize : int, default 20
        Bin size in bp for dense tracks (ignored when ``sparse=True``).
    sparse : bool, default False
        If True, write sparse tracks at the exact ``intervals`` rows via
        ``gtrack_create_sparse``; otherwise write dense fixed-bin tracks.
    defval : float, default nan
        Value of the dense bins outside ``intervals`` (NaN leaves them missing).
    overwrite : bool, default False
        If True, replace existing destination track(s), only once inference and
        staging have succeeded (an existing track is kept if anything fails, and
        replacing a track of another database is refused).
    attrs : dict[str, str], optional
        Attributes set on every track (merged with the automatic ``pymisha_nn.*``
        provenance attributes).
    max_rows_per_shard : int, default 2_000_000
        Most values (bins x heads) one ``gextract`` call returns on the Dense route;
        a chromosome with more is extracted in pieces.

    Notes
    -----
    With the default ``intervals`` and ``defval``, ``binsize`` equal to the runner's
    ``bin_size``, and virtual tracks that are heads of one sequence runner with the same
    stride (no shifts, edits or filter; ``mean``, ``max``, ``min``, ``first`` or ``last``),
    the tracks are written by ``pm.gtrack_create_from_model`` in a single pass of the model
    over the genome. Any other Dense request goes through ``pm.gextract`` and
    ``pm.gtrack_writer``, holding one chromosome of values at a time.
    """
    import pymisha as pm

    if isinstance(tracks, str):
        if not isinstance(vtracks, str) or not vtracks:
            raise ValueError(
                "When 'tracks' is a single track name, 'vtracks' must be a non-empty vtrack name"
            )
        mapping: dict[str, str] = {tracks: vtracks}
    elif isinstance(tracks, Mapping):
        mapping = dict(tracks)
    else:
        raise TypeError("tracks must be a str or Mapping[out_track_name, vtrack_name]")

    if not mapping:
        raise ValueError("tracks mapping must be non-empty")

    for out_name, vt_name in mapping.items():
        _validate_out_track_name(out_name)
        if not isinstance(vt_name, str) or not vt_name:
            raise ValueError(f"vtrack name for destination '{out_name}' must be a non-empty string")

    if not sparse and (
        isinstance(binsize, (bool, np.bool_)) or not isinstance(binsize, (int, np.integer)) or int(binsize) <= 0
    ):
        raise ValueError(f"binsize must be a positive integer, got {binsize!r}")
    binsize_i = int(binsize)

    if isinstance(max_rows_per_shard, (bool, np.bool_)) or int(max_rows_per_shard) <= 0:
        raise ValueError(f"max_rows_per_shard must be a positive integer, got {max_rows_per_shard!r}")

    if isinstance(defval, (bool, np.bool_)) or not isinstance(defval, (int, float, np.number)):
        raise ValueError(f"defval must be a float, got {defval!r}")
    defval_f = float(defval)
    if math.isinf(defval_f):
        raise ValueError(f"defval cannot be infinite, got {defval!r}")

    user_attrs = _validate_attrs(attrs)
    out_names = list(mapping.keys())
    vt_list = list(mapping.values())

    target_root = _resolve_target_root(pm)
    _check_destinations(
        pm, out_names, overwrite=overwrite, target_root=target_root, phase="preflight"
    )
    per_track_attrs = [
        _build_provenance_attrs(pm, vt_name, user_attrs, target_root=target_root)
        for vt_name in vt_list
    ]
    writer_attrs = _build_writer_attrs(out_names, per_track_attrs)

    if not sparse and intervals is None and math.isnan(defval_f):
        plan = _native_plan(pm, vt_list, binsize_i)
        if plan is not None:
            runner, heads, stride = plan
            view = _HeadsAsTracks(runner, dict(zip(out_names, heads, strict=True)), stride)
            pm.gtrack_create_from_model(
                view, stride=stride, description=description, overwrite=overwrite, attrs=writer_attrs
            )
            return out_names

    scope = pm.gintervals_all() if intervals is None else intervals
    if isinstance(scope, str):
        scope = pm.gintervals_load(scope)

    if sparse:
        _write_sparse(
            pm, out_names, vt_list, scope,
            description=description, overwrite=overwrite,
            per_track_attrs=per_track_attrs, target_root=target_root,
        )
        return out_names

    # Each gextract call stays within max_rows_per_shard and pymisha's max_data_size.
    pm_max = int(pm.CONFIG.get("max_data_size", 10_000_000) or 10_000_000)
    max_bins = max(1, min(int(max_rows_per_shard) // len(vt_list), pm_max // max(len(vt_list) + 4, 5)))
    _write_dense(
        pm, out_names, vt_list, scope,
        binsize=binsize_i, defval=defval_f, description=description,
        overwrite=overwrite, attrs=writer_attrs, max_bins=max_bins, target_root=target_root,
    )
    return out_names
