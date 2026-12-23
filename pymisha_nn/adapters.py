"""Model runners and registration APIs for pymisha_nn.

Provides:
- ``GenericPyTorchRunner``: wraps any PyTorch ``nn.Module`` or Python callable
  for DNA-sequence or multi-track CNNs.
- ``CutHeadV4Runner``: first-class adapter for biophysical ``CutHeadV4`` models
  (exposing ``log1p_count``, ``G``, ``G_local``, ``G_tilde``, ``P_motif``, ``P``,
  ``P_nuc``, ``h_nuc``, ``u_P``, ``h_P``, ``O``, ``A``, ``E``, ``lam_int``,
  ``log_beta_L``, ``log_beta_R``, ``log_beta_L_raw``, ``log_beta_R_raw``,
  ``occ_dna:k``, ``prob_left``, ``prob_right``, ``cuts_1d``, ``cuts_left``,
  ``cuts_right``, ``log_phys_rate``, plus v0.7.0
  multiscale heads ``G_pil``, ``G_18``, ``G_55``, ``G_tether``, ``G_total``,
  ``G_eff``, ``G_reg_local``, ``p_plus_pil``, and gauge-invariant ``G_*_tilde``),
  with a fast backbone-free path for DNA-only heads, native
  ``predict_tracks(rc_average=True)`` parity, deterministic frozen bias centering
  for legacy ``batch``-centered checkpoints, and support for legacy, ``exact``,
  ``exact_joint``, biophysical/v2 count-head, bank-free, multiscale, and wide-trunk
  checkpoints.
- ``CherimoyaRunner``: adapter for Cherimoya 0.2.x / 0.3.x checkpoints
  (including multi-group / stranded ``signal_groups`` models with proper
  strand-swapping RC averaging and weights-only-first loading).
- ``gvtrack_create_model``, ``gvtrack_create_cuthead``, ``gvtrack_create_cuthead_models``,
  ``discover_cuthead_runs``, ``gvtrack_create_cherimoya``.
"""

from __future__ import annotations

from collections.abc import Mapping
import copy
import dataclasses
import glob
import inspect
import numbers
import os
import pickle
import re

import sys
import warnings
from typing import Any, Callable, Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from .engine import ModelRunner, _file_identity
from .inputs import extract_track_windows_tensor, get_chrom_sizes

_CHERIMOYA_HEADS = frozenset({"count", "profile", "profile_prob", "profile_counts"})
_UNSET: Any = object()
_VTRACK_NAME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_.]*$")

def _require_int(val: Any, name: str) -> int:
    if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, np.integer)):
        raise ValueError(f"{name} must be an integer, got {val!r}")
    return int(val)

def _require_pos_int(val: Any, name: str) -> int:
    i = _require_int(val, name)
    if i <= 0:
        raise ValueError(f"{name} must be a positive integer, got {val!r}")
    return i

def _require_nonneg_int(val: Any, name: str) -> int:
    i = _require_int(val, name)
    if i < 0:
        raise ValueError(f"{name} must be a non-negative integer, got {val!r}")
    return i

# ---------------------------------------------------------------------------
# Generic PyTorch nn.Module / callable runner
# ---------------------------------------------------------------------------

def _extract_head_from_raw(raw: Any, head: str) -> torch.Tensor | np.ndarray:
    """Resolve *head* from a raw model output (Tensor, dict, tuple/list)."""
    if isinstance(raw, dict):
        if head in raw:
            return raw[head]
        raise KeyError(f"Head {head!r} not in model output keys {sorted(raw.keys())}")
    if isinstance(raw, (tuple, list)):
        if head == "default":
            return raw[0]
        if head.isdigit():
            return raw[int(head)]
        raise KeyError(f"Tuple/list model output expects head='default' or integer index, got {head!r}")
    if head in ("default", "0"):
        return raw
    if head.startswith("ch:"):
        ch = int(head.split(":", 1)[1])
        return raw[:, ch]
    raise KeyError(f"Cannot resolve head {head!r} on tensor output of shape {getattr(raw, 'shape', None)}")

def _as_device_float_tensor(
    x: np.ndarray | torch.Tensor,
    device: torch.device,
) -> tuple[torch.Tensor, bool]:
    """Convert input batch to a contiguous float32 tensor on *device*.

    Returns ``(x_t, want_tensor)`` where ``want_tensor`` is True when the caller
    passed a ``torch.Tensor`` (so outputs stay on device without a host round-trip).
    """
    if isinstance(x, torch.Tensor):
        t = x
        if t.device != device or t.dtype != torch.float32:
            t = t.to(device=device, dtype=torch.float32, non_blocking=True)
        if not t.is_contiguous():
            t = t.contiguous()
        return t, True
    t = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)).to(
        device, non_blocking=True
    )
    return t, False


def _to_tensor_2d_or_1d(val: Any, device: torch.device) -> torch.Tensor:
    if isinstance(val, torch.Tensor):
        t = val.detach().float()
        if t.device != device:
            t = t.to(device, non_blocking=True)
    else:
        t = torch.from_numpy(np.ascontiguousarray(val, dtype=np.float32)).to(
            device, non_blocking=True
        )
    if t.ndim == 3 and t.shape[1] == 1:
        t = t[:, 0, :]
    elif t.ndim == 2 and t.shape[1] == 1:
        t = t[:, 0]
    return t


class GenericPyTorchRunner(ModelRunner):
    """Wrap any PyTorch ``nn.Module`` or callable into a ``ModelRunner``.

    Heads are resolved from the model output by name: a dict key, a tuple index
    (``"0"``), a channel (``"ch:2"``) or ``"default"``. ``source_opts`` are
    ``track_names``, ``rc_average``, ``batch_size``, ``stride`` and ``cache_key`` (see ``ModelRunner``).
    """

    _accepts_device_tensor = True

    def __init__(
        self,
        model: nn.Module | Callable[[torch.Tensor], Any],
        *,
        in_window: int,
        out_window: int | None = None,
        out_bin_size: int = 1,
        in_bin_size: int = 1,
        output_transform: Callable[[Any], Any] | None = None,
        device: str | torch.device = "cuda",
        amp_dtype: str | torch.dtype | None = None,
        rc_swap_pairs: dict[str, str] | None = None,
        **source_opts: Any,
    ) -> None:
        super().__init__(
            in_window=in_window,
            out_window=out_window,
            out_bin_size=out_bin_size,
            in_bin_size=in_bin_size,
            device=device,
            amp_dtype=amp_dtype,
            rc_swap_pairs=rc_swap_pairs,
            **source_opts,
        )
        self.model = model
        self.output_transform = output_transform
        if isinstance(self.model, nn.Module):
            self.model.to(self.device)
            self.model.eval()

    def _run_raw(self, x_t: torch.Tensor, heads: Sequence[str]) -> dict[str, torch.Tensor]:
        with torch.inference_mode(), self._autocast_ctx():
            raw = self.model(x_t)
            if self.output_transform is not None:
                raw = self.output_transform(raw)
        out: dict[str, torch.Tensor] = {}
        for h in heads:
            out[h] = _to_tensor_2d_or_1d(_extract_head_from_raw(raw, h), self.device)
        return out

    def predict_windows(
        self,
        x_np: np.ndarray | torch.Tensor,
        heads: Sequence[str],
        *,
        rc_average: bool = False,
    ) -> dict[str, Any]:
        needed = sorted(
            set(heads)
            | ({self.rc_swap_pairs[h] for h in heads if h in self.rc_swap_pairs} if rc_average else set())
        )
        x_t, want_tensor = _as_device_float_tensor(x_np, self.device)
        fwd = self._run_raw(x_t, needed)
        self.n_forward_passes += 1
        self.n_windows_scored += len(x_t)
        if not rc_average:
            res = {h: fwd[h] for h in heads}
        else:
            x_rc = x_t.flip(dims=(1, 2))
            rev = self._run_raw(x_rc, needed)
            self.n_forward_passes += 1
            res = self._combine_rc_dict(fwd, rev, heads)
        if want_tensor:
            return res
        return {h: t.detach().cpu().numpy() for h, t in res.items()}

# ---------------------------------------------------------------------------
# CutHeadV4 biophysical 2D ChEC-seq runner
# ---------------------------------------------------------------------------

_CUTHEAD_EXPECTED_CUT_HEADS = {
    "cuts_1d",
    "cuts_left",
    "cuts_right",
}
_CUTHEAD_BIAS_CENTERED_HEADS = {
    "log_beta_L",
    "log_beta_R",
    "lam_int",
    "prob_left",
    "prob_right",
    "cuts_1d",
    "cuts_left",
    "cuts_right",
    "log_phys_rate",
}
_CUTHEAD_BANK_ONLY_HEADS = {"occ_dna_max", "occ_dna_sum"}
_CUTHEAD_SCALAR_HEADS = {"log1p_count", "log_phys_rate"}
_CUTHEAD_MULTISCALE_DRIVE_HEADS = {
    "G_pil",
    "G_18",
    "G_55",
    "G_tether",
    "G_total",
    "G_eff",
    "G_reg_local",
}
_CUTHEAD_MULTISCALE_TILDE_HEADS = {
    "G_pil_tilde",
    "G_18_tilde",
    "G_55_tilde",
    "G_tether_tilde",
    "G_total_tilde",
    "G_eff_tilde",
}
_CUTHEAD_MULTISCALE_ONLY_HEADS = _CUTHEAD_MULTISCALE_DRIVE_HEADS | _CUTHEAD_MULTISCALE_TILDE_HEADS
_CUTHEAD_STRAND_HEADS = {"p_plus_pil"}
_CUTHEAD_1D_HEADS = {
    "G",
    "G_local",
    "G_tilde",
    "O",
    "P",
    "P_motif",
    "P_nuc",
    "h_nuc",
    "u_P",
    "h_P",
    "E",
    "A",
    "lam_int",
    "log_beta_L",
    "log_beta_R",
    "log_beta_L_raw",
    "log_beta_R_raw",
    "prob_left",
    "prob_right",
    "cuts_1d",
    "cuts_left",
    "cuts_right",
    "occ_dna_max",
    "occ_dna_sum",
}
_CUTHEAD_BACKBONE_HEADS = frozenset({
    "log1p_count",
    "O",
    "G",
    "P",
    "P_motif",
    "h_P",
    "P_nuc",
    "h_nuc",
    "E",
    "A",
    "lam_int",
    "prob_left",
    "prob_right",
    "cuts_1d",
    "cuts_left",
    "cuts_right",
    "log_phys_rate",
})
_CUTHEAD_TILDE_BASE = {
    "G_tilde": "G_local",
    "G_pil_tilde": "G_pil",
    "G_18_tilde": "G_18",
    "G_55_tilde": "G_55",
    "G_tether_tilde": "G_tether",
    "G_total_tilde": "G_total",
    "G_eff_tilde": "G_eff",
}
_CUTHEAD_RC_SWAPS = {
    "log_beta_L": "log_beta_R",
    "log_beta_R": "log_beta_L",
    "log_beta_L_raw": "log_beta_R_raw",
    "log_beta_R_raw": "log_beta_L_raw",
    "prob_left": "prob_right",
    "prob_right": "prob_left",
    "cuts_left": "cuts_right",
    "cuts_right": "cuts_left",
}


def _import_cuthead_v4(cuthead_pkg_dir: str | None = None):
    try:
        from cuthead_v4 import CutHeadV4
        return CutHeadV4
    except ImportError:
        default_dir = "/home/labs/barkailab/vovam/KLF_paper_analysis/cherimoya_trial/vplot2d"
        cand = cuthead_pkg_dir or default_dir
        if os.path.isdir(cand) and cand not in sys.path:
            sys.path.insert(0, cand)
        from cuthead_v4 import CutHeadV4
        return CutHeadV4


def _resolve_cuthead_checkpoint_path(path: str | os.PathLike[str]) -> str:
    """Resolve a CutHeadV4 checkpoint file path or run/model directory to its ``.best.pt`` file."""
    p = os.fspath(path)
    if os.path.isfile(p):
        return p
    if os.path.isdir(p):
        norm = os.path.normpath(p)
        base = os.path.basename(norm)
        for cand in (
            os.path.join(norm, "model", f"{base}.best.pt"),
            os.path.join(norm, "model", "best.pt"),
            os.path.join(norm, f"{base}.best.pt"),
            os.path.join(norm, "best.pt"),
        ):
            if os.path.isfile(cand):
                return cand
        for search_dir in (os.path.join(norm, "model"), norm):
            if os.path.isdir(search_dir):
                matches = sorted(glob.glob(os.path.join(search_dir, "*.best.pt")))
                if len(matches) == 1:
                    return matches[0]
                if len(matches) > 1:
                    raise ValueError(
                        f"Multiple .best.pt checkpoints found in {search_dir!r}: {matches}. "
                        "Pass an explicit checkpoint path or use gvtrack_create_cuthead_models()."
                    )
        raise FileNotFoundError(f"No CutHeadV4 .best.pt checkpoint found under directory {p!r}")
    return p


def discover_cuthead_runs(run_root: str | os.PathLike[str]) -> dict[str, str]:
    """Discover trained ``CutHeadV4`` run subdirectories under *run_root*.

    Inspects immediate non-hidden subdirectories of *run_root* (sorted by name) and returns
    ``{run_name: resolved_best_pt_path}`` for each directory containing a ``model/*.best.pt``,
    ``model/best.pt``, or top-level ``*.best.pt`` / ``best.pt`` checkpoint. Non-model helper
    directories (such as ``configs``, ``jobs``, ``logs``, ``summary``) are skipped.
    """
    root = os.fspath(run_root)
    if not os.path.isdir(root):
        raise FileNotFoundError(f"CutHeadV4 run directory not found: {root!r}")
    runs: dict[str, str] = {}
    for entry in sorted(os.listdir(root)):
        if entry.startswith("."):
            continue
        entry_dir = os.path.join(root, entry)
        if not os.path.isdir(entry_dir):
            continue
        has_model_dir = os.path.isdir(os.path.join(entry_dir, "model"))
        has_direct_pt = os.path.isfile(os.path.join(entry_dir, "best.pt")) or bool(
            glob.glob(os.path.join(entry_dir, "*.best.pt"))
        )
        if not (has_model_dir or has_direct_pt):
            continue
        try:
            ckpt = _resolve_cuthead_checkpoint_path(entry_dir)
        except FileNotFoundError:
            continue
        runs[entry] = ckpt
    if not runs:
        raise ValueError(
            f"No CutHeadV4 run subdirectories with .best.pt checkpoints found in {root!r}"
        )
    return runs


def _validate_cuthead_head(
    head: str,
    K: int,
    *,
    has_bank: bool = True,
    is_multiscale: bool = False,
    has_pillar_strand: bool = False,
) -> None:
    if not isinstance(head, str) or not head:
        raise ValueError(f"CutHeadV4 head must be a non-empty string, got {head!r}")
    if head in _CUTHEAD_BANK_ONLY_HEADS or head.startswith("occ_dna:"):
        if not has_bank:
            raise ValueError(
                f"CutHeadV4 head {head!r} requires a motif-bank model (model.bank is None)"
            )
        if head.startswith("occ_dna:"):
            idx_str = head.split(":", 1)[1]
            if not idx_str.isdigit():
                raise ValueError(f"Invalid occ_dna filter index in {head!r}; expected 'occ_dna:<0..{K - 1}>'")
            idx = int(idx_str)
            if 0 <= idx < K:
                return
            raise ValueError(f"occ_dna filter index {idx} out of range [0, {K})")
        return
    if head in _CUTHEAD_MULTISCALE_ONLY_HEADS:
        if not is_multiscale:
            raise ValueError(
                f"CutHeadV4 head {head!r} requires a multiscale checkpoint (head_mode='multiscale')"
            )
        return
    if head in _CUTHEAD_STRAND_HEADS:
        if not has_pillar_strand:
            raise ValueError(
                f"CutHeadV4 head {head!r} requires a multiscale or single-pillar checkpoint"
            )
        return
    if head in _CUTHEAD_SCALAR_HEADS or head in _CUTHEAD_1D_HEADS:
        return
    supported = set(_CUTHEAD_SCALAR_HEADS | _CUTHEAD_1D_HEADS)
    if not has_bank:
        supported -= _CUTHEAD_BANK_ONLY_HEADS
    if is_multiscale:
        supported |= _CUTHEAD_MULTISCALE_ONLY_HEADS
    if has_pillar_strand:
        supported |= _CUTHEAD_STRAND_HEADS
    bank_hint = f" or 'occ_dna:<0..{K - 1}>'" if has_bank else ""
    raise ValueError(
        f"Unknown CutHeadV4 head {head!r}. Supported for this model: "
        f"{sorted(supported)}{bank_hint}"
    )

def _resolve_cuthead_cond(model: Any, cond: int | str) -> int:
    if isinstance(cond, str):
        cnames = list(getattr(model, "cond_names", []))
        if cond not in cnames:
            raise ValueError(f"Condition {cond!r} not in model.cond_names={cnames}")
        return cnames.index(cond)
    c = _require_int(cond, "cond")
    n_cond = int(model.n_cond)
    if not (0 <= c < n_cond):
        raise ValueError(f"cond={c} out of range [0, {n_cond})")
    return c

def _coerce_numeric_bias_center(val: Any) -> float | None:
    """Coerce numeric scalars (Python int/float, numpy float32/int64, 0-d ndarray/Tensor)
    to Python float, returning None if *val* is not a real numeric scalar."""
    if isinstance(val, (bool, np.bool_)):
        return None
    if isinstance(val, numbers.Real):
        return float(val)
    if isinstance(val, np.ndarray) and val.ndim == 0:
        if np.issubdtype(val.dtype, np.number) and not np.issubdtype(val.dtype, np.complexfloating):
            return float(val.item())
        return None
    if isinstance(val, torch.Tensor) and val.ndim == 0 and val.dtype != torch.bool and not val.is_complex():
        return float(val.item())
    return None

def _load_loci_chroms_mids(
    loci: str | os.PathLike[str] | Any,
) -> tuple[np.ndarray, np.ndarray]:
    """Load ``(chroms, mids)`` from a vplot2d ``.npz`` file or an intervals DataFrame."""
    import pandas as pd

    if isinstance(loci, (str, os.PathLike)):
        with np.load(str(loci), allow_pickle=False) as d:
            chroms = np.asarray(d["chroms"]).astype(str)
            if "mids" in d:
                mids = np.asarray(d["mids"], dtype=np.int64)
            else:
                mids = (
                    np.asarray(d["starts"], dtype=np.int64)
                    + np.asarray(d["ends"], dtype=np.int64)
                ) // 2
        return chroms, mids
    if isinstance(loci, pd.DataFrame):
        chroms = loci["chrom"].astype(str).to_numpy()
        if "mid" in loci.columns:
            mids = loci["mid"].to_numpy(dtype=np.int64)
        else:
            mids = (loci["start"].to_numpy(dtype=np.int64) + loci["end"].to_numpy(dtype=np.int64)) // 2
        return chroms, mids
    raise TypeError(f"Expected path to .npz file or DataFrame, got {type(loci).__name__}")

def calibrate_cuthead_bias_center(
    model_or_path: Any,
    peaks: str | os.PathLike[str] | Any,
    negatives: str | os.PathLike[str] | Any | None = None,
    *,
    negative_ratio: float = 0.25,
    jitter: int = 500,
    jitter_negatives: bool = True,
    n_peaks: int = 2048,
    seed: int = 0,
    batch_size: int = 128,
    device: str | torch.device | None = None,
    cuthead_pkg_dir: str | None = None,
) -> float:
    """Calibrate a deterministic MNase bias centering constant for a legacy
    ``bias_center_mode='batch'`` ``CutHeadV4`` checkpoint using its training loci.

    Samples up to *n_peaks* peak loci plus ``round(n_peaks * negative_ratio)``
    negative loci (when *negatives* is given), jittered uniformly in
    ``[-jitter, +jitter]``, and returns ``0.5 * (mean(log_bL) + mean(log_bR))``.
    Pass training-chromosome-filtered DataFrames if your `.npz` files also include
    validation/test chromosomes. Never mutates an existing runner or model's device.
    """
    import pymisha as pm
    from pymisha import _shared

    if getattr(_shared, "_GROOT", None) is None:
        raise RuntimeError(
            "No active pymisha genome database (call pm.gsetroot(...) before "
            "calibrate_cuthead_bias_center())."
        )

    if isinstance(model_or_path, (str, os.PathLike)):
        dev = torch.device(device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu"))
        if dev.type == "cuda" and not torch.cuda.is_available():
            dev = torch.device("cpu")
        CutHeadV4 = _import_cuthead_v4(cuthead_pkg_dir)
        model = CutHeadV4.load(_resolve_cuthead_checkpoint_path(model_or_path), device=str(dev))
        bias_mod = model.mnase_bias.to(dev)
        bias_mod.eval()
    else:
        model = model_or_path.model if isinstance(model_or_path, CutHeadV4Runner) else model_or_path
        src_bias = model.mnase_bias
        src_dev = next(src_bias.parameters()).device
        if device is None:
            dev = src_dev
            bias_mod = src_bias
        else:
            dev = torch.device(device)
            if dev.type == "cuda" and not torch.cuda.is_available():
                dev = torch.device("cpu")
            # Deep-copy the tiny mnase_bias submodule instead of moving caller's model in-place!
            if dev != src_dev:
                bias_mod = copy.deepcopy(src_bias).to(dev)
                bias_mod.eval()
            else:
                bias_mod = src_bias

    rng = np.random.default_rng(int(seed))
    p_chroms, p_mids = _load_loci_chroms_mids(peaks)
    if len(p_mids) == 0:
        raise ValueError("peaks contains 0 loci")
    k_p = min(int(n_peaks), len(p_mids))
    p_idx = rng.choice(len(p_mids), size=k_p, replace=False)
    p_chroms = p_chroms[p_idx]
    p_mids = p_mids[p_idx]
    if jitter > 0:
        p_mids = p_mids + rng.integers(-int(jitter), int(jitter) + 1, size=k_p)

    chrom_parts = [p_chroms.astype(object)]
    start_parts = [p_mids - 1057]

    if negatives is not None and negative_ratio > 0.0:
        n_chroms, n_mids = _load_loci_chroms_mids(negatives)
        if len(n_mids) > 0:
            k_n = min(max(1, int(round(k_p * float(negative_ratio)))), len(n_mids))
            n_idx = rng.choice(len(n_mids), size=k_n, replace=False)
            sel_n_mids = n_mids[n_idx]
            if jitter > 0 and jitter_negatives:
                sel_n_mids = sel_n_mids + rng.integers(-int(jitter), int(jitter) + 1, size=k_n)
            chrom_parts.append(n_chroms[n_idx].astype(object))
            start_parts.append(sel_n_mids - 1057)

    all_chroms = np.concatenate(chrom_parts)
    all_starts = np.concatenate(start_parts)
    windows = pd.DataFrame({"chrom": all_chroms, "start": all_starts, "end": all_starts + 2114})
    x_np = pm.gseq_onehot(windows, pad=True, dtype=np.float32)

    total_sum = 0.0
    total_count = 0
    bs = max(1, int(batch_size))
    with torch.inference_mode():
        for i in range(0, len(x_np), bs):
            xt = torch.from_numpy(np.ascontiguousarray(x_np[i : i + bs], dtype=np.float32)).to(dev)
            lbL = bias_mod._raw(xt).float()
            lbR = bias_mod._raw(xt.flip(dims=(1, 2))).flip(dims=(1,)).float()
            total_sum += float(0.5 * (lbL.sum().item() + lbR.sum().item()))
            total_count += int(lbL.numel())
    return total_sum / max(total_count, 1)

class CutHeadV4Runner(ModelRunner):
    """Native GPU runner for ``cuthead_v4.CutHeadV4`` checkpoints.

    Parameters
    ----------
    bias_center : None | float | "batch", default None
        Controls MNase bias centering for legacy checkpoints saved with
        ``bias_center_mode="batch"`` (newer ``"ema"`` / ``"none"`` checkpoints
        already store their fixed centering constant and ignore this argument):

        - ``None`` (default): all bias-invariant heads (``log1p_count``, ``G``,
          ``G_local``, ``P_motif``, ``P``, ``P_nuc``, ``O``, ``A``, ``E``,
          ``occ_dna:*``, ``log_beta_*_raw``) work with zero extra arguments;
          requesting any of the 9 bias-centered heads (``log_beta_L/R``,
          ``lam_int``, ``prob_left/right``, ``cuts_1d``, ``cuts_left/right``,
          ``log_phys_rate``) on a legacy
          batch-centered checkpoint raises ``ValueError`` rather than silently
          using batch-dependent or miscalibrated centering.
        - ``float``: freeze that explicit scalar centering constant (compute
          from the checkpoint's training loci via
          :func:`calibrate_cuthead_bias_center`).
        - ``"batch"``: opt into legacy ``predict_tracks`` per-batch mean
          centering (emits ``RuntimeWarning``; bias-centered heads vary with
          batch composition).
    """

    _accepts_device_tensor = True

    def __init__(
        self,
        model_or_path: Any,
        *,
        cond: int | str = 0,
        bias_center: str | float | None = None,
        device: str | torch.device = "cuda",
        amp_dtype: str | torch.dtype | None = None,
        cuthead_pkg_dir: str | None = None,
        **source_opts: Any,
    ) -> None:
        ckpt_path: str | None = None
        if isinstance(model_or_path, (str, os.PathLike)):
            ckpt_path = _resolve_cuthead_checkpoint_path(model_or_path)
            CutHeadV4 = _import_cuthead_v4(cuthead_pkg_dir)
            dev_str = str(device)
            if dev_str.startswith("cuda") and not torch.cuda.is_available():
                dev_str = "cpu"
            model = CutHeadV4.load(ckpt_path, device=dev_str)
        else:
            model = model_or_path

        in_win = int(getattr(model, "in_window", 2114))
        super().__init__(
            in_window=in_win,
            out_window=1000,
            out_bin_size=1,
            device=device,
            amp_dtype=amp_dtype,
            rc_swap_pairs=_CUTHEAD_RC_SWAPS,
            **source_opts,
        )
        self.checkpoint_path = ckpt_path
        self._checkpoint_id = _file_identity(ckpt_path)
        self.model = model.to(self.device)
        self.model.eval()
        # Pad irregular tail batches to fixed buckets on CUDA so CheriBlock
        # Triton megakernels never re-JIT for every tail batch size.
        self.pad_batch = self.device.type == "cuda"

        self._slice_start = int(getattr(self.model, "slice_start", max(0, (in_win - 2114) // 2)))
        self.cond = _resolve_cuthead_cond(self.model, cond)
        self._has_bank = getattr(self.model, "bank", None) is not None
        self._K = int(getattr(self.model, "K", 0)) if self._has_bank else 0
        self._scale_params = dict(getattr(self.model, "scale_params", None) or {})
        self._single_pillar = bool(getattr(self.model, "single_pillar", False))
        self._is_multiscale = bool(self._scale_params) and not self._single_pillar
        self._has_pillar_strand = bool(self._scale_params)
        self._count_head_mode = str(getattr(self.model, "count_head_mode", "linear"))

        # MNase bias centering policy: validate bias_center regardless of checkpoint mode
        model_center_mode = getattr(self.model.mnase_bias, "center_mode", "batch")
        self._fixed_bias_mean: float | None = None
        self._requires_bias_center: bool = False

        num_bc: float | None = None
        if bias_center is not None and bias_center != "batch":
            num_bc = _coerce_numeric_bias_center(bias_center)
            if num_bc is None:
                if bias_center == "auto":
                    raise ValueError(
                        "bias_center='auto' was removed in pymisha_nn 0.2.1; pass None "
                        "(default for bias-invariant heads and newer ema/none checkpoints), "
                        "a calibrated float from calibrate_cuthead_bias_center(), or 'batch'."
                    )
                raise ValueError(
                    f"Unsupported bias_center={bias_center!r}; expected None, a real number "
                    "(e.g. from calibrate_cuthead_bias_center()), or 'batch'"
                )
            if not np.isfinite(num_bc):
                raise ValueError(f"bias_center must be finite, got {bias_center!r}")

        if model_center_mode == "batch":
            if bias_center is None:
                self._fixed_bias_mean = None
                self._requires_bias_center = True
            elif bias_center == "batch":
                self._fixed_bias_mean = None
                warnings.warn(
                    "CutHeadV4Runner: bias_center='batch' enabled on a legacy batch-centered "
                    "checkpoint; log_beta_L/R, lam_int, prob_left/right, cuts_1d/left/right, "
                    "and log_phys_rate will depend on batch composition. Pass bias_center=<float> (from "
                    "calibrate_cuthead_bias_center) for deterministic per-locus values.",
                    RuntimeWarning,
                    stacklevel=2,
                )
            else:
                assert num_bc is not None
                self._fixed_bias_mean = num_bc
        elif bias_center is not None:
            warnings.warn(
                f"CutHeadV4Runner: checkpoint already uses bias_center_mode={model_center_mode!r}; "
                f"ignoring explicit bias_center={bias_center!r}.",
                UserWarning,
                stacklevel=2,
            )

        self._inspect_physics_signature()

    def _inspect_physics_signature(self) -> None:
        phys_sig = inspect.signature(self.model.physics_c[self.cond].marginal_1d_probs)
        self._marginal_takes_log_r_sharp = "log_R_sharp" in phys_sig.parameters
        self._marginal_takes_log_w4 = "log_w4" in phys_sig.parameters
        self._marginal_takes_log_w4_pre = "log_w4_pre" in phys_sig.parameters
        fc_sig = inspect.signature(self.model.forward_cond)
        self._forward_cond_takes_compute_count = "compute_count" in fc_sig.parameters

    def _with_cond(self, new_cond: int) -> CutHeadV4Runner:
        """Create a lightweight weight-sharing view targeting *new_cond* without duplicating weights."""
        view = object.__new__(CutHeadV4Runner)
        ModelRunner.__init__(
            view,
            in_window=self.in_window,
            out_window=self.out_window,
            out_bin_size=self.out_bin_size,
            in_bin_size=self.in_bin_size,
            device=self.device,
            amp_dtype=self.amp_dtype,
            rc_swap_pairs=self.rc_swap_pairs,
            rc_average=self.rc_average,
            batch_size=self.batch_size,
            stride=self.stride,
        )
        view.checkpoint_path = self.checkpoint_path
        view._checkpoint_id = self._checkpoint_id
        view._cache_key = self._cache_key
        view._cache_off = self._cache_off
        view.model = self.model
        view.pad_batch = self.pad_batch
        view._slice_start = self._slice_start
        view.cond = int(new_cond)
        view._has_bank = self._has_bank
        view._K = self._K
        view._scale_params = dict(self._scale_params)
        view._single_pillar = self._single_pillar
        view._is_multiscale = self._is_multiscale
        view._has_pillar_strand = self._has_pillar_strand
        view._count_head_mode = self._count_head_mode
        view._fixed_bias_mean = self._fixed_bias_mean
        view._requires_bias_center = self._requires_bias_center
        view._inspect_physics_signature()
        return view

    def _check_bias_center_for_heads(self, heads: Sequence[str]) -> None:
        if not self._requires_bias_center:
            return
        bad = [h for h in heads if h in _CUTHEAD_BIAS_CENTERED_HEADS]
        if bad:
            raise ValueError(
                f"Legacy CutHeadV4 checkpoint uses bias_center_mode='batch' (no stored bias_mean), "
                f"so head(s) {bad} depend on batch composition unless calibrated. Either:\n"
                f"  1) Pass bias_center=<float> calibrated from training loci via "
                f"pmnn.calibrate_cuthead_bias_center(ckpt, peaks_npz, negatives_npz),\n"
                f"  2) Pass bias_center='batch' to explicitly opt into legacy per-batch centering, or\n"
                f"  3) Use a checkpoint trained with bias_center_mode='ema' or 'none'."
            )

    def _cache_key_extra(self) -> tuple | None:
        mode = getattr(self.model.mnase_bias, "center_mode", "batch")
        if mode == "batch" and self._fixed_bias_mean is None and not self._requires_bias_center:
            return None  # bias_center="batch": the values depend on the batch, never cached
        return (self.cond, self._fixed_bias_mean)

    @property
    def fixed_bias_mean(self) -> float | None:
        """Frozen MNase bias centering constant (None if model uses ema/none or legacy batch mode)."""
        return self._fixed_bias_mean

    @property
    def tether_to_bg_scale(self) -> float:
        """Gauge-invariant tethered-to-background ratio ``sum(w_tether) / c_bg`` for ``self.cond``."""
        phys = self.model.physics_c[self.cond]
        if hasattr(phys, "tether_to_bg_tensor"):
            return float(phys.tether_to_bg_tensor().detach().float().item())
        if hasattr(phys, "scalars"):
            return float(phys.scalars()["tether_to_bg_scale"])
        return float(
            (
                F.softplus(phys.tether_w_raw.detach().float()).sum()
                / F.softplus(phys.c_bg_raw.detach().float()).clamp(min=1e-8)
            ).item()
        )

    def _local_dna(self, x_t: torch.Tensor) -> torch.Tensor:
        if hasattr(self.model, "local_input"):
            return self.model.local_input(x_t)
        if self._slice_start > 0 and x_t.shape[-1] == self.in_window:
            return x_t[:, :, self._slice_start : self._slice_start + 2114]
        return x_t

    def _compute_mnase_bias(self, x_f: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self._fixed_bias_mean is not None:
            log_bL = self.model.mnase_bias._raw(x_f)
            log_bR = self.model.mnase_bias._raw(x_f.flip(dims=(1, 2))).flip(dims=(1,))
            return log_bL - self._fixed_bias_mean, log_bR - self._fixed_bias_mean
        return self.model.mnase_bias(x_f)

    def _replace_base_bias(
        self, base: Any, log_bL: torch.Tensor, log_bR: torch.Tensor
    ) -> Any:
        if dataclasses.is_dataclass(base):
            return dataclasses.replace(base, log_bL=log_bL, log_bR=log_bR)
        out = list(base)
        out[1] = log_bL
        out[2] = log_bR
        return tuple(out)

    def _predict_linear_count(self, base: Any) -> torch.Tensor:
        """Evaluate linear count head in fp32 + optional ``count_extra()`` matching CutHeadV4."""
        h_pool = base.h_pool if dataclasses.is_dataclass(base) else base[6]
        extras = getattr(base, "extras", None) or {}
        with torch.amp.autocast(device_type=h_pool.device.type, enabled=False):
            pred = self.model.count_heads[self.cond](h_pool.float()).squeeze(-1).float()
        count_extra = getattr(self.model, "count_extra", None)
        if callable(count_extra):
            extra_term = count_extra(self.cond, extras)
            if torch.is_tensor(extra_term) or extra_term != 0.0:
                pred = pred + (extra_term.float() if torch.is_tensor(extra_term) else float(extra_term))
        return pred

    def _compute_base_fields(self, x_t: torch.Tensor):
        # Always delegate to the installed model's base_fields() and preserve its full
        # return object (e.g. BaseFields dataclass with extras, or legacy 7/8-tuple),
        # substituting only the calibrated bias pair when needed.
        base = self.model.base_fields(x_t)
        if self._fixed_bias_mean is None:
            return base
        log_bL, log_bR = self._compute_mnase_bias(self._local_dna(x_t).float())
        return self._replace_base_bias(base, log_bL, log_bR)

    def _extract_scale_dict_tracks(
        self, local_slot: Any, sl: slice
    ) -> dict[str, torch.Tensor]:
        if (
            self._has_pillar_strand
            and isinstance(local_slot, tuple)
            and len(local_slot) >= 3
            and isinstance(local_slot[2], dict)
        ):
            scales = {k: v[:, self.cond, sl].float() for k, v in local_slot[2].items()}
            if self._is_multiscale and all(k in scales for k in ("G_pil", "G_18", "G_55")):
                l1_18 = float(getattr(self.model, "l1_18_mult", 1.25))
                l1_55 = float(getattr(self.model, "l1_55_mult", 1.50))
                scales["G_reg_local"] = (
                    scales["G_pil"] + l1_18 * scales["G_18"] + l1_55 * scales["G_55"]
                )
            return scales
        return {}

    def _populate_tilde_heads(
        self,
        raw: dict[str, torch.Tensor],
        heads: Sequence[str],
        drives: dict[str, torch.Tensor],
    ) -> None:
        if not any(h in _CUTHEAD_TILDE_BASE for h in heads):
            return
        scale = self.tether_to_bg_scale
        for h in heads:
            base_key = _CUTHEAD_TILDE_BASE.get(h)
            if base_key is not None:
                raw[h] = drives[base_key].float() * scale

    def _forward_dna_only(self, x_t: torch.Tensor, heads: Sequence[str]) -> dict[str, torch.Tensor]:
        """Fast backbone-free path for strictly local DNA heads (MNase bias, bank, local_heads)."""
        sl = slice(557, 1557)
        raw: dict[str, torch.Tensor] = {}
        x_loc = self._local_dna(x_t)

        with torch.inference_mode(), self._autocast_ctx():
            if "log_beta_L_raw" in heads or "log_beta_R_raw" in heads:
                x_loc_f = x_loc.float()
                if "log_beta_L_raw" in heads:
                    raw["log_beta_L_raw"] = self.model.mnase_bias._raw(x_loc_f)[:, sl].float()
                if "log_beta_R_raw" in heads:
                    raw["log_beta_R_raw"] = (
                        self.model.mnase_bias._raw(x_loc_f.flip(dims=(1, 2))).flip(dims=(1,))[:, sl].float()
                    )
            if "log_beta_L" in heads or "log_beta_R" in heads:
                lbL, lbR = self._compute_mnase_bias(x_loc.float())
                if "log_beta_L" in heads:
                    raw["log_beta_L"] = lbL[:, sl].float()
                if "log_beta_R" in heads:
                    raw["log_beta_R"] = lbR[:, sl].float()

            need_local = any(
                h not in {"log_beta_L", "log_beta_R", "log_beta_L_raw", "log_beta_R_raw"}
                for h in heads
            )
            if need_local:
                drives: dict[str, torch.Tensor] = {}
                if self._has_bank:
                    occ_dna = self.model.bank.occupancy_dna(x_loc)
                    occ_sl = occ_dna[:, :, sl].float()
                    if "occ_dna_max" in heads:
                        raw["occ_dna_max"] = occ_sl.max(dim=1).values
                    if "occ_dna_sum" in heads:
                        raw["occ_dna_sum"] = occ_sl.sum(dim=1)
                    for h in heads:
                        if h.startswith("occ_dna:"):
                            k = int(h.split(":", 1)[1])
                            raw[h] = occ_sl[:, k, :]
                    if "G_local" in heads or "G_tilde" in heads:
                        g_w = self.model.bank.g(self.cond).float()
                        g_loc = torch.einsum("k,bkl->bl", g_w, occ_sl)
                        drives["G_local"] = g_loc
                        if "G_local" in heads:
                            raw["G_local"] = g_loc
                    if "u_P" in heads:
                        p_w = self.model.bank.p(self.cond).float()
                        raw["u_P"] = torch.einsum("k,bkl->bl", p_w, occ_sl)
                else:
                    raw_local = self.model.local_heads.dna_raw(x_loc)
                    if isinstance(raw_local, tuple) and len(raw_local) == 3:
                        g_all, u_p_dna, _extra = raw_local
                        g_loc = g_all[:, self.cond, sl].float()
                        drives["G_local"] = g_loc
                        if "G_local" in heads:
                            raw["G_local"] = g_loc
                        if "u_P" in heads:
                            u_p_c = u_p_dna[:, self.cond, sl] if u_p_dna.ndim == 3 else u_p_dna[:, sl]
                            raw["u_P"] = u_p_c.float()
                        scales = self._extract_scale_dict_tracks(raw_local, sl)
                        drives.update(scales)
                        for k, v in scales.items():
                            if k in heads:
                                raw[k] = v
                    else:
                        o_dummy = torch.ones(
                            (len(x_loc), x_loc.shape[-1]), device=x_loc.device, dtype=torch.float32
                        )
                        g_loc_full, _, u_p_full, _, _ = self.model.local_heads.fields(
                            raw_local, o_dummy, c=self.cond
                        )
                        g_loc = g_loc_full[:, sl].float()
                        drives["G_local"] = g_loc
                        if "G_local" in heads:
                            raw["G_local"] = g_loc
                        if "u_P" in heads:
                            raw["u_P"] = u_p_full[:, sl].float()
                self._populate_tilde_heads(raw, heads, drives)

        return {h: raw[h].detach().float() for h in heads}

    def _forward_from_base(
        self, x_t: torch.Tensor, base: Any, heads: Sequence[str]
    ) -> dict[str, torch.Tensor]:
        """Evaluate *heads* from an already-computed ``base_fields`` container (inside inference_mode)."""
        need_expected_cuts = any(h in _CUTHEAD_EXPECTED_CUT_HEADS for h in heads)
        need_count = ("log1p_count" in heads) or need_expected_cuts
        need_biophys_count = need_count and (self._count_head_mode != "linear")
        need_physics = need_biophys_count or need_expected_cuts or any(
            h in {"E", "A", "lam_int", "prob_left", "prob_right", "log_phys_rate"}
            for h in heads
        )
        need_prob_marginals = need_expected_cuts or any(
            h in {"prob_left", "prob_right"} for h in heads
        )
        need_raw_bias = any(h in {"log_beta_L_raw", "log_beta_R_raw"} for h in heads)

        sl = slice(557, 1557)  # TRIM : TRIM + OUT_WINDOW
        raw: dict[str, torch.Tensor] = {}

        if need_raw_bias:
            x_loc_f = self._local_dna(x_t).float()
            if "log_beta_L_raw" in heads:
                raw["log_beta_L_raw"] = self.model.mnase_bias._raw(x_loc_f)[:, sl].float()
            if "log_beta_R_raw" in heads:
                raw["log_beta_R_raw"] = (
                    self.model.mnase_bias._raw(x_loc_f.flip(dims=(1, 2))).flip(dims=(1,))[:, sl].float()
                )

        if len(base) < 7:
            raise RuntimeError(
                f"Unsupported CutHeadV4.base_fields() return length {len(base)} (expected >= 7)"
            )
        O_raw, log_bL, log_bR, local_slot, P_nuc_raw, h_nuc_raw, h_pool = base[:7]
        O = O_raw[:, self.cond] if O_raw.ndim == 3 else O_raw
        P_nuc = (
            (P_nuc_raw[:, self.cond] if P_nuc_raw.ndim == 3 else P_nuc_raw)
            if P_nuc_raw is not None
            else None
        )
        h_nuc = (
            (h_nuc_raw[:, self.cond] if h_nuc_raw.ndim == 3 else h_nuc_raw)
            if h_nuc_raw is not None
            else None
        )

        if "O" in heads:
            raw["O"] = O[:, sl].float()
        if "log_beta_L" in heads:
            raw["log_beta_L"] = log_bL[:, sl].float()
        if "log_beta_R" in heads:
            raw["log_beta_R"] = log_bR[:, sl].float()
        if self._has_bank:
            if "occ_dna_max" in heads:
                raw["occ_dna_max"] = local_slot[:, :, sl].float().max(dim=1).values
            if "occ_dna_sum" in heads:
                raw["occ_dna_sum"] = local_slot[:, :, sl].float().sum(dim=1)
            for h in heads:
                if h.startswith("occ_dna:"):
                    k = int(h.split(":", 1)[1])
                    raw[h] = local_slot[:, k, sl].float()

        drives: dict[str, torch.Tensor] = {}
        if need_physics:
            fc_kw: dict[str, Any] = {"c": self.cond, "return_tracks": True}
            if self._forward_cond_takes_compute_count:
                fc_kw["compute_count"] = need_count
            logits_2d, plc, tr = self.model.forward_cond(base, **fc_kw)
            if "log1p_count" in heads:
                raw["log1p_count"] = plc.float()
            for k in (
                "G", "G_local", "O", "P", "P_motif", "P_nuc", "u_P", "h_P",
                "E", "A", "lam_int", "log_beta_L", "log_beta_R", "log_phys_rate",
                "G_pil", "G_18", "G_55", "G_tether", "G_total", "G_eff", "G_reg_local", "p_plus_pil",
            ):
                if k in tr and tr[k] is not None:
                    val_f = tr[k].float()
                    if k in heads:
                        raw[k] = val_f
                    if k in ("G_local", "G_pil", "G_18", "G_55", "G_tether", "G_total", "G_eff"):
                        drives[k] = val_f
            if "h_nuc" in heads:
                hn = tr.get("h_nuc")
                if hn is not None:
                    raw["h_nuc"] = hn.float()
                elif h_nuc is not None:
                    raw["h_nuc"] = h_nuc[:, sl].float()
                else:
                    raw["h_nuc"] = torch.zeros_like(O[:, sl]).float()
            if ("u_P" in heads and "u_P" not in raw) or ("h_P" in heads and "h_P" not in raw):
                if self._has_bank:
                    if "u_P" in heads and "u_P" not in raw:
                        raw["u_P"] = torch.einsum(
                            "k,bkl->bl", self.model.bank.p(self.cond).float(), local_slot[:, :, sl].float()
                        )
                    if "h_P" in heads and "h_P" not in raw:
                        _, _, Pk = self.model.bank.fields(local_slot, O, c=self.cond)
                        raw["h_P"] = -torch.log1p(-Pk[:, :, sl].float().clamp(max=1.0 - 1e-5)).sum(dim=1)
                else:
                    _, _, u_p_full, h_p_full, _ = self.model.local_heads.fields(local_slot, O, c=self.cond)
                    if "u_P" in heads and "u_P" not in raw:
                        raw["u_P"] = u_p_full[:, sl].float()
                    if "h_P" in heads and "h_P" not in raw:
                        raw["h_P"] = h_p_full[:, sl].float()
            if self._has_pillar_strand:
                scales = self._extract_scale_dict_tracks(local_slot, sl)
                for k, v in scales.items():
                    drives.setdefault(k, v)
                    if k in heads and k not in raw:
                        raw[k] = v
            self._populate_tilde_heads(raw, heads, drives)
            if need_prob_marginals:
                phys = self.model.physics_c[self.cond]
                mkw: dict[str, Any] = {}
                if self._marginal_takes_log_r_sharp:
                    mkw["log_R_sharp"] = tr.get("log_R_sharp")
                if self._marginal_takes_log_w4:
                    mkw["log_w4"] = tr.get("log_w4")
                if self._marginal_takes_log_w4_pre:
                    mkw["log_w4_pre"] = tr.get("log_w4_pre")
                marg = phys.marginal_1d_probs(logits_2d, **mkw)
                p_left = marg[:, 0, :].float()
                p_right = marg[:, 1, :].float()
                if "prob_left" in heads:
                    raw["prob_left"] = p_left
                if "prob_right" in heads:
                    raw["prob_right"] = p_right
                if need_expected_cuts:
                    cnt = torch.expm1(plc.float()).clamp(min=0.0).unsqueeze(-1)
                    if "cuts_left" in heads:
                        raw["cuts_left"] = cnt * p_left
                    if "cuts_right" in heads:
                        raw["cuts_right"] = cnt * p_right
                    if "cuts_1d" in heads:
                        raw["cuts_1d"] = cnt * (p_left + p_right)
        else:
            if "log1p_count" in heads:
                raw["log1p_count"] = self._predict_linear_count(base)
            if "P_nuc" in heads:
                raw["P_nuc"] = (
                    P_nuc[:, sl] if P_nuc is not None else torch.zeros_like(O[:, sl])
                ).float()
            if "h_nuc" in heads:
                raw["h_nuc"] = (
                    h_nuc[:, sl] if h_nuc is not None else torch.zeros_like(O[:, sl])
                ).float()
            if self._has_pillar_strand:
                scales = self._extract_scale_dict_tracks(local_slot, sl)
                drives.update(scales)
                for k, v in scales.items():
                    if k in heads:
                        raw[k] = v
            if self._has_bank and "u_P" in heads:
                raw["u_P"] = torch.einsum(
                    "k,bkl->bl", self.model.bank.p(self.cond).float(), local_slot[:, :, sl].float()
                )
            need_fields = any(
                h in {"G", "G_local", "G_tilde", "P", "P_motif", "h_P"} for h in heads
            ) or (not self._has_bank and "u_P" in heads)
            if need_fields:
                if self._has_bank:
                    G_local, P_motif, Pk = self.model.bank.fields(local_slot, O, c=self.cond)
                    h_P = -torch.log1p(-Pk.float().clamp(max=1.0 - 1e-5)).sum(dim=1)
                else:
                    G_local, P_motif, u_P_dna, h_P, _ = self.model.local_heads.fields(
                        local_slot, O, c=self.cond
                    )
                    if "u_P" in heads:
                        raw["u_P"] = u_P_dna[:, sl].float()
                P_total = (1.0 - (1.0 - P_motif) * (1.0 - P_nuc)) if P_nuc is not None else P_motif
                G = O * G_local
                drives["G_local"] = G_local[:, sl].float()
                if "G" in heads:
                    raw["G"] = G[:, sl].float()
                if "G_local" in heads:
                    raw["G_local"] = drives["G_local"]
                if "P_motif" in heads:
                    raw["P_motif"] = P_motif[:, sl].float()
                if "P" in heads:
                    raw["P"] = P_total[:, sl].float()
                if "h_P" in heads:
                    raw["h_P"] = h_P[:, sl].float()
            self._populate_tilde_heads(raw, heads, drives)

        return {h: raw[h].detach().float() for h in heads}

    def _forward_windows_once(self, x_t: torch.Tensor, heads: Sequence[str]) -> dict[str, torch.Tensor]:
        self._check_bias_center_for_heads(heads)
        if not any(h in _CUTHEAD_BACKBONE_HEADS for h in heads):
            return self._forward_dna_only(x_t, heads)
        with torch.inference_mode(), self._autocast_ctx():
            base = self._compute_base_fields(x_t)
            return self._forward_from_base(x_t, base, heads)

    def _forward_windows_rc_native(
        self, x_t: torch.Tensor, heads: Sequence[str]
    ) -> dict[str, torch.Tensor]:
        """Exact CutHeadV4.predict_tracks(..., rc_average=True): symmetrize backbone O/P_nuc before physics."""
        need_expected_cuts = any(h in _CUTHEAD_EXPECTED_CUT_HEADS for h in heads)
        need_count = ("log1p_count" in heads) or need_expected_cuts
        with torch.inference_mode(), self._autocast_ctx():
            base_f, base_r_partial = self.model.base_fields_rc_avg(x_t)
            if self._fixed_bias_mean is not None:
                lbL, lbR = self._compute_mnase_bias(self._local_dna(x_t).float())
                base_f = self._replace_base_bias(base_f, lbL, lbR)
                base_r_partial = self._replace_base_bias(
                    base_r_partial, lbR.flip(dims=(-1,)), lbL.flip(dims=(-1,))
                )
            if need_expected_cuts:
                # Defer cuts_1d/cuts_left/cuts_right until after RC-averaging log1p_count
                # so they match CutHeadV4.predict_2d_vplot(..., rc_average=True) exactly.
                base_heads = list(
                    dict.fromkeys(
                        [h for h in heads if h not in _CUTHEAD_EXPECTED_CUT_HEADS]
                        + ["log1p_count"]
                        + (["prob_left"] if ("cuts_left" in heads or "cuts_1d" in heads) else [])
                        + (["prob_right"] if ("cuts_right" in heads or "cuts_1d" in heads) else [])
                    )
                )
            else:
                base_heads = list(heads)
            res = self._forward_from_base(x_t, base_f, base_heads)
            if need_count:
                if self._count_head_mode == "linear":
                    plc_r = self._predict_linear_count(base_r_partial)
                else:
                    x_rc_loc = self._local_dna(x_t.flip(dims=(1, 2)))
                    if self._has_bank:
                        slot_r = self.model.bank.occupancy_dna(x_rc_loc)
                    else:
                        slot_r = self.model.local_heads.dna_raw(x_rc_loc)
                    if dataclasses.is_dataclass(base_r_partial):
                        base_r = dataclasses.replace(base_r_partial, local_slot=slot_r)
                    else:
                        tmp = list(base_r_partial)
                        tmp[3] = slot_r
                        base_r = tuple(tmp)
                    _, plc_r, _ = self.model.forward_cond(base_r, c=self.cond, return_tracks=False)
                plc_avg = 0.5 * (res["log1p_count"] + plc_r.detach().float())
                res["log1p_count"] = plc_avg
                if need_expected_cuts:
                    cnt = torch.expm1(plc_avg).clamp(min=0.0).unsqueeze(-1)
                    if "cuts_left" in heads:
                        res["cuts_left"] = cnt * res["prob_left"]
                    if "cuts_right" in heads:
                        res["cuts_right"] = cnt * res["prob_right"]
                    if "cuts_1d" in heads:
                        res["cuts_1d"] = cnt * (res["prob_left"] + res["prob_right"])
        return {h: res[h] for h in heads}

    def predict_windows(
        self,
        x_np: np.ndarray | torch.Tensor,
        heads: Sequence[str],
        *,
        rc_average: bool = False,
    ) -> dict[str, Any]:
        for h in heads:
            _validate_cuthead_head(
                h,
                self._K,
                has_bank=self._has_bank,
                is_multiscale=self._is_multiscale,
                has_pillar_strand=self._has_pillar_strand,
            )
        self._check_bias_center_for_heads(heads)
        x_t, want_tensor = _as_device_float_tensor(x_np, self.device)
        need_backbone = any(h in _CUTHEAD_BACKBONE_HEADS for h in heads)
        has_native_rc = hasattr(self.model, "base_fields_rc_avg")

        if not rc_average:
            res = self._forward_windows_once(x_t, heads)
            self.n_forward_passes += 1
            self.n_windows_scored += len(x_t)
        elif has_native_rc:
            if not need_backbone:
                res = self._forward_dna_only(x_t, heads)
                self.n_forward_passes += 1
                self.n_windows_scored += len(x_t)
            else:
                res = self._forward_windows_rc_native(x_t, heads)
                self.n_forward_passes += 2
                self.n_windows_scored += len(x_t)
        else:
            needed = sorted(
                set(heads)
                | {self.rc_swap_pairs[h] for h in heads if h in self.rc_swap_pairs}
            )
            fwd = self._forward_windows_once(x_t, needed)
            x_rc = x_t.flip(dims=(1, 2))
            rev = self._forward_windows_once(x_rc, needed)
            self.n_forward_passes += 2
            self.n_windows_scored += len(x_t)
            res = self._combine_rc_dict(fwd, rev, heads)
            if "p_plus_pil" in heads:
                res["p_plus_pil"] = 0.5 * (fwd["p_plus_pil"] + (1.0 - rev["p_plus_pil"].flip(-1)))

        if want_tensor:
            return res
        return {h: t.detach().cpu().numpy() for h, t in res.items()}

# ---------------------------------------------------------------------------
# Cherimoya 0.2.x / 0.3.x runner
# ---------------------------------------------------------------------------

def _resolve_cherimoya_group_span(
    model: Any, track_idx: int, group_idx: int | None
) -> tuple[int, int, int]:
    """Map profile channel *track_idx* to ``(group_idx, group_start, group_end)``
    via ``model.signal_groups``.

    Cherimoya normalizes multi-channel (e.g. stranded ``[2]``) signal groups with
    one joint softmax across ``(group_width * out_length)`` so the group's channels
    sum to 1.0 in probability and ``expm1(count)`` in expected counts.
    """
    t = _require_nonneg_int(track_idx, "track_idx")
    sgs = getattr(model, "signal_groups", None)
    if not sgs:
        g = t if group_idx is None else _require_nonneg_int(group_idx, "group_idx")
        return g, t, t + 1
    if group_idx is not None:
        g = _require_nonneg_int(group_idx, "group_idx")
        if not (0 <= g < len(sgs)):
            raise ValueError(f"group_idx={g} out of range for model.signal_groups={list(sgs)}")
        start = sum(int(w) for w in sgs[:g])
        end = start + int(sgs[g])
        if not (start <= t < end):
            raise ValueError(
                f"track_idx={t} does not belong to group_idx={g} "
                f"(group channel span is [{start}, {end}) in signal_groups={list(sgs)})"
            )
        return g, start, end
    offset = 0
    for g_idx, width in enumerate(sgs):
        w = int(width)
        if offset <= t < offset + w:
            return g_idx, offset, offset + w
        offset += w
    raise ValueError(
        f"track_idx={t} out of range for model.signal_groups={list(sgs)}"
    )

def _validate_cherimoya_head(head: str) -> None:
    if not isinstance(head, str) or head not in _CHERIMOYA_HEADS:
        raise ValueError(
            f"Unknown Cherimoya head {head!r}. Supported: {sorted(_CHERIMOYA_HEADS)}"
        )

def _load_cherimoya_checkpoint(
    path: str,
    *,
    device_str: str,
    allow_unsafe_pickle: bool = False,
) -> nn.Module:
    """Safely load a Cherimoya checkpoint using ``weights_only=True`` first.

    Modern Cherimoya checkpoints (``{'config': ..., 'state_dict': ...}``) are
    loaded in a single ``weights_only=True`` read without arbitrary pickle code
    execution. Legacy full-module pickled checkpoints require explicit
    ``allow_unsafe_pickle=True``.
    """
    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
    except (pickle.UnpicklingError, RuntimeError) as exc:
        if not allow_unsafe_pickle:
            raise ValueError(
                f"Checkpoint {path!r} could not be loaded with weights_only=True "
                "(it may be a legacy pickled nn.Module checkpoint or an untrusted file). "
                "If you trust this checkpoint file, pass allow_unsafe_pickle=True."
            ) from exc
        loaded = torch.load(path, map_location="cpu", weights_only=False)
        if isinstance(loaded, nn.Module):
            return loaded.to(device_str)
        if isinstance(loaded, dict) and "config" in loaded and "state_dict" in loaded:
            payload = loaded
        else:
            raise ValueError(f"Unrecognized Cherimoya checkpoint format in {path!r}") from exc

    if isinstance(payload, dict) and "config" in payload and "state_dict" in payload:
        from cherimoya import Cherimoya

        init_sig = inspect.signature(Cherimoya.__init__)
        cfg = dict(payload["config"])
        if "compile" in init_sig.parameters:
            cfg["compile"] = False
        model = Cherimoya(**cfg)
        model.load_state_dict(payload["state_dict"])
        return model.to(device_str)

    raise ValueError(f"Unrecognized Cherimoya checkpoint format in {path!r}")

class CherimoyaRunner(ModelRunner):
    """Adapter for standard 1D Cherimoya checkpoints (`.torch` files).

    Exposes heads:
    - ``"count"``: scalar predicted log-count per window (shape ``(B,)``)
    - ``"profile"``: raw 1 bp profile logits (shape ``(B, out_window)``)
    - ``"profile_prob"``: softmax probabilities over ``out_window`` (joint across group)
    - ``"profile_counts"``: ``profile_prob * expm1(count)`` (predicted 1 bp counts)
    """

    _accepts_device_tensor = True

    def __init__(
        self,
        model_or_path: Any,
        *,
        in_window: int = 2114,
        out_window: int = 1000,
        track_idx: int = 0,
        group_idx: int | None = None,
        device: str | torch.device = "cuda",
        amp_dtype: str | torch.dtype | None = None,
        allow_unsafe_pickle: bool = False,
        **source_opts: Any,
    ) -> None:
        ckpt_path: str | None = None
        if isinstance(model_or_path, (str, os.PathLike)):
            ckpt_path = str(model_or_path)
            dev_str = str(device)
            if dev_str.startswith("cuda") and not torch.cuda.is_available():
                dev_str = "cpu"
            model = _load_cherimoya_checkpoint(
                ckpt_path,
                device_str=dev_str,
                allow_unsafe_pickle=allow_unsafe_pickle,
            )
        else:
            model = model_or_path
        super().__init__(
            in_window=in_window,
            out_window=out_window,
            out_bin_size=1,
            device=device,
            amp_dtype=amp_dtype,
            **source_opts,
        )
        self.checkpoint_path = ckpt_path
        self._checkpoint_id = _file_identity(ckpt_path)
        self.model = model.to(self.device)
        self.model.eval()
        self.pad_batch = self.device.type == "cuda"
        self.track_idx = _require_nonneg_int(track_idx, "track_idx")
        self.group_idx, self._group_start, self._group_end = _resolve_cherimoya_group_span(
            self.model, self.track_idx, group_idx
        )
        # Mirror cherimoya.io.channel_permutation_from_groups: within each signal group,
        # RC reverses channel order (singleton stays fixed; stranded (+, -) swaps to (-, +)).
        self._rc_partner_track_idx = self._group_start + self._group_end - 1 - self.track_idx

    def _cache_key_extra(self) -> tuple | None:
        return (self.track_idx, self.group_idx)

    def _with_channel(self, track_idx: int, group_idx: int | None) -> CherimoyaRunner:
        """Create a lightweight weight-sharing view selecting *(track_idx, group_idx)*."""
        g, g_start, g_end = _resolve_cherimoya_group_span(self.model, track_idx, group_idx)
        view = object.__new__(CherimoyaRunner)
        ModelRunner.__init__(
            view,
            in_window=self.in_window,
            out_window=self.out_window,
            out_bin_size=self.out_bin_size,
            in_bin_size=self.in_bin_size,
            device=self.device,
            amp_dtype=self.amp_dtype,
            rc_swap_pairs=self.rc_swap_pairs,
            rc_average=self.rc_average,
            batch_size=self.batch_size,
            stride=self.stride,
        )
        view.checkpoint_path = self.checkpoint_path
        view._checkpoint_id = self._checkpoint_id
        view._cache_key = self._cache_key
        view._cache_off = self._cache_off
        view.model = self.model
        view.pad_batch = self.pad_batch
        view.track_idx = int(track_idx)
        view.group_idx = g
        view._group_start = g_start
        view._group_end = g_end
        view._rc_partner_track_idx = g_start + g_end - 1 - int(track_idx)
        return view

    def _run_once(
        self,
        x_t: torch.Tensor,
        heads: Sequence[str],
        *,
        is_rc: bool = False,
    ) -> dict[str, torch.Tensor]:
        for h in heads:
            _validate_cherimoya_head(h)
        sel_track = self._rc_partner_track_idx if is_rc else self.track_idx
        with torch.inference_mode(), self._autocast_ctx():
            y_prof_all, y_cnt = self.model(x_t)
            y_prof_all = y_prof_all.float()
            y_cnt = y_cnt.float()
            if y_prof_all.ndim == 3:
                y_prof = y_prof_all[:, sel_track, :]
            else:
                y_prof = y_prof_all
            if y_cnt.ndim == 2:
                y_cnt = y_cnt[:, self.group_idx]
            out: dict[str, torch.Tensor] = {}
            if "count" in heads:
                out["count"] = y_cnt
            if "profile" in heads:
                out["profile"] = y_prof
            if "profile_prob" in heads or "profile_counts" in heads:
                g_start, g_end = self._group_start, self._group_end
                if y_prof_all.ndim == 3 and (g_end - g_start) > 1 and g_end <= y_prof_all.shape[1]:
                    # Joint softmax over all channels × positions in the signal group
                    # (matches cherimoya's _mixture_loss / ExpectedCountsWrapper).
                    grp = y_prof_all[:, g_start:g_end, :]
                    b_sz, g_w, seq_l = grp.shape
                    grp_prob = F.softmax(grp.reshape(b_sz, g_w * seq_l), dim=-1).reshape(b_sz, g_w, seq_l)
                    prob = grp_prob[:, sel_track - g_start, :]
                else:
                    prob = F.softmax(y_prof, dim=-1)
                if "profile_prob" in heads:
                    out["profile_prob"] = prob
                if "profile_counts" in heads:
                    out["profile_counts"] = prob * torch.expm1(y_cnt).clamp(min=0.0).unsqueeze(-1)
        return {h: out[h].detach().float() for h in heads}

    def predict_windows(
        self,
        x_np: np.ndarray | torch.Tensor,
        heads: Sequence[str],
        *,
        rc_average: bool = False,
    ) -> dict[str, Any]:
        for h in heads:
            _validate_cherimoya_head(h)
        x_t, want_tensor = _as_device_float_tensor(x_np, self.device)
        fwd = self._run_once(x_t, heads, is_rc=False)
        self.n_forward_passes += 1
        self.n_windows_scored += len(x_t)
        if not rc_average:
            res = fwd
        else:
            x_rc = x_t.flip(dims=(1, 2))
            rev = self._run_once(x_rc, heads, is_rc=True)
            self.n_forward_passes += 1
            res = self._combine_rc_dict(fwd, rev, heads)
        if want_tensor:
            return res
        return {h: t.detach().cpu().numpy() for h, t in res.items()}

# ---------------------------------------------------------------------------
# Public registration functions
# ---------------------------------------------------------------------------

_TRACK_REDUCES = frozenset({"avg", "mean", "sum", "max", "min", "first", "last", "stddev", "std"})


def _reduce_1d(vals: np.ndarray, func: str) -> float:
    arr = np.asarray(vals, dtype=np.float64)
    fin = arr[~np.isnan(arr)]
    if fin.size == 0:
        return float("nan")
    if func in ("avg", "mean"):
        return float(np.mean(fin))
    if func == "sum":
        return float(np.sum(fin))
    if func == "max":
        return float(np.max(fin))
    if func == "min":
        return float(np.min(fin))
    if func == "first":
        return float(fin[0])
    if func == "last":
        return float(fin[-1])
    if func in ("stddev", "std"):
        return float(np.std(fin, ddof=1)) if fin.size > 1 else float("nan")
    raise ValueError(f"Unsupported track-input reduce={func!r}; supported: {sorted(_TRACK_REDUCES)}")


class _WindowFunction:
    """A pymisha function source for multi-track input models (``input_type='tracks'``).

    Evaluates ``head`` of ``runner`` on the window of ``runner.in_window_bp`` bp centred on
    each interval's midpoint (``(start + end) // 2``). Supports both scalar ``(B,)`` heads and
    1D spatial ``(B, out_window)`` heads (slicing the output bins overlapping the query
    interval and reducing with ``reduce``). Windows past a chromosome end are padded with
    ``fill_nan``.
    """

    def __init__(
        self,
        runner: ModelRunner,
        head: str,
        tracks: Sequence[str],
        fill_nan: float = 0.0,
        reduce: str = "avg",
    ) -> None:
        if reduce not in _TRACK_REDUCES:
            raise ValueError(
                f"Unsupported reduce={reduce!r} for input_type='tracks'; "
                f"supported: {sorted(_TRACK_REDUCES)}"
            )
        self.runner = runner
        self.head = head
        self.tracks = list(tracks)
        self.fill_nan = float(fill_nan)
        self.reduce = reduce

    def __call__(self, intervals: Any) -> np.ndarray:
        import pymisha as pm

        r = self.runner
        n = len(intervals)
        if n == 0:
            return np.empty(0, dtype=np.float64)
        chroms = intervals["chrom"].astype(str).to_numpy(dtype=object)
        s = intervals["start"].to_numpy(dtype=np.int64)
        e = intervals["end"].to_numpy(dtype=np.int64)
        valid = e > s
        out = np.full(n, np.nan, dtype=np.float64)
        if not np.any(valid):
            return out

        v_idx = np.flatnonzero(valid)
        chroms_v = chroms[v_idx]
        s_v = s[v_idx]
        e_v = e[v_idx]
        centers_v = (s_v + e_v) // 2
        win_starts_v = centers_v - r.in_window_bp // 2
        sizes = get_chrom_sizes(pm)
        out_bin = r.out_bin_size
        out_win = r.out_window
        left_out = (out_win // 2) * out_bin

        for lo in range(0, len(v_idx), r.batch_size):
            hi = min(lo + r.batch_size, len(v_idx))
            x = extract_track_windows_tensor(
                pm,
                self.tracks,
                chroms_v[lo:hi],
                win_starts_v[lo:hi],
                r.in_window_bp,
                binsize=r.in_bin_size,
                fill_nan=self.fill_nan,
                chrom_sizes=sizes,
            )
            raw_v = r.predict_padded(x, [self.head], rc_average=False)[self.head]
            v = raw_v.detach().cpu().numpy() if isinstance(raw_v, torch.Tensor) else np.asarray(raw_v)
            if v.ndim == 1:
                out[v_idx[lo:hi]] = v
            elif v.ndim == 2:
                if v.shape[1] != out_win:
                    raise ValueError(
                        f"Head {self.head!r} returned shape {v.shape}; expected ({hi - lo}, {out_win})"
                    )
                c_b = centers_v[lo:hi]
                s_b = s_v[lo:hi]
                e_b = e_v[lo:hi]
                out_starts = c_b - left_out
                for i in range(hi - lo):
                    rel_s = int((s_b[i] - out_starts[i]) // out_bin)
                    rel_e = int((e_b[i] - out_starts[i] + out_bin - 1) // out_bin)
                    rel_s = max(0, min(out_win, rel_s))
                    rel_e = max(0, min(out_win, rel_e))
                    if rel_e <= rel_s:
                        c_bin = min(max(int((c_b[i] - out_starts[i]) // out_bin), 0), out_win - 1)
                        sl_vals = v[i, c_bin : c_bin + 1]
                    else:
                        sl_vals = v[i, rel_s:rel_e]
                    out[v_idx[lo + i]] = _reduce_1d(sl_vals, self.reduce)
            else:
                raise ValueError(
                    f"Head {self.head!r} gives {v.ndim - 1}-D output per window; expected 0-D or 1-D"
                )
        return out


def _probe_head(
    runner: ModelRunner,
    head: str,
    n_channels: int,
    *,
    check_out_window: bool = False,
) -> int:
    """Output dimensions per window of ``head`` (0: one value, 1: a profile).

    Built-in ``CutHeadV4Runner`` and ``CherimoyaRunner`` are classified statically with
    zero GPU forward passes. Generic / custom runners are probed once with an all-zero
    window (without affecting ``n_forward_passes`` / ``n_windows_scored``) and cached in
    ``runner._head_dims``. Raises ``ValueError`` for unknown heads or mismatched shapes.
    """
    if isinstance(runner, CutHeadV4Runner):
        _validate_cuthead_head(
            head,
            runner._K,
            has_bank=runner._has_bank,
            is_multiscale=runner._is_multiscale,
            has_pillar_strand=runner._has_pillar_strand,
        )
        runner._check_bias_center_for_heads([head])
        return 0 if head in _CUTHEAD_SCALAR_HEADS else 1
    if isinstance(runner, CherimoyaRunner):
        _validate_cherimoya_head(head)
        return 0 if head == "count" else 1
    from .alphagenome import AlphaGenomeRunner
    if isinstance(runner, AlphaGenomeRunner):
        runner.validate_head(head)
        return 1

    cached = runner._head_dims.get(head)
    if cached is not None:
        return cached

    saved_passes = runner.n_forward_passes
    saved_windows = runner.n_windows_scored
    x = np.zeros((1, n_channels, runner.in_window), dtype=np.float32)
    try:
        out = runner.predict_windows(x, [head])
    except KeyError as exc:
        raise ValueError(str(exc.args[0]) if exc.args else str(exc)) from None
    finally:
        runner.n_forward_passes = saved_passes
        runner.n_windows_scored = saved_windows

    val = out[head]
    shape = tuple(val.shape) if isinstance(val, torch.Tensor) else np.asarray(val).shape
    if len(shape) == 1 and shape[0] == 1:
        dim = 0
    elif len(shape) == 2 and shape[0] == 1:
        if check_out_window and shape[1] != runner.out_window:
            raise ValueError(
                f"Head {head!r} returned shape {shape} for 1 window; "
                f"expected (1, {runner.out_window}) to match out_window={runner.out_window}"
            )
        dim = 1
    else:
        raise ValueError(
            f"Head {head!r} returned shape {shape} for 1 window; "
            f"expected (1,) or (1, {runner.out_window})"
        )
    runner._head_dims[head] = dim
    return dim


def _func_of(reduce: str) -> str:
    """pymisha ``func`` for a ``reduce`` name (``mean`` is pymisha's ``avg``)."""
    if not isinstance(reduce, str):
        raise ValueError(
            f"reduce must be a pymisha virtual track function name (e.g. 'mean', 'sum', 'max'), "
            f"got {reduce!r}"
        )
    return "avg" if reduce.lower() == "mean" else reduce.lower()


def _set_source_opt(runner: ModelRunner, name: str, value: Any) -> None:
    """Set ``rc_average`` / ``batch_size`` on a runner. Once the runner has virtual tracks a
    different value is refused: the option belongs to the runner, shared by its tracks."""
    if value is None:
        return
    if name == "batch_size":
        value = _require_pos_int(value, "batch_size")
    else:
        value = bool(value)
    if getattr(runner, "_has_vtracks", False) and getattr(runner, name) != value:
        raise ValueError(
            f"{name}={value!r} conflicts with the reused runner's {name}={getattr(runner, name)!r}; "
            "it applies to every virtual track of the runner"
        )
    setattr(runner, name, value)


def gvtrack_create_model(
    vtrack_name: str,
    model: ModelRunner | nn.Module | Callable[[torch.Tensor], Any],
    *,
    input_type: str = "seq",
    tracks: Sequence[str] | None = None,
    track_binsize: int | None = None,
    fill_nan: float = 0.0,
    window: int | None = None,
    out_window: int | None = None,
    out_bin_size: int | None = None,
    head: str = "default",
    output_transform: Callable[[Any], Any] | None = None,
    reduce: str = "mean",
    rc_average: bool | None = None,
    device: str | torch.device = "cuda",
    amp_dtype: str | torch.dtype | None = None,
    batch_size: int | None = None,
    stride: int | None = None,
    sshift: int = 0,
    eshift: int = 0,
    edits: pd.DataFrame | None = None,
    anchor: str | None = "center",
) -> ModelRunner:
    """Register a head of a PyTorch CNN, a callable or a ``ModelRunner`` as a pymisha
    virtual track, and return the runner (pass it again to register more heads; heads of
    one runner share its forward passes).

    Every sequence-input head (``input_type='seq'``) — both 1D profiles and scalar
    one-value-per-window heads — is registered as a native pymisha model source:
    ``pm.gvtrack_create(vtrack_name, runner, head=head, func=reduce, stride=stride)``.
    Scalar heads are broadcast across the runner's ``out_window`` bins inside ``score()``,
    so profile and scalar heads share one GPU forward pass, pymisha's session cache
    (``cache_key``), ``edits=`` sequence knockouts, and ``pm.gextract_variants``.

    Multi-track input models (``input_type='tracks'``) are registered as pymisha function
    sources (:class:`_WindowFunction`) supporting both scalar ``(B,)`` and 1D spatial
    ``(B, out_window)`` outputs.

    ``reduce`` is the pymisha virtual track function (``mean`` = ``avg``); ``reduce='sum'``
    is rejected on scalar heads. ``rc_average`` and ``batch_size`` belong to the runner
    (defaults False and 128). ``edits`` / ``anchor`` apply to sequence-input heads only.
    """
    import pymisha as pm

    if input_type not in ("seq", "tracks"):
        raise ValueError(f"input_type must be 'seq' or 'tracks', got {input_type!r}")
    if not isinstance(vtrack_name, str) or not _VTRACK_NAME_RE.match(vtrack_name):
        raise ValueError(
            f"Invalid virtual track name {vtrack_name!r}: must start with a letter "
            "and contain only letters, digits, underscores, and dots"
        )
    if not isinstance(head, str) or not head:
        raise ValueError(f"head must be a non-empty string, got {head!r}")
    func = _func_of(reduce)

    reused = isinstance(model, ModelRunner)
    if reused:
        runner = model
        if output_transform is not None:
            raise ValueError(
                "output_transform cannot be passed when reusing an existing ModelRunner"
            )
        if out_window is not None and _require_pos_int(out_window, "out_window") != runner.out_window:
            raise ValueError(
                f"out_window={out_window} conflicts with reused runner.out_window={runner.out_window}"
            )
        if out_bin_size is not None and _require_pos_int(out_bin_size, "out_bin_size") != runner.out_bin_size:
            raise ValueError(
                f"out_bin_size={out_bin_size} conflicts with reused runner.out_bin_size={runner.out_bin_size}"
            )
        if input_type == "tracks":
            if track_binsize is not None and _require_pos_int(track_binsize, "track_binsize") != runner.in_bin_size:
                raise ValueError(
                    f"track_binsize={track_binsize} conflicts with reused runner.in_bin_size={runner.in_bin_size}"
                )
        elif runner.in_bin_size != 1:
            raise ValueError(
                f"Cannot reuse a track-input runner (in_bin_size={runner.in_bin_size}) "
                "with input_type='seq'"
            )
        if window is not None and _require_pos_int(window, "window") != runner.in_window_bp:
            raise ValueError(
                f"window={window} bp conflicts with reused runner genomic window "
                f"({runner.in_window_bp} bp = {runner.in_window} x {runner.in_bin_size} bp)"
            )
    else:
        if window is None:
            raise ValueError("window (in bp) must be specified when passing a raw nn.Module / callable")
        w_bp = _require_pos_int(window, "window")
        if input_type == "tracks":
            tb = _require_pos_int(track_binsize, "track_binsize")
            if w_bp % tb != 0:
                raise ValueError(
                    f"Track-input window ({w_bp}) must be divisible by track_binsize ({tb})"
                )
            in_len, in_bin = w_bp // tb, tb
            out_bin = tb if out_bin_size is None else _require_pos_int(out_bin_size, "out_bin_size")
        else:
            in_len, in_bin = w_bp, 1
            out_bin = 1 if out_bin_size is None else _require_pos_int(out_bin_size, "out_bin_size")
        runner = GenericPyTorchRunner(
            model,
            in_window=in_len,
            out_window=in_len if out_window is None else _require_pos_int(out_window, "out_window"),
            out_bin_size=out_bin,
            in_bin_size=in_bin,
            output_transform=output_transform,
            device=device,
            amp_dtype=amp_dtype,
        )
    _set_source_opt(runner, "rc_average", rc_average)
    _set_source_opt(runner, "batch_size", batch_size)

    if input_type == "tracks":
        if not tracks or not all(isinstance(t, str) and t for t in tracks):
            raise ValueError("tracks must be a non-empty list of track names when input_type='tracks'")
        if runner.rc_average:
            raise ValueError("rc_average=True is only valid for input_type='seq'")
        if edits is not None:
            raise ValueError("edits apply to sequence input, not to input_type='tracks'")
        if func not in _TRACK_REDUCES:
            raise ValueError(
                f"Unsupported reduce={reduce!r} for input_type='tracks'; "
                f"supported: {sorted(_TRACK_REDUCES)}"
            )
        head_dim = _probe_head(runner, head, len(tracks), check_out_window=True)
        if head_dim == 0 and func == "sum":
            raise ValueError(
                f"reduce={reduce!r} cannot be used on one-value-per-window head {head!r}; use 'mean'/'avg'"
            )
        pm.gvtrack_create(
            vtrack_name,
            _WindowFunction(runner, head, tracks, fill_nan, reduce=func),
            sshift=sshift,
            eshift=eshift,
        )
        runner._has_vtracks = True
        return runner

    head_dim = _probe_head(runner, head, 4, check_out_window=True)
    if head_dim == 0 and func == "sum":
        raise ValueError(
            f"reduce={reduce!r} cannot be used on one-value-per-window head {head!r}; use 'mean'/'avg'"
        )

    added = head not in runner.track_names
    if added:
        runner.track_names.append(head)
    try:
        kw = {} if edits is None else {"edits": edits, "anchor": anchor}
        pm.gvtrack_create(vtrack_name, runner, func=func, sshift=sshift, eshift=eshift, head=head, stride=stride, **kw)
    except BaseException:
        if added:
            runner.track_names.remove(head)
        raise
    runner._has_vtracks = True
    return runner


def _register_heads(
    runner: ModelRunner,
    prefix: str,
    heads: str | Sequence[str],
    reduce_of: Callable[[str], str],
    **kwargs: Any,
) -> list[str]:
    """Register each head as ``<prefix>_<head>`` (``prefix`` alone for a single head given as a
    string); on failure removes the virtual tracks this call created."""
    import pymisha as pm

    single = isinstance(heads, str)
    head_list = [heads] if single else list(heads)
    if not head_list:
        raise ValueError("heads must be non-empty")
    done: list[str] = []
    try:
        for h in head_list:
            name = prefix if single else f"{prefix}_{h.replace(':', '_')}"
            gvtrack_create_model(name, runner, head=h, reduce=reduce_of(h), **kwargs)
            done.append(name)
    except BaseException:
        for name in done:
            pm.gvtrack_rm(name)
        raise
    return done


def gvtrack_create_cuthead(
    prefix: str,
    model_or_path: Any,
    *,
    heads: str | Sequence[str] = ("log1p_count", "G", "P_motif", "O", "A"),
    cond: int | str = _UNSET,
    bias_center: str | float | None = _UNSET,
    reduce: str | dict[str, str] = "mean",
    rc_average: bool | None = None,
    device: str | torch.device = "cuda",
    amp_dtype: str | torch.dtype | None = None,
    batch_size: int | None = None,
    stride: int | None = None,
    sshift: int = 0,
    eshift: int = 0,
    edits: pd.DataFrame | None = None,
    anchor: str | None = "center",
    cuthead_pkg_dir: str | None = None,
) -> tuple[CutHeadV4Runner, list[str]]:
    """Register one or more biophysical ``CutHeadV4`` virtual tracks sharing one runner.

    Both profile heads and scalar heads (``log1p_count``, ``log_phys_rate``) are native
    pymisha model source heads sharing forward passes, ``stride``, ``cache_key``,
    ``edits=``, and ``pm.gextract_variants``.
    """
    if isinstance(model_or_path, CutHeadV4Runner):
        if bias_center is not _UNSET and bias_center is not None:
            raise ValueError(
                "bias_center cannot be passed to gvtrack_create_cuthead() when passing an "
                "already-constructed CutHeadV4Runner; set bias_center on CutHeadV4Runner(...) instead."
            )
        base_runner = model_or_path
        if cond is _UNSET:
            runner = base_runner
        else:
            req_cond = _resolve_cuthead_cond(base_runner.model, cond)
            runner = base_runner if req_cond == base_runner.cond else base_runner._with_cond(req_cond)
    else:
        runner = CutHeadV4Runner(
            model_or_path,
            cond=0 if cond is _UNSET else cond,
            bias_center=None if bias_center is _UNSET else bias_center,
            device=device,
            amp_dtype=amp_dtype,
            cuthead_pkg_dir=cuthead_pkg_dir,
        )

    head_list = [heads] if isinstance(heads, str) else list(heads)
    for h in head_list:
        _validate_cuthead_head(
            h,
            runner._K,
            has_bank=runner._has_bank,
            is_multiscale=runner._is_multiscale,
            has_pillar_strand=runner._has_pillar_strand,
        )
    runner._check_bias_center_for_heads(head_list)

    def reduce_of(h: str) -> str:
        if h in _CUTHEAD_SCALAR_HEADS:
            return "mean"   # one value per window, broadcast across out_window bins
        return reduce.get(h, "mean") if isinstance(reduce, dict) else reduce

    names = _register_heads(
        runner, prefix, heads, reduce_of, rc_average=rc_average, batch_size=batch_size,
        stride=stride, sshift=sshift, eshift=eshift, edits=edits, anchor=anchor,
    )
    return runner, names


def gvtrack_create_cuthead_models(
    models: Mapping[str, Any] | str | os.PathLike[str],
    *,
    names: Sequence[str] | Mapping[str, str] | None = None,
    heads: str | Sequence[str] = ("log1p_count", "G", "P_motif", "O", "A"),
    cond: int | str | Mapping[str, int | str] = _UNSET,
    bias_center: str | float | None | Mapping[str, str | float | None] = _UNSET,
    reduce: str | dict[str, str] = "mean",
    rc_average: bool | None = None,
    device: str | torch.device = "cuda",
    amp_dtype: str | torch.dtype | None = None,
    batch_size: int | None = None,
    stride: int | None = None,
    sshift: int = 0,
    eshift: int = 0,
    edits: pd.DataFrame | None = None,
    anchor: str | None = "center",
    cuthead_pkg_dir: str | None = None,
) -> tuple[dict[str, CutHeadV4Runner], dict[str, list[str]]]:
    """Register multiple ``CutHeadV4`` checkpoints / models in one atomic call.

    Parameters
    ----------
    models : Mapping[str, Any] | path-like
        Either a mapping ``{prefix: ckpt_or_run_dir_or_model_or_runner}``, or a parent run
        directory scanned via :func:`discover_cuthead_runs` (e.g. a multi-construct ladder
        directory containing ``<run>/model/<run>.best.pt`` subdirectories).
    names : Sequence[str] | Mapping[str, str] | None, default None
        Optional subset selector (list of keys from *models* / discovered runs) or rename
        mapping ``{source_key: vtrack_prefix}``.
    heads, cond, bias_center, ... :
        Forwarded to :func:`gvtrack_create_cuthead` for each model. ``cond`` and
        ``bias_center`` may also be mappings keyed by model prefix.

    Returns
    -------
    runners : dict[str, CutHeadV4Runner]
        Mapping ``{prefix: runner}`` in registration order.
    vtracks : dict[str, list[str]]
        Mapping ``{prefix: [vtrack_names...]}`` in registration order.

    If registration fails for any model, all virtual tracks created earlier in this call
    are removed automatically via ``pm.gvtrack_rm``.
    """
    import pymisha as pm

    if isinstance(models, (str, os.PathLike)):
        source: Mapping[str, Any] = discover_cuthead_runs(models)
    elif isinstance(models, Mapping):
        source = models
    else:
        raise TypeError(
            f"models must be a Mapping[prefix, model_or_path] or a run-root directory path, "
            f"got {type(models).__name__}"
        )

    if names is None:
        spec: dict[str, Any] = dict(source)
    elif isinstance(names, Mapping):
        spec = {}
        for src_key, dst_prefix in names.items():
            if src_key not in source:
                raise ValueError(
                    f"Requested model {src_key!r} not found in available models {sorted(source.keys())}"
                )
            if dst_prefix in spec:
                raise ValueError(f"Duplicate target prefix {dst_prefix!r} in names mapping")
            spec[str(dst_prefix)] = source[src_key]
    elif isinstance(names, (str, bytes)):
        raise TypeError("names must be a sequence of model keys or a {source_key: prefix} mapping, not str")
    else:
        spec = {}
        for src_key in names:
            if src_key not in source:
                raise ValueError(
                    f"Requested model {src_key!r} not found in available models {sorted(source.keys())}"
                )
            if src_key in spec:
                raise ValueError(f"Duplicate model key {src_key!r} in names")
            spec[str(src_key)] = source[src_key]

    if not spec:
        raise ValueError("models must be non-empty")

    single = isinstance(heads, str)
    head_list = [heads] if single else list(heads)
    if not head_list:
        raise ValueError("heads must be non-empty")

    seen_vts: set[str] = set()
    for prefix in spec:
        if not isinstance(prefix, str) or not _VTRACK_NAME_RE.match(prefix):
            raise ValueError(
                f"Invalid virtual track prefix {prefix!r}: must start with a letter "
                "and contain only letters, digits, underscores, and dots"
            )
        for h in head_list:
            if not isinstance(h, str) or not h:
                raise ValueError(f"CutHeadV4 head must be a non-empty string, got {h!r}")
            vt_name = prefix if single else f"{prefix}_{h.replace(':', '_')}"
            if vt_name in seen_vts:
                raise ValueError(f"Duplicate virtual track name {vt_name!r} in gvtrack_create_cuthead_models()")
            seen_vts.add(vt_name)

    runners: dict[str, CutHeadV4Runner] = {}
    vtracks: dict[str, list[str]] = {}
    created: list[str] = []
    try:
        for prefix, model_or_path in spec.items():
            c_i = cond.get(prefix, _UNSET) if isinstance(cond, Mapping) else cond
            bc_i = bias_center.get(prefix, _UNSET) if isinstance(bias_center, Mapping) else bias_center
            runner, vt_names = gvtrack_create_cuthead(
                prefix,
                model_or_path,
                heads=heads,
                cond=c_i,
                bias_center=bc_i,
                reduce=reduce,
                rc_average=rc_average,
                device=device,
                amp_dtype=amp_dtype,
                batch_size=batch_size,
                stride=stride,
                sshift=sshift,
                eshift=eshift,
                edits=edits,
                anchor=anchor,
                cuthead_pkg_dir=cuthead_pkg_dir,
            )
            runners[prefix] = runner
            vtracks[prefix] = vt_names
            created.extend(vt_names)
    except BaseException:
        for vt in created:
            try:
                pm.gvtrack_rm(vt)
            except Exception:
                pass
        raise
    return runners, vtracks


def gvtrack_create_cherimoya(
    prefix: str,
    model_or_path: Any,
    *,
    heads: str | Sequence[str] = ("count", "profile_counts"),
    in_window: int = _UNSET,
    out_window: int = _UNSET,
    track_idx: int = _UNSET,
    group_idx: int | None = _UNSET,
    reduce: str | dict[str, str] = "sum",
    rc_average: bool | None = None,
    device: str | torch.device = "cuda",
    amp_dtype: str | torch.dtype | None = None,
    batch_size: int | None = None,
    stride: int | None = None,
    sshift: int = 0,
    eshift: int = 0,
    edits: pd.DataFrame | None = None,
    anchor: str | None = "center",
    allow_unsafe_pickle: bool = False,
) -> tuple[CherimoyaRunner, list[str]]:
    """Register Cherimoya 1D model virtual tracks sharing one runner.

    Both profile heads and ``count`` are native pymisha model source heads sharing
    forward passes, ``stride``, ``cache_key``, ``edits=``, and ``pm.gextract_variants``.
    """
    if isinstance(model_or_path, CherimoyaRunner):
        base_runner = model_or_path
        if in_window is not _UNSET and _require_pos_int(in_window, "in_window") != base_runner.in_window:
            raise ValueError(
                f"in_window={in_window} conflicts with reused CherimoyaRunner.in_window={base_runner.in_window}"
            )
        if out_window is not _UNSET and _require_pos_int(out_window, "out_window") != base_runner.out_window:
            raise ValueError(
                f"out_window={out_window} conflicts with reused CherimoyaRunner.out_window={base_runner.out_window}"
            )
        if track_idx is _UNSET and group_idx is _UNSET:
            runner = base_runner
        else:
            req_t = base_runner.track_idx if track_idx is _UNSET else _require_nonneg_int(track_idx, "track_idx")
            req_g = None if group_idx is _UNSET else (
                None if group_idx is None else _require_nonneg_int(group_idx, "group_idx")
            )
            resolved_g, _, _ = _resolve_cherimoya_group_span(base_runner.model, req_t, req_g)
            if req_t == base_runner.track_idx and resolved_g == base_runner.group_idx:
                runner = base_runner
            else:
                runner = base_runner._with_channel(req_t, req_g)
    else:
        runner = CherimoyaRunner(
            model_or_path,
            in_window=2114 if in_window is _UNSET else _require_pos_int(in_window, "in_window"),
            out_window=1000 if out_window is _UNSET else _require_pos_int(out_window, "out_window"),
            track_idx=0 if track_idx is _UNSET else _require_nonneg_int(track_idx, "track_idx"),
            group_idx=None if group_idx is _UNSET else group_idx,
            device=device,
            amp_dtype=amp_dtype,
            allow_unsafe_pickle=allow_unsafe_pickle,
        )

    for h in [heads] if isinstance(heads, str) else list(heads):
        _validate_cherimoya_head(h)

    def reduce_of(h: str) -> str:
        if h == "count":
            return "mean"   # one value per window, broadcast across out_window bins
        return reduce.get(h, "sum") if isinstance(reduce, dict) else reduce

    names = _register_heads(
        runner, prefix, heads, reduce_of, rc_average=rc_average, batch_size=batch_size,
        stride=stride, sshift=sshift, eshift=eshift, edits=edits, anchor=anchor,
    )
    return runner, names
