"""End-to-end GPU verification & benchmark of pymisha_nn 0.4.0 on real mammalian models.

Strictly READ-ONLY on ~/mm10 (never writes tracks or intervals to ~/mm10).

Models tested:
1. CutHeadV4.3 single-TF biophysical CNN:
   KLF5FULL_v4_3_K64_s0/best.pt
2. CutHeadV4.4 (coop=True) & CutHeadV4.2 (nuc=True):
   KLF5FULL_v4_4_coop_s0/KLF5FULL_v4_4_coop.best.pt & KLF5FULL_v4_2_K64_nuc_s0/best.pt
3. Cherimoya 0.3.1 1D CNN:
   KLF5FULL_pooled.torch
4. Optional CutHeadV4 exact+ema+rf11 checkpoint (AR_dLBD, skipped if absent).

Verifies:
- Exact numerical parity vs CutHeadV4.predict_tracks(ohe) across profile + scalar heads
- Shared-pass execution (all 5 CutHeadV4 heads including scalar log1p_count -> 1 forward pass)
- Active-head filtering (pymisha passes heads= so unqueried heads are skipped)
- Session output cache (cache_key -> 0 windows scored on repeat query until gvtrack_cache_clear)
- Live biological correlation via pm.gcor against real KLF5FULL ChEC-seq in ~/mm10
- Live gscreen / gsummary / gquantiles / gextract_torch on CutHeadV4 biophysical tracks
- Per-bin centered vs chromosome-origin grid parity and 1 Mb chr3 throughput benchmarks
- Live GPU variant scoring / ISM via pm.gextract_variants + motif knockout via edits=
"""

from __future__ import annotations

import os
import time
import warnings

import numpy as np
import pandas as pd
import torch

try:
    import pytest
except ImportError:  # pragma: no cover
    class _DummyPytest:
        @staticmethod
        def fixture(*args, **kwargs):
            return lambda fn: fn

        @staticmethod
        def skip(msg: str) -> None:
            raise RuntimeError(f"SKIP: {msg}")

    pytest = _DummyPytest()  # type: ignore[assignment]

import pymisha as pm
import pymisha_nn as pmnn

MM10_DB = "/home/labs/barkailab/vovam/mm10"
VPLOT_DIR = "/home/labs/barkailab/vovam/KLF_paper_analysis/cherimoya_trial/vplot2d"
KLF5_V43_CKPT = os.path.join(VPLOT_DIR, "models/KLF5FULL_v4_3_K64_s0/best.pt")
KLF5_V44_COOP_CKPT = os.path.join(VPLOT_DIR, "models/KLF5FULL_v4_4_coop_s0/KLF5FULL_v4_4_coop.best.pt")
KLF5_V42_NUC_CKPT = os.path.join(VPLOT_DIR, "models/KLF5FULL_v4_2_K64_nuc_s0/best.pt")
KLF5_EVAL_NPZ = os.path.join(VPLOT_DIR, "data/KLF5FULL_own_eval.npz")
KLF5_POOLED_NPZ = os.path.join(VPLOT_DIR, "data/KLF5FULL_pooled.npz")
KLF5_NEGS_NPZ = os.path.join(VPLOT_DIR, "data/KLF5FULL_negatives.npz")
KLF5_CHERI_CKPT = (
    "/home/labs/barkailab/vovam/KLF_paper_analysis/cherimoya_trial/"
    "cheri031/pooled/KLF5FULL_pooled/KLF5FULL_pooled.torch"
)
AR_DLBD_CKPT = "/home/labs/barkailab/vovam/runs/AR_dLBD/model/AR_dLBD.best.pt"
AR_DLBD_PEAKS_NPZ = "/home/labs/barkailab/vovam/runs/AR_dLBD/data/AR_dLBD_peaks.npz"
AR_LADDER_ROOT = "/home/labs/barkailab/vovam/runs/AR_truncations_multiscale_v070"
AR_OLD_ROOT = "/home/labs/barkailab/vovam/runs/AR_truncations"
AR_LADDER_ORDER = [
    "mAR_WT_lig",
    "AR_dLBD_PBGW",
    "NMuMG_AR_dLBD_dN100",
    "NMuMG_AR_dLBD_dN150",
    "NMuMG_AR_dLBD_dN200",
    "NMuMG_mAR_dLBD_dN300",
    "NMuMG_mAR_dLBD_dN350",
    "NmuMG_mAR_dLBD_dN400",
    "NmuMG_mAR_dLBD_dN450",
    "mAR_DBD",
]
OBS_KLF5_TRACK = "nmumg.chec.klf.bw20bin.repeats.klf5full_1"


def _clear_cache() -> None:
    if hasattr(pm, "gvtrack_cache_clear"):
        pm.gvtrack_cache_clear()


class _HeadSpy:
    """Records the heads of every ``predict_windows`` call of a runner."""

    def __init__(self, runner) -> None:
        self.calls: list[list[str]] = []
        orig = runner.predict_windows

        def spy(x_np, heads, *, rc_average=False):
            self.calls.append(list(heads))
            return orig(x_np, heads, rc_average=rc_average)

        runner.predict_windows = spy


def _onehot_windows(chroms, starts, width: int) -> np.ndarray:
    """(N, 4, width) float32 one-hot of genome windows, all zeros past a chromosome end."""
    starts = np.asarray(starts, dtype=np.int64)
    windows = pd.DataFrame({"chrom": np.asarray(chroms, dtype=object), "start": starts, "end": starts + width})
    return pm.gseq_onehot(windows, pad=True, dtype=np.float32)


def _make_bins_df(chrom: str, start: int, end: int, step: int) -> pd.DataFrame:
    starts = np.arange(start, end, step, dtype=np.int64)
    return pd.DataFrame({"chrom": chrom, "start": starts, "end": np.minimum(starts + step, end)})


def _build_ism_variants(chrom: str, start: int, end: int) -> pd.DataFrame:
    seq = pm.gseq_extract(pd.DataFrame({"chrom": [chrom], "start": [start], "end": [end]}))[0].upper()
    rows = []
    for offset, ref_base in enumerate(seq):
        pos = start + offset
        for alt in "ACGT":
            if alt != ref_base:
                rows.append((chrom, pos, ref_base, alt))
    return pd.DataFrame(rows, columns=["chrom", "start", "ref", "alt"])


@pytest.fixture(scope="module")
def device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


@pytest.fixture(scope="module")
def mm10_session():
    if not os.path.isdir(MM10_DB):
        pytest.skip(f"mm10 misha DB not found at {MM10_DB}")
    pm.gsetroot(MM10_DB)
    pm.CONFIG["multitasking"] = False
    pm.CONFIG["max_data_size"] = 50_000_000
    yield pm
    pm.gvtrack_clear()
    _clear_cache()


def _load_klf5_test_peaks() -> pd.DataFrame:
    """Load held-out chr1/chr3/chr6 KLF5FULL test peaks as 300 bp centered intervals."""
    if not os.path.exists(KLF5_EVAL_NPZ):
        pytest.skip(f"Missing {KLF5_EVAL_NPZ}")
    d = np.load(KLF5_EVAL_NPZ, allow_pickle=True)
    chroms = np.asarray(d["chroms"]).astype(str)
    mids = np.asarray(d["mids"], dtype=np.int64)
    keep = np.isin(chroms, ["chr1", "chr3", "chr6"])
    chroms = chroms[keep]
    mids = mids[keep]
    step = max(1, len(mids) // 128)
    idx = np.arange(0, len(mids), step)[:128]
    return pd.DataFrame({
        "chrom": chroms[idx],
        "start": mids[idx] - 150,
        "end":   mids[idx] + 150,
    }).reset_index(drop=True)


@pytest.fixture(scope="module")
def klf5_test_peaks() -> pd.DataFrame:
    return _load_klf5_test_peaks()


def test_cuthead_v43_exact_parity_and_shared_cache(mm10_session, klf5_test_peaks, device):
    if not os.path.exists(KLF5_V43_CKPT):
        pytest.skip(f"Checkpoint not found: {KLF5_V43_CKPT}")

    pm.gvtrack_clear()
    _clear_cache()
    inv_heads = ("log1p_count", "G", "P_motif", "O", "A")
    runner, vnames = pmnn.gvtrack_create_cuthead(
        "klf5",
        KLF5_V43_CKPT,
        heads=inv_heads,
        device=device,
        batch_size=128,
    )
    assert runner.fixed_bias_mean is None
    assert runner.track_names == list(inv_heads)

    # Warm pymisha's one-time geometry probe and Triton kernel, then clear session cache
    _ = pm.gextract(vnames[:1], intervals=klf5_test_peaks.iloc[:1], iterator=klf5_test_peaks.iloc[:1], progress=False)
    _clear_cache()
    runner.reset_stats()
    spy = _HeadSpy(runner)

    df = pm.gextract(
        vnames,
        intervals=klf5_test_peaks,
        iterator=klf5_test_peaks,
        colnames=list(inv_heads),
        progress=False,
    )
    assert df is not None and len(df) == len(klf5_test_peaks)
    # 128 peaks, batch_size=128, all 5 heads (including scalar log1p_count) -> EXACTLY 1 GPU pass!
    assert runner.n_forward_passes == 1, f"Expected 1 shared GPU pass, got {runner.n_forward_passes}"
    assert spy.calls == [list(inv_heads)], f"Expected 1 shared call for all 5 heads, got {spy.calls}"

    df_ord = df.sort_values("intervalID").reset_index(drop=True)

    # Independent direct call to CutHeadV4.predict_tracks on the exact same windows
    mids = (klf5_test_peaks["start"].to_numpy() + klf5_test_peaks["end"].to_numpy()) // 2
    ohe = _onehot_windows(klf5_test_peaks["chrom"].to_numpy(), mids - 1057, 2114
    )
    ref = runner.model.predict_tracks(ohe, c=0)

    # 300 bp peak around center maps to [350:650] of the 1000 bp output window.
    np.testing.assert_allclose(df_ord["log1p_count"].to_numpy(), ref["log1p_count"], rtol=1e-5, atol=1e-5)
    for h in ("G", "P_motif", "O", "A"):
        ref_mean = ref[h][:, 350:650].mean(axis=1)
        np.testing.assert_allclose(df_ord[h].to_numpy(), ref_mean, rtol=1e-5, atol=1e-5)

    # Legacy bias_center_mode="batch" checkpoint MUST refuse ALL 6 bias-centered heads when bias_center=None
    for bh in ("log_beta_L", "log_beta_R", "lam_int", "prob_left", "prob_right", "log_phys_rate"):
        raised_reg = False
        try:
            pmnn.gvtrack_create_cuthead("bad_bc", runner.model, heads=(bh,), device=device)
        except ValueError:
            raised_reg = True
        assert raised_reg, f"Expected ValueError registering {bh!r} with bias_center=None on legacy ckpt"

        raised_pred = False
        try:
            runner.predict_windows(ohe[:2], [bh])
        except ValueError:
            raised_pred = True
        assert raised_pred, f"Expected ValueError predicting {bh!r} with bias_center=None on legacy ckpt"

    # Passing bias_center="auto" must raise ValueError with removal hint
    try:
        pmnn.CutHeadV4Runner(runner.model, bias_center="auto", device=device)
        assert False, "Expected ValueError for removed bias_center='auto'"
    except ValueError as exc:
        assert "removed" in str(exc)

    # Passing bias_center= together with an existing CutHeadV4Runner must raise ValueError
    try:
        pmnn.gvtrack_create_cuthead("bad_runner_bc", runner, heads=("G",), bias_center=-0.65)
        assert False, "Expected ValueError when passing bias_center alongside an existing runner"
    except ValueError:
        pass

    # Calibrate deterministic training-mix bias_center using the checkpoint's training peaks + negatives.
    # Also verify calibrating an existing CUDA runner with device="cpu" does NOT break the CUDA runner!
    bc_cpu = pmnn.calibrate_cuthead_bias_center(
        runner,
        KLF5_POOLED_NPZ,
        KLF5_NEGS_NPZ,
        negative_ratio=0.25,
        jitter=500,
        n_peaks=128,
        seed=0,
        device="cpu",
    )
    assert np.isfinite(bc_cpu)
    _ = runner.predict_windows(ohe[:2], ["G"])

    bc = pmnn.calibrate_cuthead_bias_center(
        runner.model,
        KLF5_POOLED_NPZ,
        KLF5_NEGS_NPZ,
        negative_ratio=0.25,
        jitter=500,
        n_peaks=2048,
        seed=0,
        device=device,
    )
    assert np.isfinite(bc)

    # Numeric scalar coercion: np.float32, np.int64, and 0-d np.ndarray must all be accepted
    for scalar_bc in (np.float32(bc), np.array(bc, dtype=np.float32), np.int64(0)):
        r_tmp = pmnn.CutHeadV4Runner(runner.model, bias_center=scalar_bc, device=device)
        assert np.isclose(r_tmp.fixed_bias_mean, float(scalar_bc), atol=1e-6)

    r_cal = pmnn.CutHeadV4Runner(runner.model, bias_center=bc, device=device, batch_size=128)
    assert r_cal.fixed_bias_mean == bc

    # Batch-independence check across peak batch vs bg batch vs single-locus padded query
    ohe_bg = _onehot_windows(klf5_test_peaks["chrom"].to_numpy(), mids + 15_000 - 1057, 2114
    )
    bheads = ["log_beta_L", "lam_int", "prob_left", "prob_right", "log_phys_rate"]
    o_pk = r_cal.predict_windows(ohe[:128], bheads)
    o_bg = r_cal.predict_windows(np.concatenate([ohe[:1], ohe_bg[:127]], axis=0), bheads)
    o_one = r_cal.predict_padded(ohe[:1], bheads, rc_average=False)
    for h in bheads:
        dab = float(np.max(np.abs(o_pk[h][0] - o_bg[h][0])))
        dac = float(np.max(np.abs(o_pk[h][0] - o_one[h][0])))
        tol_bg = 1e-5 if h == "log_beta_L" else 1e-4
        tol_one = 1e-5 if h == "log_beta_L" else 5e-3
        assert dab < tol_bg, f"Batch dependence on {h}: peak-vs-bg diff={dab:.3e}"
        assert dac < tol_one, f"Single-locus dependence on {h}: peak-vs-padded1 diff={dac:.3e}"

    # Verify training-mix calibration against an independent training-like 4:1 batch (different seed!)
    rng = np.random.default_rng(999)
    dp = np.load(KLF5_POOLED_NPZ, allow_pickle=True)
    dn = np.load(KLF5_NEGS_NPZ, allow_pickle=True)
    p_idx = rng.choice(len(dp["mids"]), size=102, replace=False)
    n_idx = rng.choice(len(dn["mids"]), size=26, replace=False)
    p_jit = rng.integers(-500, 501, size=102)
    tr_ch = np.concatenate([dp["chroms"][p_idx].astype(str), dn["chroms"][n_idx].astype(str)]).astype(object)
    tr_st = np.concatenate([dp["mids"][p_idx].astype(np.int64) + p_jit, dn["mids"][n_idx].astype(np.int64)]) - 1057
    x_tr = _onehot_windows(tr_ch, tr_st, 2114)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        r_batch = pmnn.CutHeadV4Runner(runner.model, bias_center="batch", device=device)
    o_cal_tr = r_cal.predict_windows(x_tr, ["lam_int", "log_phys_rate"])
    o_batch_tr = r_batch.predict_windows(x_tr, ["lam_int", "log_phys_rate"])
    tr_ratio = float(np.median(o_cal_tr["lam_int"] / np.maximum(o_batch_tr["lam_int"], 1e-12)))
    tr_dlpr = float(np.median(o_cal_tr["log_phys_rate"] - o_batch_tr["log_phys_rate"]))
    print(
        f"\n[PARITY + TRAINING CALIB OK] CutHeadV4.3 (bias_center={bc:+.4f}): "
        f"training-like 4:1 batch lam_int ratio={tr_ratio:.3f}, dlog_phys_rate={tr_dlpr:+.3f}"
    )
    assert 0.94 <= tr_ratio <= 1.06, f"Calibrated bias_center off on training batch: ratio={tr_ratio:.3f}"
    assert abs(tr_dlpr) < 0.10, f"Calibrated bias_center off on training batch: dlog_phys_rate={tr_dlpr:+.3f}"

    # Explicit legacy bias_center="batch" reproduces predict_tracks() on log_beta_L & prob_left
    pm.gvtrack_clear()
    _clear_cache()
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        r_leg, vnames_leg = pmnn.gvtrack_create_cuthead(
            "klf5_leg",
            runner.model,
            heads=("log_beta_L", "prob_left"),
            bias_center="batch",
            device=device,
            batch_size=128,
        )
    assert any(issubclass(w.category, RuntimeWarning) for w in rec)
    assert r_leg.cache_key is None
    df_leg = pm.gextract(
        vnames_leg,
        intervals=klf5_test_peaks,
        iterator=klf5_test_peaks,
        colnames=["log_beta_L", "prob_left"],
        progress=False,
    ).sort_values("intervalID").reset_index(drop=True)
    np.testing.assert_allclose(df_leg["log_beta_L"].to_numpy(), ref["log_beta_L"][:, 350:650].mean(axis=1), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(df_leg["prob_left"].to_numpy(), ref["prob_2d"].sum(axis=1)[:, 350:650].mean(axis=1), rtol=1e-5, atol=1e-5)


def test_cuthead_v43_live_biological_correlation_and_verbs(mm10_session, klf5_test_peaks, device):
    """Live gcor, gscreen, gsummary, gquantiles, and gextract_torch against real KLF5FULL ChEC-seq."""
    pm.gvtrack_clear()
    _clear_cache()
    runner, vnames = pmnn.gvtrack_create_cuthead(
        "klf5",
        KLF5_V43_CKPT,
        heads=("log1p_count", "G", "P_motif", "O"),
        device=device,
        batch_size=128,
    )
    assert pm.gtrack_exists(OBS_KLF5_TRACK), f"Missing {OBS_KLF5_TRACK} in ~/mm10"
    pm.gvtrack_create("obs_klf5_sum", OBS_KLF5_TRACK, func="sum", sshift=-350, eshift=350)

    neg_iv = klf5_test_peaks.assign(
        start=klf5_test_peaks["start"] + 15_000,
        end=klf5_test_peaks["end"] + 15_000,
    )
    neg_iv = pm.gintervals_force_range(neg_iv)
    both = pd.concat([klf5_test_peaks, neg_iv], ignore_index=True)

    cor = pm.gcor(
        "klf5_log1p_count",
        "np.log1p(np.where(np.isnan(obs_klf5_sum), 0, obs_klf5_sum))",
        intervals=both,
        iterator=both,
    )
    r_val = float(np.asarray(cor).ravel()[0])
    print(f"\n[BIO CORR] Live pm.gcor(CutHeadV4.3 log1p_count vs observed KLF5FULL ChEC) = {r_val:.4f} (n={len(both)})")
    assert r_val > 0.65, f"Expected strong positive correlation with observed KLF5FULL ChEC, got {r_val:.4f}"

    # Verify gsummary, gquantiles, gscreen on live CutHeadV4 tracks
    summ = pm.gsummary("klf5_G", intervals=klf5_test_peaks, iterator=klf5_test_peaks)
    assert summ["Total intervals"] == len(klf5_test_peaks) and summ["Max"] > 0.0

    q = pm.gquantiles("klf5_G", percentiles=[0.5, 0.9], intervals=klf5_test_peaks, iterator=klf5_test_peaks)
    q_vals = np.asarray(q, dtype=float).ravel()
    hits = pm.gscreen(f"klf5_G > {q_vals[0]:.6f} & klf5_O > 0.1", intervals=klf5_test_peaks, iterator=klf5_test_peaks)
    assert hits is not None and len(hits) > 0

    # Verify gextract_torch with both profile and scalar heads on device
    cpu_df = pm.gextract(
        ["klf5_G", "klf5_log1p_count"],
        intervals=klf5_test_peaks,
        iterator=klf5_test_peaks,
        colnames=["G", "cnt"],
        progress=False,
    )
    torch_res = pm.gextract_torch(
        ["klf5_G", "klf5_log1p_count"],
        intervals=klf5_test_peaks,
        iterator=klf5_test_peaks,
        colnames=["G", "cnt"],
        device=device,
    )
    assert isinstance(torch_res["G"], torch.Tensor) and torch_res["G"].device.type == torch.device(device).type
    assert isinstance(torch_res["cnt"], torch.Tensor) and torch_res["cnt"].device.type == torch.device(device).type
    np.testing.assert_allclose(torch_res["G"].cpu().numpy(), cpu_df["G"].to_numpy(), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(torch_res["cnt"].cpu().numpy(), cpu_df["cnt"].to_numpy(), rtol=1e-5, atol=1e-5)
    print(f"[VERBS + TORCH OK] gsummary max G={summ['Max']:.4f}, q50/q90=({q_vals[0]:.4f}, {q_vals[1]:.4f}), gscreen hits={len(hits)}")


def test_cuthead_v43_tiled_vs_window_parity_and_benchmark(mm10_session, klf5_test_peaks, device):
    """Verify exact parity between per-bin centered windows and chromosome-origin stride=1000
    grid on shift-equivariant CutHeadV4 heads, plus 200 kb 1 bp and 512-peak warm throughput."""
    pm.gvtrack_clear()
    _clear_cache()

    chr3_peaks = klf5_test_peaks[klf5_test_peaks["chrom"] == "chr3"]
    mid0 = int((chr3_peaks["start"].iloc[0] + chr3_peaks["end"].iloc[0]) // 2)
    s0 = (mid0 - 5000) // 20 * 20
    parity_scope = pd.DataFrame({"chrom": ["chr3"], "start": [s0], "end": [s0 + 10_000]})
    bins_500 = _make_bins_df("chr3", s0, s0 + 10_000, 20)

    # 1. Strictly shift-equivariant heads: exact parity between per-bin centered frames & stride=1000 grid
    exact_heads = ("G_local", "occ_dna_max", "occ_dna:0", "log_beta_L_raw", "log_beta_R_raw")
    r_win, v_win = pmnn.gvtrack_create_cuthead(
        "ew", KLF5_V43_CKPT, heads=exact_heads, device=device, batch_size=128,
    )
    r_grid, v_grid = pmnn.gvtrack_create_cuthead(
        "eg", r_win.model, heads=exact_heads, device=device, batch_size=128, stride=1000,
    )

    # Warm geometry & GPU once before timing
    _ = pm.gextract(v_win[:1], intervals=bins_500.iloc[:1], iterator=bins_500.iloc[:1], progress=False)
    _ = pm.gextract(v_grid[:1], intervals=parity_scope.assign(end=s0 + 100), iterator=20, progress=False)
    _clear_cache()
    r_win.reset_stats()
    r_grid.reset_stats()

    if device == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    df_win = pm.gextract(v_win, intervals=bins_500, iterator=bins_500, colnames=list(exact_heads), progress=False)
    if device == "cuda":
        torch.cuda.synchronize()
    dt_win = time.perf_counter() - t0

    if device == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    df_grid = pm.gextract(v_grid, intervals=parity_scope, iterator=20, colnames=list(exact_heads), progress=False)
    if device == "cuda":
        torch.cuda.synchronize()
    dt_grid = time.perf_counter() - t0

    df_win = df_win.sort_values("intervalID").reset_index(drop=True)
    assert len(df_win) == 500 and len(df_grid) == 500
    assert r_grid.n_forward_passes == 1
    assert r_win.n_forward_passes == 4
    print(f"\n[EXACT GRID (S=1000) vs PER-BIN WINDOWS @ 10 kb, 500 bins (20 bp), 5 shift-equivariant heads]")
    print(f"  Per-bin frames: {dt_win*1000:.1f} ms ({r_win.n_forward_passes} passes, {r_win.n_windows_scored} win)")
    print(f"  Grid (S=1000):  {dt_grid*1000:.1f} ms ({r_grid.n_forward_passes} pass, {r_grid.n_windows_scored} win) -> {dt_win / max(dt_grid, 1e-6):.1f}x faster")

    mad_tol = 2e-3 if (device == "cuda" and getattr(torch.backends.cudnn, "allow_tf32", False)) else 1e-4
    for h in exact_heads:
        a = df_win[h].to_numpy()
        b = df_grid[h].to_numpy()
        mad = float(np.max(np.abs(a - b)))
        corr = float(np.corrcoef(a, b)[0, 1]) if np.std(a) > 1e-12 else 1.0
        print(f"  head={h:<16s}  r={corr:.6f}  max_abs_diff={mad:.2e}")
        assert corr > 0.99999, f"Head {h} grid vs per-bin corr={corr}"
        assert mad < mad_tol, f"Head {h} grid vs per-bin max_abs_diff={mad} (tol={mad_tol})"

    # 2. Steady-state 1 bp throughput benchmark: 200 kb × 5 exact shift-equivariant heads (stride=1000)
    bench_scope = pd.DataFrame({"chrom": ["chr3"], "start": [s0], "end": [s0 + 200_000]})
    pm.gvtrack_clear()
    _clear_cache()
    r_bench, v_bench = pmnn.gvtrack_create_cuthead(
        "b", r_win.model, heads=exact_heads, device=device, batch_size=256, stride=1000,
    )
    _ = pm.gextract(v_bench[:1], intervals=parity_scope.assign(end=s0 + 20), iterator=20, progress=False)
    _clear_cache()
    r_bench.reset_stats()
    if device == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    df_1bp = pm.gextract(v_bench, intervals=bench_scope, iterator=1, colnames=list(exact_heads), progress=False)
    if device == "cuda":
        torch.cuda.synchronize()
    dt_1bp = time.perf_counter() - t0
    assert len(df_1bp) == 200_000
    print(
        f"[THROUGHPUT 1 bp EXACT] 200 kb × 5 heads (1,000,000 values) in "
        f"{dt_1bp:.3f} s ({200_000 / dt_1bp:,.0f} bp/s, {r_bench.n_windows_scored} windows)"
    )

    # 3. Warm steady-state window throughput for full CutHeadV4.3 (all 5 biophysical heads across 512 peaks)
    p512 = pd.concat(
        [klf5_test_peaks.assign(start=klf5_test_peaks["start"] + k * 2, end=klf5_test_peaks["end"] + k * 2) for k in range(4)],
        ignore_index=True,
    )
    pm.gvtrack_clear()
    _clear_cache()
    r_wbench, v_wbench = pmnn.gvtrack_create_cuthead(
        "wb", r_win.model, heads=("log1p_count", "G", "P_motif", "O", "A"),
        device=device, batch_size=128,
    )
    _ = pm.gextract(v_wbench, intervals=klf5_test_peaks, iterator=klf5_test_peaks, progress=False)
    _clear_cache()
    r_wbench.reset_stats()
    if device == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    df_512 = pm.gextract(v_wbench, intervals=p512, iterator=p512, colnames=["cnt", "G", "P", "O", "A"], progress=False)
    if device == "cuda":
        torch.cuda.synchronize()
    dt_512 = time.perf_counter() - t0
    assert len(df_512) == 512 and r_wbench.n_forward_passes == 4
    print(
        f"[THROUGHPUT FULL V4.3 WARM] 512 peaks × 5 heads (backbone+bank+physics) in "
        f"{dt_512:.3f} s ({512 / dt_512:,.0f} loci/s, {r_wbench.n_forward_passes} GPU batches)"
    )


def test_cuthead_v43_gextract_variants_ism(mm10_session, klf5_test_peaks, device):
    """Live single-base ISM via pm.gextract_variants() (explicit table & variants=None)
    on BOTH profile (G) and scalar (log1p_count) heads, plus motif knockout via edits=."""
    pm.gvtrack_clear()
    _clear_cache()
    runner, _ = pmnn.gvtrack_create_cuthead(
        "klf5", KLF5_V43_CKPT, heads=("G",), device=device, batch_size=128,
    )
    df = pm.gextract("klf5_G", intervals=klf5_test_peaks, iterator=klf5_test_peaks, colnames=["G"], progress=False)
    top_row = df.loc[df["G"].idxmax()]
    top_iv = pd.DataFrame({"chrom": [top_row["chrom"]], "start": [int(top_row["start"])], "end": [int(top_row["end"])]})

    prof = pm.gextract("klf5_G", intervals=top_iv, iterator=1, colnames=["G"], progress=False)
    summit = int(prof.loc[prof["G"].idxmax(), "start"])
    summit_iv = pd.DataFrame({"chrom": [top_row["chrom"]], "start": [summit], "end": [summit + 1]})

    # Register BOTH G and log1p_count on one runner and score explicit +/-8 bp ISM (51 mutations)
    pm.gvtrack_clear()
    _clear_cache()
    runner_ism, _ = pmnn.gvtrack_create_cuthead(
        "klf5", runner.model, heads=("G", "log1p_count"), device=device, batch_size=128,
    )
    variants = _build_ism_variants(str(top_row["chrom"]), summit - 8, summit + 9)
    assert len(variants) == 17 * 3
    ism = pm.gextract_variants(
        "klf5_G",
        intervals=summit_iv,
        variants=variants,
        iterator=summit_iv,
    )
    ism_cnt = pm.gextract_variants(
        "klf5_log1p_count",
        intervals=summit_iv,
        variants=variants,
        iterator=summit_iv,
    )
    assert ism is not None and len(ism) == 17 * 3
    assert ism_cnt is not None and len(ism_cnt) == 17 * 3
    delta = (ism["klf5_G.alt"] - ism["klf5_G.ref"]).to_numpy()
    min_delta = float(np.min(delta))
    ref_g = float(ism["klf5_G.ref"].iloc[0])
    print(
        f"\n[VARIANT ISM] Top KLF5 summit {top_row['chrom']}:{summit} ref G={ref_g:.4f}, "
        f"strongest single-base disruption delta={min_delta:.4f} ({len(ism)} mutations)"
    )
    assert min_delta < -0.1 * ref_g

    # Exact manual parity check on the strongest-effect mutation for BOTH G and log1p_count
    worst_idx = int(np.argmin(delta))
    worst = ism.iloc[worst_idx]
    worst_cnt = ism_cnt[(ism_cnt["pos"] == worst["pos"]) & (ism_cnt["alt"] == worst["alt"])].iloc[0]
    ohe_ref = _onehot_windows(np.array([top_row["chrom"]], dtype=object), np.array([summit - 1057], dtype=np.int64), 2114
    )
    base_map = {"A": 0, "C": 1, "G": 2, "T": 3}
    ohe_alt = ohe_ref.copy()
    rel = int(worst["pos"]) - (summit - 1057)
    ohe_alt[0, :, rel] = 0.0
    ohe_alt[0, base_map[worst["alt"]], rel] = 1.0
    manual_tr = runner_ism.model.predict_tracks(ohe_alt, c=0)
    manual_alt_g = float(manual_tr["G"][0, 500])
    manual_alt_cnt = float(manual_tr["log1p_count"][0])
    np.testing.assert_allclose(worst["klf5_G.alt"], manual_alt_g, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(worst_cnt["klf5_log1p_count.alt"], manual_alt_cnt, rtol=1e-4, atol=1e-4)

    # variants=None saturates the row itself (3 substitutions at summit)
    sat = pm.gextract_variants("klf5_G", intervals=summit_iv, iterator=summit_iv)
    assert sat is not None and len(sat) == 3
    ism_at_summit = ism[ism["pos"] == summit].sort_values("alt").reset_index(drop=True)
    sat_ord = sat.sort_values("alt").reset_index(drop=True)
    np.testing.assert_allclose(sat_ord["klf5_G.ref"].to_numpy(), ism_at_summit["klf5_G.ref"].to_numpy(), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(sat_ord["klf5_G.alt"].to_numpy(), ism_at_summit["klf5_G.alt"].to_numpy(), rtol=1e-5, atol=1e-5)

    # In-silico motif knockout via edits= on the same runner reduces G at the summit
    ko_site = pd.DataFrame({"chrom": [top_row["chrom"]], "start": [summit - 8], "end": [summit + 9]})
    ko_edits = pm.gseq_edit_implant(ko_site, "A" * 17)
    pmnn.gvtrack_create_cuthead("klf5_ko", runner_ism, heads=("G", "log1p_count"), edits=ko_edits)
    ko_df = pm.gextract(
        ["klf5_G", "klf5_ko_G", "klf5_log1p_count", "klf5_ko_log1p_count"],
        intervals=summit_iv,
        iterator=summit_iv,
        colnames=["ref_G", "ko_G", "ref_cnt", "ko_cnt"],
        progress=False,
    )
    assert float(ko_df["ko_G"].iloc[0]) < float(ko_df["ref_G"].iloc[0]) * 0.9
    print(
        f"[KNOCKOUT edits= OK] G: {ko_df['ref_G'].iloc[0]:.4f} -> {ko_df['ko_G'].iloc[0]:.4f}, "
        f"log1p_count: {ko_df['ref_cnt'].iloc[0]:.4f} -> {ko_df['ko_cnt'].iloc[0]:.4f}"
    )


def test_cuthead_multicond_and_cherimoya(mm10_session, klf5_test_peaks, device):
    """Verify CutHeadV4.4 (coop=True), CutHeadV4.2 (nuc=True), AND Cherimoya 0.3.1."""
    sub_iv = klf5_test_peaks.iloc[:32].reset_index(drop=True)

    # 1. CutHeadV4.4 with thermodynamic cooperativity (coop=True)
    if os.path.exists(KLF5_V44_COOP_CKPT):
        pm.gvtrack_clear()
        _clear_cache()
        r_coop, v_coop = pmnn.gvtrack_create_cuthead(
            "v44", KLF5_V44_COOP_CKPT, heads=("log1p_count", "G", "P_motif", "O"),
            device=device, batch_size=32,
        )
        assert r_coop.model.coop is True
        _ = pm.gextract(v_coop[:1], intervals=sub_iv.iloc[:1], iterator=sub_iv.iloc[:1], progress=False)
        _clear_cache()
        r_coop.reset_stats()
        df_coop = pm.gextract(v_coop, intervals=sub_iv, iterator=sub_iv, colnames=["cnt", "G", "P", "O"], progress=False)
        assert len(df_coop) == 32 and r_coop.n_forward_passes == 1
        assert np.all(np.isfinite(df_coop[["cnt", "G", "P", "O"]].to_numpy()))
        print("\n[V4.4 COOP OK] KLF5FULL_v4_4_coop (coop=True) scored cleanly in 1 GPU pass")

    # 2. CutHeadV4.2 with nucleosome protection head (nuc=True, P_nuc > 0)
    if os.path.exists(KLF5_V42_NUC_CKPT):
        pm.gvtrack_clear()
        _clear_cache()
        r_nuc, v_nuc = pmnn.gvtrack_create_cuthead(
            "v42n", KLF5_V42_NUC_CKPT, heads=("P_motif", "P_nuc", "P"),
            device=device, batch_size=32,
        )
        assert r_nuc.model.nuc is True
        _ = pm.gextract(v_nuc[:1], intervals=sub_iv.iloc[:1], iterator=sub_iv.iloc[:1], progress=False)
        _clear_cache()
        r_nuc.reset_stats()
        df_nuc = pm.gextract(v_nuc, intervals=sub_iv, iterator=sub_iv, colnames=["Pm", "Pn", "P"], progress=False)
        assert len(df_nuc) == 32 and r_nuc.n_forward_passes == 1
        assert float(df_nuc["Pn"].max()) > 0.0
        # P_nuc queried alone must succeed cleanly
        pm.gvtrack_clear()
        _clear_cache()
        _, v_pnuc_only = pmnn.gvtrack_create_cuthead(
            "v42_pnuc_only", r_nuc.model, heads="P_nuc", device=device, stride=500,
        )
        df_pnuc = pm.gextract(v_pnuc_only, intervals=sub_iv.iloc[:2], iterator=sub_iv.iloc[:2], colnames=["Pn"], progress=False)
        assert len(df_pnuc) == 2 and np.all(np.isfinite(df_pnuc["Pn"].to_numpy()))
        print(f"[V4.2 NUC OK] KLF5FULL_v4_2_nuc (nuc=True) max P_nuc={df_nuc['Pn'].max():.4f} (+ P_nuc-alone OK)")

    # 3. Cherimoya 0.3.1 checkpoint (KLF5FULL_pooled.torch): count + profile_counts share 1 GPU pass!
    if os.path.exists(KLF5_CHERI_CKPT):
        pm.gvtrack_clear()
        _clear_cache()
        rc, v_ch = pmnn.gvtrack_create_cherimoya(
            "cheri_klf5", KLF5_CHERI_CKPT, heads=("count", "profile_counts"),
            device=device, batch_size=32,
        )
        _ = pm.gextract(v_ch[:1], intervals=sub_iv.iloc[:1], iterator=sub_iv.iloc[:1], progress=False)
        _clear_cache()
        rc.reset_stats()
        spy = _HeadSpy(rc)
        df_ch = pm.gextract(
            v_ch, intervals=sub_iv, iterator=sub_iv, colnames=["cnt", "prof_sum"], progress=False,
        )
        assert len(df_ch) == 32 and rc.n_forward_passes == 1
        assert spy.calls == [["count", "profile_counts"]], f"Expected shared pass, got {spy.calls}"
        assert np.all(np.isfinite(df_ch[["cnt", "prof_sum"]].to_numpy()))
        print("[CHERIMOYA 0.3.1 OK] KLF5FULL_pooled scored cleanly (1 shared pass for count + profile_counts)")


def test_cuthead_v43_stitched_parity_and_1mb_benchmark(mm10_session, klf5_test_peaks, device):
    """Benchmark & verify chromosome-origin strided inference + bf16 on CutHeadV4.3 & Cherimoya.

    1. Accuracy on 10 kb chr3 (500 bins @ 20 bp) vs exact per-bin centered 2114 bp windows:
       compares stride=500 fp32, stride=1000 fp32, and stride=500 bf16.
    2. Full 1 Mb chr3 dense throughput benchmark across ALL 5 CutHeadV4.3 heads
       (log1p_count, G, P_motif, O, A) at 20 bp (50k bins) AND 1 bp (1,000,000 bins).
    3. Cherimoya 0.3.1 stride=500 parity on 10 kb chr3.
    """
    pm.gvtrack_clear()
    _clear_cache()

    chr3_peaks = klf5_test_peaks[klf5_test_peaks["chrom"] == "chr3"]
    mid0 = int((chr3_peaks["start"].iloc[0] + chr3_peaks["end"].iloc[0]) // 2)
    s0 = (mid0 - 5000) // 20 * 20
    scope_10k = pd.DataFrame({"chrom": ["chr3"], "start": [s0], "end": [s0 + 10_000]})
    bins_10k = _make_bins_df("chr3", s0, s0 + 10_000, 20)
    heads = ("log1p_count", "G", "P_motif", "O", "A")

    r_ref, v_ref = pmnn.gvtrack_create_cuthead(
        "ref", KLF5_V43_CKPT, heads=heads, device=device, batch_size=256,
    )
    shared_model = r_ref.model

    # Warm geometry & Triton kernel for bs=256 before timing
    _ = pm.gextract(v_ref[:1], intervals=bins_10k.iloc[:1], iterator=bins_10k.iloc[:1], progress=False)
    _clear_cache()
    r_ref.reset_stats()

    if device == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    df_ref = pm.gextract(v_ref, intervals=bins_10k, iterator=bins_10k, colnames=list(heads), progress=False)
    if device == "cuda":
        torch.cuda.synchronize()
    dt_ref = time.perf_counter() - t0
    df_ref = df_ref.sort_values("intervalID").reset_index(drop=True)

    print("\n[GRID STRIDE PARITY @ 10 kb chr3, 500 bins (20 bp), 5 full CutHeadV4.3 heads]")
    print(f"  Exact per-bin centered baseline: {dt_ref*1000:.1f} ms ({r_ref.n_windows_scored} windows)")

    configs = [
        ("s500_fp32",   500, None,   256),
        ("s1000_fp32", 1000, None,   256),
        ("s500_bf16",   500, "bf16", 256),
    ]

    for tag, stride, amp, bs in configs:
        pm.gvtrack_clear()
        _clear_cache()
        r_st, v_st = pmnn.gvtrack_create_cuthead(
            tag, shared_model, heads=heads, device=device, amp_dtype=amp,
            batch_size=bs, stride=stride,
        )
        _ = pm.gextract(v_st[:1], intervals=scope_10k.assign(end=s0 + 20), iterator=20, progress=False)
        _clear_cache()
        r_st.reset_stats()

        if device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        df_st = pm.gextract(v_st, intervals=scope_10k, iterator=20, colnames=list(heads), progress=False)
        if device == "cuda":
            torch.cuda.synchronize()
        dt_st = time.perf_counter() - t0

        corrs = {}
        for h in heads:
            a = df_ref[h].to_numpy()
            b = df_st[h].to_numpy()
            corrs[h] = float(np.corrcoef(a, b)[0, 1]) if np.std(a) > 1e-12 else 1.0
        corr_str = "  ".join(f"{h}={corrs[h]:.4f}" for h in heads)
        print(
            f"  {tag:<14s}: {dt_st*1000:5.1f} ms ({r_st.n_windows_scored:2d} win, "
            f"{dt_ref / max(dt_st, 1e-6):5.1f}x faster) | r: {corr_str}"
        )
        if tag in ("s500_fp32", "s500_bf16"):
            for h in ("G", "P_motif", "O", "A"):
                assert corrs[h] > 0.99, f"{tag} head {h} corr={corrs[h]:.4f}"
            assert corrs["log1p_count"] > 0.90, f"{tag} log1p_count corr={corrs['log1p_count']:.4f}"

    # 2. Full 1 Mb chr3 dense throughput benchmarks (20 bp & 1 bp, fp32 vs bf16, bs=256 vs 512)
    scope_1mb = pd.DataFrame({"chrom": ["chr3"], "start": [s0], "end": [s0 + 1_000_000]})
    print("\n[1 Mb chr3 DENSE BENCHMARK × 5 FULL CutHeadV4.3 HEADS (log1p_count, G, P_motif, O, A)]")
    bench_cfgs = [
        ("20bp S=500  fp32 bs=256", 20,  500, None,   256),
        ("20bp S=500  bf16 bs=256", 20,  500, "bf16", 256),
        ("20bp S=500  bf16 bs=512", 20,  500, "bf16", 512),
        ("20bp S=1000 bf16 bs=512", 20, 1000, "bf16", 512),
        (" 1bp S=500  bf16 bs=512",  1,  500, "bf16", 512),
        (" 1bp S=1000 bf16 bs=512",  1, 1000, "bf16", 512),
    ]
    for label, it_step, stride, amp, bs in bench_cfgs:
        pm.gvtrack_clear()
        _clear_cache()
        r_b, v_b = pmnn.gvtrack_create_cuthead(
            "bm", shared_model, heads=heads, device=device, amp_dtype=amp,
            batch_size=bs, stride=stride,
        )
        _ = pm.gextract(v_b[:1], intervals=scope_10k.assign(end=s0 + 20), iterator=20, progress=False)
        _clear_cache()
        r_b.reset_stats()

        if device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        df_b = pm.gextract(v_b, intervals=scope_1mb, iterator=it_step, colnames=list(heads), progress=False)
        if device == "cuda":
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        expected_rows = 1_000_000 // it_step
        assert len(df_b) == expected_rows
        mm10_min = (2725.0 * dt) / 60.0
        print(
            f"  {label}: {dt:5.3f} s | {r_b.n_windows_scored:4d} win "
            f"({r_b.n_windows_scored / dt:6.0f} win/s) | {1e6 / dt / 1e6:.2f} Mb/s "
            f"| proj mm10: {mm10_min:4.1f} min"
        )

    # 3. Cherimoya 0.3.1 stride=500 parity on 10 kb chr3
    if os.path.exists(KLF5_CHERI_CKPT):
        pm.gvtrack_clear()
        _clear_cache()
        rc_ref, vc_ref = pmnn.gvtrack_create_cherimoya(
            "ch_ref", KLF5_CHERI_CKPT, heads=("count", "profile_counts"),
            device=device, batch_size=256,
        )
        rc_st, vc_st = pmnn.gvtrack_create_cherimoya(
            "ch_st", rc_ref.model, heads=("count", "profile_counts"),
            device=device, batch_size=256, stride=500,
        )
        df_c_ref = pm.gextract(vc_ref, intervals=bins_10k, iterator=bins_10k, colnames=["cnt", "prof"], progress=False)
        df_c_ref = df_c_ref.sort_values("intervalID").reset_index(drop=True)
        df_c_st = pm.gextract(vc_st, intervals=scope_10k, iterator=20, colnames=["cnt", "prof"], progress=False)
        r_cnt = float(np.corrcoef(df_c_ref["cnt"], df_c_st["cnt"])[0, 1])
        r_prof = float(np.corrcoef(df_c_ref["prof"], df_c_st["prof"])[0, 1])
        print(
            f"\n[CHERIMOYA 0.3.1 STRIDE=500 @ 10 kb, 20 bp] "
            f"{rc_st.n_windows_scored} vs {rc_ref.n_windows_scored} windows | "
            f"r(count)={r_cnt:.4f}, r(profile_counts)={r_prof:.4f}"
        )
        assert r_cnt > 0.90 and r_prof > 0.98


def test_cuthead_v43_stitched_chunk_invariance_and_variants(mm10_session, klf5_test_peaks, device):
    """Verify native pymisha grid invariance, variant invariance, active-head filtering,
    and session cache_key reuse on real CutHeadV4.3 + mm10:
    1. Off-grid (+7 bp) 40 kb subquery + gsummary invariance for stride=500 and stride=1000.
    2. Cross-chromosome fragment invariance (frag=1,2,3 on chr3/chr6).
    3. gextract_variants invariance across stride=None, 1000, and 500.
    4. Active-head filtering: registering (G, A) and querying only G computes only ['G'].
    5. Session cache_key reuse: repeat query scores 0 windows until pm.gvtrack_cache_clear().
    """
    pm.gvtrack_clear()
    _clear_cache()
    r0, _ = pmnn.gvtrack_create_cuthead("tmp", KLF5_V43_CKPT, heads=("G",), device=device)
    model = r0.model

    chr3_peaks = klf5_test_peaks[klf5_test_peaks["chrom"] == "chr3"]
    mid0 = int((chr3_peaks["start"].iloc[0] + chr3_peaks["end"].iloc[0]) // 2)
    s0 = (mid0 - 5000) // 20 * 20

    # 1. Off-grid (+7 bp) 40 kb subquery + gsummary invariance
    for stride in (500, 1000):
        pm.gvtrack_clear()
        _clear_cache()
        _, vts = pmnn.gvtrack_create_cuthead(
            "ci", model, heads=("G", "O", "log1p_count"), device=device, batch_size=256,
            stride=stride,
        )
        start = s0 + 7
        end = start + 40_000
        scope = pd.DataFrame({"chrom": ["chr3"], "start": [start], "end": [end]})
        full = pm.gextract(vts, intervals=scope, iterator=20, colnames=["G", "O", "cnt"], progress=False)
        b = int(full["start"].iloc[1000])
        part = pm.gextract(
            vts, intervals=pd.DataFrame({"chrom": ["chr3"], "start": [b], "end": [end]}),
            iterator=20, colnames=["G", "O", "cnt"], progress=False,
        )
        f2 = full.iloc[1000:].reset_index(drop=True)
        dG = float(np.max(np.abs(f2["G"].to_numpy() - part["G"].to_numpy())))
        dc = float(np.max(np.abs(f2["cnt"].to_numpy() - part["cnt"].to_numpy())))
        summ = pm.gsummary("ci_G", intervals=scope, iterator=20)
        sum_diff = abs(float(summ["Sum"]) - float(full["G"].sum()))
        print(
            f"\n[GRID INVARIANCE S={stride} +7bp] "
            f"max|dG|={dG:.2e}, max|dlog1p_count|={dc:.2e}, |gsummary-gextract sum|={sum_diff:.2e}"
        )
        assert dG < 1e-3, f"S={stride} subquery dG too large: {dG}"
        assert dc < 1e-2, f"S={stride} subquery dlog1p_count too large: {dc}"
        assert sum_diff < 2e-2, f"S={stride} gsummary drift: {sum_diff}"

    # 1b. Cross-chromosome fragment invariance (frag=1,2,3 on chr3/chr6)
    a3 = int(klf5_test_peaks[klf5_test_peaks["chrom"] == "chr3"]["start"].iloc[0]) // 20 * 20
    a6 = int(klf5_test_peaks[klf5_test_peaks["chrom"] == "chr6"]["start"].iloc[0]) // 20 * 20
    for frag in (1, 2, 3):
        n3 = 1000 - frag
        c_scope = pd.DataFrame({
            "chrom": ["chr3", "chr6"],
            "start": [a3, a6],
            "end": [a3 + 20 * n3, a6 + 20_000],
        })
        for stride in (500, 1000):
            pm.gvtrack_clear()
            _clear_cache()
            _, vts = pmnn.gvtrack_create_cuthead(
                "cf", model, heads=("G", "log1p_count"), device=device, batch_size=256,
                stride=stride,
            )
            full = pm.gextract(vts, intervals=c_scope, iterator=20, colnames=["G", "cnt"], progress=False)
            full = full.sort_values(["intervalID", "start"]).reset_index(drop=True)
            fr = full.iloc[n3 : n3 + frag]
            alone = pm.gextract(
                vts, intervals=fr[["chrom", "start", "end"]].reset_index(drop=True),
                iterator=20, colnames=["G", "cnt"], progress=False,
            )
            dc_f = float(np.max(np.abs(fr["cnt"].to_numpy() - alone["cnt"].to_numpy())))
            s_c = pm.gsummary("cf_log1p_count", intervals=c_scope, iterator=20)
            s_diff = abs(float(s_c["Sum"]) - float(full["cnt"].sum()))
            assert dc_f < 2e-3, f"frag={frag} S={stride} drift dc={dc_f}"
            assert s_diff < 5e-2, f"frag={frag} S={stride} gsummary drift={s_diff}"
    print("[CROSS-CHROM FRAGMENT INVARIANCE OK] frag=1,2,3 on chr3/chr6 matched grid cleanly")

    # 2. gextract_variants invariance across stride=None, 1000, 500
    pm.gvtrack_clear()
    _clear_cache()
    pmnn.gvtrack_create_cuthead("gw", model, heads="G", device=device)
    g = pm.gextract("gw", intervals=klf5_test_peaks, iterator=klf5_test_peaks, colnames=["G"], progress=False)
    row = g.loc[g["G"].idxmax()]
    m = int((row["start"] + row["end"]) // 2)
    summit_iv = pd.DataFrame({"chrom": [row["chrom"]], "start": [m], "end": [m + 1]})
    variants = _build_ism_variants(str(row["chrom"]), m - 3, m + 4)

    pm.gvtrack_clear()
    _clear_cache()
    pmnn.gvtrack_create_cuthead("iw", model, heads=("G", "log1p_count"), device=device, batch_size=128)
    ism_w = pm.gextract_variants(
        "iw_G", intervals=summit_iv, variants=variants, iterator=summit_iv
    ).sort_values(["pos", "alt"]).reset_index(drop=True)
    ism_wc = pm.gextract_variants(
        "iw_log1p_count", intervals=summit_iv, variants=variants, iterator=summit_iv
    ).sort_values(["pos", "alt"]).reset_index(drop=True)
    for stride in (1000, 500):
        pm.gvtrack_clear()
        _clear_cache()
        pmnn.gvtrack_create_cuthead(
            "ist", model, heads=("G", "log1p_count"), device=device, batch_size=128, stride=stride,
        )
        ism_s = pm.gextract_variants(
            "ist_G", intervals=summit_iv, variants=variants, iterator=summit_iv
        ).sort_values(["pos", "alt"]).reset_index(drop=True)
        ism_sc = pm.gextract_variants(
            "ist_log1p_count", intervals=summit_iv, variants=variants, iterator=summit_iv
        ).sort_values(["pos", "alt"]).reset_index(drop=True)
        dref = float(np.max(np.abs(ism_s["ist_G.ref"].to_numpy() - ism_w["iw_G.ref"].to_numpy())))
        dalt = float(np.max(np.abs(ism_s["ist_G.alt"].to_numpy() - ism_w["iw_G.alt"].to_numpy())))
        dcref = float(np.max(np.abs(ism_sc["ist_log1p_count.ref"].to_numpy() - ism_wc["iw_log1p_count.ref"].to_numpy())))
        dcalt = float(np.max(np.abs(ism_sc["ist_log1p_count.alt"].to_numpy() - ism_wc["iw_log1p_count.alt"].to_numpy())))
        print(f"[VARIANT STRIDE INVARIANCE S={stride}] dG=({dref:.2e}, {dalt:.2e}), dcnt=({dcref:.2e}, {dcalt:.2e})")
        assert dref < 1e-6 and dalt < 1e-6 and dcref < 1e-6 and dcalt < 1e-6

    # 3. Active-head filtering on CutHeadV4.3: register (G, A), query only G -> skips A/physics!
    pm.gvtrack_clear()
    _clear_cache()
    sub8 = klf5_test_peaks.iloc[:8].reset_index(drop=True)
    r_ah, _ = pmnn.gvtrack_create_cuthead("ah", model, heads=("G", "A"), device=device, batch_size=32)
    _ = pm.gextract("ah_G", intervals=sub8.iloc[:1], iterator=sub8.iloc[:1], progress=False)
    _clear_cache()
    spy = _HeadSpy(r_ah)
    _ = pm.gextract("ah_G", intervals=sub8, iterator=sub8, progress=False)
    assert spy.calls == [["G"]], f"Expected active-head filter [['G']], got {spy.calls}"
    print("[ACTIVE-HEAD FILTERING OK] Registered (G, A), queried ah_G -> scored only ['G']")

    # 4. Session cache_key hit on checkpoint-loaded CutHeadV4.3 (both G and scalar log1p_count!)
    pm.gvtrack_clear()
    _clear_cache()
    r_ck, v_ck = pmnn.gvtrack_create_cuthead(
        "ck", KLF5_V43_CKPT, heads=("G", "log1p_count"), device=device, batch_size=32,
    )
    assert r_ck.cache_key is not None
    df1 = pm.gextract(v_ck, intervals=sub8, iterator=sub8, colnames=["G", "cnt"], progress=False)
    r_ck.reset_stats()
    df2 = pm.gextract(v_ck, intervals=sub8, iterator=sub8, colnames=["G", "cnt"], progress=False)
    assert r_ck.n_windows_scored == 0, f"Expected 0 windows scored on cache hit, got {r_ck.n_windows_scored}"
    np.testing.assert_array_equal(df1["G"].to_numpy(), df2["G"].to_numpy())
    np.testing.assert_array_equal(df1["cnt"].to_numpy(), df2["cnt"].to_numpy())
    _clear_cache()
    df3 = pm.gextract(v_ck, intervals=sub8, iterator=sub8, colnames=["G", "cnt"], progress=False)
    assert r_ck.n_windows_scored == len(sub8)
    np.testing.assert_allclose(df1["G"].to_numpy(), df3["G"].to_numpy(), rtol=1e-6, atol=1e-6)
    print("[SESSION CACHE_KEY OK] Repeat query scored 0 windows for (G, log1p_count); gvtrack_cache_clear invalidated cleanly")


def test_cuthead_exact_ema_ar_dlbd(mm10_session, klf5_test_peaks, device):
    """End-to-end verification on a modern CutHeadV4 checkpoint with
    right_end_mode='exact', bias_center_mode='ema', and bias_rf=11 (AR_dLBD)."""
    if not os.path.exists(AR_DLBD_CKPT):
        pytest.skip(f"Checkpoint not found: {AR_DLBD_CKPT}")

    if os.path.exists(AR_DLBD_PEAKS_NPZ):
        d = np.load(AR_DLBD_PEAKS_NPZ, allow_pickle=False)
        chroms = np.asarray(d["chroms"]).astype(str)
        mids = np.asarray(d["mids"], dtype=np.int64)
        keep = np.isin(chroms, ["chr1", "chr3", "chr6"])
        chroms, mids = chroms[keep], mids[keep]
        step = max(1, len(mids) // 128)
        idx = np.arange(0, len(mids), step)[:128]
        ar_peaks = pd.DataFrame({
            "chrom": chroms[idx],
            "start": mids[idx] - 150,
            "end": mids[idx] + 150,
        }).reset_index(drop=True)
    else:
        ar_peaks = klf5_test_peaks

    all_heads = (
        "log1p_count", "G", "P_motif", "O", "A", "E",
        "lam_int", "log_beta_L", "log_beta_R",
        "prob_left", "prob_right", "log_phys_rate",
    )

    pm.gvtrack_clear()
    _clear_cache()
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        runner, vnames = pmnn.gvtrack_create_cuthead(
            "ar",
            AR_DLBD_CKPT,
            heads=all_heads,
            device=device,
            batch_size=128,
        )
    assert not any(issubclass(w.category, (RuntimeWarning, UserWarning)) for w in rec)
    assert runner.model.right_end_mode == "exact"
    assert runner.model.mnase_bias.center_mode == "ema"
    assert runner.model.mnase_bias.rf == 11
    assert runner.fixed_bias_mean is None

    _ = pm.gextract(vnames[:1], intervals=ar_peaks.iloc[:1], iterator=ar_peaks.iloc[:1], progress=False)
    _clear_cache()
    runner.reset_stats()
    df = pm.gextract(
        vnames,
        intervals=ar_peaks,
        iterator=ar_peaks,
        colnames=list(all_heads),
        progress=False,
    ).sort_values("intervalID").reset_index(drop=True)
    assert len(df) == len(ar_peaks)
    assert runner.n_forward_passes == 1

    mids = (ar_peaks["start"].to_numpy() + ar_peaks["end"].to_numpy()) // 2
    ohe = _onehot_windows(ar_peaks["chrom"].to_numpy(), mids - 1057, 2114)
    ref = runner.model.predict_tracks(ohe, c=0)

    np.testing.assert_allclose(df["log1p_count"].to_numpy(), ref["log1p_count"], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(df["log_phys_rate"].to_numpy(), ref["log_phys_rate"], rtol=1e-5, atol=1e-5)
    for h in ("G", "P_motif", "O", "A", "E", "lam_int", "log_beta_L", "log_beta_R"):
        np.testing.assert_allclose(df[h].to_numpy(), ref[h][:, 350:650].mean(axis=1), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(
        df["prob_left"].to_numpy(), ref["prob_1d"][:, 0, 350:650].mean(axis=1), rtol=1e-5, atol=1e-5
    )
    np.testing.assert_allclose(
        df["prob_right"].to_numpy(), ref["prob_1d"][:, 1, 350:650].mean(axis=1), rtol=1e-5, atol=1e-5
    )

    ohe_bg = _onehot_windows(ar_peaks["chrom"].to_numpy(), mids + 15_000 - 1057, 2114)
    bheads = ["log_beta_L", "log_beta_R", "lam_int", "prob_left", "prob_right", "log_phys_rate"]
    o_pk = runner.predict_windows(ohe[:128], bheads)
    o_bg = runner.predict_windows(np.concatenate([ohe[:1], ohe_bg[:127]], axis=0), bheads)
    for h in bheads:
        dab = float(np.max(np.abs(o_pk[h][0] - o_bg[h][0])))
        assert dab < 1e-5, f"AR_dLBD ema checkpoint batch dependence on {h}: {dab:.3e}"

    with warnings.catch_warnings(record=True) as rec_ema:
        warnings.simplefilter("always")
        r_ign = pmnn.CutHeadV4Runner(runner.model, bias_center=-0.5, device=device)
    assert any(issubclass(w.category, UserWarning) for w in rec_ema)
    assert r_ign.fixed_bias_mean is None

    chr3_p = ar_peaks[ar_peaks["chrom"] == "chr3"]
    mid0 = int((chr3_p["start"].iloc[0] + chr3_p["end"].iloc[0]) // 2)
    s0 = (mid0 - 5000) // 20 * 20
    scope_10k = pd.DataFrame({"chrom": ["chr3"], "start": [s0], "end": [s0 + 10_000]})
    bins_10k = _make_bins_df("chr3", s0, s0 + 10_000, 20)

    pm.gvtrack_clear()
    _clear_cache()
    ex_heads = ("G_local", "occ_dna_max", "log_beta_L_raw", "log_beta_R_raw")
    _, vw = pmnn.gvtrack_create_cuthead("arw", runner.model, heads=ex_heads, device=device)
    _, vg = pmnn.gvtrack_create_cuthead("arg", runner.model, heads=ex_heads, device=device, stride=1000)
    dw = pm.gextract(vw, intervals=bins_10k, iterator=bins_10k, colnames=list(ex_heads), progress=False).sort_values("intervalID").reset_index(drop=True)
    dg = pm.gextract(vg, intervals=scope_10k, iterator=20, colnames=list(ex_heads), progress=False)
    for h in ex_heads:
        np.testing.assert_allclose(dg[h].to_numpy(), dw[h].to_numpy(), rtol=1e-4, atol=1e-4)

    pm.gvtrack_clear()
    _clear_cache()
    st_heads = ("log1p_count", "G", "P_motif", "O", "A", "lam_int")
    _, vsw = pmnn.gvtrack_create_cuthead("asw", runner.model, heads=st_heads, device=device, batch_size=256)
    _, vss = pmnn.gvtrack_create_cuthead("ass", runner.model, heads=st_heads, device=device, batch_size=256, stride=500)
    dsw = pm.gextract(vsw, intervals=bins_10k, iterator=bins_10k, colnames=list(st_heads), progress=False).sort_values("intervalID").reset_index(drop=True)
    dss = pm.gextract(vss, intervals=scope_10k, iterator=20, colnames=list(st_heads), progress=False)
    corrs = {h: float(np.corrcoef(dsw[h], dss[h])[0, 1]) for h in st_heads}
    for h in ("G", "P_motif", "O", "A", "lam_int"):
        assert corrs[h] > 0.99, f"AR_dLBD stride=500 corr on {h}={corrs[h]:.4f}"
    assert corrs["log1p_count"] > 0.90
    corr_str = "  ".join(f"{h}={corrs[h]:.4f}" for h in st_heads)
    print(
        f"\n[AR_dLBD exact+ema+rf11 OK] 12/12 heads exact parity (1 pass), 0.0 batch dep, "
        f"rf=11 grid exact, stride=500 r: {corr_str}"
    )


def _load_narrowpeak_test_loci(bed_path: str, n: int = 128) -> pd.DataFrame:
    """Load *n* evenly strided 300-bp held-out chr1/chr3/chr6 peaks from a narrowPeak BED."""
    df = pd.read_csv(bed_path, sep="\t", header=None)
    chroms = df[0].astype(str).to_numpy()
    starts = df[1].to_numpy(dtype=np.int64)
    ends = df[2].to_numpy(dtype=np.int64)
    if df.shape[1] >= 10:
        rel_peak = pd.to_numeric(df[9], errors="coerce").fillna(-1).to_numpy(dtype=np.int64)
        mids = np.where(rel_peak >= 0, starts + rel_peak, (starts + ends) // 2)
    else:
        mids = (starts + ends) // 2
    sizes = pm.gintervals_all().set_index("chrom")["end"].to_dict()
    clens = np.array([sizes.get(c, 0) for c in chroms], dtype=np.int64)
    keep = np.isin(chroms, ["chr1", "chr3", "chr6"]) & (mids >= 2000) & (mids + 2000 <= clens)
    chroms = chroms[keep]
    mids = mids[keep]
    step = max(1, len(mids) // n)
    idx = np.arange(0, len(mids), step)[:n]
    return pd.DataFrame({
        "chrom": chroms[idx],
        "start": mids[idx] - 150,
        "end": mids[idx] + 150,
    }).reset_index(drop=True)


def test_cuthead_v070_ar_truncation_ladder(mm10_session, klf5_test_peaks, device):
    """End-to-end GPU verification of CutHeadV4 v0.7.0 multiscale models on ~/mm10:
    1. Exact 30-head parity vs CutHeadV4.predict_tracks(rc_average=False AND True) on AR_dLBD_PBGW.
    2. Fast backbone-free DNA-only path + stride=1000 grid exactness + 200 kb 1 bp benchmark.
    3. All 10 AR_truncations_multiscale_v070 checkpoints loaded simultaneously via
       gvtrack_create_cuthead_models (70 live vtracks in one pm.gextract), biophysical
       ladder assertions (sharp pillar shift in DBD, O-G_55 NDR coupling loss in DBD),
       and live single-base ARE ISM via pm.gextract_variants.
    """
    from unittest.mock import patch

    if not os.path.isdir(AR_LADDER_ROOT):
        pytest.skip(f"AR_truncations_multiscale_v070 not found at {AR_LADDER_ROOT}")

    ar_dlbd_dir = os.path.join(AR_LADDER_ROOT, "AR_dLBD_PBGW")
    dlbd_bed = os.path.join(AR_OLD_ROOT, "AR_dLBD_PBGW/data/AR_dLBD_PBGW.peaks.narrowPeak")
    dbd_bed = os.path.join(AR_OLD_ROOT, "mAR_DBD/data/mAR_DBD.peaks.narrowPeak")
    if not (os.path.isdir(ar_dlbd_dir) and os.path.isfile(dlbd_bed) and os.path.isfile(dbd_bed)):
        pytest.skip("Missing AR_dLBD_PBGW / mAR_DBD run dir or narrowPeak BEDs")

    dlbd_peaks = _load_narrowpeak_test_loci(dlbd_bed, n=128)
    dbd_peaks = _load_narrowpeak_test_loci(dbd_bed, n=128)

    # 1. Exact 30-head parity (rc_average=False AND rc_average=True) on AR_dLBD_PBGW (loaded via run dir)
    all_v070_heads = (
        "log1p_count", "G", "G_local", "G_tilde",
        "G_pil", "G_18", "G_55", "G_tether", "G_total", "G_eff", "G_reg_local",
        "G_pil_tilde", "G_18_tilde", "G_55_tilde", "G_tether_tilde", "G_total_tilde",
        "p_plus_pil", "O", "P", "P_motif", "u_P", "h_P",
        "E", "A", "lam_int", "log_beta_L", "log_beta_R", "prob_left", "prob_right", "log_phys_rate",
    )
    tilde_map = {
        "G_tilde": "G_local",
        "G_pil_tilde": "G_pil",
        "G_18_tilde": "G_18",
        "G_55_tilde": "G_55",
        "G_tether_tilde": "G_tether",
        "G_total_tilde": "G_total",
    }

    pm.gvtrack_clear()
    _clear_cache()
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        r_ms, v_ms = pmnn.gvtrack_create_cuthead(
            "ar_ms", ar_dlbd_dir, heads=all_v070_heads, device=device, batch_size=128,
        )
    assert not any(issubclass(w.category, (RuntimeWarning, UserWarning)) for w in rec)
    assert r_ms.model.head_mode == "multiscale"
    assert r_ms.model.count_head_mode == "biophysical_v2"
    assert r_ms.model.right_end_mode == "exact_joint"
    assert r_ms.model.mnase_bias.center_mode == "ema"
    assert r_ms.tether_to_bg_scale > 50.0

    mids = (dlbd_peaks["start"].to_numpy() + dlbd_peaks["end"].to_numpy()) // 2
    ohe = _onehot_windows(dlbd_peaks["chrom"].to_numpy(), mids - 1057, 2114)

    for rc_flag in (False, True):
        pm.gvtrack_clear()
        _clear_cache()
        runner_c, vts_c = pmnn.gvtrack_create_cuthead(
            "ar_c", r_ms.model, heads=all_v070_heads, device=device,
            batch_size=128, rc_average=rc_flag,
        )
        _ = pm.gextract(vts_c[:1], intervals=dlbd_peaks.iloc[:1], iterator=dlbd_peaks.iloc[:1], progress=False)
        _clear_cache()
        runner_c.reset_stats()

        df_c = pm.gextract(
            vts_c, intervals=dlbd_peaks, iterator=dlbd_peaks,
            colnames=list(all_v070_heads), progress=False,
        ).sort_values("intervalID").reset_index(drop=True)
        assert len(df_c) == len(dlbd_peaks)
        assert runner_c.n_forward_passes == (2 if rc_flag else 1)

        ref = r_ms.model.predict_tracks(ohe, c=0, rc_average=rc_flag)
        for h in all_v070_heads:
            got = df_c[h].to_numpy()
            if h in ("log1p_count", "log_phys_rate"):
                exp = ref[h]
            elif h == "prob_left":
                exp = ref["prob_1d"][:, 0, 350:650].mean(axis=1)
            elif h == "prob_right":
                exp = ref["prob_1d"][:, 1, 350:650].mean(axis=1)
            elif h in tilde_map:
                exp = ref[tilde_map[h]][:, 350:650].mean(axis=1) * runner_c.tether_to_bg_scale
            else:
                exp = ref[h][:, 350:650].mean(axis=1)
            np.testing.assert_allclose(got, exp, rtol=1e-5, atol=1e-5, err_msg=f"rc={rc_flag} head={h}")

    print(
        f"\n[CutHeadV4 v0.7.0 PARITY OK] AR_dLBD_PBGW: 30/30 heads exact (<1e-5) for BOTH "
        f"rc_average=False (1 pass) and rc_average=True (O_sym parity), scale={r_ms.tether_to_bg_scale:.1f}"
    )

    # 2. Fast backbone-free DNA-only path + stride=1000 exactness + 200 kb @ 1 bp throughput
    dna_heads = ("G_pil", "G_18", "G_55", "G_tether", "G_eff", "G_tether_tilde", "u_P", "p_plus_pil")
    chr3_p = dlbd_peaks[dlbd_peaks["chrom"] == "chr3"]
    mid0 = int((chr3_p["start"].iloc[0] + chr3_p["end"].iloc[0]) // 2)
    s0 = (mid0 - 5000) // 20 * 20
    scope_10k = pd.DataFrame({"chrom": ["chr3"], "start": [s0], "end": [s0 + 10_000]})
    bins_10k = _make_bins_df("chr3", s0, s0 + 10_000, 20)

    pm.gvtrack_clear()
    _clear_cache()
    r_dw, v_dw = pmnn.gvtrack_create_cuthead(
        "dw", r_ms.model, heads=dna_heads, device=device, batch_size=256, rc_average=True,
    )
    r_dg, v_dg = pmnn.gvtrack_create_cuthead(
        "dg", r_ms.model, heads=dna_heads, device=device, batch_size=256, rc_average=True, stride=1000,
    )
    with patch.object(r_ms.model.backbone, "forward", side_effect=AssertionError("backbone must not run for DNA-only heads")):
        df_dw = pm.gextract(v_dw, intervals=bins_10k, iterator=bins_10k, colnames=list(dna_heads), progress=False)
        df_dw = df_dw.sort_values("intervalID").reset_index(drop=True)
        df_dg = pm.gextract(v_dg, intervals=scope_10k, iterator=20, colnames=list(dna_heads), progress=False)
    mad_tol = 2e-3 if (device == "cuda" and getattr(torch.backends.cudnn, "allow_tf32", False)) else 1e-4
    for h in dna_heads:
        a = df_dw[h].to_numpy()
        b = df_dg[h].to_numpy()
        corr = float(np.corrcoef(a, b)[0, 1]) if np.std(a) > 1e-12 else 1.0
        mad = float(np.max(np.abs(a - b)))
        assert corr > 0.99999, f"DNA-only head {h} grid corr={corr}"
        assert mad < mad_tol, f"DNA-only head {h} grid mad={mad}"

    # 200 kb @ 1 bp DNA-only multiscale throughput (bf16, stride=1000)
    scope_200k = pd.DataFrame({"chrom": ["chr3"], "start": [s0], "end": [s0 + 200_000]})
    pm.gvtrack_clear()
    _clear_cache()
    r_d200, v_d200 = pmnn.gvtrack_create_cuthead(
        "d200", r_ms.model, heads=dna_heads, device=device, amp_dtype="bf16",
        batch_size=256, rc_average=True, stride=1000,
    )
    _ = pm.gextract(v_d200[:1], intervals=scope_10k.assign(end=s0 + 20), iterator=20, progress=False)
    _clear_cache()
    r_d200.reset_stats()
    with patch.object(r_ms.model.backbone, "forward", side_effect=AssertionError("backbone must not run")):
        if device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        df_200k = pm.gextract(v_d200, intervals=scope_200k, iterator=1, colnames=list(dna_heads), progress=False)
        if device == "cuda":
            torch.cuda.synchronize()
        dt_200k = time.perf_counter() - t0
    assert len(df_200k) == 200_000
    print(
        f"[DNA-ONLY MULTISCALE FAST PATH OK] 0 backbone calls, 8 heads grid r>0.99999 | "
        f"200 kb @ 1 bp (bf16, rc=True) in {dt_200k:.3f} s ({200_000 / dt_200k:,.0f} bp/s)"
    )

    # 3. Load ALL 10 AR_truncations_multiscale_v070 models simultaneously via gvtrack_create_cuthead_models
    discovered = pmnn.discover_cuthead_runs(AR_LADDER_ROOT)
    assert len(discovered) == 10, f"Expected 10 AR ladder runs, got {sorted(discovered)}"
    assert set(discovered.keys()) == set(AR_LADDER_ORDER)

    pm.gvtrack_clear()
    _clear_cache()
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    ladder_heads = ("log1p_count", "G_pil_tilde", "G_18_tilde", "G_55_tilde", "G_tether_tilde", "O", "P_motif")
    runners, vts = pmnn.gvtrack_create_cuthead_models(
        AR_LADDER_ROOT,
        names=AR_LADDER_ORDER,
        heads=ladder_heads,
        rc_average=True,
        amp_dtype="bf16",
        device=device,
        batch_size=128,
    )
    assert list(runners.keys()) == AR_LADDER_ORDER
    flat_vts = [vt for name in AR_LADDER_ORDER for vt in vts[name]]
    assert len(flat_vts) == 10 * len(ladder_heads)

    # Warm once, clear cache, then time 70 live neural virtual tracks in one pm.gextract
    _ = pm.gextract(flat_vts, intervals=dbd_peaks.iloc[:2], iterator=dbd_peaks.iloc[:2], progress=False)
    _clear_cache()
    if device == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    df_lad = pm.gextract(flat_vts, intervals=dbd_peaks, iterator=dbd_peaks, progress=False)
    if device == "cuda":
        torch.cuda.synchronize()
    dt_lad = time.perf_counter() - t0
    df_lad = df_lad.sort_values("intervalID").reset_index(drop=True)
    assert len(df_lad) == len(dbd_peaks)
    assert np.all(np.isfinite(df_lad[flat_vts].to_numpy()))

    vram_mb = (torch.cuda.max_memory_allocated() / (1024 ** 2)) if device == "cuda" else 0.0
    print(
        f"\n[10-MODEL AR LADDER: 70 LIVE VTRACKS IN 1 gextract] "
        f"{len(dbd_peaks)} held-out DBD peaks in {dt_lad:.3f} s (peak VRAM={vram_mb:.0f} MB)"
    )
    print(
        f"  {'Construct':<22s} {'scale':>6s} {'cnt':>6s} {'Gpil~':>7s} {'G18~':>7s} {'G55~':>7s} "
        f"{'f_tet':>6s} {'f_pil':>6s} {'O':>6s} {'P_mot':>6s}"
    )
    f_tet_by_stage: dict[str, float] = {}
    g55_by_stage: dict[str, float] = {}
    for name in AR_LADDER_ORDER:
        gp = float(df_lad[f"{name}_G_pil_tilde"].mean())
        g18 = float(df_lad[f"{name}_G_18_tilde"].mean())
        g55 = float(df_lad[f"{name}_G_55_tilde"].mean())
        gt = float(df_lad[f"{name}_G_tether_tilde"].mean())
        ft = gt / max(gt + g55, 1e-8)
        fpil = gp / max(gt, 1e-8)
        f_tet_by_stage[name] = ft
        g55_by_stage[name] = g55
        cnt = float(df_lad[f"{name}_log1p_count"].mean())
        o_m = float(df_lad[f"{name}_O"].mean())
        pm_m = float(df_lad[f"{name}_P_motif"].mean())
        print(
            f"  {name:<22s} {runners[name].tether_to_bg_scale:6.1f} {cnt:6.2f} "
            f"{gp:7.2f} {g18:7.2f} {g55:7.2f} {ft:6.3f} {fpil:6.3f} {o_m:6.3f} {pm_m:6.3f}"
        )

    # Biophysical check 1: losing the AR NTD collapses broad NDR drive (G_55_tilde) and drives f_tether -> ~1 in mAR_DBD
    assert f_tet_by_stage["mAR_DBD"] > 0.90, f"Expected mAR_DBD f_tether > 0.90, got {f_tet_by_stage['mAR_DBD']:.3f}"
    for ntd_name in (
        "mAR_WT_lig", "AR_dLBD_PBGW", "NMuMG_AR_dLBD_dN100", "NMuMG_AR_dLBD_dN150",
        "NMuMG_AR_dLBD_dN200", "NMuMG_mAR_dLBD_dN300", "NMuMG_mAR_dLBD_dN350",
    ):
        assert f_tet_by_stage["mAR_DBD"] > f_tet_by_stage[ntd_name] + 0.35, (
            f"Expected mAR_DBD f_tether ({f_tet_by_stage['mAR_DBD']:.3f}) >> "
            f"{ntd_name} ({f_tet_by_stage[ntd_name]:.3f})"
        )
        assert g55_by_stage[ntd_name] > 20.0 * max(g55_by_stage["mAR_DBD"], 1e-6), (
            f"Expected G_55_tilde collapse in mAR_DBD ({g55_by_stage['mAR_DBD']:.3f}) vs "
            f"{ntd_name} ({g55_by_stage[ntd_name]:.3f})"
        )

    # Biophysical check 2: live pm.gcor(O, G_55_tilde) across 1-kb peak+flank 100-bp bins collapses in mAR_DBD
    s1k = ((dlbd_peaks["start"] + dlbd_peaks["end"]) // 2 - 500) // 100 * 100
    dlbd_1kb = pd.DataFrame({"chrom": dlbd_peaks["chrom"], "start": s1k, "end": s1k + 1000})
    r_o_g55_dlbd = float(
        pm.gcor("AR_dLBD_PBGW_O", "AR_dLBD_PBGW_G_55_tilde", intervals=dlbd_1kb, iterator=100)[0]
    )
    r_o_g55_dbd = float(
        pm.gcor("mAR_DBD_O", "mAR_DBD_G_55_tilde", intervals=dlbd_1kb, iterator=100)[0]
    )
    print(f"  Live pm.gcor(O, G_55_tilde @ 1-kb/100bp): AR_dLBD_PBGW={r_o_g55_dlbd:.3f} vs mAR_DBD={r_o_g55_dbd:.3f}")
    assert r_o_g55_dlbd > 0.25 and r_o_g55_dlbd > r_o_g55_dbd + 0.15, (
        f"Expected strong O-G_55 coupling in AR_dLBD_PBGW ({r_o_g55_dlbd:.3f}) vs mAR_DBD ({r_o_g55_dbd:.3f})"
    )

    # Biophysical check 3: live single-base ARE ISM across constructs at strongest mAR_DBD G_tether_tilde peak
    top_row = df_lad.loc[df_lad["mAR_DBD_G_tether_tilde"].idxmax()]
    top_iv = pd.DataFrame({
        "chrom": [top_row["chrom"]],
        "start": [int(top_row["start"])],
        "end": [int(top_row["end"])],
    })
    prof = pm.gextract("mAR_DBD_G_tether_tilde", intervals=top_iv, iterator=1, colnames=["gt"], progress=False)
    summit = int(prof.loc[prof["gt"].idxmax(), "start"])
    summit_iv = pd.DataFrame({"chrom": [top_row["chrom"]], "start": [summit], "end": [summit + 1]})
    variants = _build_ism_variants(str(top_row["chrom"]), summit - 8, summit + 9)

    ism_dbd = pm.gextract_variants(
        "mAR_DBD_G_tether_tilde", intervals=summit_iv, variants=variants, iterator=summit_iv
    )
    ism_wt = pm.gextract_variants(
        "mAR_WT_lig_G_tether_tilde", intervals=summit_iv, variants=variants, iterator=summit_iv
    )
    assert len(ism_dbd) == 51 and len(ism_wt) == 51
    ref_dbd = float(ism_dbd["mAR_DBD_G_tether_tilde.ref"].iloc[0])
    min_d_dbd = float((ism_dbd["mAR_DBD_G_tether_tilde.alt"] - ism_dbd["mAR_DBD_G_tether_tilde.ref"]).min())
    ref_wt = float(ism_wt["mAR_WT_lig_G_tether_tilde.ref"].iloc[0])
    min_d_wt = float((ism_wt["mAR_WT_lig_G_tether_tilde.alt"] - ism_wt["mAR_WT_lig_G_tether_tilde.ref"]).min())
    print(
        f"  [AR ISM @ {top_row['chrom']}:{summit}] mAR_DBD ref={ref_dbd:.1f} min_delta={min_d_dbd:.1f} | "
        f"mAR_WT_lig ref={ref_wt:.1f} min_delta={min_d_wt:.1f}"
    )
    assert min_d_dbd < -0.2 * ref_dbd
