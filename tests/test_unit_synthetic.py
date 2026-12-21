"""Unit and integration tests for pymisha_nn on pymisha's example database.

Covers:
1. DNA-sequence CNN exact parity vs manual gseq_extract + PyTorch forward pass
2. Chromosome boundary zero-padding (start < 0 and end > chrom_len)
3. RC-averaging + RC head-pair swapping
4. gvtrack_iterator(sshift, eshift) shifts
5. Heads of one runner share its forward passes
6. Chromosome-origin window grid on fixed-bin iterators (pymisha model source)
7. Multi-track input CNN (input_type="tracks", a pymisha function source)
8. Live pymisha verbs: gextract, gscreen, gsummary, gquantiles, gcor, gdist
9. Live variant scoring via pm.gextract_variants(variants=...)
10. Multi-head track materialization via gtrack_create_from_model() in a temp DB
"""

from __future__ import annotations

import os
import shutil
import tempfile

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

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


def _onehot(seqs, window: int, left_pads=None) -> np.ndarray:
    """(N, 4, window) float32 one-hot of DNA strings; string i starts left_pads[i] bp into
    its window and the rest of the window is N (all zeros)."""
    pads = [0] * len(seqs) if left_pads is None else [int(p) for p in left_pads]
    padded = [("N" * p + s).ljust(window, "N") for s, p in zip(seqs, pads, strict=True)]
    return pm.gseq_onehot(padded, dtype=np.float32)


class ToySeqCNN(nn.Module):
    """Shift-equivariant 2-layer 1D ConvNet outputting 2 spatial heads + 1 scalar."""

    def __init__(self) -> None:
        super().__init__()
        torch.manual_seed(42)
        self.conv1 = nn.Conv1d(4, 8, kernel_size=7, padding=3)
        self.conv2 = nn.Conv1d(8, 2, kernel_size=5, padding=2)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        h = self.act(self.conv1(x))
        y = self.conv2(h)  # (B, 2, L)
        return {
            "h0": y[:, 0, :],
            "h1": y[:, 1, :],
            "scalar": y[:, 0, :].mean(dim=-1),
        }


class ToyTrackCNN(nn.Module):
    """Multi-channel 2-layer 1D ConvNet over numeric genomic tracks (upgrade to glm_pred)."""

    def __init__(self, in_channels: int = 2) -> None:
        super().__init__()
        torch.manual_seed(123)
        self.net = nn.Sequential(
            nn.Conv1d(in_channels, 6, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(6, 1, kernel_size=3, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # (B, 1, L_bins) -> (B,) scalar
        return self.net(x).mean(dim=(1, 2))


@pytest.fixture(scope="module")
def device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


@pytest.fixture(autouse=True)
def reset_example_db():
    pm.gdb_init_examples()
    pm.gvtrack_clear()
    if hasattr(pm, "gvtrack_cache_clear"):
        pm.gvtrack_cache_clear()
    pmnn.invalidate_chrom_size_cache()
    yield
    pm.gvtrack_clear()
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

    def shared(self, *heads: str) -> bool:
        """Every call that computes one of *heads* computes all of them."""
        want = set(heads)
        return all(want <= set(c) for c in self.calls if want & set(c))


def test_seq_cnn_parity_and_shared_cache(device: str):
    model = ToySeqCNN()
    runner = pmnn.gvtrack_create_model(
        "cnn_h0", model, input_type="seq", window=100, out_window=100,
        head="h0", reduce="mean", device=device,
    )
    pmnn.gvtrack_create_model(
        "cnn_h1", runner, input_type="seq", window=100, out_window=100,
        head="h1", reduce="max", device=device,
    )
    pmnn.gvtrack_create_model(
        "cnn_sc", runner, input_type="seq", window=100, out_window=100,
        head="scalar", device=device,
    )

    chrom0 = str(pm.gintervals_all()["chrom"].iloc[0])
    # Deliberately unsorted / overlapping intervals to verify row-order preservation
    iv = pd.DataFrame({
        "chrom": [chrom0, chrom0, chrom0, chrom0],
        "start": [5000, 1000, 3000, 1000],
        "end":   [5020, 1020, 3020, 1020],
    })

    spy = _HeadSpy(runner)
    res = pm.gextract(
        ["cnn_h0", "cnn_h1", "cnn_sc"],
        intervals=iv,
        iterator=iv,
        colnames=["h0", "h1", "sc"],
        progress=False,
    )
    assert res is not None and len(res) == 4
    # Profile and scalar heads all live natively on one runner and share every forward pass
    assert runner.track_names == ["h0", "h1", "scalar"]
    assert spy.shared("h0", "h1", "scalar") and spy.calls, spy.calls

    # Recover input row order via intervalID (A14)
    res_ord = res.sort_values("intervalID").reset_index(drop=True)

    # Independent manual reference via gseq_extract + .upper() + PyTorch
    mids = (iv["start"].to_numpy() + iv["end"].to_numpy()) // 2
    win_df = pd.DataFrame({"chrom": iv["chrom"], "start": mids - 50, "end": mids + 50})
    seqs = pm.gseq_extract(win_df)
    ohe = _onehot(seqs, 100)
    with torch.inference_mode():
        ref = model.to(device)(torch.from_numpy(ohe).to(device))
    # 20 bp interval maps to center [40:60] of 100 bp output window
    ref_h0 = ref["h0"][:, 40:60].mean(dim=1).cpu().numpy()
    ref_h1 = ref["h1"][:, 40:60].max(dim=1).values.cpu().numpy()
    ref_sc = ref["scalar"].cpu().numpy()

    np.testing.assert_allclose(res_ord["h0"].to_numpy(), ref_h0, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(res_ord["h1"].to_numpy(), ref_h1, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(res_ord["sc"].to_numpy(), ref_sc, rtol=1e-5, atol=1e-5)


def test_active_head_filtering(device: str):
    """pymisha passes heads= to ModelRunner.score so only heads used by the query are computed."""
    model = ToySeqCNN()
    runner = pmnn.gvtrack_create_model(
        "sp_h0", model, input_type="seq", window=100, out_window=100,
        head="h0", reduce="mean", device=device,
    )
    pmnn.gvtrack_create_model(
        "sp_h1", runner, input_type="seq", window=100, out_window=100,
        head="h1", reduce="mean", device=device,
    )
    pmnn.gvtrack_create_model(
        "sp_sc", runner, input_type="seq", window=100, out_window=100,
        head="scalar", device=device,
    )
    assert runner.track_names == ["h0", "h1", "scalar"]

    chrom0 = str(pm.gintervals_all()["chrom"].iloc[0])
    iv = pd.DataFrame({"chrom": [chrom0, chrom0], "start": [1000, 3000], "end": [1020, 3020]})

    # Warm pymisha's one-time geometry probe for this runner
    _ = pm.gextract("sp_h0", intervals=iv.iloc[:1], iterator=iv.iloc[:1], progress=False)
    if hasattr(pm, "gvtrack_cache_clear"):
        pm.gvtrack_cache_clear()

    spy = _HeadSpy(runner)
    _ = pm.gextract("sp_h0", intervals=iv, iterator=iv, progress=False)
    assert spy.calls == [["h0"]], f"Expected only ['h0'] computed, got {spy.calls}"

    spy.calls.clear()
    _ = pm.gextract(["sp_h0", "sp_sc"], intervals=iv, iterator=iv, progress=False)
    assert spy.calls == [["h0", "scalar"]], f"Expected ['h0', 'scalar'] computed, got {spy.calls}"

    spy.calls.clear()
    _ = pm.gextract("sp_sc", intervals=iv, iterator=iv, progress=False)
    assert spy.calls == [["scalar"]], f"Expected only ['scalar'] computed, got {spy.calls}"


def test_boundary_zero_padding(device: str):
    model = ToySeqCNN()
    pmnn.gvtrack_create_model(
        "cnn_edge", model, input_type="seq", window=100, out_window=100,
        head="scalar", device=device,
    )
    all_chr = pm.gintervals_all()
    chrom0 = str(all_chr["chrom"].iloc[0])
    clen = int(all_chr["end"].iloc[0])
    iv = pd.DataFrame({
        "chrom": [chrom0, chrom0],
        "start": [0, clen - 10],
        "end":   [10, clen],
    })
    res = pm.gextract("cnn_edge", intervals=iv, iterator=iv, colnames=["v"], progress=False)
    assert res is not None and len(res) == 2
    assert np.all(np.isfinite(res["v"].to_numpy()))

    # Verify exact zero-padded reference at start=0 (mid=5, win=[-45, 55))
    s_edge = pm.gseq_extract(pd.DataFrame({"chrom": [chrom0], "start": [0], "end": [55]}))[0]
    ohe_edge = _onehot([s_edge], 100, left_pads=np.array([45]))
    with torch.inference_mode():
        ref0 = float(model.to(device)(torch.from_numpy(ohe_edge).to(device))["scalar"][0].cpu())
    res_ord = res.sort_values("intervalID").reset_index(drop=True)
    np.testing.assert_allclose(res_ord["v"].iloc[0], ref0, rtol=1e-5, atol=1e-5)


def test_rc_average_and_swap_pairs(device: str):
    model = ToySeqCNN()
    runner = pmnn.GenericPyTorchRunner(
        model, in_window=100, out_window=100, device=device,
        rc_swap_pairs={"h0": "h1", "h1": "h0"},
    )
    pmnn.gvtrack_create_model(
        "cnn_rc", runner, input_type="seq", window=100, head="h0",
        reduce="mean", rc_average=True,
    )
    chrom0 = str(pm.gintervals_all()["chrom"].iloc[0])
    iv = pd.DataFrame({"chrom": [chrom0], "start": [2000], "end": [2020]})
    res = pm.gextract("cnn_rc", intervals=iv, iterator=iv, colnames=["v"], progress=False)

    seqs = pm.gseq_extract(pd.DataFrame({"chrom": [chrom0], "start": [1960], "end": [2060]}))
    x = torch.from_numpy(_onehot(seqs, 100)).to(device)
    with torch.inference_mode():
        y_f = model.to(device)(x)["h0"].cpu().numpy()
        y_r = model.to(device)(x.flip((1, 2)))["h1"].cpu().numpy()[..., ::-1]
    ref = float((0.5 * (y_f + y_r))[:, 40:60].mean())
    np.testing.assert_allclose(res["v"].iloc[0], ref, rtol=1e-5, atol=1e-5)


def test_gvtrack_iterator_shifts(device: str):
    model = ToySeqCNN()
    pmnn.gvtrack_create_model(
        "cnn_shift", model, input_type="seq", window=100, out_window=100,
        head="scalar", device=device,
    )
    pm.gvtrack_iterator("cnn_shift", sshift=50, eshift=50)
    pmnn.gvtrack_create_model(
        "cnn_plain", model, input_type="seq", window=100, out_window=100,
        head="scalar", device=device,
    )
    chrom0 = str(pm.gintervals_all()["chrom"].iloc[0])
    iv0 = pd.DataFrame({"chrom": [chrom0], "start": [3000], "end": [3020]})
    iv1 = pd.DataFrame({"chrom": [chrom0], "start": [3050], "end": [3070]})
    v0 = pm.gextract("cnn_shift", intervals=iv0, iterator=iv0, colnames=["v"], progress=False)["v"].iloc[0]
    v1 = pm.gextract("cnn_plain", intervals=iv1, iterator=iv1, colnames=["v"], progress=False)["v"].iloc[0]
    np.testing.assert_allclose(v0, v1, rtol=1e-6, atol=1e-6)


def test_grid_windows_from_chromosome_origin(device: str):
    """On a fixed-bin iterator the windows of a profile head tile the chromosome from 0 with
    the runner's stride; a bin covered by several output spans takes the span whose centre
    is nearest (ties to the lower start). Checked against a direct forward pass of every
    window, for a model whose output (60 bp) is the centre of its input (100 bp)."""
    base = ToySeqCNN()

    class TrimmedToySeqCNN(nn.Module):
        """Returns central 60 bp of a 100 bp input."""

        def __init__(self, inner: nn.Module) -> None:
            super().__init__()
            self.inner = inner

        def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
            y = self.inner(x)
            return {"h0": y["h0"][:, 20:80], "scalar": y["scalar"]}

    model = TrimmedToySeqCNN(base).to(device)
    chrom0 = str(pm.gintervals_all()["chrom"].iloc[0])
    lo, hi = 10_000, 12_000

    def reference(stride: int) -> np.ndarray:
        """1 bp predictions over [lo, hi) from the chromosome-origin grid of stride."""
        k_all = np.arange((lo - 60) // stride, hi // stride + 2)
        k_all = k_all[k_all >= 0]
        seq_starts = k_all * stride + 30 - 50  # output span [k*stride, k*stride + 60)
        seqs = pm.gseq_extract(pd.DataFrame({"chrom": chrom0, "start": seq_starts, "end": seq_starts + 100}))
        with torch.inference_mode():
            out = model(torch.from_numpy(_onehot(seqs, 100)).to(device))["h0"].cpu().numpy()
        pos = np.arange(lo, hi)
        vals = np.empty(len(pos))
        for i, p in enumerate(pos):
            ks = [j for j, k in enumerate(k_all) if k * stride <= p < k * stride + 60]
            j = min(ks, key=lambda j: (abs(2 * p + 1 - 2 * (k_all[j] * stride + 30)), k_all[j]))
            vals[i] = out[j, p - k_all[j] * stride]
        return vals

    scope = pd.DataFrame({"chrom": [chrom0], "start": [lo], "end": [hi]})
    for stride in (None, 30, 20):
        pm.gvtrack_clear()
        runner = pmnn.GenericPyTorchRunner(model, in_window=100, out_window=60, device=device, batch_size=8)
        sizes: list[int] = []
        orig = runner.predict_windows
        runner.predict_windows = lambda x, h, rc_average=False: (sizes.append(len(x)), orig(x, h, rc_average=rc_average))[1]
        pmnn.gvtrack_create_model("g_h0", runner, head="h0", stride=stride)
        df = pm.gextract("g_h0", intervals=scope, iterator=20, colnames=["v"], progress=False)
        ref = reference(60 if stride is None else stride).reshape(-1, 20).mean(axis=1)
        assert len(df) == 100
        np.testing.assert_allclose(df["v"].to_numpy(), ref, rtol=1e-5, atol=1e-5)
        assert max(sizes) <= 8  # the runner's batch_size bounds every score call
        # A sub-range gives the same values (no dependence on the query)
        sub = pm.gextract("g_h0", intervals=pd.DataFrame({"chrom": [chrom0], "start": [lo + 1000], "end": [hi]}),
                          iterator=20, colnames=["v"], progress=False)
        np.testing.assert_allclose(sub["v"].to_numpy(), df["v"].to_numpy()[50:], rtol=1e-6, atol=1e-6)
        summ = pm.gsummary("g_h0", intervals=scope, iterator=20)
        np.testing.assert_allclose(float(summ["Sum"]), float(df["v"].sum()), rtol=1e-5, atol=1e-4)

    # An odd number of output bins is accepted
    pm.gvtrack_clear()
    pmnn.gvtrack_create_model(
        "odd", lambda x: torch.ones((len(x), 5), device=x.device), window=10, out_window=5, device=device
    )
    odd = pm.gextract("odd", intervals=scope, iterator=20, progress=False)
    np.testing.assert_allclose(odd["odd"].to_numpy(), 1.0)


def test_model_output_cache_and_cache_key(device: str):
    """With a cache_key pymisha scores a window once per session; the key follows the
    settings that change the output, and a runner without one is not cached."""
    if not hasattr(pm, "gvtrack_cache_clear"):
        pytest.skip("pymisha without the model output cache")
    pm.gvtrack_cache_clear()
    model = ToySeqCNN()
    kw = dict(in_window=100, out_window=100, device=device, track_names=["h0", "h1"])
    runner = pmnn.GenericPyTorchRunner(model, cache_key="toy", **kw)
    assert pmnn.GenericPyTorchRunner(model, **kw).cache_key is None
    other = pmnn.GenericPyTorchRunner(model, cache_key="toy", rc_average=True, **kw)
    assert runner.cache_key != other.cache_key and hash(runner.cache_key) is not None

    chrom0 = str(pm.gintervals_all()["chrom"].iloc[0])
    scope = pd.DataFrame({"chrom": [chrom0], "start": [10_000], "end": [12_000]})
    pm.gvtrack_create("c_h0", runner, head="h0")
    pm.gvtrack_create("c_h0max", runner, head="h0", func="max")
    first = pm.gextract("c_h0", intervals=scope, iterator=20, progress=False)
    assert runner.n_windows_scored >= 20
    runner.reset_stats()
    again = pm.gextract(["c_h0", "c_h0max"], intervals=scope, iterator=20, progress=False)
    assert runner.n_windows_scored <= 1  # at most pymisha's probe of the output size
    np.testing.assert_array_equal(first["c_h0"].to_numpy(), again["c_h0"].to_numpy())

    runner.cache_key = None  # switched off: scored again
    assert runner.cache_key is None
    pm.gextract("c_h0", intervals=scope, iterator=20, progress=False)
    assert runner.n_windows_scored >= 20
    pm.gvtrack_cache_clear()

    # A runner loaded from a file is keyed by the file; views add their selection
    with tempfile.NamedTemporaryFile(suffix=".pt") as fh:
        fh.write(b"weights")
        fh.flush()
        from pymisha_nn.engine import _file_identity

        ident = _file_identity(fh.name)
        assert ident is not None and ident[1] == 7
        loaded = pmnn.GenericPyTorchRunner(model, **kw)
        loaded._checkpoint_id = ident
        assert loaded.cache_key is not None and ident in loaded.cache_key
    assert _file_identity(None) is None and _file_identity("/no/such/file") is None


def test_knockout_with_edits(device: str):
    """Profile and scalar heads with edits= predict the edited genome next to the reference,
    including windows that overhang chromosome start (zero-padded without midpoint drift)."""
    import inspect

    if "edits" not in inspect.signature(pm.gvtrack_create).parameters:
        pytest.skip("pymisha without edits=")
    model = ToySeqCNN()
    runner = pmnn.GenericPyTorchRunner(model, in_window=100, out_window=100, device=device, track_names=["h0"])
    chrom0 = str(pm.gintervals_all()["chrom"].iloc[0])
    site_mid = pd.DataFrame({"chrom": [chrom0], "start": [5040], "end": [5060]})
    site_edge = pd.DataFrame({"chrom": [chrom0], "start": [10], "end": [30]})
    ko = pd.concat(
        [pm.gseq_edit_implant(site_edge, "A" * 20), pm.gseq_edit_implant(site_mid, "A" * 20)],
        ignore_index=True,
    )
    pm.gvtrack_create("ko_ref", runner, head="h0")
    pm.gvtrack_create("ko_alt", runner, head="h0", edits=ko)
    # Scalar head is also a native model source on the same runner
    pmnn.gvtrack_create_model("ko_s_ref", runner, head="scalar")
    pmnn.gvtrack_create_model("ko_s_alt", runner, head="scalar", edits=ko)
    iv = pd.DataFrame({
        "chrom": chrom0,
        "start": [5040, 9040, 5090, 10],
        "end":   [5060, 9060, 5110, 30],
    })
    res = pm.gextract(["ko_ref", "ko_alt", "ko_s_ref", "ko_s_alt"], intervals=iv, iterator=iv, progress=False)
    res = res.sort_values("intervalID").reset_index(drop=True)

    def fwd(start: int, edited: bool, edit_lo: int = 5040, edit_hi: int = 5060) -> dict[str, torch.Tensor]:
        c_start = max(start, 0)
        left_pad = c_start - start
        seq = pm.gseq_extract(pd.DataFrame({"chrom": [chrom0], "start": [c_start], "end": [start + 100]}))[0]
        if edited:
            lo = max(edit_lo - c_start, 0)
            hi = min(edit_hi - c_start, len(seq))
            if hi > lo:
                seq = seq[:lo] + "A" * (hi - lo) + seq[hi:]
        lp = np.array([left_pad], dtype=np.int64) if left_pad > 0 else None
        x = torch.from_numpy(_onehot([seq], 100, left_pads=lp)).to(device)
        with torch.inference_mode():
            return {k: v.cpu() for k, v in model.to(device)(x).items()}

    # Profile head: window 5000..5100 holds [5040, 5060) at bins 40..60
    np.testing.assert_allclose(res["ko_ref"].iloc[0], float(fwd(5000, False)["h0"][0, 40:60].mean()), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(res["ko_alt"].iloc[0], float(fwd(5000, True)["h0"][0, 40:60].mean()), rtol=1e-5, atol=1e-5)
    assert abs(res["ko_alt"].iloc[0] - res["ko_ref"].iloc[0]) > 1e-3
    assert res["ko_alt"].iloc[1] == res["ko_ref"].iloc[1]  # window untouched by edits
    # Scalar head: windows 5000..5100 (row 0) and 5050..5150 (row 2) meet the mid edit
    for i, start in ((0, 5000), (2, 5050)):
        np.testing.assert_allclose(res["ko_s_ref"].iloc[i], float(fwd(start, False)["scalar"][0]), rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(res["ko_s_alt"].iloc[i], float(fwd(start, True)["scalar"][0]), rtol=1e-5, atol=1e-5)
        assert abs(res["ko_s_alt"].iloc[i] - res["ko_s_ref"].iloc[i]) > 1e-4
    assert res["ko_s_alt"].iloc[1] == res["ko_s_ref"].iloc[1]
    # Chromosome-start boundary row [10, 30): window [-30, 70) zero-padded on [-30, 0), no midpoint drift!
    ref_edge = fwd(-30, False, 10, 30)
    alt_edge = fwd(-30, True, 10, 30)
    np.testing.assert_allclose(res["ko_ref"].iloc[3], float(ref_edge["h0"][0, 40:60].mean()), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(res["ko_alt"].iloc[3], float(alt_edge["h0"][0, 40:60].mean()), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(res["ko_s_ref"].iloc[3], float(ref_edge["scalar"][0]), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(res["ko_s_alt"].iloc[3], float(alt_edge["scalar"][0]), rtol=1e-5, atol=1e-5)


def test_track_input_cnn_parity(device: str):
    """Multi-track input 2-layer CNNs: both scalar (B,) and spatial (B, L_bins) outputs
    vs independent reference, plus fill_nan=nan handling."""
    model = ToyTrackCNN(in_channels=2)
    pmnn.gvtrack_create_model(
        "track_cnn",
        model,
        input_type="tracks",
        tracks=["dense_track", "sparse_track"],
        track_binsize=20,
        window=200,  # 10 bins of 20 bp
        fill_nan=0.0,
        device=device,
    )
    chrom0 = str(pm.gintervals_all()["chrom"].iloc[0])
    iv = pd.DataFrame({
        "chrom": [chrom0, chrom0],
        "start": [10_000, 20_000],
        "end":   [10_020, 20_020],
    })
    res = pm.gextract("track_cnn", intervals=iv, iterator=iv, colnames=["v"], progress=False)
    res_ord = res.sort_values("intervalID").reset_index(drop=True)

    # Independent reference built directly from pm.gextract on the exact 10
    # interval-relative 20 bp bins (no circular call to extract_track_windows_tensor)
    mids = (iv["start"].to_numpy() + iv["end"].to_numpy()) // 2
    x_rows = []
    for c, m in zip(iv["chrom"], mids):
        b_starts = (int(m) - 100) + 20 * np.arange(10, dtype=np.int64)
        bins_df = pd.DataFrame({"chrom": [c] * 10, "start": b_starts, "end": b_starts + 20})
        ex = pm.gextract(
            ["dense_track", "sparse_track"], intervals=bins_df, iterator=bins_df,
            colnames=["t0", "t1"], progress=False,
        ).sort_values("intervalID").reset_index(drop=True)
        arr = np.nan_to_num(ex[["t0", "t1"]].to_numpy(dtype=np.float32), nan=0.0).T  # (2, 10)
        x_rows.append(arr)
    x_ref = np.stack(x_rows, axis=0)
    with torch.inference_mode():
        ref = model.to(device)(torch.from_numpy(x_ref).to(device)).cpu().numpy()
    np.testing.assert_allclose(res_ord["v"].to_numpy(), ref, rtol=1e-5, atol=1e-5)

    # Spatial-output track CNN: (B, C, L_bins) -> (B, L_bins), out_bin_size defaults to track_binsize
    class SpatialTrackCNN(nn.Module):
        def __init__(self, in_channels: int = 2) -> None:
            super().__init__()
            torch.manual_seed(456)
            self.net = nn.Sequential(
                nn.Conv1d(in_channels, 4, kernel_size=3, padding=1),
                nn.GELU(),
                nn.Conv1d(4, 1, kernel_size=3, padding=1),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.net(x)[:, 0, :]

    sp_model = SpatialTrackCNN(in_channels=2)
    sp_runner = pmnn.gvtrack_create_model(
        "track_cnn_sp",
        sp_model,
        input_type="tracks",
        tracks=["dense_track", "sparse_track"],
        track_binsize=20,
        window=200,
        reduce="mean",
        fill_nan=0.0,
        device=device,
    )
    pmnn.gvtrack_create_model(
        "track_cnn_sp_max",
        sp_runner,
        input_type="tracks",
        tracks=["dense_track", "sparse_track"],
        track_binsize=20,
        reduce="max",
        fill_nan=0.0,
    )
    assert sp_runner.out_bin_size == 20 and sp_runner.out_window == 10
    # 40 bp interval [10_000, 10_040) -> center 10_020 -> window [9920, 10_120) -> bins [4:6]
    iv_sp = pd.DataFrame({"chrom": [chrom0], "start": [10_000], "end": [10_040]})
    res_sp = pm.gextract(
        ["track_cnn_sp", "track_cnn_sp_max"],
        intervals=iv_sp,
        iterator=iv_sp,
        colnames=["v_mean", "v_max"],
        progress=False,
    )
    b_starts_sp = 9920 + 20 * np.arange(10, dtype=np.int64)
    bins_sp = pd.DataFrame({"chrom": [chrom0] * 10, "start": b_starts_sp, "end": b_starts_sp + 20})
    ex_sp = pm.gextract(
        ["dense_track", "sparse_track"], intervals=bins_sp, iterator=bins_sp,
        colnames=["t0", "t1"], progress=False,
    ).sort_values("intervalID").reset_index(drop=True)
    x_sp_ref = np.nan_to_num(ex_sp[["t0", "t1"]].to_numpy(dtype=np.float32), nan=0.0).T[None, :, :]
    with torch.inference_mode():
        y_sp_ref = sp_model.to(device)(torch.from_numpy(x_sp_ref).to(device)).cpu().numpy()
    np.testing.assert_allclose(res_sp["v_mean"].iloc[0], float(y_sp_ref[0, 4:6].mean()), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(res_sp["v_max"].iloc[0], float(y_sp_ref[0, 4:6].max()), rtol=1e-5, atol=1e-5)

    # fill_nan=nan must not crash with invalid expression syntax
    x_nan = pmnn.extract_track_windows_tensor(
        pm, ["sparse_track"], np.array([chrom0], dtype=object),
        np.array([10_000], dtype=np.int64), 200, binsize=20, fill_nan=float("nan"),
    )
    assert x_nan.shape == (1, 1, 10)


def test_all_pymisha_verbs(device: str):
    """Verify gscreen, gsummary, gquantiles, gcor, gdist all work on model vtracks."""
    model = ToySeqCNN()
    pmnn.gvtrack_create_model(
        "cnn_v", model, input_type="seq", window=100, out_window=100,
        head="h0", reduce="mean", device=device,
    )
    chrom0 = str(pm.gintervals_all()["chrom"].iloc[0])
    scope = pd.DataFrame({"chrom": [chrom0], "start": [10_000], "end": [12_000]})

    summ = pm.gsummary("cnn_v", intervals=scope, iterator=20)
    assert summ["Total intervals"] == 100
    assert summ["NaN intervals"] == 0

    q = pm.gquantiles("cnn_v", percentiles=[0.5, 0.9], intervals=scope, iterator=20)
    q_vals = np.asarray(q, dtype=float).ravel()
    assert len(q_vals) == 2 and q_vals[1] >= q_vals[0]

    hits = pm.gscreen(f"cnn_v > {q_vals[0]:.6f}", intervals=scope, iterator=20)
    assert hits is not None and len(hits) > 0

    cor = pm.gcor("cnn_v", "np.where(np.isnan(dense_track), 0, dense_track)", intervals=scope, iterator=20)
    assert np.isfinite(float(np.asarray(cor).ravel()[0]))

    dist = pm.gdist("cnn_v", [-np.inf, q_vals[0], np.inf], intervals=scope, iterator=20)
    assert int(np.sum(dist)) == 100


def test_gextract_variants_explicit_table(device: str):
    """Explicit variants and variants=None saturation on BOTH profile and scalar heads:
    .ref and .alt are the model on the window centred on the row, unedited and edited."""
    model = ToySeqCNN()
    runner = pmnn.gvtrack_create_model(
        "cnn_var", model, input_type="seq", window=100, out_window=100,
        head="h0", reduce="mean", device=device,
    )
    pmnn.gvtrack_create_model("cnn_var_sc", runner, head="scalar")

    chrom0 = str(pm.gintervals_all()["chrom"].iloc[0])
    iv = pd.DataFrame({"chrom": [chrom0], "start": [5000], "end": [5001]})
    seq = pm.gseq_extract(pd.DataFrame({"chrom": [chrom0], "start": [4950], "end": [5050]}))[0]
    ref_base = seq[50].upper()
    alts = [b for b in "ACGT" if b != ref_base]
    # Saturation mutagenesis is an explicit table of the 3 alternatives at each position
    variants = pd.DataFrame({"chrom": chrom0, "start": 5000, "ref": ref_base, "alt": alts})

    from pymisha import variants as pm_variants

    res = pm.gextract_variants("cnn_var", intervals=iv, variants=variants, iterator=iv)
    res2 = pm_variants.gextract_variants("cnn_var", intervals=iv, variants=variants, iterator=iv)
    assert res is not None and len(res) == 3
    pd.testing.assert_frame_equal(res, res2)

    # Scalar head is natively supported by gextract_variants (alone or alongside profile heads)
    res_sc = pm.gextract_variants("cnn_var_sc", intervals=iv, variants=variants, iterator=iv)
    assert res_sc is not None and len(res_sc) == 3

    ohe_ref = _onehot([seq], 100)
    base_map = {"A": 0, "C": 1, "G": 2, "T": 3}
    with torch.inference_mode():
        out_ref = model.to(device)(torch.from_numpy(ohe_ref).to(device))
        y_ref = float(out_ref["h0"][0, 50].cpu())
        sc_ref = float(out_ref["scalar"][0].cpu())
    for (_, row), (_, row_sc) in zip(res.iterrows(), res_sc.iterrows(), strict=True):
        ohe_alt = ohe_ref.copy()
        ohe_alt[0, :, 50] = 0.0
        ohe_alt[0, base_map[row["alt"]], 50] = 1.0
        with torch.inference_mode():
            out_alt = model.to(device)(torch.from_numpy(ohe_alt).to(device))
            y_alt = float(out_alt["h0"][0, 50].cpu())
            sc_alt = float(out_alt["scalar"][0].cpu())
        np.testing.assert_allclose(row["cnn_var.ref"], y_ref, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(row["cnn_var.alt"], y_alt, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(row_sc["cnn_var_sc.ref"], sc_ref, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(row_sc["cnn_var_sc.alt"], sc_alt, rtol=1e-5, atol=1e-5)

    # variants=None is every substitution in the row itself: the same three here
    sat = pm.gextract_variants("cnn_var", intervals=iv, iterator=iv)
    sat_sc = pm.gextract_variants("cnn_var_sc", intervals=iv, iterator=iv)
    key = ["pos", "alt"]
    pd.testing.assert_frame_equal(
        sat.sort_values(key).reset_index(drop=True)[[*key, "cnn_var.ref", "cnn_var.alt"]],
        res.sort_values(key).reset_index(drop=True)[[*key, "cnn_var.ref", "cnn_var.alt"]],
    )
    pd.testing.assert_frame_equal(
        sat_sc.sort_values(key).reset_index(drop=True)[[*key, "cnn_var_sc.ref", "cnn_var_sc.alt"]],
        res_sc.sort_values(key).reset_index(drop=True)[[*key, "cnn_var_sc.ref", "cnn_var_sc.alt"]],
    )

    # reduce="sum" on a scalar sequence head must be refused upfront
    raised_sum = False
    try:
        pmnn.gvtrack_create_model("cnn_bad_sc_sum", model, window=100, head="scalar", reduce="sum", device=device)
    except ValueError:
        raised_sum = True
    assert raised_sum and "cnn_bad_sc_sum" not in pm.gvtrack_ls()


def test_no_pymisha_patching(device: str):
    """Registering and querying model vtracks changes no pymisha function or setting."""
    from pymisha import extract as pm_extract
    from pymisha import variants as pm_variants

    before = {n: getattr(pm, n) for n in dir(pm) if callable(getattr(pm, n))}
    prev_mt = pm.CONFIG.get("multitasking", True)

    model = ToySeqCNN()
    runner = pmnn.gvtrack_create_model("np_h0", model, window=100, head="h0", device=device)
    pmnn.gvtrack_create_model("np_sc", runner, head="scalar")
    chrom0 = str(pm.gintervals_all()["chrom"].iloc[0])
    iv = pd.DataFrame({"chrom": [chrom0], "start": [5000], "end": [5020]})
    pm.gextract(["np_h0", "np_sc"], intervals=iv, iterator=iv, progress=False)

    after = {n: getattr(pm, n) for n in dir(pm) if callable(getattr(pm, n))}
    assert all(after[n] is before[n] for n in before), [n for n in before if after[n] is not before[n]]
    assert pm.gextract is pm_extract.gextract
    assert pm.gextract_variants is pm_variants.gextract_variants
    assert pm.CONFIG.get("multitasking", True) == prev_mt
    assert not hasattr(pm, "gvtrack_create_model")


def test_validation_and_gvtrack_filter(device: str):
    """Vtrack name/clash validation, and gvtrack_filter masking part of a model vtrack."""
    model = ToySeqCNN()
    for bad_name in ("", "1bad", "bad-name", "has space"):
        raised = False
        try:
            pmnn.gvtrack_create_model(bad_name, model, window=100, head="h0", device=device)
        except ValueError:
            raised = True
        assert raised, f"Expected ValueError for invalid vtrack name {bad_name!r}"

    # Clash with an existing regular track in example DB
    raised = False
    try:
        pmnn.gvtrack_create_model("dense_track", model, window=100, head="h0", device=device)
    except ValueError:
        raised = True
    assert raised, "Expected ValueError when vtrack clashes with existing regular track"

    # Clash with existing intervals set (if example DB has any)
    existing_ivs = pm.gintervals_ls()
    if existing_ivs:
        raised = False
        try:
            pmnn.gvtrack_create_model(existing_ivs[0], model, window=100, head="h0", device=device)
        except ValueError:
            raised = True
        assert raised, f"Expected ValueError when vtrack clashes with intervals set {existing_ivs[0]!r}"

    # gvtrack_filter masks the filtered part, as for any value source: [5000, 5020) is
    # output bins 40..59 of the centred window; the filter keeps 50..59
    def ramp(x: torch.Tensor) -> torch.Tensor:
        return torch.arange(x.shape[-1], device=x.device, dtype=x.dtype).expand(len(x), -1)

    pmnn.gvtrack_create_model("filt_vt", ramp, window=100, device=device)
    chrom0 = str(pm.gintervals_all()["chrom"].iloc[0])
    filt = pd.DataFrame({"chrom": [chrom0], "start": [5000], "end": [5010]})
    pm.gvtrack_filter("filt_vt", filt)
    iv = pd.DataFrame({"chrom": [chrom0], "start": [5000], "end": [5020]})
    v = float(pm.gextract("filt_vt", intervals=iv, iterator=iv, progress=False).iloc[0, 3])
    np.testing.assert_allclose(v, 54.5)


def test_user_python_vars_in_expressions(device: str):
    """Python variables in expression strings resolve from the caller across pymisha
    verbs, both without and with model vtracks, and nothing else leaks in."""
    chrom0 = str(pm.gintervals_all()["chrom"].iloc[0])
    iv = pd.DataFrame({"chrom": [chrom0], "start": [0], "end": [10_000]})
    thr = 0.2  # noqa: F841
    k = 3.0  # noqa: F841
    args = 2.5  # noqa: F841
    breaks = [0.0, 0.1, 0.2, 0.5, 1.0]

    # 1. Non-model track queries using local Python variables
    df_e = pm.gextract("dense_track * k", intervals=iv, iterator=50, colnames=["v"], progress=False)
    df_e_ref = pm.gextract("dense_track * k", intervals=iv, iterator=50, colnames=["v"], progress=False, vars={"k": 3.0})
    np.testing.assert_allclose(df_e["v"].to_numpy(), df_e_ref["v"].to_numpy(), equal_nan=True)

    # A variable named 'args' resolves to the caller's float
    df_args = pm.gextract("dense_track * args", intervals=iv, iterator=50, colnames=["v"], progress=False)
    df_args_ref = pm.gextract("dense_track * 2.5", intervals=iv, iterator=50, colnames=["v"], progress=False)
    np.testing.assert_allclose(df_args["v"].to_numpy(), df_args_ref["v"].to_numpy(), equal_nan=True)

    sc = pm.gscreen("dense_track > thr", intervals=iv, iterator=50)
    sc_ref = pm.gscreen("dense_track > thr", intervals=iv, iterator=50, vars={"thr": 0.2})
    assert (sc is None) == (sc_ref is None)
    if sc is not None:
        assert len(sc) == len(sc_ref)

    su = pm.gsummary("dense_track * k", intervals=iv, iterator=50)
    su_ref = pm.gsummary("dense_track * k", intervals=iv, iterator=50, vars={"k": 3.0})
    np.testing.assert_allclose(float(su["Sum"]), float(su_ref["Sum"]))

    q = pm.gquantiles("dense_track * k", [0.5, 0.9], intervals=iv, iterator=50)
    q_ref = pm.gquantiles("dense_track * k", [0.5, 0.9], intervals=iv, iterator=50, vars={"k": 3.0})
    np.testing.assert_allclose(np.asarray(q, dtype=float), np.asarray(q_ref, dtype=float), equal_nan=True)

    gd = pm.gdist("dense_track * k", breaks, intervals=iv, iterator=50)
    gd_ref = pm.gdist("dense_track * k", breaks, intervals=iv, iterator=50, vars={"k": 3.0})
    np.testing.assert_array_equal(gd, gd_ref)

    mat = pm.gextract_matrix("dense_track * k", intervals=iv, iterator=50)
    mat_ref = pm.gextract_matrix("dense_track * 3.0", intervals=iv, iterator=50)
    np.testing.assert_allclose(mat, mat_ref, equal_nan=True)

    # An undefined variable fails
    raised_unk = False
    try:
        pm.gextract("dense_track * active", intervals=iv, iterator=50, progress=False)
    except ValueError:
        raised_unk = True
    assert raised_unk, "undefined variable 'active' resolved to something"

    # 2. Model vtrack queries using local Python variables across all verbs
    pmnn.gvtrack_create_model("v_var", ToySeqCNN(), window=100, out_window=100, head="h0", device=device)
    iv2 = pd.DataFrame({"chrom": [chrom0], "start": [10_000], "end": [11_000]})
    scale = 2.0  # noqa: F841
    m_df = pm.gextract("v_var * scale", intervals=iv2, iterator=100, colnames=["v"], progress=False)
    m_ref = pm.gextract("v_var * 2.0", intervals=iv2, iterator=100, colnames=["v"], progress=False)
    np.testing.assert_allclose(m_df["v"].to_numpy(), m_ref["v"].to_numpy(), rtol=1e-5, atol=1e-5)

    m_su = pm.gsummary("v_var * scale", intervals=iv2, iterator=100)
    np.testing.assert_allclose(float(m_su["Sum"]), float(m_ref["v"].sum()), rtol=1e-5, atol=1e-4)

    m_q = pm.gquantiles("v_var * scale", [0.5], intervals=iv2, iterator=100)
    cutoff = float(np.asarray(m_q, dtype=float).ravel()[0])  # noqa: F841
    m_sc = pm.gscreen("v_var * scale > cutoff", intervals=iv2, iterator=100)
    assert m_sc is not None and len(m_sc) > 0

    m_mat = pm.gextract_matrix("v_var * scale", intervals=iv2, iterator=100)
    np.testing.assert_allclose(m_mat.ravel(), m_ref["v"].to_numpy(), rtol=1e-5, atol=1e-5)


def test_cherimoya_multigroup_signal_groups_mapping(device: str):
    """CherimoyaRunner maps track_idx across multi-group signal_groups=[2, 3] AND
    normalizes multi-channel (stranded) groups with one joint softmax across channels*length."""

    class MockCherimoya(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.signal_groups = [2, 3]
            self.trimming = 50

        def forward(self, x: torch.Tensor):
            b = x.shape[0]
            # 5 profile tracks with distinct logits across channels & positions, 2 group counts
            pos = torch.linspace(-1.0, 1.0, 100, device=x.device)
            prof = torch.zeros((b, 5, 100), dtype=torch.float32, device=x.device)
            for t in range(5):
                prof[:, t, :] = float(t) * 0.5 + pos
            cnts = torch.tensor([[3.0, 5.0]], dtype=torch.float32, device=x.device).expand(b, 2)
            return prof, cnts

    mock = MockCherimoya()
    r0 = pmnn.CherimoyaRunner(mock, track_idx=0, in_window=200, out_window=100, device=device)
    r1 = pmnn.CherimoyaRunner(mock, track_idx=1, in_window=200, out_window=100, device=device)
    r3 = pmnn.CherimoyaRunner(mock, track_idx=3, in_window=200, out_window=100, device=device)
    assert r0.group_idx == 0 and r1.group_idx == 0 and r3.group_idx == 1
    x = np.zeros((2, 4, 200), dtype=np.float32)
    o0 = r0.predict_windows(x, ["count", "profile", "profile_prob", "profile_counts"])
    o1 = r1.predict_windows(x, ["count", "profile", "profile_prob", "profile_counts"])
    o3 = r3.predict_windows(x, ["count", "profile"])
    np.testing.assert_allclose(o0["count"], [3.0, 3.0])
    np.testing.assert_allclose(o3["count"], [5.0, 5.0])
    # Stranded group [2] (tracks 0 & 1): joint softmax sums to 1.0 across both strands,
    # and summed profile_counts equals expm1(count)!
    prob_sum = o0["profile_prob"].sum(axis=-1) + o1["profile_prob"].sum(axis=-1)
    cnt_sum = o0["profile_counts"].sum(axis=-1) + o1["profile_counts"].sum(axis=-1)
    np.testing.assert_allclose(prob_sum, [1.0, 1.0], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(cnt_sum, np.expm1(o0["count"]), rtol=1e-5, atol=1e-4)
    # Channel 1 had higher logits (+0.5) than channel 0, so it must carry >50% of the mass
    assert float(o1["profile_prob"][0].sum()) > float(o0["profile_prob"][0].sum())
    assert pmnn.__version__ == "0.6.0"


def test_gtrack_create_from_model_multihead(device: str):
    """Materialize 2 CNN heads, sharing forward passes, into a temporary isolated misha DB."""
    src_db = pm.gdb_info()["path"]
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_db = os.path.join(tmpdir, "db_copy")
        shutil.copytree(src_db, tmp_db)
        pm.gsetroot(tmp_db)
        pmnn.invalidate_chrom_size_cache()
        pm.gvtrack_clear()

        model = ToySeqCNN()
        runner = pmnn.gvtrack_create_model(
            "m_h0", model, input_type="seq", window=100, out_window=100,
            head="h0", reduce="mean", device=device,
        )
        pmnn.gvtrack_create_model(
            "m_h1", runner, input_type="seq", window=100, out_window=100,
            head="h1", reduce="mean", device=device,
        )

        chrom0 = str(pm.gintervals_all()["chrom"].iloc[0])
        scope = pd.DataFrame({"chrom": [chrom0], "start": [10_000], "end": [12_000]})
        spy = _HeadSpy(runner)
        created = pmnn.gtrack_create_from_model(
            {"pred.h0": "m_h0", "pred.h1": "m_h1"},
            description="Toy CNN materialized heads",
            intervals=scope,
            binsize=20,
            overwrite=True,
            attrs={"model": "ToySeqCNN", "source": "pymisha_nn"},
        )
        assert created == ["pred.h0", "pred.h1"]
        assert spy.shared("h0", "h1") and spy.calls  # both heads from the same forward passes
        assert pm.gtrack_exists("pred.h0") and pm.gtrack_exists("pred.h1")
        assert pm.gtrack_attr_get("pred.h0", "model") == "ToySeqCNN"

        # Compare materialized tracks against live vtrack values
        cmp = pm.gextract(
            ["pred.h0", "m_h0", "pred.h1", "m_h1"],
            intervals=scope,
            iterator=20,
            colnames=["t0", "v0", "t1", "v1"],
            progress=False,
        )
        np.testing.assert_allclose(cmp["t0"].to_numpy(), cmp["v0"].to_numpy(), rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(cmp["t1"].to_numpy(), cmp["v1"].to_numpy(), rtol=1e-5, atol=1e-5)

        # Safe overwrite: an exception during GPU compute must NOT destroy existing track!
        class FailingModel(nn.Module):
            def forward(self, x):
                if len(x) > 1:  # single-window probes pass, the real batches fail
                    raise RuntimeError("simulated GPU OOM during materialization")
                return torch.zeros((len(x), x.shape[-1]), device=x.device)

        pmnn.gvtrack_create_model("m_fail", FailingModel(), window=100, out_window=100, device=device)
        raised_fail = False
        try:
            pmnn.gtrack_create_from_model(
                {"pred.h0": "m_fail"},
                description="should fail safely",
                intervals=scope,
                binsize=20,
                overwrite=True,
            )
        except RuntimeError:
            raised_fail = True
        assert raised_fail
        assert pm.gtrack_exists("pred.h0"), "Existing track was destroyed on failed overwrite!"
        after = pm.gextract("pred.h0", intervals=scope, iterator=20, colnames=["t0"], progress=False)
        np.testing.assert_allclose(after["t0"].to_numpy(), cmp["t0"].to_numpy(), rtol=1e-6, atol=1e-6)

        # Sparse materialization path
        sp_iv = pd.DataFrame({"chrom": [chrom0, chrom0], "start": [10_000, 11_000], "end": [10_040, 11_040]})
        pmnn.gtrack_create_from_model(
            {"pred.sp0": "m_h0", "pred.sp1": "m_h1"},
            description="Sparse CNN tracks",
            intervals=sp_iv,
            sparse=True,
            overwrite=True,
        )
        sp_cmp = pm.gextract(
            ["pred.sp0", "m_h0", "pred.sp1", "m_h1"], intervals=sp_iv, iterator=sp_iv,
            colnames=["t0", "v0", "t1", "v1"], progress=False,
        )
        np.testing.assert_allclose(sp_cmp["t0"].to_numpy(), sp_cmp["v0"].to_numpy(), rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(sp_cmp["t1"].to_numpy(), sp_cmp["v1"].to_numpy(), rtol=1e-5, atol=1e-5)

        # Rollback safety: if the 2nd destination gtrack_mv fails mid-swap (staged Sparse route),
        # BOTH original pred.sp0 and pred.sp1 must be restored intact with no leftover temp/backup tracks!
        orig_mv = pm.gtrack_mv

        def _failing_second_dest_mv(src: str, dest: str) -> None:
            if src.startswith("pmnn_tmp_") and dest == "pred.sp1":
                raise RuntimeError("simulated disk error on 2nd track swap")
            orig_mv(src, dest)

        pm.gtrack_mv = _failing_second_dest_mv
        raised_swap = False
        try:
            pmnn.gtrack_create_from_model(
                {"pred.sp0": "m_h1", "pred.sp1": "m_h0"},  # deliberately swapped heads
                description="should roll back cleanly",
                intervals=sp_iv,
                sparse=True,
                overwrite=True,
            )
        except RuntimeError:
            raised_swap = True
        finally:
            pm.gtrack_mv = orig_mv
        assert raised_swap
        assert pm.gtrack_exists("pred.sp0") and pm.gtrack_exists("pred.sp1")
        rb = pm.gextract(["pred.sp0", "pred.sp1"], intervals=sp_iv, iterator=sp_iv, colnames=["t0", "t1"], progress=False)
        np.testing.assert_allclose(rb["t0"].to_numpy(), sp_cmp["t0"].to_numpy(), rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(rb["t1"].to_numpy(), sp_cmp["t1"].to_numpy(), rtol=1e-6, atol=1e-6)
        assert not any(t.startswith("pmnn_") for t in pm.gtrack_ls())


def test_gtrack_create_from_model_routes(device: str):
    """The native route (pm.gtrack_create_from_model), the Dense route and defval all write
    the values gextract gives for the virtual tracks."""
    from unittest.mock import patch

    src_db = pm.gdb_info()["path"]
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_db = os.path.join(tmpdir, "db_copy")
        shutil.copytree(src_db, tmp_db)
        pm.gsetroot(tmp_db)
        pmnn.invalidate_chrom_size_cache()
        pm.gvtrack_clear()

        # 20 bp output bins: 100 bp in, the central 60 bp out as 3 bins
        def binned(x: torch.Tensor) -> dict[str, torch.Tensor]:
            y = ToySeqCNN().to(x.device)(x)
            return {h: y[h][:, 20:80].reshape(len(x), 3, 20).mean(dim=2) for h in ("h0", "h1")}

        runner = pmnn.gvtrack_create_model(
            "rt_h0", binned, window=100, out_window=3, out_bin_size=20, head="h0", device=device
        )
        pmnn.gvtrack_create_model("rt_h1", runner, head="h1", reduce="max")
        genome = pm.gintervals_all()
        chrom0, size0 = str(genome["chrom"].iloc[0]), int(genome["end"].iloc[0])
        ends = pd.DataFrame({
            "chrom": [chrom0, chrom0, chrom0],
            "start": [0, 100_000, size0 - 400],
            "end": [400, 100_400, size0],
        })

        def same(tracks, vtracks, scope):
            cmp = pm.gextract([*tracks, *vtracks], intervals=scope, iterator=20, progress=False)
            for t, v in zip(tracks, vtracks, strict=True):
                np.testing.assert_allclose(cmp[t].to_numpy(), cmp[v].to_numpy(), rtol=1e-5, atol=1e-5, equal_nan=True)
            return cmp

        # Native: whole genome at the runner's bin size, with the destination names as given
        with (
            patch.object(pm, "gtrack_create_from_model", wraps=pm.gtrack_create_from_model) as native,
            patch.object(pm, "gextract", side_effect=AssertionError("the native route does not gextract")),
        ):
            created = pmnn.gtrack_create_from_model(
                {"nat.first": "rt_h0", "nat.second": "rt_h1"}, binsize=20, attrs={"tag": "native"}
            )
        assert native.call_count == 1 and created == ["nat.first", "nat.second"]
        assert pm.gtrack_attr_get("nat.first", "tag") == "native"
        assert pm.gtrack_attr_get("nat.first", "pymisha_nn.head") == "h0"
        assert pm.gtrack_attr_get("nat.second", "pymisha_nn.head") == "h1"
        cmp = same(["nat.first", "nat.second"], ["rt_h0", "rt_h1"], ends)
        assert np.isfinite(cmp["nat.first"].to_numpy()).sum() > 30

        # Dense: another bin size, a scope, a shifted virtual track or defval leave the native route
        with patch.object(pm, "gtrack_create_from_model", side_effect=AssertionError("not native")):
            pmnn.gtrack_create_from_model("den.b40", "rt_h0", binsize=40, intervals=ends)
            pmnn.gtrack_create_from_model("den.scope", "rt_h0", binsize=20, intervals=ends)
            pmnn.gvtrack_create_model("rt_shift", runner, head="h0", sshift=-20, eshift=20)
            pmnn.gtrack_create_from_model("den.shift", "rt_shift", binsize=20, intervals=ends)
            pmnn.gtrack_create_from_model(
                {"den.fill0": "rt_h0", "den.fill1": "rt_h1"}, binsize=20, intervals=ends.iloc[1:2], defval=-1.0
            )
        same(["den.scope", "den.shift"], ["rt_h0", "rt_shift"], ends)
        b40 = pm.gextract(["den.b40", "rt_h0"], intervals=ends, iterator=40, colnames=["t", "v"], progress=False)
        np.testing.assert_allclose(b40["t"].to_numpy(), b40["v"].to_numpy(), rtol=1e-5, atol=1e-5, equal_nan=True)
        # a bin outside the scope is NaN without defval and defval with it, on every chromosome
        outside = pd.DataFrame({
            "chrom": [chrom0, str(genome["chrom"].iloc[1])], "start": [200_000, 1000], "end": [200_100, 1100],
        })
        out_vals = pm.gextract(["den.scope", "den.fill0", "den.fill1"], intervals=outside, iterator=20, progress=False)
        assert np.isnan(out_vals["den.scope"].to_numpy()).all()
        np.testing.assert_allclose(out_vals["den.fill0"].to_numpy(), -1.0)
        np.testing.assert_allclose(out_vals["den.fill1"].to_numpy(), -1.0)
        same(["den.fill0", "den.fill1"], ["rt_h0", "rt_h1"], ends.iloc[1:2])


def test_materialize_safety_rollback_and_cross_db(device: str):
    """Regressions #2, #11, and the row-budgeted Dense route + provenance."""
    from unittest.mock import patch

    src_db = pm.gdb_info()["path"]
    with tempfile.TemporaryDirectory() as tmpdir:
        genome_db = os.path.join(tmpdir, "genome")
        project_db = os.path.join(tmpdir, "project")
        shutil.copytree(src_db, genome_db)
        pm.gsetroot(genome_db)
        pmnn.invalidate_chrom_size_cache()
        pm.gvtrack_clear()

        chrom0 = str(pm.gintervals_all()["chrom"].iloc[0])
        iv = pd.DataFrame({"chrom": [chrom0], "start": [10_000], "end": [10_040]})
        scope_10k = pd.DataFrame({"chrom": [chrom0], "start": [10_000], "end": [20_000]})

        def const_pair(x: torch.Tensor) -> dict[str, torch.Tensor]:
            b, _, l = x.shape
            return {
                "a": torch.full((b, l), 7.0, device=x.device),
                "b": torch.full((b, l), 11.0, device=x.device),
            }

        r = pmnn.gvtrack_create_model("mat_a", const_pair, window=40, head="a", device=device)
        pmnn.gvtrack_create_model("mat_b", r, window=40, head="b", device=device)

        # 1. Sparse overwrite failure on 2nd head must leave BOTH original tracks + attrs intact!
        pmnn.gtrack_create_from_model(
            {"sp_a": "mat_a", "sp_b": "mat_b"},
            intervals=iv,
            sparse=True,
            overwrite=True,
            attrs={"tag": "orig_v1"},
        )
        orig_create_sparse = pm.gtrack_create_sparse
        calls = {"n": 0}

        def _fail_second_sparse(*args, **kwargs):
            calls["n"] += 1
            if calls["n"] == 2:
                raise OSError("simulated sparse write failure on 2nd head")
            return orig_create_sparse(*args, **kwargs)

        with patch.object(pm, "gtrack_create_sparse", side_effect=_fail_second_sparse):
            raised = False
            try:
                pmnn.gtrack_create_from_model(
                    {"sp_a": "mat_b", "sp_b": "mat_a"},
                    intervals=iv,
                    sparse=True,
                    overwrite=True,
                    attrs={"tag": "new_v2"},
                )
            except OSError:
                raised = True
            assert raised

        assert pm.gtrack_exists("sp_a") and pm.gtrack_exists("sp_b")
        assert pm.gtrack_attr_get("sp_a", "tag") == "orig_v1"
        assert pm.gtrack_attr_get("sp_b", "tag") == "orig_v1"
        chk = pm.gextract(["sp_a", "sp_b"], intervals=iv, iterator=iv, colnames=["a", "b"], progress=False)
        np.testing.assert_allclose(chk["a"].to_numpy(), [7.0])
        np.testing.assert_allclose(chk["b"].to_numpy(), [11.0])
        assert not any(t.startswith("pmnn_") for t in (pm.gtrack_ls() or []))

        # 2. A failure on the Dense route (inside gtrack_writer) must also preserve the original track!
        pmnn.gtrack_create_from_model(
            {"dn_a": "mat_a"},
            intervals=iv,
            binsize=20,
            sparse=False,
            overwrite=True,
            attrs={"tag": "dense_orig"},
        )
        with patch.object(pm, "gextract", side_effect=OSError("simulated dense extract error")):
            raised_dn = False
            try:
                pmnn.gtrack_create_from_model(
                    {"dn_a": "mat_b"},
                    intervals=iv,
                    binsize=20,
                    sparse=False,
                    overwrite=True,
                    attrs={"tag": "dense_new"},
                )
            except OSError:
                raised_dn = True
            assert raised_dn
        assert pm.gtrack_exists("dn_a")
        assert pm.gtrack_attr_get("dn_a", "tag") == "dense_orig"
        chk_dn = pm.gextract("dn_a", intervals=iv, iterator=20, colnames=["a"], progress=False)
        np.testing.assert_allclose(chk_dn["a"].to_numpy(), [7.0, 7.0])

        # 3. overwrite=False must re-check at publication time if destination appeared during inference!
        orig_gextract = pm.gextract

        def _gextract_with_concurrent_creator(*args, **kwargs):
            out = orig_gextract(*args, **kwargs)
            if not pm.gtrack_exists("race_dst"):
                pm.gtrack_create_sparse("race_dst", "concurrent", iv, values=[99.0])
            return out

        with patch.object(pm, "gextract", side_effect=_gextract_with_concurrent_creator):
            raised_race = False
            try:
                pmnn.gtrack_create_from_model(
                    "race_dst",
                    "mat_a",
                    intervals=iv,
                    binsize=20,
                    sparse=True,
                    overwrite=False,
                )
            except (FileExistsError, ValueError):
                raised_race = True
            assert raised_race, "overwrite=False must refuse a destination created during inference"
        race_val = pm.gextract("race_dst", intervals=iv, iterator=iv, colnames=["v"], progress=False)
        np.testing.assert_allclose(race_val["v"].to_numpy(), [99.0])
        assert not any(t.startswith("pmnn_") for t in (pm.gtrack_ls() or []))

        # 4. Row-budgeted Dense route: force many small bin-aligned gextract calls per chromosome
        pmnn.gtrack_create_from_model(
            {"chunked.a": "mat_a", "chunked.b": "mat_b"},
            intervals=scope_10k,
            binsize=20,
            overwrite=True,
            max_rows_per_shard=80,  # 500 bins × 2 heads -> 13 gextract calls of <= 40 bins
        )
        assert pm.gtrack_attr_get("chunked.a", "pymisha_nn.head") == "a"
        assert pm.gtrack_attr_get("chunked.b", "pymisha_nn.head") == "b"
        ch_cmp = pm.gextract(
            ["chunked.a", "chunked.b"], intervals=scope_10k, iterator=20, colnames=["a", "b"], progress=False
        )
        assert len(ch_cmp) == 500
        np.testing.assert_allclose(ch_cmp["a"].to_numpy(), 7.0)
        np.testing.assert_allclose(ch_cmp["b"].to_numpy(), 11.0)

        # 5. Cross-database overwrite (#11): genome DB + userpath=project must NOT delete
        #    or move a genome-owned track into project on either dense or sparse overwrite!
        if hasattr(pm, "gdb_create_linked") and hasattr(pm, "gtrack_dataset"):
            pm.gtrack_create_sparse("revPersist", "genome original", iv, values=[7.0])
            pm.gdb_create_linked(project_db, genome_db)
            pm.gdb_init(genome_db, userpath=project_db)
            pm.CONFIG["multitasking"] = False
            pmnn.invalidate_chrom_size_cache()
            pmnn.gvtrack_create_model("mat_proj", const_pair, window=40, head="b", device=device)

            for is_sparse in (False, True):
                raised_xdb = False
                try:
                    pmnn.gtrack_create_from_model(
                        "revPersist",
                        "mat_proj",
                        intervals=iv,
                        binsize=20,
                        sparse=is_sparse,
                        overwrite=True,
                    )
                except ValueError as exc:
                    raised_xdb = "database" in str(exc).lower()
                assert raised_xdb, f"Cross-DB overwrite (sparse={is_sparse}) must be refused!"

            # Reopen genome DB independently and verify revPersist is untouched!
            pm.gdb_init(genome_db)
            assert pm.gtrack_exists("revPersist"), "Original track disappeared from genome DB!"
            pers = pm.gextract("revPersist", intervals=iv, iterator=iv, colnames=["v"], progress=False)
            np.testing.assert_allclose(pers["v"].to_numpy(), [7.0])

            # Reopen project DB independently and verify revPersist was NOT moved there!
            pm.gdb_init(project_db)
            assert not pm.gtrack_exists("revPersist")


def test_cherimoya_rc_strand_swap_and_safe_checkpoint(device: str):
    """Regressions #4, #7 (Cherimoya reuse), #9 (weights_only), and #14 (reused selector)."""

    class AsymStrandedCherimoya(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.signal_groups = [2, 1]

        def forward(self, x: torch.Tensor):
            b, _, l = x.shape
            pos = torch.arange(l, device=x.device, dtype=torch.float32)  # 0..L-1
            # Channel 0 (+): pos * 0.1
            # Channel 1 (-): 2.0 + pos * 0.2
            # Channel 2 (singleton): 5.0 + pos * 0.3
            c0 = (pos * 0.1).expand(b, l)
            c1 = (2.0 + pos * 0.2).expand(b, l)
            c2 = (5.0 + pos * 0.3).expand(b, l)
            prof = torch.stack([c0, c1, c2], dim=1)
            cnts = torch.tensor([[3.0, 4.0]], device=x.device).expand(b, 2)
            return prof, cnts

    m = AsymStrandedCherimoya()
    x_np = np.zeros((2, 4, 10), dtype=np.float32)

    r0 = pmnn.CherimoyaRunner(m, in_window=10, out_window=10, track_idx=0, device=device)
    r1 = pmnn.CherimoyaRunner(m, in_window=10, out_window=10, track_idx=1, device=device)
    r2 = pmnn.CherimoyaRunner(m, in_window=10, out_window=10, track_idx=2, device=device)

    # Exact manual RC reference: fwd channel i averaged with flipped RC partner channel
    with torch.inference_mode():
        p_all, c_all = m.to(device)(torch.from_numpy(x_np).to(device))
        grp0_prob = torch.softmax(p_all[:, 0:2, :].reshape(2, 20), dim=-1).reshape(2, 2, 10).cpu().numpy()
        grp1_prob = torch.softmax(p_all[:, 2, :], dim=-1).cpu().numpy()
        p_np = p_all.cpu().numpy()
        expm1_c = np.expm1(c_all.cpu().numpy())

    out0 = r0.predict_windows(x_np, ["count", "profile", "profile_prob", "profile_counts"], rc_average=True)
    out1 = r1.predict_windows(x_np, ["count", "profile", "profile_prob", "profile_counts"], rc_average=True)
    out2 = r2.predict_windows(x_np, ["count", "profile", "profile_prob", "profile_counts"], rc_average=True)

    # Group 0 (+, -): track 0 pairs with reversed track 1; track 1 pairs with reversed track 0
    np.testing.assert_allclose(out0["profile"], 0.5 * (p_np[:, 0, :] + p_np[:, 1, ::-1]), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(out1["profile"], 0.5 * (p_np[:, 1, :] + p_np[:, 0, ::-1]), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(out0["profile_prob"], 0.5 * (grp0_prob[:, 0, :] + grp0_prob[:, 1, ::-1]), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(out1["profile_prob"], 0.5 * (grp0_prob[:, 1, :] + grp0_prob[:, 0, ::-1]), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(
        out0["profile_counts"],
        0.5 * (grp0_prob[:, 0, :] + grp0_prob[:, 1, ::-1]) * expm1_c[:, 0:1],
        rtol=1e-5,
        atol=1e-4,
    )
    # Singleton group 1: track 2 pairs with reversed track 2
    np.testing.assert_allclose(out2["profile"], 0.5 * (p_np[:, 2, :] + p_np[:, 2, ::-1]), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(out2["profile_prob"], 0.5 * (grp1_prob + grp1_prob[:, ::-1]), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(out2["count"], [4.0, 4.0])

    # Explicit inconsistent group_idx MUST be rejected (#4 secondary)
    for bad_t, bad_g in ((0, 1), (1, 1), (2, 0)):
        raised = False
        try:
            pmnn.CherimoyaRunner(m, in_window=10, out_window=10, track_idx=bad_t, group_idx=bad_g, device=device)
        except ValueError:
            raised = True
        assert raised, f"Expected ValueError for inconsistent track_idx={bad_t}, group_idx={bad_g}"

    # Reusing a CherimoyaRunner preserves geometry (#7) and respects explicit track_idx (#14)!
    chrom0 = str(pm.gintervals_all()["chrom"].iloc[0])
    iv = pd.DataFrame({"chrom": [chrom0], "start": [100], "end": [101]})

    class ConstPair(nn.Module):
        signal_groups = [2]

        def forward(self, x):
            return (
                torch.stack([torch.ones_like(x[:, 0, :]), 3.0 * torch.ones_like(x[:, 0, :])], dim=1),
                torch.ones_like(x[:, 0, :1]),
            )

    run0 = pmnn.CherimoyaRunner(ConstPair(), in_window=10, out_window=10, track_idx=0, device=device)
    r_same, _ = pmnn.gvtrack_create_cherimoya("ch_same", run0, heads="profile", reduce="mean")
    assert r_same is run0 and r_same.seq_len == 10

    r_other, _ = pmnn.gvtrack_create_cherimoya(
        "ch_other", run0, track_idx=1, heads="profile", reduce="mean"
    )
    assert r_other.model is run0.model and r_other.track_idx == 1
    assert r_other.seq_len == 10
    val_other = float(pm.gextract("ch_other", intervals=iv, iterator=1, progress=False).iloc[0, 3])
    np.testing.assert_allclose(val_other, 3.0)

    # Reusing nondefault runner (track_idx=1) WITHOUT track_idx inherits track_idx=1!
    r_inh, _ = pmnn.gvtrack_create_cherimoya("ch_inh", r_other, heads="profile", reduce="mean")
    assert r_inh is r_other
    val_inh = float(pm.gextract("ch_inh", intervals=iv, iterator=1, progress=False).iloc[0, 3])
    np.testing.assert_allclose(val_inh, 3.0)

    # Conflicting in_window on reused runner MUST raise ValueError
    raised_w = False
    try:
        pmnn.gvtrack_create_cherimoya("ch_badw", run0, in_window=20, heads="profile")
    except ValueError:
        raised_w = True
    assert raised_w

    # Safe checkpoint loading (#9): refuse unrecognized safe files and legacy pickle unless opted in
    with tempfile.TemporaryDirectory() as tmpdir:
        bad_path = os.path.join(tmpdir, "bad.torch")
        torch.save({"foo": torch.zeros(2)}, bad_path)
        raised_bad = False
        try:
            pmnn.CherimoyaRunner(bad_path, device=device)
        except ValueError:
            raised_bad = True
        assert raised_bad

        legacy_path = os.path.join(tmpdir, "legacy.torch")
        torch.save(nn.Conv1d(4, 1, kernel_size=1), legacy_path)
        raised_leg = False
        try:
            pmnn.CherimoyaRunner(legacy_path, device=device)
        except ValueError as exc:
            raised_leg = "allow_unsafe_pickle" in str(exc)
        assert raised_leg, "Legacy pickled nn.Module must be refused unless allow_unsafe_pickle=True"

        r_leg = pmnn.CherimoyaRunner(legacy_path, device=device, allow_unsafe_pickle=True)
        assert isinstance(r_leg.model, nn.Conv1d)


def test_reused_track_runner_geometry(device: str):
    """Regression #7: a reused track-input runner preserves its genomic window in bp (not bins)."""

    chrom0 = str(pm.gintervals_all()["chrom"].iloc[0])

    # 1. Reused track-input runner keeps 400 bp window (NOT 20 bp!)
    seen_shapes: list[tuple[int, ...]] = []

    def track_fn(x: torch.Tensor) -> torch.Tensor:
        seen_shapes.append(tuple(x.shape))
        return x[:, 0, :].mean(dim=-1)

    r_tr = pmnn.gvtrack_create_model(
        "tr_orig",
        track_fn,
        input_type="tracks",
        tracks=["dense_track"],
        track_binsize=20,
        window=400,
        device=device,
    )
    pmnn.gvtrack_create_model(
        "tr_reused",
        r_tr,
        input_type="tracks",
        tracks=["dense_track"],
        track_binsize=20,
    )
    assert r_tr.in_window_bp == 400 and r_tr.in_window == 20

    # Conflicting override on reused runner must raise ValueError
    for bad_kw in (dict(window=200), dict(track_binsize=10)):
        raised = False
        try:
            pmnn.gvtrack_create_model(
                "tr_bad", r_tr, input_type="tracks", tracks=["dense_track"], **bad_kw
            )
        except ValueError:
            raised = True
        assert raised

    seen_shapes.clear()
    iv_tr = pd.DataFrame({"chrom": [chrom0], "start": [10_000], "end": [10_020]})
    df_tr = pm.gextract(["tr_orig", "tr_reused"], intervals=iv_tr, iterator=iv_tr, colnames=["a", "b"], progress=False)
    np.testing.assert_allclose(df_tr["a"].to_numpy(), df_tr["b"].to_numpy())
    assert seen_shapes == [(1, 1, 20), (1, 1, 20)]  # one window per interval and vtrack


def test_registration_validation_and_atomic_multihead(device: str):
    """Regression #10: reject invalid configs upfront and keep multi-head registration atomic."""
    model = ToySeqCNN()
    bad_cases = [
        dict(batch_size=-1),
        dict(batch_size=0),
        dict(batch_size=True),
        dict(reduce="not_a_reducer"),
        dict(reduce=lambda a: a.mean()),
        dict(head="no_such_head"),
        dict(out_bin_size=2, out_window=50, stride=3),  # stride not a multiple of the bin size
        dict(window=0),
    ]
    for kwargs in bad_cases:
        raised = False
        try:
            pmnn.gvtrack_create_model(
                "bad_cfg", model, window=kwargs.pop("window", 100), head=kwargs.pop("head", "h0"),
                device=device, **kwargs,
            )
        except ValueError:
            raised = True
        assert raised, f"Expected ValueError for invalid registration kwargs {kwargs!r}"
        assert "bad_cfg" not in pm.gvtrack_ls()

    # rc_average belongs to the runner: changing it once the runner has vtracks is refused
    r = pmnn.gvtrack_create_model("rc_a", model, window=100, head="h0", device=device)
    raised_rc = False
    try:
        pmnn.gvtrack_create_model("rc_b", r, head="h1", rc_average=True)
    except ValueError:
        raised_rc = True
    assert raised_rc and "rc_b" not in pm.gvtrack_ls() and not r.rc_average

    # Atomic multi-head registration: invalid 2nd head must NOT leave 1st head installed or overwritten!
    class DummyCheri(nn.Module):
        signal_groups = [1]

        def forward(self, x):
            return torch.zeros((len(x), 1, 10), device=x.device), torch.zeros((len(x), 1), device=x.device)

    pmnn.gvtrack_create_model("at_count", model, window=100, head="scalar", device=device)
    orig_src = pm.gvtrack_info("at_count")["src"]
    raised_atom = False
    try:
        pmnn.gvtrack_create_cherimoya(
            "at", DummyCheri(), in_window=10, out_window=10, heads=("count", "nonexistent_head"), device=device
        )
    except ValueError:
        raised_atom = True
    assert raised_atom
    assert pm.gvtrack_info("at_count")["src"] is orig_src, "Failed multi-head registration overwrote pre-existing entry!"

    # A failure after the first head is registered removes what this call created
    raised_late = False
    try:
        pmnn.gvtrack_create_cherimoya(
            "at2", DummyCheri(), in_window=10, out_window=10, heads=("count", "profile"),
            reduce="not_a_reducer", device=device,
        )
    except ValueError:
        raised_late = True
    assert raised_late
    assert "at2_count" not in pm.gvtrack_ls() and "at2_profile" not in pm.gvtrack_ls()


def test_collapsed_shifted_intervals_and_2d_dim_refused(device: str):
    """Regression #15: collapsed shifted intervals give NaN, for profile heads and for
    one-value-per-window heads. A 2D projection (gvtrack_iterator dim=) of a model vtrack
    is refused by pymisha."""
    chrom0 = str(pm.gintervals_all()["chrom"].iloc[0])

    def ones(x: torch.Tensor) -> dict[str, torch.Tensor]:
        return {"p": torch.ones((len(x), x.shape[-1]), device=x.device), "s": torch.ones(len(x), device=x.device)}

    for head in ("p", "s"):
        for sh_s, sh_e in ((8, -8), (5, -5)):
            pm.gvtrack_clear()
            pmnn.gvtrack_create_model("emp_vt", ones, window=20, head=head, sshift=sh_s, eshift=sh_e, device=device)
            iv_bad = pd.DataFrame({"chrom": [chrom0], "start": [100], "end": [110]})
            r_bad = pm.gextract("emp_vt", intervals=iv_bad, iterator=iv_bad, colnames=["v"], progress=False)
            assert np.isnan(r_bad["v"].iloc[0]), f"Collapsed interval must be NaN (head {head})"

            iv_mix = pd.DataFrame({
                "chrom": [chrom0, chrom0, chrom0],
                "start": [100, 120, 160],
                "end": [110, 150, 170],
            })
            r_mix = pm.gextract("emp_vt", intervals=iv_mix, iterator=iv_mix, colnames=["v"], progress=False)
            r_mix = r_mix.sort_values("intervalID").reset_index(drop=True)
            assert np.isnan(r_mix["v"].iloc[0])
            np.testing.assert_allclose(r_mix["v"].iloc[1], 1.0)
            assert np.isnan(r_mix["v"].iloc[2])

    pm.gvtrack_clear()
    pmnn.gvtrack_create_model("d_ax1", ToySeqCNN(), window=100, head="h0", device=device)
    raised = False
    try:
        pm.gvtrack_iterator("d_ax1", dim=1)
    except ValueError:
        raised = True
    assert raised


def test_synthetic_cuthead_v4_contracts(device: str):
    """Regressions #1, #8, and #14 on synthetic CutHeadV4 mocks covering:
    - 8-tuple base_fields() with h_lse
    - biophysical count_head_mode routing through forward_cond
    - bank-free (local_heads) model
    - right_end_mode='exact_joint' passing log_w4 to marginal_1d_probs
    - P_nuc queried alone on a nuc=False model
    - a profile head (P_nuc) as a pymisha model source
    - reusing CutHeadV4Runner with a different cond= selector
    """

    class _MockBias(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.center_mode = "ema"
            self.p = nn.Parameter(torch.zeros(1))

        def _raw(self, x: torch.Tensor) -> torch.Tensor:
            return x[:, 0, :] * 0.2

        def forward(self, x: torch.Tensor):
            rL = self._raw(x)
            rR = self._raw(x.flip((1, 2))).flip((1,))
            return rL - 0.1, rR - 0.1

    class _MockPhysics(nn.Module):
        def __init__(self, right_end_mode: str = "exact_joint", scale: float = 1.0) -> None:
            super().__init__()
            self.right_end_mode = right_end_mode
            self.scale = scale
            self.tether_w_raw = nn.Parameter(torch.zeros(1))
            self.register_buffer("K_tether", torch.ones(1, 1, 3) / 3.0)
            self.tether_half = 1
            self.c_bg_raw = nn.Parameter(torch.zeros(1))
            self.seen_log_w4: list[bool] = []

        def marginal_1d_probs(self, logits_2d, log_R_sharp=None, log_w4=None):
            self.seen_log_w4.append(log_w4 is not None)
            b = logits_2d.shape[0]
            pL = torch.full((b, 1000), 0.1 * self.scale, device=logits_2d.device)
            pR = torch.full((b, 1000), (0.9 if log_w4 is not None else 0.5) * self.scale, device=logits_2d.device)
            return torch.stack([pL, pR], dim=1)

    class _MockLocalHeads(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.register_buffer("o_ref", torch.tensor(0.5))

        def dna_raw(self, x: torch.Tensor) -> torch.Tensor:
            return torch.full((len(x), 1, x.shape[-1]), 0.4, device=x.device)

        def fields(self, slot, O, c=0):
            g_loc = slot[:, 0, :] * (c + 1)
            p_mot = torch.full_like(O, 0.2)
            return g_loc, p_mot, p_mot, p_mot, None

    class _MockCutHead(nn.Module):
        def __init__(self, *, nuc: bool, has_bank: bool, count_mode: str) -> None:
            super().__init__()
            self.n_cond = 2
            self.cond_names = ["C0", "C1"]
            self.nuc = nuc
            self.count_head_mode = count_mode
            self.K = 2 if has_bank else 0
            self.mnase_bias = _MockBias()
            self.bank = None if not has_bank else _MockLocalHeads()
            self.local_heads = _MockLocalHeads()
            self.physics_c = nn.ModuleList([_MockPhysics("exact_joint", 1.0), _MockPhysics("exact_joint", 2.0)])
            self.count_heads = nn.ModuleList([nn.Linear(4, 1), nn.Linear(4, 1)])

        def backbone(self, x: torch.Tensor) -> torch.Tensor:
            return torch.full((len(x), 4, x.shape[-1]), 0.5, device=x.device)

        def openness(self, h: torch.Tensor) -> torch.Tensor:
            return torch.full((len(h), h.shape[-1]), 0.6, device=h.device)

        def nuc_protection(self, h: torch.Tensor, return_hazard: bool = False):
            pn = torch.full((len(h), h.shape[-1]), 0.25, device=h.device)
            if return_hazard:
                return pn, pn, pn
            return pn, pn

        def base_fields(self, x: torch.Tensor):
            h = self.backbone(x)
            h_out = h[:, :, 557:1557]
            h_pool = h_out.mean(dim=-1)
            h_lse = torch.logsumexp(h_out, dim=-1)
            O = self.openness(h)
            lbL, lbR = self.mnase_bias(x.float())
            slot = self.local_heads.dna_raw(x)
            if self.nuc:
                pn, _, hn = self.nuc_protection(h, return_hazard=True)
            else:
                pn, hn = None, None
            # 8-tuple!
            return O, lbL, lbR, slot, pn, hn, h_pool, h_lse

        def forward_cond(self, base, c=0, return_tracks=False):
            assert len(base) == 8, f"Expected full 8-tuple passed to forward_cond, got {len(base)}"
            O, lbL, lbR, slot, pn, _hn, h_pool, h_lse = base
            sl = slice(557, 1557)
            g_loc, p_mot, _, _, _ = self.local_heads.fields(slot, O, c=c)
            p_tot = (1.0 - (1.0 - p_mot) * (1.0 - pn)) if pn is not None else p_mot
            G = O * g_loc
            E = (1.0 - p_tot).clamp(min=1e-4)
            A = torch.full_like(O, 0.8 * (c + 1))
            beta_bond = torch.exp(0.5 * (lbL[:, 1:] + lbR[:, :-1]))
            lam_int = torch.nn.functional.pad(
                0.5 * (A[:, :-1] + A[:, 1:]) * 0.5 * (E[:, :-1] + E[:, 1:]) * beta_bond, (0, 1)
            )
            logits_2d = torch.zeros((len(O), 2, 1000), device=O.device)
            plc = torch.full((len(O),), 3.5 + float(c), device=O.device)
            tracks = {
                "G": G[:, sl],
                "G_local": g_loc[:, sl],
                "O": O[:, sl],
                "P": p_tot[:, sl],
                "P_motif": p_mot[:, sl],
                "P_nuc": pn[:, sl] if pn is not None else torch.zeros_like(p_mot[:, sl]),
                "E": E[:, sl],
                "A": A[:, sl],
                "lam_int": lam_int[:, sl],
                "log_beta_L": lbL[:, sl],
                "log_beta_R": lbR[:, sl],
                "log_phys_rate": torch.full((len(O),), 1.2 + float(c), device=O.device),
                "log_R_sharp": torch.zeros_like(O),
                "log_w4": torch.zeros((len(O), 2, 1000, 4), device=O.device),
            }
            return logits_2d, plc, tracks

    x = np.zeros((2, 4, 2114), dtype=np.float32)
    x[:, 0, ::2] = 1.0

    # 1. Bank-free + biophysical count head + 8-tuple + exact_joint log_w4
    m_nuc = _MockCutHead(nuc=True, has_bank=False, count_mode="biophysical")
    r_c0 = pmnn.CutHeadV4Runner(m_nuc, cond=0, device=device)
    out = r_c0.predict_windows(x, ["log1p_count", "G", "P_nuc", "prob_right", "lam_int"])
    np.testing.assert_allclose(out["log1p_count"], [3.5, 3.5])
    np.testing.assert_allclose(out["P_nuc"], 0.25)
    # exact_joint MUST pass log_w4 so prob_right is 0.9 (not fallback 0.5)!
    assert m_nuc.physics_c[0].seen_log_w4 == [True]
    np.testing.assert_allclose(out["prob_right"], 0.9)

    # nuc=False: P_nuc alone must return zeros (not KeyError)
    m_nonuc = _MockCutHead(nuc=False, has_bank=False, count_mode="biophysical")
    r_nonuc = pmnn.CutHeadV4Runner(m_nonuc, cond=0, device=device)
    np.testing.assert_allclose(r_nonuc.predict_windows(x, ["P_nuc"])["P_nuc"], 0.0)

    # Reusing CutHeadV4Runner with a DIFFERENT cond= must score the requested condition (#14)
    r_c1, _ = pmnn.gvtrack_create_cuthead("ch_c1", r_c0, cond="C1", heads="log1p_count")
    assert r_c1.model is r_c0.model and r_c1.cond == 1
    chrom0 = str(pm.gintervals_all()["chrom"].iloc[0])
    iv = pd.DataFrame({"chrom": [chrom0], "start": [2000], "end": [2020]})
    v_c1 = float(pm.gextract("ch_c1", intervals=iv, iterator=iv, progress=False).iloc[0, 3])
    np.testing.assert_allclose(v_c1, 4.5)

    # Both profile and scalar heads are native pymisha model source heads on the same runner
    _, names = pmnn.gvtrack_create_cuthead("ch", r_c0, heads=("P_nuc", "log1p_count"))
    assert names == ["ch_P_nuc", "ch_log1p_count"] and r_c0.track_names == ["P_nuc", "log1p_count"]
    grid = pm.gextract(names, intervals=pd.DataFrame({"chrom": [chrom0], "start": [5000], "end": [5200]}),
                       iterator=100, colnames=["pn", "cnt"], progress=False)
    np.testing.assert_allclose(grid["pn"].to_numpy(), 0.25, rtol=1e-6)
    np.testing.assert_allclose(grid["cnt"].to_numpy(), 3.5, rtol=1e-6)


def test_hotpath_chrom_sizes_no_gdb_info_reread(device: str):
    """Improvement #2: hot-path gextract must not call pm.gdb_info() on chrom-size cache hits,
    and must still invalidate automatically on pm.gsetroot()."""
    from unittest.mock import patch

    chrom0 = str(pm.gintervals_all()["chrom"].iloc[0])
    iv = pd.DataFrame({"chrom": [chrom0], "start": [1000], "end": [1020]})
    pmnn.gvtrack_create_model(
        "hp_vt", lambda x: x.sum(dim=(1, 2)), window=20, device=device
    )
    pmnn.gvtrack_create_model(
        "hp_tr",
        lambda x: x.mean(dim=(1, 2)),
        input_type="tracks",
        tracks=["dense_track"],
        track_binsize=20,
        window=100,
        device=device,
    )
    # Warm chrom_sizes cache
    v0 = pm.gextract(["hp_vt", "hp_tr"], intervals=iv, iterator=iv, colnames=["s", "t"], progress=False)

    # Subsequent calls MUST NOT invoke pm.gdb_info()!
    with patch.object(pm, "gdb_info", side_effect=AssertionError("gdb_info should not be called on cache hit")):
        v1 = pm.gextract(["hp_vt", "hp_tr"], intervals=iv, iterator=iv, colnames=["s", "t"], progress=False)
    np.testing.assert_allclose(v1["s"].to_numpy(), v0["s"].to_numpy())
    np.testing.assert_allclose(v1["t"].to_numpy(), v0["t"].to_numpy())


_PM030_SHADOW_TEST_GLOBAL = 999.0


def test_pymisha_030_gpu_verbs_and_gextract_torch(device: str):
    """Verify pymisha >= 0.30 gextract_torch and device=... verbs work natively with model vtracks."""
    if not hasattr(pm, "gextract_torch"):
        pytest.skip("gextract_torch requires pymisha >= 0.29")

    import inspect

    if "device" not in inspect.signature(pm.gsummary).parameters:
        pytest.skip("device= on summary/screen/cor verbs requires pymisha >= 0.30")

    model = ToySeqCNN()
    runner = pmnn.gvtrack_create_model(
        "gpu_m0", model, input_type="seq", window=100, out_window=100,
        head="h0", reduce="mean", device=device,
    )
    pmnn.gvtrack_create_model(
        "gpu_m1", runner, input_type="seq", window=100, out_window=100,
        head="h1", reduce="mean", device=device,
    )
    chrom0 = str(pm.gintervals_all()["chrom"].iloc[0])
    scope = pd.DataFrame({"chrom": [chrom0], "start": [10_000], "end": [12_000]})

    # Reference CPU gextract
    cpu_df = pm.gextract(
        ["gpu_m0", "gpu_m1", "dense_track"],
        intervals=scope,
        iterator=20,
        colnames=["m0", "m1", "dt"],
        progress=False,
    )

    # 1. gextract_torch: zero-copy GPU path (cache_key=None), shared forward passes + exact parity
    assert runner.cache_key is None
    pmnn.gvtrack_create_model("gpu_sc", runner, head="scalar")
    cpu_sc = pm.gextract("gpu_sc", intervals=scope, iterator=20, colnames=["sc"], progress=False)
    spy = _HeadSpy(runner)
    torch_res = pm.gextract_torch(
        ["gpu_m0", "gpu_m1", "gpu_sc", "dense_track"],
        intervals=scope,
        iterator=20,
        colnames=["m0", "m1", "sc", "dt"],
        device=device,
    )
    assert spy.shared("h0", "h1", "scalar") and spy.calls, spy.calls
    assert isinstance(torch_res["m0"], torch.Tensor)
    assert isinstance(torch_res["sc"], torch.Tensor)
    assert torch_res["m0"].device.type == torch.device(device).type
    assert torch_res["sc"].device.type == torch.device(device).type
    np.testing.assert_allclose(torch_res["m0"].cpu().numpy(), cpu_df["m0"].to_numpy(), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(torch_res["m1"].cpu().numpy(), cpu_df["m1"].to_numpy(), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(torch_res["sc"].cpu().numpy(), cpu_sc["sc"].to_numpy(), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(
        torch_res["dt"].cpu().numpy(), cpu_df["dt"].to_numpy(), rtol=1e-5, atol=1e-5, equal_nan=True
    )

    # 2. gextract(..., device=device)
    spy.calls.clear()
    gpu_df = pm.gextract(
        ["gpu_m0", "gpu_m1", "dense_track"],
        intervals=scope,
        iterator=20,
        colnames=["m0", "m1", "dt"],
        device=device,
        progress=False,
    )
    assert spy.shared("h0", "h1") and spy.calls
    np.testing.assert_allclose(gpu_df["m0"].to_numpy(), cpu_df["m0"].to_numpy(), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(gpu_df["m1"].to_numpy(), cpu_df["m1"].to_numpy(), rtol=1e-5, atol=1e-5)

    # 3. gsummary, gquantiles, gscreen, gcor, gdist, gpartition, glookup, gextract_matrix on device=
    summ_cpu = pm.gsummary("gpu_m0", intervals=scope, iterator=20)
    summ_gpu = pm.gsummary("gpu_m0", intervals=scope, iterator=20, device=device)
    np.testing.assert_allclose(summ_gpu.to_numpy(), summ_cpu.to_numpy(), rtol=1e-5, atol=1e-5, equal_nan=True)

    q_cpu = pm.gquantiles("gpu_m0", [0.25, 0.5, 0.75], intervals=scope, iterator=20)
    q_gpu = pm.gquantiles("gpu_m0", [0.25, 0.5, 0.75], intervals=scope, iterator=20, device=device)
    np.testing.assert_allclose(np.asarray(q_gpu, dtype=float), np.asarray(q_cpu, dtype=float), rtol=1e-5, atol=1e-5)

    med = float(np.asarray(q_gpu, dtype=float).ravel()[1])
    sc_cpu = pm.gscreen(f"gpu_m0 > {med:.6f}", intervals=scope, iterator=20)
    sc_gpu = pm.gscreen(f"gpu_m0 > {med:.6f}", intervals=scope, iterator=20, device=device)
    assert len(sc_gpu) == len(sc_cpu)
    np.testing.assert_array_equal(sc_gpu["start"].to_numpy(), sc_cpu["start"].to_numpy())

    cor_cpu = pm.gcor("gpu_m0", "np.where(np.isnan(dense_track), 0, dense_track)", intervals=scope, iterator=20)
    cor_gpu = pm.gcor(
        "gpu_m0", "np.where(np.isnan(dense_track), 0, dense_track)", intervals=scope, iterator=20, device=device
    )
    np.testing.assert_allclose(
        np.asarray(cor_gpu, dtype=float), np.asarray(cor_cpu, dtype=float), rtol=1e-5, atol=1e-5
    )

    breaks = [-1e9, med, 1e9]
    dist_cpu = pm.gdist("gpu_m0", breaks, intervals=scope, iterator=20)
    dist_gpu = pm.gdist("gpu_m0", breaks, intervals=scope, iterator=20, device=device)
    np.testing.assert_allclose(dist_gpu, dist_cpu)

    part_cpu = pm.gpartition("gpu_m0", breaks, intervals=scope, iterator=20)
    part_gpu = pm.gpartition("gpu_m0", breaks, intervals=scope, iterator=20, device=device)
    assert len(part_gpu) == len(part_cpu)

    lu_cpu = pm.glookup([10.0, 20.0], "gpu_m0", breaks, intervals=scope, iterator=20)
    lu_gpu = pm.glookup([10.0, 20.0], "gpu_m0", breaks, intervals=scope, iterator=20, device=device)
    np.testing.assert_allclose(lu_gpu["value"].to_numpy(), lu_cpu["value"].to_numpy())

    mat_cpu = pm.gextract_matrix("gpu_m0", intervals=scope, iterator=20)
    mat_gpu = pm.gextract_matrix("gpu_m0", intervals=scope, iterator=20, device=device)
    np.testing.assert_allclose(mat_gpu, mat_cpu, rtol=1e-5, atol=1e-5)

    # 4. gtrack_create(..., device=device) in a temp DB
    src_db = pm.gdb_info()["path"]
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_db = os.path.join(tmpdir, "db")
        shutil.copytree(src_db, tmp_db)
        pm.gsetroot(tmp_db)
        pmnn.invalidate_chrom_size_cache()
        pm.gvtrack_clear()
        pmnn.gvtrack_create_model(
            "tc_m0", model, input_type="seq", window=100, out_window=100,
            head="h0", reduce="mean", device=device,
        )
        pm.gtrack_create("gpu_created_m0", "from gpu model", "tc_m0", iterator=1000, device=device)
        assert pm.gtrack_exists("gpu_created_m0")
        chk_df = pm.gextract(
            ["gpu_created_m0", "tc_m0"],
            intervals=pd.DataFrame({"chrom": [chrom0], "start": [0], "end": [10_000]}),
            iterator=1000,
            colnames=["disk", "live"],
            progress=False,
        )
        np.testing.assert_allclose(chk_df["disk"].to_numpy(), chk_df["live"].to_numpy(), rtol=1e-5, atol=1e-5)
    if hasattr(pm, "gpu_clear"):
        pm.gpu_clear()


def test_pymisha_030_gtrack_writer_and_fasta_gsetroot(device: str):
    """Verify the gtrack_writer Dense route and FASTA-only gsetroot inference."""
    from unittest.mock import patch

    if not hasattr(pm, "gtrack_writer"):
        pytest.skip("gtrack_writer requires pymisha >= 0.28")

    # 1. Verify gtrack_create_from_model uses gtrack_writer without Parquet or gtrack_create_dense
    src_db = pm.gdb_info()["path"]
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_db = os.path.join(tmpdir, "db")
        shutil.copytree(src_db, tmp_db)
        pm.gsetroot(tmp_db)
        pmnn.invalidate_chrom_size_cache()
        pm.gvtrack_clear()

        chrom0 = str(pm.gintervals_all()["chrom"].iloc[0])
        scope = pd.DataFrame({"chrom": [chrom0], "start": [10_000], "end": [10_200]})
        model = ToySeqCNN()
        r = pmnn.gvtrack_create_model(
            "gw_h0", model, window=100, out_window=100, head="h0", reduce="mean", device=device
        )
        pmnn.gvtrack_create_model(
            "gw_h1", r, window=100, out_window=100, head="h1", reduce="mean", device=device
        )

        with patch.object(pm, "gtrack_create_dense", side_effect=AssertionError("should use gtrack_writer")):
            pmnn.gtrack_create_from_model(
                {"gw.a": "gw_h0", "gw.b": "gw_h1"},
                intervals=scope,
                binsize=20,
                overwrite=True,
                attrs={"tag": "gw_v1"},
            )

        assert pm.gtrack_exists("gw.a") and pm.gtrack_exists("gw.b")
        assert pm.gtrack_attr_get("gw.a", "tag") == "gw_v1"
        assert pm.gtrack_attr_get("gw.a", "pymisha_nn.head") == "h0"
        assert pm.gtrack_attr_get("gw.b", "pymisha_nn.head") == "h1"

        cmp_df = pm.gextract(
            ["gw.a", "gw.b", "gw_h0", "gw_h1"],
            intervals=scope,
            iterator=20,
            colnames=["da", "db", "la", "lb"],
            progress=False,
        )
        np.testing.assert_allclose(cmp_df["da"].to_numpy(), cmp_df["la"].to_numpy(), rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(cmp_df["db"].to_numpy(), cmp_df["lb"].to_numpy(), rtol=1e-5, atol=1e-5)

        # Rollback on overwrite=True failure inside gtrack_writer leaves original tracks intact
        with patch.object(pm, "gextract", side_effect=RuntimeError("boom during writer inference")):
            raised = False
            try:
                pmnn.gtrack_create_from_model(
                    {"gw.a": "gw_h1", "gw.b": "gw_h0"},
                    intervals=scope,
                    binsize=20,
                    overwrite=True,
                    attrs={"tag": "gw_v2"},
                )
            except RuntimeError:
                raised = True
            assert raised
        assert pm.gtrack_attr_get("gw.a", "tag") == "gw_v1"
        chk_after = pm.gextract("gw.a", intervals=scope, iterator=20, colnames=["da"], progress=False)
        np.testing.assert_allclose(chk_after["da"].to_numpy(), cmp_df["la"].to_numpy(), rtol=1e-5, atol=1e-5)

        # Publish-time overwrite=False race check inside gtrack_writer
        orig_gextract = pm.gextract

        def _race_create(*args, **kwargs):
            out = orig_gextract(*args, **kwargs)
            if not pm.gtrack_exists("gw_race"):
                pm.gtrack_create_sparse("gw_race", "concurrent", scope.iloc[:1], values=[42.0])
            return out

        with patch.object(pm, "gextract", side_effect=_race_create):
            raised_race = False
            try:
                pmnn.gtrack_create_from_model(
                    "gw_race", "gw_h0", intervals=scope, binsize=20, overwrite=False
                )
            except (FileExistsError, ValueError):
                raised_race = True
            assert raised_race
        rv = pm.gextract("gw_race", intervals=scope.iloc[:1], iterator=scope.iloc[:1], colnames=["v"], progress=False)
        np.testing.assert_allclose(rv["v"].to_numpy(), [42.0])

        # 2. FASTA-only gsetroot (pymisha >= 0.30)
        if hasattr(pm._shared, "_FASTA"):
            fa_path = os.path.join(tmpdir, "mini.fa")
            fai_path = fa_path + ".fai"
            seq = ("ACGTACGTNN" * 200)  # 2000 bp
            with open(fa_path, "w") as fh:
                fh.write(">contig1\n")
                for i in range(0, len(seq), 80):
                    fh.write(seq[i : i + 80] + "\n")
            # Standard .fai: name, length, offset (after '>contig1\n' = 9), line_bases=80, line_width=81
            with open(fai_path, "w") as fh:
                fh.write(f"contig1\t{len(seq)}\t9\t80\t81\n")

            pm.gsetroot(fa_path)
            pm.gvtrack_clear()
            pmnn.gvtrack_create_model(
                "fa_m", model, window=100, out_window=100, head="h0", reduce="mean",
                device=device,
            )
            fa_iv = pd.DataFrame({"chrom": ["contig1"], "start": [500], "end": [600]})
            fa_df = pm.gextract("fa_m", intervals=fa_iv, iterator=20, colnames=["v"], progress=False)
            assert len(fa_df) == 5 and np.all(np.isfinite(fa_df["v"].to_numpy()))

            fa_torch = pm.gextract_torch("fa_m", intervals=fa_iv, iterator=20, colnames=["v"], device=device)
            np.testing.assert_allclose(fa_torch["v"].cpu().numpy(), fa_df["v"].to_numpy(), rtol=1e-5, atol=1e-5)

            fa_iv1 = pd.DataFrame({"chrom": ["contig1"], "start": [500], "end": [501]})
            fa_var = pm.gextract_variants(
                "fa_m",
                intervals=fa_iv1,
                variants=pd.DataFrame({"chrom": ["contig1"], "start": [500], "ref": [seq[500]], "alt": ["T" if seq[500] != "T" else "A"]}),
                iterator=fa_iv1,
            )
            assert fa_var is not None and len(fa_var) == 1


def test_pymisha_030_namespace_and_gwith_vtracks(device: str):
    """Verify pymisha >= 0.30 _hidden_globals scoping is preserved and gwith_vtracks works."""
    from pymisha import expr as pm_expr

    if not hasattr(pm_expr, "_is_pymisha_frame") or not hasattr(pm, "gwith_vtracks"):
        pytest.skip("Requires pymisha >= 0.30 (_is_pymisha_frame and gwith_vtracks)")

    chrom0 = str(pm.gintervals_all()["chrom"].iloc[0])
    iv = pd.DataFrame({"chrom": [chrom0], "start": [0], "end": [1000]})

    # Enclosing function defines _PM030_SHADOW_TEST_GLOBAL as a local that inner() does NOT reference:
    # pymisha 0.30.2 must hide the module global _PM030_SHADOW_TEST_GLOBAL rather than silently reading 999.0.
    def outer():
        _PM030_SHADOW_TEST_GLOBAL = 123.0  # noqa: F841

        def inner():
            return pm.gextract("dense_track * _PM030_SHADOW_TEST_GLOBAL", intervals=iv, iterator=50, progress=False)

        return inner()

    raised = False
    try:
        outer()
    except (ValueError, NameError, pm.error):
        raised = True
    assert raised, "pymisha 0.30 _hidden_globals must hide the module global"

    # gwith_vtracks cleanly restores model vtracks on exit
    pm.gvtrack_clear()
    with pm.gwith_vtracks():
        pmnn.gvtrack_create_model(
            "scoped_m", ToySeqCNN(), window=100, out_window=100, head="h0", device=device
        )
        assert "scoped_m" in pm.gvtrack_ls()
        df = pm.gextract("scoped_m", intervals=iv, iterator=100, colnames=["v"], progress=False)
        assert len(df) == 10
    assert "scoped_m" not in pm.gvtrack_ls()


def test_synthetic_cuthead_v070_multiscale_and_multi_models(device: str):
    """Verify CutHeadV4 v0.7.0 multiscale/protection/gauge-invariant heads, fast DNA-only
    path, native predict_tracks(rc_average=True) parity, BaseFields.extras preservation,
    WideCutHeadV4 geometry, run discovery, and atomic gvtrack_create_cuthead_models."""
    import dataclasses
    from unittest.mock import patch

    @dataclasses.dataclass
    class _MockBaseFields:
        O: torch.Tensor
        log_bL: torch.Tensor
        log_bR: torch.Tensor
        local_slot: object
        P_nuc: torch.Tensor | None
        h_nuc: torch.Tensor | None
        h_pool: torch.Tensor
        h_lse: torch.Tensor
        extras: dict = dataclasses.field(default_factory=dict)

        def _t8(self):
            return (
                self.O, self.log_bL, self.log_bR, self.local_slot,
                self.P_nuc, self.h_nuc, self.h_pool, self.h_lse,
            )

        def __len__(self):
            return 8

        def __iter__(self):
            return iter(self._t8())

        def __getitem__(self, idx):
            return self._t8()[idx]

    class _MockMSBias(nn.Module):
        def __init__(self, center_mode: str = "ema") -> None:
            super().__init__()
            self.center_mode = center_mode
            self.p = nn.Parameter(torch.zeros(1))

        def _raw(self, x: torch.Tensor) -> torch.Tensor:
            return 0.25 * x[:, 0, :] - 0.15 * x[:, 3, :]

        def forward(self, x: torch.Tensor):
            rL = self._raw(x)
            rR = self._raw(x.flip((1, 2))).flip((1,))
            if self.center_mode == "batch":
                m = 0.5 * (rL.mean() + rR.mean())
                return rL - m, rR - m
            return rL - 0.05, rR - 0.05

    class _MockMSPhysics(nn.Module):
        def __init__(self, scale: float = 1.0) -> None:
            super().__init__()
            self.scale = float(scale)
            self._tether_ratio = 150.0 * self.scale
            self.p = nn.Parameter(torch.zeros(1))

        def tether_to_bg_tensor(self) -> torch.Tensor:
            return torch.tensor(self._tether_ratio, device=self.p.device, dtype=torch.float32)

        def marginal_1d_probs(self, logits_2d, log_R_sharp=None, log_w4=None):
            b = logits_2d.shape[0]
            pL = torch.full((b, 1000), 0.25 * self.scale, device=logits_2d.device)
            pR = torch.full((b, 1000), 0.75 * self.scale, device=logits_2d.device)
            return torch.stack([pL, pR], dim=1)

    class _MockMSLocalHeads(nn.Module):
        def __init__(self, gain: float = 1.0) -> None:
            super().__init__()
            self.gain = float(gain)
            self.register_buffer("o_ref", torch.tensor(0.5))

        def dna_raw(self, x: torch.Tensor, return_motif_hist: bool = False):
            gc = x[:, 1, :] + x[:, 2, :]
            at = x[:, 0, :] + x[:, 3, :]
            pil = (0.1 + 0.5 * gc) * self.gain
            medium = (0.2 + 0.3 * at) * self.gain
            broad = (0.35 + 0.25 * gc) * self.gain
            tether = pil + medium
            total = tether + broad
            eff = tether * (tether / (total + 1e-4))
            # RC-antisymmetric + strand probability: p(RC).flip == 1 - p
            p_plus = torch.sigmoid(1.5 * (x[:, 0, :] - x[:, 3, :]))
            u_p = 0.15 + 0.2 * gc
            tracks = {
                "G_pil": pil.unsqueeze(1),
                "G_18": medium.unsqueeze(1),
                "G_55": broad.unsqueeze(1),
                "G_tether": tether.unsqueeze(1),
                "G_total": total.unsqueeze(1),
                "G_eff": eff.unsqueeze(1),
                "p_plus_pil": p_plus.unsqueeze(1),
            }
            raw = (eff.unsqueeze(1), u_p, tracks)
            if return_motif_hist:
                motif_raw = torch.ones((len(x), 4), device=x.device, dtype=torch.float32)
                return raw, motif_raw
            return raw

        def fields(self, raw_local, O: torch.Tensor, c: int = 0):
            g_all, u_p, _ = raw_local
            g_loc = g_all[:, c].float()
            # Nonlinear in O so O_sym before physics differs from averaging P_motif(O_f), P_motif(O_r)
            p_mot = (1.0 - torch.exp(-1.8 * O.float() * u_p.float())).clamp(max=0.95)
            h_p = -torch.log1p(-p_mot.clamp(max=1.0 - 1e-5))
            return g_loc, p_mot, u_p.float(), h_p, None

    class _MockMSCutHead(nn.Module):
        def __init__(
            self,
            *,
            gain: float = 1.0,
            scale: float = 1.0,
            in_window: int = 2114,
            bias_center_mode: str = "ema",
            nuc: bool = True,
        ) -> None:
            super().__init__()
            self.n_cond = 1
            self.cond_names = ["AR"]
            self.head_mode = "multiscale"
            self.in_window = int(in_window)
            self.slice_start = (self.in_window - 2114) // 2
            self.nuc = bool(nuc)
            self.count_head_mode = "biophysical_v2"
            self.bank = None
            self.K = 0
            self.scale_params = {"count_track": "G_eff", "mu_min": 6.0, "mu_max": 22.0}
            self.single_pillar = False
            self.l1_18_mult = 1.25
            self.l1_55_mult = 1.50
            self.mnase_bias = _MockMSBias(center_mode=bias_center_mode)
            self.local_heads = _MockMSLocalHeads(gain=gain)
            self.physics_c = nn.ModuleList([_MockMSPhysics(scale=scale)])
            self.count_heads = nn.ModuleList([nn.Linear(4, 1)])
            self.backbone_calls = 0

        def local_input(self, x: torch.Tensor) -> torch.Tensor:
            if self.slice_start > 0 and x.shape[-1] == self.in_window:
                return x[:, :, self.slice_start : self.slice_start + 2114]
            return x

        def backbone(self, x: torch.Tensor) -> torch.Tensor:
            self.backbone_calls += 1
            b, _, l = x.shape
            ramp = torch.linspace(0.2, 1.4, l, device=x.device, dtype=torch.float32).view(1, 1, l)
            # Deliberately non-RC-symmetric feature map
            return ramp * (0.4 + x[:, :1, :] * 0.8 + x[:, 2:3, :] * 0.3).expand(b, 4, l)

        def trunk(self, x: torch.Tensor):
            h_wide = self.backbone(x)
            if self.slice_start > 0:
                s = self.slice_start
                return h_wide[:, :, s : s + 2114], x[:, :, s : s + 2114], {}
            return h_wide, x, {}

        def openness(self, h: torch.Tensor) -> torch.Tensor:
            return torch.nn.functional.softplus(h[:, 0, :])

        def nuc_protection(self, h: torch.Tensor):
            pn = (0.1 + 0.2 * torch.sigmoid(h[:, 0, :])).clamp(max=0.9)
            hn = -torch.log1p(-pn)
            return pn, hn

        def base_fields(self, x: torch.Tensor):
            h, x_loc, _ = self.trunk(x)
            h_out = h[:, :, 557:1557].float()
            h_pool = h_out.mean(dim=-1)
            h_lse = torch.logsumexp(h_out, dim=-1)
            O = self.openness(h)
            lbL, lbR = self.mnase_bias(x_loc.float())
            slot, motif_raw = self.local_heads.dna_raw(x_loc, return_motif_hist=True)
            pn, hn = self.nuc_protection(h) if self.nuc else (None, None)
            extras = {"h_rings": h_pool * 0.5, "motif_raw": motif_raw}
            return _MockBaseFields(O, lbL, lbR, slot, pn, hn, h_pool, h_lse, extras=extras)

        @torch.no_grad()
        def base_fields_rc_avg(self, x: torch.Tensor):
            bf_f = self.base_fields(x)
            h_r, _, _ = self.trunk(x.flip((1, 2)))
            h_r_out = h_r[:, :, 557:1557].float()
            h_pool_r = h_r_out.mean(dim=-1)
            h_lse_r = torch.logsumexp(h_r_out, dim=-1)
            O_sym = 0.5 * (bf_f.O + self.openness(h_r).flip((-1,)))
            if self.nuc:
                pn_r, hn_r = self.nuc_protection(h_r)
                pn_sym = 0.5 * (bf_f.P_nuc + pn_r.flip((-1,)))
                hn_sym = 0.5 * (bf_f.h_nuc + hn_r.flip((-1,)))
            else:
                pn_sym, hn_sym = None, None
            bf_out = dataclasses.replace(bf_f, O=O_sym, P_nuc=pn_sym, h_nuc=hn_sym)
            bf_r_partial = _MockBaseFields(
                O=O_sym.flip((-1,)),
                log_bL=bf_f.log_bR.flip((-1,)),
                log_bR=bf_f.log_bL.flip((-1,)),
                local_slot=None,
                P_nuc=pn_sym.flip((-1,)) if pn_sym is not None else None,
                h_nuc=hn_sym.flip((-1,)) if hn_sym is not None else None,
                h_pool=h_pool_r,
                h_lse=h_lse_r,
                extras={"h_rings": h_pool_r * 0.5, "motif_raw": bf_f.extras["motif_raw"]},
            )
            return bf_out, bf_r_partial

        def forward_cond(self, base, c=0, return_tracks=False, compute_count=True):
            assert isinstance(base, _MockBaseFields), "Expected _MockBaseFields (extras must be preserved)"
            if compute_count:
                assert "h_rings" in base.extras and "motif_raw" in base.extras
            O, lbL, lbR, slot, pn, hn = base.O, base.log_bL, base.log_bR, base.local_slot, base.P_nuc, base.h_nuc
            sl = slice(557, 1557)
            g_loc, p_mot, u_p, h_p, _ = self.local_heads.fields(slot, O, c=c)
            p_tot = (1.0 - (1.0 - p_mot) * (1.0 - pn)) if pn is not None else p_mot
            G = O * g_loc
            scales = {k: v[:, c] for k, v in slot[2].items()}
            scales["G_reg_local"] = (
                scales["G_pil"] + self.l1_18_mult * scales["G_18"] + self.l1_55_mult * scales["G_55"]
            )
            E = (1.0 - p_tot).clamp(min=1e-4)
            A = 0.05 * O + 2.0 * (O * scales["G_total"]) + 1e-5
            lam_int = A * E * torch.exp(0.5 * (lbL + lbR))
            logits_2d = torch.zeros((len(O), 2, 1000), device=O.device)
            log_phys_rate = torch.log(lam_int[:, sl].sum(dim=-1).clamp(min=1e-6))
            if compute_count:
                plc = (
                    base.extras["h_rings"].mean(dim=-1)
                    + torch.log1p(G[:, sl].sum(dim=-1))
                    + 0.1 * log_phys_rate
                )
            else:
                plc = logits_2d.new_zeros(len(O))
            scale_sl = {k: v[:, sl] for k, v in scales.items()}
            tracks = {
                **scale_sl,
                "G": G[:, sl],
                "G_local": g_loc[:, sl],
                "O": O[:, sl],
                "P": p_tot[:, sl],
                "P_motif": p_mot[:, sl],
                "u_P": u_p[:, sl],
                "h_P": h_p[:, sl],
                "P_nuc": pn[:, sl] if pn is not None else torch.zeros_like(p_mot[:, sl]),
                "h_nuc": hn[:, sl] if hn is not None else None,
                "E": E[:, sl],
                "A": A[:, sl],
                "lam_int": lam_int[:, sl],
                "log_beta_L": lbL[:, sl],
                "log_beta_R": lbR[:, sl],
                "log_phys_rate": log_phys_rate,
                "log_R_sharp": torch.zeros_like(O),
                "log_w4": torch.zeros((len(O), 2, 1000, 4), device=O.device),
            }
            return logits_2d, plc, tracks

        @torch.no_grad()
        def predict_tracks(self, x_np: np.ndarray, c: int = 0, rc_average: bool = False):
            dev = next(self.parameters()).device
            x = torch.from_numpy(np.ascontiguousarray(x_np, dtype=np.float32)).to(dev)
            if rc_average:
                bf_f, bf_r_part = self.base_fields_rc_avg(x)
                l2, plc_f, tr = self.forward_cond(bf_f, c=c, return_tracks=True)
                slot_r = self.local_heads.dna_raw(self.local_input(x.flip((1, 2))))
                bf_r = dataclasses.replace(bf_r_part, local_slot=slot_r)
                _, plc_r, _ = self.forward_cond(bf_r, c=c, return_tracks=False)
                plc = 0.5 * (plc_f + plc_r)
            else:
                bf = self.base_fields(x)
                l2, plc, tr = self.forward_cond(bf, c=c, return_tracks=True)
            p1 = self.physics_c[c].marginal_1d_probs(l2, log_R_sharp=tr["log_R_sharp"], log_w4=tr["log_w4"])
            out = {"log1p_count": plc.cpu().numpy(), "prob_1d": p1.cpu().numpy()}
            for k, v in tr.items():
                if k not in ("log_R_sharp", "log_w4") and v is not None:
                    out[k] = v.cpu().numpy()
            return out

    rng = np.random.default_rng(7)
    idx_bases = rng.integers(0, 4, size=(2, 2114))
    x_np = np.eye(4, dtype=np.float32)[idx_bases].transpose(0, 2, 1)

    all_heads = (
        "log1p_count", "G", "G_local", "G_tilde",
        "G_pil", "G_18", "G_55", "G_tether", "G_total", "G_eff", "G_reg_local",
        "G_pil_tilde", "G_18_tilde", "G_55_tilde", "G_tether_tilde", "G_total_tilde", "G_eff_tilde",
        "p_plus_pil", "O", "P", "P_motif", "P_nuc", "h_nuc", "u_P", "h_P",
        "E", "A", "lam_int", "log_beta_L", "log_beta_R", "prob_left", "prob_right",
        "cuts_1d", "cuts_left", "cuts_right", "log_phys_rate",
    )
    tilde_map = {
        "G_tilde": "G_local",
        "G_pil_tilde": "G_pil",
        "G_18_tilde": "G_18",
        "G_55_tilde": "G_55",
        "G_tether_tilde": "G_tether",
        "G_total_tilde": "G_total",
        "G_eff_tilde": "G_eff",
    }

    # 1. Exact parity across all 33 heads for BOTH rc_average=False and rc_average=True
    m = _MockMSCutHead(gain=1.3, scale=1.5, nuc=True).to(device)
    r = pmnn.CutHeadV4Runner(m, device=device)
    assert np.isclose(r.tether_to_bg_scale, 225.0)
    for rc in (False, True):
        out = r.predict_windows(x_np, all_heads, rc_average=rc)
        ref = m.predict_tracks(x_np, c=0, rc_average=rc)
        for h in all_heads:
            if h == "prob_left":
                expected = ref["prob_1d"][:, 0, :]
            elif h == "prob_right":
                expected = ref["prob_1d"][:, 1, :]
            elif h == "cuts_left":
                cnt = np.maximum(np.expm1(ref["log1p_count"]), 0.0)[:, None]
                expected = cnt * ref["prob_1d"][:, 0, :]
            elif h == "cuts_right":
                cnt = np.maximum(np.expm1(ref["log1p_count"]), 0.0)[:, None]
                expected = cnt * ref["prob_1d"][:, 1, :]
            elif h == "cuts_1d":
                cnt = np.maximum(np.expm1(ref["log1p_count"]), 0.0)[:, None]
                expected = cnt * (ref["prob_1d"][:, 0, :] + ref["prob_1d"][:, 1, :])
            elif h in tilde_map:
                expected = ref[tilde_map[h]] * r.tether_to_bg_scale
            else:
                expected = ref[h]
            np.testing.assert_allclose(out[h], expected, rtol=1e-5, atol=1e-5, err_msg=f"rc={rc} head={h}")
    # Requesting cuts_1d alone (without log1p_count/prob_left/prob_right) matches exact RC-averaged counts
    for rc in (False, True):
        solo = r.predict_windows(x_np, ["cuts_1d"], rc_average=rc)
        assert list(solo.keys()) == ["cuts_1d"]
        ref = m.predict_tracks(x_np, c=0, rc_average=rc)
        cnt = np.maximum(np.expm1(ref["log1p_count"]), 0.0)[:, None]
        np.testing.assert_allclose(
            solo["cuts_1d"], cnt * (ref["prob_1d"][:, 0, :] + ref["prob_1d"][:, 1, :]), rtol=1e-5, atol=1e-5
        )
    # Verify p_plus_pil is NOT flattened to 0.5 under rc_average=True
    p_rc = r.predict_windows(x_np, ["p_plus_pil"], rc_average=True)["p_plus_pil"]
    assert float(np.max(np.abs(p_rc - 0.5))) > 0.2

    # 2. Fast backbone-free DNA-only path (0 backbone calls for both rc_average=False and True!)
    dna_only_heads = (
        "G_local", "G_tilde", "G_pil", "G_18", "G_55", "G_tether", "G_total", "G_eff",
        "G_reg_local", "G_pil_tilde", "G_18_tilde", "G_55_tilde", "G_tether_tilde",
        "G_total_tilde", "G_eff_tilde", "u_P", "p_plus_pil",
        "log_beta_L", "log_beta_R", "log_beta_L_raw", "log_beta_R_raw",
    )
    ref_rc0 = m.predict_tracks(x_np, c=0, rc_average=False)
    m.backbone_calls = 0
    with patch.object(m, "backbone", side_effect=AssertionError("backbone must not run on DNA-only heads")):
        for rc in (False, True):
            r.reset_stats()
            out_dna = r.predict_windows(x_np, dna_only_heads, rc_average=rc)
            assert r.n_forward_passes == 1
            for h in dna_only_heads:
                if h in ("log_beta_L_raw", "log_beta_R_raw"):
                    assert np.all(np.isfinite(out_dna[h]))
                elif h in tilde_map:
                    np.testing.assert_allclose(
                        out_dna[h], ref_rc0[tilde_map[h]] * r.tether_to_bg_scale, rtol=1e-5, atol=1e-5
                    )
                else:
                    np.testing.assert_allclose(out_dna[h], ref_rc0[h], rtol=1e-5, atol=1e-5)
    assert m.backbone_calls == 0

    # 3. nuc=False returns zeros for P_nuc and h_nuc without error
    m_nonuc = _MockMSCutHead(nuc=False).to(device)
    r_nonuc = pmnn.CutHeadV4Runner(m_nonuc, device=device)
    out_nn = r_nonuc.predict_windows(x_np, ["P_nuc", "h_nuc", "A"])
    np.testing.assert_allclose(out_nn["P_nuc"], 0.0)
    np.testing.assert_allclose(out_nn["h_nuc"], 0.0)

    # 4. Head validation errors (multiscale-only rejected on non-multiscale; bank-only rejected on multiscale)
    for bad_h in ("occ_dna:0", "occ_dna_max", "occ_dna_sum"):
        raised = False
        try:
            r.predict_windows(x_np, [bad_h])
        except ValueError:
            raised = True
        assert raised, f"Expected ValueError for bank head {bad_h!r} on multiscale model"

    m_plain = _MockMSCutHead(nuc=False).to(device)
    m_plain.scale_params = {}
    m_plain.head_mode = "free_scalar"
    r_plain = pmnn.CutHeadV4Runner(m_plain, device=device)
    for bad_h in ("G_pil", "G_18", "G_55", "G_tether", "G_pil_tilde", "p_plus_pil"):
        raised = False
        try:
            r_plain.predict_windows(x_np, [bad_h])
        except ValueError:
            raised = True
        assert raised, f"Expected ValueError for multiscale head {bad_h!r} on non-multiscale model"

    # 5. Calibrated fixed_bias_mean preserves BaseFields.extras on biophysical_v2 (rc=False and True)
    m_bat = _MockMSCutHead(bias_center_mode="batch").to(device)
    r_bat_uncal = pmnn.CutHeadV4Runner(m_bat, device=device)
    for bad_bc_h in ("cuts_1d", "cuts_left", "cuts_right"):
        raised = False
        try:
            r_bat_uncal.predict_windows(x_np, [bad_bc_h])
        except ValueError:
            raised = True
        assert raised, f"Expected ValueError for uncalibrated legacy batch bias_center on {bad_bc_h!r}"
    r_bat = pmnn.CutHeadV4Runner(m_bat, bias_center=0.05, device=device)
    for rc in (False, True):
        out_b = r_bat.predict_windows(x_np, ["log1p_count", "lam_int", "log_beta_L", "cuts_1d"], rc_average=rc)
        assert np.all(np.isfinite(out_b["log1p_count"]))
        assert np.all(np.isfinite(out_b["lam_int"]))
        assert np.all(np.isfinite(out_b["cuts_1d"]))

    # 6. WideCutHeadV4 geometry (in_window=2314, slice_start=100) + live pm.gextract
    m_wide = _MockMSCutHead(in_window=2314, gain=1.0).to(device)
    r_wide, v_wide = pmnn.gvtrack_create_cuthead("wd", m_wide, heads=("G_pil_tilde", "O", "log1p_count"), device=device)
    assert r_wide.seq_len == 2314 and r_wide.out_window == 1000 and r_wide._slice_start == 100
    chrom0 = str(pm.gintervals_all()["chrom"].iloc[0])
    iv = pd.DataFrame({"chrom": [chrom0, chrom0], "start": [5000, 9000], "end": [5200, 9200]})
    df_wide = pm.gextract(v_wide, intervals=iv, iterator=iv, colnames=["gp", "o", "cnt"], progress=False)
    assert len(df_wide) == 2 and np.all(np.isfinite(df_wide[["gp", "o", "cnt"]].to_numpy()))

    # 7. discover_cuthead_runs, run-dir resolution, gvtrack_create_cuthead_models, & atomic rollback
    m_a = _MockMSCutHead(gain=1.0, scale=1.0).to(device)
    m_b = _MockMSCutHead(gain=2.0, scale=1.5).to(device)
    with tempfile.TemporaryDirectory() as tmpdir:
        os.makedirs(os.path.join(tmpdir, "configs"))
        os.makedirs(os.path.join(tmpdir, "logs"))
        os.makedirs(os.path.join(tmpdir, "summary"))
        os.makedirs(os.path.join(tmpdir, "run_A", "model"))
        os.makedirs(os.path.join(tmpdir, "run_B", "model"))
        ckpt_a = os.path.join(tmpdir, "run_A", "model", "run_A.best.pt")
        ckpt_b = os.path.join(tmpdir, "run_B", "model", "run_B.best.pt")
        open(ckpt_a, "wb").close()
        open(ckpt_b, "wb").close()

        disc = pmnn.discover_cuthead_runs(tmpdir)
        assert disc == {"run_A": ckpt_a, "run_B": ckpt_b}

        class _FakeLoader:
            @staticmethod
            def load(path: str, device: str = "cpu"):
                return m_a if path == ckpt_a else m_b

        pm.gvtrack_clear()
        with patch("pymisha_nn.adapters._import_cuthead_v4", return_value=_FakeLoader):
            # Passing run_root directory + names rename mapping
            runners, vts = pmnn.gvtrack_create_cuthead_models(
                tmpdir,
                names={"run_A": "modA", "run_B": "modB"},
                heads=("G_pil_tilde", "log1p_count"),
                rc_average=True,
                device=device,
            )
        assert list(runners.keys()) == ["modA", "modB"]
        assert vts == {
            "modA": ["modA_G_pil_tilde", "modA_log1p_count"],
            "modB": ["modB_G_pil_tilde", "modB_log1p_count"],
        }
        flat_vts = [vt for cols in vts.values() for vt in cols]
        df_mm = pm.gextract(flat_vts, intervals=iv, iterator=iv, progress=False)
        assert len(df_mm) == 2
        # modB has gain=2.0 and scale=1.5 -> G_pil_tilde is 3x modA!
        np.testing.assert_allclose(
            df_mm["modB_G_pil_tilde"].to_numpy(),
            3.0 * df_mm["modA_G_pil_tilde"].to_numpy(),
            rtol=1e-5,
            atol=1e-5,
        )

        # Atomic rollback: 2nd model fails (multiscale head on non-multiscale m_plain) -> 1st model cleaned up!
        pm.gvtrack_clear()
        raised_rb = False
        try:
            pmnn.gvtrack_create_cuthead_models(
                {"ok1": m_a, "bad2": m_plain},
                heads=("G_pil", "O"),
                device=device,
            )
        except ValueError:
            raised_rb = True
        assert raised_rb
        assert pm.gvtrack_ls() == [], f"Expected atomic rollback leaving no vtracks, got {pm.gvtrack_ls()}"

    # 8. count_head_mode='linear' + count_extra() fp32 parity for log1p_count and cuts_1d (rc=False/True)
    #    plus fallback RC path (no base_fields_rc_avg) and gvtrack_create_cuthead sum vs mean
    class _MockLinearExtraCutHead(_MockMSCutHead):
        def __init__(self) -> None:
            super().__init__(gain=1.0, scale=1.0, nuc=True)
            self.count_head_mode = "linear"
            with torch.no_grad():
                self.count_heads[0].weight.fill_(0.25)
                self.count_heads[0].bias.fill_(0.5)

        def count_extra(self, c: int, extras: dict) -> torch.Tensor:
            return 0.75 * extras["h_rings"].mean(dim=-1).float()

        def forward_cond(self, base, c=0, return_tracks=False, compute_count=True):
            l2, _, tr = super().forward_cond(base, c=c, return_tracks=return_tracks, compute_count=False)
            if compute_count:
                with torch.amp.autocast(device_type=base.h_pool.device.type, enabled=False):
                    plc = self.count_heads[c](base.h_pool.float()).squeeze(-1).float() + self.count_extra(c, base.extras)
            else:
                plc = l2.new_zeros(len(base.O))
            return l2, plc, tr

    m_lin = _MockLinearExtraCutHead().to(device)
    r_lin = pmnn.CutHeadV4Runner(m_lin, device=device, amp_dtype="bf16" if device == "cuda" else None)
    for rc in (False, True):
        # Solo log1p_count hits the non-physics linear branch; cuts_1d hits _forward_windows_rc_native
        out_cnt = r_lin.predict_windows(x_np, ["log1p_count"], rc_average=rc)
        out_c1d = r_lin.predict_windows(x_np, ["cuts_1d", "cuts_left", "cuts_right"], rc_average=rc)
        ref_lin = m_lin.predict_tracks(x_np, c=0, rc_average=rc)
        np.testing.assert_allclose(out_cnt["log1p_count"], ref_lin["log1p_count"], rtol=1e-5, atol=1e-5)
        cnt_exp = np.maximum(np.expm1(ref_lin["log1p_count"]), 0.0)[:, None]
        np.testing.assert_allclose(
            out_c1d["cuts_1d"], cnt_exp * (ref_lin["prob_1d"][:, 0, :] + ref_lin["prob_1d"][:, 1, :]), rtol=1e-5, atol=1e-5
        )
        np.testing.assert_allclose(out_c1d["cuts_left"], cnt_exp * ref_lin["prob_1d"][:, 0, :], rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(out_c1d["cuts_right"], cnt_exp * ref_lin["prob_1d"][:, 1, :], rtol=1e-5, atol=1e-5)

    # Fallback RC path (no base_fields_rc_avg): cuts_left <-> cuts_right swap properly
    m_fb = _MockLinearExtraCutHead().to(device)
    r_fb = pmnn.CutHeadV4Runner(m_fb, device=device)
    with patch.object(type(m_fb), "base_fields_rc_avg", new=property(lambda _s: (_ for _ in ()).throw(AttributeError()))):
        out_fb = r_fb.predict_windows(x_np, ["cuts_1d", "cuts_left", "cuts_right"], rc_average=True)
        # cuts_left + cuts_right must still equal cuts_1d exactly under fallback RC swapping
        np.testing.assert_allclose(out_fb["cuts_left"] + out_fb["cuts_right"], out_fb["cuts_1d"], rtol=1e-5, atol=1e-5)

    # gvtrack_create_cuthead reduce="sum" vs reduce="mean" on cuts_1d (200 bp interval => sum == 200 * mean)
    pm.gvtrack_clear()
    _, vt_mean = pmnn.gvtrack_create_cuthead("c1d_m", m_lin, heads="cuts_1d", reduce="mean", device=device)
    _, vt_sum = pmnn.gvtrack_create_cuthead("c1d_s", m_lin, heads="cuts_1d", reduce="sum", device=device)
    df_sm = pm.gextract(vt_mean + vt_sum, intervals=iv, iterator=iv, colnames=["m", "s"], progress=False)
    np.testing.assert_allclose(df_sm["s"].to_numpy(), 200.0 * df_sm["m"].to_numpy(), rtol=1e-4, atol=1e-4)
