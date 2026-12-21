# `pymisha_nn` - PyTorch CNNs as `pymisha` virtual tracks

Wraps **any PyTorch `nn.Module` or callable** - DNA sequence-to-function CNNs or multi-track genomic CNNs - as a [`pymisha`](https://github.com/tanaylab/pymisha) model source, so its predictions are virtual tracks.

Model predictions can be queried in standard `pymisha` verbs (`gextract`, `gextract_torch`, `gextract_matrix`, `gscreen`, `gcor`, `gsummary`, `gquantiles`, `gdist`, `glookup`, `gpartition`, `gextract_variants`, and `device="cuda"` / `device="cpu"`), combined in expressions with on-disk tracks, or written to disk with `gtrack_create_from_model`.

`pymisha_nn` uses `pymisha`'s public model and function virtual track sources (`pm.gvtrack_create(name, model, head=...)`) and does not change `pymisha`.

## Key Features

- **Model runners:** `GenericPyTorchRunner` wraps a model taking `(B, 4, L)` one-hot DNA (`A, C, G, T`; `N` and chromosome overhangs zero-padded) and returning a tensor, tuple, or dict of heads, with optional AMP and reverse-complement averaging (with strand-paired heads). A runner is itself a `pymisha` model source (`seq_len`, `bin_size`, `track_names`, `score`, `stride`, `batch_size`).
- **Shared forward passes & active-head filtering:** both profile and scalar (one-value-per-window) sequence heads registered on one runner share one forward pass per window, and `score(codes, heads=...)` computes only the heads referenced by the query.
- **Window placement by `pymisha`:** one centred window per interval on an intervals iterator; on fixed bins, output spans that tile the chromosome from position 0 with the runner's stride, so values do not depend on the query.
- **Track-input CNNs (`input_type="tracks"`):** registered by `gvtrack_create_model` as `pymisha` function sources supporting both scalar `(B,)` and 1D spatial `(B, L_bins)` outputs.
- **Variant scoring & edits:** `pm.gextract_variants(..., variants=table)` and `edits=` work natively on both profile and scalar sequence heads.
- **Track materialization:** `gtrack_create_from_model()` writes several heads to dense or sparse tracks with atomic staging, rollback on failure, and cross-database overwrite protection.
- **Model loaders:** `CutHeadV4Runner` / `gvtrack_create_cuthead` and `CherimoyaRunner` / `gvtrack_create_cherimoya` (safe `weights_only=True` checkpoint loading), and `calibrate_cuthead_bias_center`.

---

## Installation

```bash
pip install git+https://github.com/vmindel/pymisha_nn_plugin.git
```

Or from a local checkout:

```bash
git clone https://github.com/vmindel/pymisha_nn_plugin.git
cd pymisha_nn_plugin
pip install -e .
```

Requires Python `>=3.10`, `torch`, `numpy`, `pandas`, and `pymisha>=0.34.0` (model virtual tracks and `pm.gtrack_create_from_model`).

---

## Quickstart: Any PyTorch DNA CNN

### 1. Wrap the model and register its heads

```python
import torch
import torch.nn as nn
import pymisha as pm
import pymisha_nn as pmnn

class MySeqCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(4, 64, kernel_size=15, padding=7),
            nn.GELU(),
            nn.Conv1d(64, 64, kernel_size=9, padding=4),
            nn.GELU(),
        )
        self.profile_head = nn.Conv1d(64, 1, kernel_size=1)
        self.count_head = nn.Linear(64, 1)

    def forward(self, x):  # x: (B, 4, L)
        h = self.stem(x)
        return {
            "profile": self.profile_head(h)[:, 0, :],  # (B, L) 1 bp profile
            "count": self.count_head(h.mean(dim=-1)).squeeze(-1),  # (B,) one value per window
        }

pm.gsetroot("/path/to/genome_db")

model = MySeqCNN()  # load your trained weights here

runner = pmnn.GenericPyTorchRunner(
    model,
    in_window=2048,                      # input window in bp
    out_window=2048,                     # output bins (even or odd); smaller for trimmed models
    out_bin_size=1,                      # bp per output bin (e.g. 32 for Borzoi-like models)
    track_names=["profile", "count"],    # dict key, tuple index ("0"), channel ("ch:2"), or "default"
    rc_average=True,                     # average forward + reverse-complement predictions
    device="cuda",
    amp_dtype="bf16",                    # None (fp32), "bf16", or "fp16"
    batch_size=256,                      # most windows per forward pass
)
pm.gvtrack_create("cnn_profile", runner, head="profile", func="avg")
pm.gvtrack_create("cnn_count", runner, head="count", func="avg")

# Score peaks alongside an on-disk observed track in one query
peaks = pm.gintervals_import_bed("peaks.bed", keep_order=True)
df = (
    pm.gextract(
        ["cnn_profile", "cnn_count", "np.where(np.isnan(obs_signal), 0, obs_signal)"],
        intervals=peaks,
        iterator=peaks,
        colnames=["pred_prof", "pred_cnt", "obs"],
    )
    .sort_values("intervalID")
    .drop(columns="intervalID")
)

# Standard pymisha verbs work on model virtual tracks (CPU or device="cuda")
r = float(pm.gcor("cnn_count", "np.where(np.isnan(obs_signal), 0, obs_signal)",
                  intervals=peaks, iterator=peaks)[0])
q99 = float(pm.gquantiles("cnn_profile", percentiles=0.99, intervals=peaks, iterator=20).iloc[0])
hits = pm.gscreen(f"cnn_profile > {q99:g}", intervals=peaks, iterator=20)
```

`pmnn.gvtrack_create_model("cnn_profile", model, window=2048, head="profile", reduce="mean", rc_average=True, device="cuda")` builds the runner and registers the head in one call; pass the returned runner to register more heads on it.

### 2. Where the windows go

On an intervals iterator each interval gets one window centred on it (several, stepping by the stride, for an interval longer than the stride). On a fixed-bin iterator (`iterator=20`) the output spans tile the chromosome from position 0, stepping by the stride, and each bin takes the window whose output centre is nearest. The stride defaults to the whole output span; set it on the runner (`stride=`) or per virtual track (`pm.gvtrack_create(..., stride=500)`). See `pm.gvtrack_create` for the details.

### 3. GPU tensors (`gextract_torch`) and FASTA-only genomes

```python
t = pm.gextract_torch(
    ["cnn_profile", "obs_signal"],
    intervals=peaks,
    iterator=20,
    colnames=["prof", "obs"],
    device="cuda",
)
# t["prof"], t["obs"] are torch.Tensor objects on CUDA

# FASTA-only inference (requires genome.fa + genome.fa.fai; no track DB needed)
pm.gsetroot("/path/to/genome.fa")
with pm.gwith_vtracks():
    pm.gvtrack_create("fa_cnn", runner, head="profile")
    df = pm.gextract("fa_cnn", intervals=pm.gintervals("chr1", 10_000, 20_000), iterator=20)
```

> **Tip:** Pass `iterator=` explicitly. `pm.gvtrack_iterator(name, sshift=..., eshift=...)` shifts the frames as for any virtual track; `dim=` (2D projection) is refused for model virtual tracks.

---

## Multi-Track Input CNNs (`input_type="tracks"`)

Run a PyTorch CNN over existing `pymisha` numeric tracks. Each window is extracted as a `(B, C, window // track_binsize)` float32 tensor (zero/`fill_nan`-padded at chromosome edges); the model can return either one scalar value per window `(B,)` or a 1D spatial profile `(B, out_window)` reduced over overlapping bins with `reduce=`:

```python
runner = pmnn.gvtrack_create_model(
    "epi_cnn",
    model=track_cnn,    # (B, C, L_bins) -> (B,) or (B, L_bins)
    input_type="tracks",
    tracks=["chip_track_a", "chip_track_b", "atac_track"],
    track_binsize=20,   # bp per input bin
    window=2000,        # 100 input bins of 20 bp
    fill_nan=0.0,       # replacement for missing values inside input tracks
    reduce="mean",      # reducer for spatial (B, L_bins) outputs
    device="cuda",
    batch_size=256,
)

scores = pm.gextract("epi_cnn", intervals=peaks, iterator=peaks)
```

---

## Variant Scoring & In-Silico Mutagenesis (`gextract_variants`)

Both profile and scalar sequence heads score an explicit variants table; each row is scored on one window centred on it, unedited (`ref`) and edited (`alt`):

```python
snps = pm.gintervals_import_vcf("variants.vcf")
var_df = pm.gextract_variants("cnn_profile", intervals=peaks, variants=snps, iterator=peaks)
var_df["delta"] = var_df["cnn_profile.alt"] - var_df["cnn_profile.ref"]
# Scalar sequence heads work the same way:
cnt_df = pm.gextract_variants("cnn_count", intervals=peaks, variants=snps, iterator=peaks)
```

For saturation mutagenesis, pass a table with the three alternative bases of every position of interest, or `variants=None` for every substitution inside the row itself.

---

## Materializing Predictions to On-Disk Tracks

Write one or several model virtual tracks to disk with `gtrack_create_from_model()`:

```python
pmnn.gtrack_create_from_model(
    {
        "pred.cnn.profile": "cnn_profile",
        "pred.cnn.count":   "cnn_count",
    },
    description="CNN predictions",
    intervals=locus,          # None = pm.gintervals_all()
    binsize=20,               # dense fixed-bin tracks (or sparse=True for irregular intervals)
    defval=float("nan"),
    overwrite=True,
    attrs={"model": "my_seq_cnn_v1"},
)
```

With the default `intervals` and `defval`, a `binsize` equal to the runner's output bin size, and virtual tracks that are plain heads of one sequence runner, the tracks are written by `pm.gtrack_create_from_model` in a single pass of the model over the genome. Any other dense request (a scope, another `binsize`, a `defval`, track-input models, shifted or edited virtual tracks) is extracted chromosome by chromosome into `pm.gtrack_writer`, which stages the tracks and rolls back on error; `sparse=True` stages sparse tracks under temporary names and swaps them in with rollback. On every route an existing track is replaced only once the new one is complete, and cross-database overwrites (e.g., overwriting a parent genome track when writing to a separate `userpath` project DB) are refused upfront.

---

## Custom Adapters & Built-in Model Helpers

To integrate a custom model family, subclass `pmnn.ModelRunner` and implement `predict_windows(x, heads, rc_average=...)`, returning `{head: (B, out_L) or (B,)}`; the base class provides `score` and the other `pymisha` model source attributes.

`pymisha_nn` also ships optional built-in adapters:
- **`gvtrack_create_cherimoya` / `CherimoyaRunner`** - 1D sequence-to-function `cherimoya` checkpoints (including multi-group stranded `signal_groups`, strand-swapping RC averaging, and `weights_only=True` loading).
- **`gvtrack_create_cuthead` / `gvtrack_create_cuthead_models` / `CutHeadV4Runner`** - biophysical 2D ChEC-seq `CutHeadV4` models (including v0.7.0 multiscale drives, gauge-invariant `*_tilde` heads, fast DNA-only evaluation, native `predict_tracks(rc_average=True)` parity, and multi-checkpoint registration via `discover_cuthead_runs`).

See [GUIDE.md](GUIDE.md) for detailed recipes and adapter-specific documentation.

---

## Upgrading from 0.3

- `pmnn.install(pm)` is gone (it was already a deprecated no-op); remove the call. The sequence one-hot helpers are gone too: use `pm.gseq_onehot(windows, pad=True, dtype=np.float32)`.
- The window placement modes (`tiled`, `tile_size`, `tile_flank`, `supports_tiled`, `stitch_stride`, `stitch_blend`) are gone: `pymisha` places the windows. `stitch_stride` is now `stride`.
- `reduce` takes `pymisha` virtual track function names (`mean`, `sum`, `max`, `min`, ...); `center`, `lse`, callables and `reduce_scope` are gone.
- `rc_average` and `batch_size` belong to the runner, shared by its virtual tracks.
- `variant_reach` is gone: pass `variants=`, or `variants=None` for every substitution inside the row itself.
- `clear_model_cache` is gone. `pymisha` keeps the outputs of a runner that has a `cache_key` (set for runners loaded from a checkpoint path; pass `cache_key=` for a model object) for the session: `pm.gvtrack_cache_clear()` empties it.
- Any sequence head (profile or scalar) can be registered on an edited genome: `pm.gvtrack_create(name, runner, head=..., edits=pm.gseq_edit_shuffle(sites, k=2, seed=60427))` or `pmnn.gvtrack_create_model(name, runner, head=..., edits=...)` (see GUIDE.md, Recipe 5).

---

## Running Tests

Run the portable synthetic unit suite (uses `pymisha`'s built-in example DB, no external checkpoints required):

```bash
python tests/run_all.py --unit-only
# or with pytest:
pytest tests/test_unit_synthetic.py
```
