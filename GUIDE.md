# `pymisha_nn` User Guide

How to run PyTorch CNNs (`CutHeadV4`, `Cherimoya`, or your own DNA / multi-track `nn.Module`) **live on GPU inside `pymisha`** - usable directly in `gextract`, `gextract_torch`, `gscreen`, `gcor`, `gsummary`, `gquantiles`, `gdist`, `glookup`, `gpartition`, `gextract_variants`, and `device="cuda"` verbs. Requires `pymisha >= 0.34.0` (tested against `0.36.0`).

---

## 1. Setup on WEXAC

`pymisha_nn` is a standalone module - it does not modify `pymisha`, your conda environment or your `mm10` track DB.

Add both `pymisha_nn` and (if using `CutHeadV4`) `vplot2d` to `PYTHONPATH`, and run GPU scripts through `bsub` using `seqtfun031` (never run torch/GPU work on the login node):

```bash
#!/bin/bash
#BSUB -J my_cnn_misha
#BSUB -q short-gpu
#BSUB -gpu "num=1:j_exclusive=no:gmem=16G"
#BSUB -R "rusage[mem=32000]"
#BSUB -M 32000
#BSUB -R "affinity[thread*4]"
#BSUB -oo logs/run.%J.log
#BSUB -eo logs/run.%J.err
set -euo pipefail

PY=/home/labs/barkailab/vovam/miniconda/envs/seqtfun031/bin/python
export PYTHONNOUSERSITE=1 TORCHDYNAMO_DISABLE=1
export PYTHONPATH="/home/labs/barkailab/vovam/projects/pymisha_nn:/home/labs/barkailab/vovam/KLF_paper_analysis/cherimoya_trial/vplot2d:${PYTHONPATH:-}"

$PY my_analysis.py
```

Inside Python:

```python
import pymisha as pm
import pymisha_nn as pmnn

pm.gsetroot("/home/labs/barkailab/vovam/mm10")
```

---

## 2. Mental Model

1. **Wrap your CNN in a runner** (`GenericPyTorchRunner`, `CutHeadV4Runner`, `CherimoyaRunner`, or your own `ModelRunner` subclass). A runner is a `pymisha` model source: it has `seq_len`, `bin_size`, `track_names`, `score`, `stride` and `batch_size`.
2. **Register heads as virtual tracks:** `pm.gvtrack_create("klf5_G", runner, head="G")`, or the helpers `pmnn.gvtrack_create_model` / `gvtrack_create_cuthead` / `gvtrack_create_cherimoya`, which build the runner and call `pm.gvtrack_create` for you.
3. **Query it like any misha track:** pass the vtrack names to `pm.gextract`, `pm.gextract_torch`, `pm.gscreen`, `pm.gcor`, `pm.gsummary`, `pm.gquantiles`, `pm.gdist`, `pm.glookup`, `pm.gpartition` or `pm.gextract_variants` (including `device="cuda"`).

Heads registered on the same runner share its forward passes: a query that reads `klf5_log1p_count`, `klf5_G`, and `klf5_O` runs the model once per window and keeps all three heads. `pymisha` passes `heads=` to `runner.score(codes, heads=...)`, so only the heads referenced by the query are computed (e.g., querying `klf5_G` alone skips physics and other unused heads).

Scalar sequence heads (`log1p_count`, `log_phys_rate`, Cherimoya `count`, or any `(B,)` scalar output of your own sequence model) are broadcast across `runner.out_window` bins inside `score()`, so they are native `pymisha` model source heads — sharing forward passes, `cache_key` session caching, `edits=`, and `pm.gextract_variants` with profile heads. Multi-track input models (`input_type="tracks"`) are registered as `pymisha` function sources supporting both scalar `(B,)` and 1D spatial `(B, out_window)` outputs.

---

## 3. Where the Windows Go

`pymisha` places the windows of every sequence-input head (profile and scalar; see `pm.gvtrack_create`):

| Iterator | Windows |
|---|---|
| **Intervals** (`iterator=peaks`) | Each interval (after `sshift`/`eshift`) gets one window centred on it when it is no longer than the stride; longer intervals get several, stepping by the stride symmetrically about the centre. |
| **Fixed bins** (`iterator=20`, or none) | Output spans tile the chromosome from position 0, stepping by the stride, as genome-wide inference writes a track. The value at a position does not depend on the query, so `gextract`, `gscreen`, `gsummary` and `gtrack_create_from_model` agree. |

- The **stride** (`stride=` on `gvtrack_create` / the helpers, or the runner's `stride`) defaults to the whole output span (1000 bp for `CutHeadV4` / `Cherimoya`): each bin is predicted once. A smaller stride (a multiple of the output bin size) runs more windows and keeps, for each bin, the window whose output centre is nearest, so bins sit further from window edges.
- Every forward pass is at the model's training length (2114 bp for `CutHeadV4`), so `CheriBlock` LayerNorm statistics are as in training.
- Both even and odd output bin counts (`out_window`) are supported by `pymisha >= 0.31.0`.
- `rc_average=True` on the runner averages forward and reverse-complement predictions inside `score`, swapping strand-paired heads (`rc_swap_pairs`).

---

## 4. Recipes

### Recipe 1: `CutHeadV4` Biophysical Models (`gvtrack_create_cuthead`)

#### Available `heads`

| Head | Shape | Meaning |
|---|---|---|
| `"log1p_count"` | scalar | Predicted `log(1 + total fragments)` in ±500 bp |
| `"G"` | 1 bp | Effective tethered generator field `O * G_local` (`O * G_eff` on multiscale) |
| `"P_motif"` | 1 bp | Openness-gated TF motif protection |
| `"P_nuc"` | 1 bp | Nucleosome protection (`nuc=True` checkpoints; `0` otherwise) |
| `"h_nuc"` | 1 bp | Unbounded nucleosome steric hazard (`nuc=True`; `0` otherwise) |
| `"P"` | 1 bp | Total protection (`1 - (1 - P_motif)(1 - P_nuc)`) |
| `"u_P"` | 1 bp | Intrinsic pre-footprint DNA steric protection (**DNA-only fast path**) |
| `"h_P"` | 1 bp | Openness-gated spread motif steric hazard |
| `"O"` | 1 bp | Smooth chromatin openness |
| `"A"` | 1 bp | Local MNase cleavage activity |
| `"E"` | 1 bp | Exposure `1 - P` |
| `"lam_int"` | 1 bp | Effective cut intensity `A * E * beta_mid` |
| `"log_beta_L"`, `"log_beta_R"` | 1 bp | Centered MNase bias (**DNA-only fast path**; native `ema`/`none` checkpoints, or `bias_center` on legacy) |
| `"prob_left"`, `"prob_right"` | 1 bp | Marginal 1D fragment-end probabilities from 2D V-plot |
| `"log_phys_rate"` | scalar | Log total 2D physics rate |
| `"G_local"` | 1 bp | Direct DNA generator affinity (**DNA-only fast path**, no backbone) |
| `"G_tilde"` | 1 bp | Gauge-invariant generator ratio `G_local * tether_to_bg_scale` (`EqBp/bp`, **DNA-only fast path**) |
| `"G_pil"`, `"G_18"`, `"G_55"` | 1 bp | `v0.7.0` multiscale pillar / 18-bp / 55-bp local DNA drives (**DNA-only fast path**) |
| `"G_tether"`, `"G_total"`, `"G_eff"`, `"G_reg_local"` | 1 bp | `v0.7.0` multiscale tethered (`G_pil + G_18`), total, effective, and L1-weighted drives (**DNA-only fast path**) |
| `"G_pil_tilde"`, `"G_18_tilde"`, `"G_55_tilde"`, `"G_tether_tilde"`, `"G_total_tilde"`, `"G_eff_tilde"` | 1 bp | `v0.7.0` multiscale drives scaled by `tether_to_bg_scale` (`EqBp/bp` for cross-construct comparison, **DNA-only fast path**) |
| `"p_plus_pil"` | 1 bp | `v0.7.0` plus-strand pillar probability (**DNA-only fast path**, preserved on `+` strand under `rc_average=True`) |
| `"occ_dna:<k>"` | 1 bp | Binding probability of motif-bank filter `k` (`0..K-1`, `head_mode="bank"`, **DNA-only fast path**) |
| `"occ_dna_max"`, `"occ_dna_sum"` | 1 bp | Max / sum occupancy across all `K` motif filters (`head_mode="bank"`, **DNA-only fast path**) |
| `"log_beta_L_raw"`, `"log_beta_R_raw"` | 1 bp | Uncentered MNase bias (**DNA-only fast path**, matches `score_sequences()`) |

> **Fast DNA-only path & `rc_average=True` parity:** Querying only DNA-only heads (e.g. `G_pil`, `G_18`, `G_55`, `G_tether_tilde`, `G_tilde`, `u_P`, `p_plus_pil`, `occ_dna:*`, `log_beta_*`) automatically skips the 9-layer dilated `CherimoyaBackbone` (strictly shift-equivariant 21-bp RF, exact at `stride=1000`). When `rc_average=True` is enabled on `CutHeadV4Runner`, it matches `CutHeadV4.predict_tracks(..., rc_average=True)` verbatim—symmetrizing backbone openness `O` (and `P_nuc`) before nonlinear protection/physics, preserving `+`-strand `p_plus_pil`, and averaging forward + RC `log1p_count`. Run directories (e.g. `.../AR_dLBD_PBGW` or `.../model`) are resolved automatically to their `.best.pt` checkpoint.

> **MNase bias centering on legacy checkpoints (`bias_center`):** Newer `CutHeadV4` checkpoints trained with `bias_center_mode="ema"` or `"none"` already store a fixed centering constant and work out of the box for every head. Older checkpoints saved without `bias_center_mode` default to per-batch mean centering inside `CutHeadV4.predict_tracks()`, which makes `log_beta_L/R`, `lam_int`, `prob_left/right`, and `log_phys_rate` depend on batch composition. With the default `bias_center=None`, all bias-invariant heads (`log1p_count`, `G`, `G_local`, `P_motif`, `P`, `P_nuc`, `O`, `A`, `E`, `occ_dna:*`, `log_beta_*_raw`) work silently, while requesting any of those 6 bias-centered heads on a legacy checkpoint raises `ValueError` rather than guessing an uncalibrated constant. To score those 6 heads on a legacy checkpoint, calibrate the training-mix constant once via `bc = pmnn.calibrate_cuthead_bias_center(ckpt, peaks_npz, negatives_npz, negative_ratio=0.25, jitter=500)` and pass `bias_center=bc` (or pass `bias_center="batch"` to opt into legacy per-batch centering with a `RuntimeWarning`).

#### Scoring peaks alongside real observed tracks

```python
import pandas as pd
import numpy as np
import pymisha as pm
import pymisha_nn as pmnn

pm.gsetroot("/home/labs/barkailab/vovam/mm10")

ckpt = "/home/labs/barkailab/vovam/KLF_paper_analysis/cherimoya_trial/vplot2d/models/KLF5FULL_v4_3_K64_s0/best.pt"

# Registers klf5_log1p_count, klf5_G, klf5_P_motif, klf5_O, klf5_A, klf5_occ_dna_0
runner, vtracks = pmnn.gvtrack_create_cuthead(
    "klf5",
    ckpt,
    heads=("log1p_count", "G", "P_motif", "O", "A", "occ_dna:0"),
    cond=0,            # int index or condition name for multi-condition models
    reduce="mean",     # pymisha vtrack function over each interval's bins ("mean", "sum", "max", "min", ...)
    device="cuda",
    amp_dtype="bf16",
    batch_size=256,
)
# All 6 heads (including scalar log1p_count) share one native pymisha model source and forward passes.

# Also create a normal misha vtrack for the observed KLF5 ChEC-seq track
pm.gvtrack_create(
    "obs_klf5",
    "nmumg.chec.klf.bw20bin.repeats.klf5full_1",
    func="sum", sshift=-350, eshift=350,
)

# Load peaks (keep_order=True preserves BED row order)
peaks = pm.gintervals_import_bed("my_peaks.bed", keep_order=True)
peaks = pm.gintervals_normalize(peaks, 300)

# Extract all model heads + observed signal in one query (all 6 model heads share one forward pass)
df = (
    pm.gextract(
        [*vtracks, "np.log1p(np.where(np.isnan(obs_klf5), 0, obs_klf5))"],
        intervals=peaks,
        iterator=peaks,
        colnames=["pred_cnt", "G", "P_motif", "O", "A", "occ0", "obs_log1p"],
    )
    .sort_values("intervalID")
    .drop(columns="intervalID")
)

# Live correlation across peaks
r = float(pm.gcor("klf5_log1p_count", "np.log1p(np.where(np.isnan(obs_klf5), 0, obs_klf5))",
                  intervals=peaks, iterator=peaks)[0])
print(f"Pearson r = {r:.4f}")
```

#### Dense locus / chromosome scan

```python
runner, vtracks = pmnn.gvtrack_create_cuthead(
    "klf5",
    ckpt,
    heads=("G", "P_motif", "O", "A"),
    device="cuda",
    amp_dtype="bf16",
    batch_size=256,
    stride=500,              # default: the whole 1000 bp output span
)

locus = pd.DataFrame({"chrom": ["chr3"], "start": [93_000_000], "end": [94_000_000]})

# 1 Mb @ 20 bp across 4 biophysical heads, windows on the chromosome-origin grid
df = pm.gextract(vtracks, intervals=locus, iterator=20)

# Live biophysical peak calling directly with gscreen:
q99 = float(pm.gquantiles("klf5_G", percentiles=0.99, intervals=locus, iterator=20).iloc[0])
active_generators = pm.gscreen(f"klf5_G > {q99:g} & klf5_O > 0.3", intervals=locus, iterator=20)
```

#### Multi-model comparison (e.g. `CutHeadV4 v0.7.0` AR truncation ladder via `gvtrack_create_cuthead_models`)

Load and compare several trained `CutHeadV4` checkpoints (or an entire parent run directory containing `<run>/model/<run>.best.pt` subdirectories) in one atomic call. Use the gauge-invariant `*_tilde` (`EqBp/bp`) heads when comparing amplitudes across independently trained constructs:

```python
run_root = "/home/labs/barkailab/vovam/runs/AR_truncations_multiscale_v070"

# Inspect discovered runs: {'AR_dLBD_PBGW': '.../AR_dLBD_PBGW.best.pt', ...}
runs = pmnn.discover_cuthead_runs(run_root)

# Register all constructs (or a subset/renamed dict via names=...) simultaneously
runners, vtracks = pmnn.gvtrack_create_cuthead_models(
    run_root,
    names={
        "mAR_WT_lig": "wt",
        "AR_dLBD_PBGW": "dlbd",
        "NMuMG_mAR_dLBD_dN300": "dn300",
        "mAR_DBD": "dbd",
    },
    heads=("log1p_count", "G_pil_tilde", "G_18_tilde", "G_55_tilde", "G_tether_tilde", "O", "P_motif"),
    rc_average=True,
    amp_dtype="bf16",
    device="cuda",
    batch_size=128,
)

# Extract all models & heads side-by-side in one pm.gextract call
all_vts = [vt for cols in vtracks.values() for vt in cols]
df = pm.gextract(all_vts, intervals=peaks, iterator=peaks).sort_values("intervalID")

# Compare NDR openness coupling (O vs G_55) and variant effects across constructs
r_dlbd = float(pm.gcor("dlbd_O", "dlbd_G_55_tilde", intervals=peaks, iterator=100)[0])
r_dbd  = float(pm.gcor("dbd_O",  "dbd_G_55_tilde",  intervals=peaks, iterator=100)[0])
ism_dbd = pm.gextract_variants("dbd_G_tether_tilde", intervals=summit_iv, variants=snps, iterator=summit_iv)
```

---

### Recipe 2: `Cherimoya` Checkpoints (`gvtrack_create_cherimoya`)

Works with `cherimoya 0.3.1` `.torch` files via safe `weights_only=True` loading (`compile=False` automatically so Triton/cudagraphs don't conflict); for trusted legacy `0.2.0` full-module pickled `.torch` files, pass `allow_unsafe_pickle=True`:

```python
cheri_ckpt = "/home/labs/barkailab/vovam/KLF_paper_analysis/cherimoya_trial/cheri031/pooled/KLF5FULL_pooled/KLF5FULL_pooled.torch"

runner, vtracks = pmnn.gvtrack_create_cherimoya(
    "cheri",
    cheri_ckpt,
    heads=("count", "profile_counts"),   # also "profile" (logits), "profile_prob"
    device="cuda",
    amp_dtype="bf16",
    batch_size=256,
)

df = pm.gextract(vtracks, intervals=locus, iterator=20)
```

---

### Recipe 3: Any Custom PyTorch DNA CNN

Plug in any `nn.Module` (or Python callable) that accepts a float32 tensor `(B, 4, window)` (channels `A, C, G, T`; `N` = all zeros):

```python
runner = pmnn.GenericPyTorchRunner(
    my_cnn,                     # nn.Module or callable(x_tensor) -> Tensor | tuple | dict
    in_window=2114,
    out_window=1000,            # defaults to in_window; even or odd bin counts supported
    out_bin_size=1,             # bp per output bin (e.g. 32 for Borzoi-like models)
    track_names=["profile", "second_head"],  # dict keys, tuple indices ("0"), channels ("ch:2"), or "default"
    rc_average=True,            # average forward + reverse-complement predictions
    device="cuda",
    amp_dtype="bf16",
    batch_size=256,
)
pm.gvtrack_create("my_pred", runner, head="profile")                 # func="avg" by default
pm.gvtrack_create("my_pred_h2", runner, head="second_head", func="max")
```

`pmnn.gvtrack_create_model("my_pred", my_cnn, window=2114, out_window=1000, head="profile", ...)` does the same in one call (it builds the runner and returns it; pass the runner again to add heads), and also handles heads that give one value per window.

---

### Recipe 4: Multi-Track Input CNN (`input_type="tracks"`)

A multi-layer PyTorch CNN operating on existing `pymisha` tracks (direct deep-learning counterpart to R `misha`'s `glm_pred`):

```python
# `my_track_cnn` takes (B, C, L_bins) where C = len(tracks) and L_bins = window // track_binsize,
# and returns either (B,) or (B, out_window) (reduced over overlapping bins with reduce=).
pmnn.gvtrack_create_model(
    "epi_cnn",
    model=my_track_cnn,
    input_type="tracks",
    tracks=[
        "nmumg.chec.klf.bw20bin.repeats.klf5full_1",
        "nmumg.chec.klf.bw20bin.repeats.klf15full_1",
    ],
    track_binsize=20,           # bin size of input tracks in bp
    window=2000,                # 100 bins of 20 bp
    fill_nan=0.0,               # NaN replacement before feeding the CNN
    reduce="mean",              # reducer for spatial (B, out_window) outputs
    device="cuda",
    batch_size=256,
)

scores = pm.gextract("epi_cnn", intervals=peaks, iterator=peaks)
```

---

### Recipe 5: Live GPU Variant Scoring & ISM (`pm.gextract_variants`)

Both profile and scalar sequence heads score an explicit table of variants: each row gets one window centred on it, unedited for `.ref` and with the substitution for `.alt`, so the difference is the variant's effect alone. With `variants=None` every substitution inside the row itself is scored.

```python
pmnn.gvtrack_create_cuthead("klf5_g", ckpt, heads="G", device="cuda", batch_size=256)
summit = 180029946
summit_iv = pm.gintervals("chr1", summit, summit + 1)

# Explicit table of SNPs (chrom, start [0-based], ref, alt - e.g. from gintervals_import_vcf)
snps = pd.DataFrame({
    "chrom": ["chr1", "chr1"],
    "start": [180029945, 180029948],
    "ref":   ["G", "C"],
    "alt":   ["A", "T"],
})
var_df = pm.gextract_variants("klf5_g", intervals=summit_iv, variants=snps, iterator=summit_iv)
var_df["delta"] = var_df["klf5_g.alt"] - var_df["klf5_g.ref"]

# Saturation mutagenesis: list the 3 alternatives of every base in +/-10 bp
pos = np.arange(summit - 10, summit + 11)
ref = pm.gseq_extract(pm.gintervals("chr1", int(pos[0]), int(pos[-1]) + 1))[0].upper()
ism = pd.DataFrame([(p, r, a) for p, r in zip(pos, ref) for a in "ACGT" if a != r],
                   columns=["start", "ref", "alt"]).assign(chrom="chr1")
ism_df = pm.gextract_variants("klf5_g", intervals=summit_iv, variants=ism, iterator=summit_iv)
```

**In-silico knockouts and other edits (`edits=`).** Any sequence head (profile or scalar) registered with `edits=` predicts an edited genome, next to the reference prediction and to observed tracks in one `gextract`. The edits come from `pymisha`'s `gseq_edit_*` builders (shuffle, implant, insert, delete, transplant, reverse complement), which take intervals:

```python
runner = pmnn.CutHeadV4Runner(ckpt, device="cuda", batch_size=256, track_names=["G", "log1p_count"])
ko = pm.gseq_edit_shuffle(motif_sites, k=2, seed=60427)   # one shuffled site per row of motif_sites
pm.gvtrack_create("g", runner, head="G")
pm.gvtrack_create("g_ko", runner, head="G", edits=ko)
pm.gvtrack_create("cnt_ko", runner, head="log1p_count", edits=ko)
pm.gextract(["g", "g_ko", "g_ko - g", "cnt_ko"], intervals=peaks, iterator=peaks)
```

Only the windows that reach an edit are scored again. `pmnn.gvtrack_create_model`, `gvtrack_create_cuthead`, and `gvtrack_create_cherimoya` also accept `edits=` and `anchor=` directly.

---

### Recipe 6: Materialize Predictions as On-Disk `pymisha` Tracks (`gtrack_create_from_model`)

`pm.gtrack_create(name, description, "klf5_G", iterator=20)` writes one head. For **multi-head** materialization in one query (profile heads of one runner share forward passes) with automatic provenance attributes and cross-DB overwrite protection, use `pmnn.gtrack_create_from_model`. With the default `intervals` and `defval`, a `binsize` equal to the runner's output bin size, and virtual tracks that are plain heads of one sequence runner, the tracks are written by `pm.gtrack_create_from_model` in a single pass of the model over the genome. Any other dense request (a scope, another `binsize`, a `defval`, track-input models, shifted or edited virtual tracks) is extracted chromosome by chromosome into `pm.gtrack_writer`, which stages the tracks and rolls back on error; `sparse=True` stages sparse tracks under temporary names and swaps them in with rollback. Existing destination tracks are never replaced until inference and staging succeed:

```python
# Tip: write derived tracks to a project-local trackdb or dataset rather than cluttering ~/mm10!
pmnn.gtrack_create_from_model(
    {
        "pred.klf5.count": "klf5_log1p_count",
        "pred.klf5.G":     "klf5_G",
        "pred.klf5.P":     "klf5_P_motif",
        "pred.klf5.O":     "klf5_O",
    },
    description="CutHeadV4.3 KLF5FULL predictions (stride 500, bf16)",
    intervals=region_or_none,   # None = pm.gintervals_all()
    binsize=20,                 # dense fixed-bin track (or sparse=True for irregular intervals)
    defval=float("nan"),        # keep NaN for uncovered continuous bins
    overwrite=True,
    attrs={"model": "KLF5FULL_v4_3_K64_s0", "stride": "500"},
)
```

---

### Recipe 7: `pymisha 0.30+` GPU Tensors (`gextract_torch`), `device="cuda"`, & FASTA-Only Genomes

Model virtual tracks work in `gextract_torch` and every `device=` verb:

```python
# 1. Return CUDA tensors directly (klf5 heads share forward passes) + GPU-resident observed track
out = pm.gextract_torch(
    ["klf5_G", "klf5_O", "obs_klf5"],
    intervals=locus,
    iterator=20,
    colnames=["G", "O", "obs"],
    device="cuda",
)
# out["G"], out["O"], out["obs"] are float64 CUDA tensors

# 2. Mix live neural vtracks with GPU-resident physical tracks in device="cuda" verbs
r = float(pm.gcor("klf5_log1p_count", "obs_klf5", intervals=peaks, iterator=peaks, device="cuda")[0])
hits = pm.gscreen("klf5_G > 0.2 & obs_klf5 > 5", intervals=locus, iterator=20, device="cuda")

# 3. Score a sequence model on ANY indexed FASTA (.fa + .fai) without building a misha DB
pm.gsetroot("/path/to/custom_genome.fa")
with pm.gwith_vtracks():
    pmnn.gvtrack_create_cuthead("fa_klf5", ckpt, heads="G", device="cuda", stride=500)
    fa_df = pm.gextract("fa_klf5", intervals=pm.gintervals("contig1", 0, 50_000), iterator=20)
```

> **Tip:** Call `pm.gpu_clear()` after heavy `device="cuda"` / `gextract_torch` runs to free GPU-cached physical tracks and genome sequence buffers if VRAM is tight.

---

## 5. Quick Gotchas & Tips

- **Pass `iterator=` explicitly** (e.g. `iterator=peaks` or `iterator=20`). With no iterator, a profile head iterates its runner's output bin size.
- **Multitasking:** `pymisha` runs the model in the calling process before it forks, and the child processes do not touch the model. If a CUDA query misbehaves with multitasking, set `pm.CONFIG["multitasking"] = False`.
- **Query size:** `pymisha` refuses a query that needs more than 20 million output bins of one head; scan chromosome by chromosome or write a track with `gtrack_create_from_model`.
- **Keep `gextract` row order aligned:** just like standard `pymisha`, call `.sort_values("intervalID").drop(columns="intervalID")` when matching rows back to an unsorted peaks DataFrame.
- **Raise `max_data_size` for large 1 bp extractions:** e.g. `pm.CONFIG["max_data_size"] = 100_000_000` when pulling >1M rows in one `gextract` call (or iterate chromosome-by-chromosome).
- **`pm.gquantiles` / `pm.gcor` return shapes:** pass `percentiles=` (never `probs=`); `gquantiles` returns a `pandas.Series` (index with `.iloc[0]`) and `gcor` returns a 1D NumPy array (extract scalar with `float(cor[0])`).
- **Standard vtrack helpers & validation:** `pm.gvtrack_ls()`, `pm.gvtrack_info("klf5_G")`, `pm.gvtrack_iterator("klf5_G", sshift=-100, eshift=100)`, `pm.gvtrack_rm("klf5_G")`, `pm.gvtrack_clear()`, and `pm.gwith_vtracks()` (on `pymisha >= 0.28`) all work, and vtrack names follow `pymisha`'s clash validation (existing tracks and interval sets cannot be shadowed). `pm.gvtrack_filter(...)` masks part of a model vtrack as for any track. `pm.gvtrack_iterator(..., dim=)` (2D projection) is refused for model vtracks.
- **First-call warmup:** Expect ~8-10 s once per session for `CheriBlock` Triton JIT compilation.
- **Check GPU stats anytime:** `runner.n_forward_passes`, `runner.n_windows_scored` (reset with `runner.reset_stats()`). `pymisha` probes one all-N window once per runner object (cached until `seq_len`, `bin_size`, `track_names`, or `cache_key` change) to learn the output geometry.
- **Session cache of predictions:** a runner loaded from a checkpoint path has a `cache_key` (the file's path, size and modification time, with `rc_average`, `amp_dtype`, the device type and the adapter's selection such as `cond`), so `pymisha` keeps each scored window's output (both profile and scalar heads) in host memory and later queries (another `reduce`, another iterator, an edited genome over the same loci) score only windows not seen before. For a model object pass `cache_key=` to the runner (any hashable value that identifies the weights); without it nothing is cached (and `gextract_torch(..., device="cuda")` keeps tensors on GPU zero-copy). `runner.cache_key = None` switches it off, `pm.gvtrack_cache_clear()` empties the cache, `pm.CONFIG["model_cache_size"]` bounds it (bytes, 0 = off). Change the key if you change a model's weights in place. A `CutHeadV4Runner` with `bias_center="batch"` is never cached.
