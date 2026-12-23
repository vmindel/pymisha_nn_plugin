"""AlphaGenome PyTorch adapter for ``pymisha_nn`` virtual tracks.

Wraps ``alphagenome_pytorch.AlphaGenome`` as a native ``pymisha`` model source
(:class:`AlphaGenomeRunner`) with:

- Centered output cropping (e.g. ``131,072 bp -> 65,536 bp``) so heads only run
  on the central output span with ample flanks and zero edge artifacts.
- Active-head and decoder skipping: querying only 128-bp modalities
  (``chip_tf``, ``chip_histone``) or running in ``resolution=128`` mode skips
  the expensive 1-bp U-Net decoder completely.
- Cropped CPU embedding LRU cache (1-bp and 128-bp tiers) so adding additional
  AlphaGenome tracks at the same locus—or inspecting multiple modalities on an
  in-silico edited window—avoids re-running the 450M-parameter transformer.
- Metadata-aware head catalog (mouse / human parquet, CSV, or TSV) with
  human-readable labels, free aggregate summary heads (``dnase:mean``,
  ``atac:mean``, ``rna_seq:mean_pos/neg``, ``cage:mean_pos/neg``), and automatic
  ``+``/``-`` strand pairing for ``rc_average=True``.
- Lightweight weight-sharing views (:meth:`AlphaGenomeRunner._with_config`) so
  switching context length, resolution, or organism reuses loaded GPU weights.
"""

from __future__ import annotations

from collections import OrderedDict
import hashlib
import os
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from .engine import ModelRunner, _check_int_param, _file_identity, _resolve_amp_dtype

# 1D modalities supported as pymisha virtual tracks.
# (contact_maps is 2D pair-resolution and splice_junctions is pairwise sparse.)
ALPHAGENOME_1D_MODALITIES = (
    "dnase",
    "atac",
    "chip_histone",
    "chip_tf",
    "rna_seq",
    "cage",
    "procap",
    "splice_sites",
    "splice_site_usage",
)
_GENOME_TRACK_HEADS = frozenset({"dnase", "atac", "rna_seq", "cage", "procap", "chip_histone", "chip_tf"})
_128BP_ONLY_MODALITIES = frozenset({"chip_histone", "chip_tf"})
_1BP_ONLY_MODALITIES = frozenset({"splice_sites", "splice_site_usage"})
_STRANDED_MODALITIES = frozenset({"rna_seq", "cage", "procap", "splice_sites", "splice_site_usage"})

_MODALITY_LABELS = {
    "summary": "Summary (Mean)",
    "dnase": "DNase-seq",
    "atac": "ATAC-seq",
    "chip_histone": "Histone ChIP-seq",
    "chip_tf": "TF ChIP-seq",
    "rna_seq": "RNA-seq",
    "cage": "CAGE",
    "procap": "PRO-cap",
    "splice_sites": "Splice Sites",
    "splice_site_usage": "Splice Usage",
    "contact_maps": "Hi-C / Micro-C",
}
ALPHAGENOME_PAIR_BIN_SIZE = 2048

_ORGANISM_TO_IDX = {
    "human": 0,
    "homo_sapiens": 0,
    "hg38": 0,
    "hg19": 0,
    "0": 0,
    "mouse": 1,
    "mus_musculus": 1,
    "mm10": 1,
    "mm39": 1,
    "1": 1,
}
_IDX_TO_ORGANISM = {0: "human", 1: "mouse"}

# Standard WEXAC + mounted macOS search paths for pretrained weights and metadata.
_DEFAULT_WEIGHTS_CANDIDATES = (
    "/home/labs/barkailab/vovam/projects/skeleton_mpra_alphagenome/weights/alphagenome_pytorch/model_all_folds.safetensors",
    "/Volumes/barkailab/vovam/projects/skeleton_mpra_alphagenome/weights/alphagenome_pytorch/model_all_folds.safetensors",
)
_DEFAULT_METADATA_DIRS = (
    "/home/labs/barkailab/vovam/projects/chec_alphagenome/ref",
    "/Volumes/barkailab/vovam/projects/chec_alphagenome/ref",
    "/home/labs/barkailab/vovam/projects/skeleton_mpra_alphagenome/ref",
    "/Volumes/barkailab/vovam/projects/skeleton_mpra_alphagenome/ref",
)


def normalize_alphagenome_organism(organism: int | str) -> tuple[int, str]:
    """Normalize organism specifier (``'mouse'``/``'human'``/``0``/``1``/``'mm10'``/``'hg38'``)."""
    if isinstance(organism, bool):
        raise ValueError(f"Invalid organism={organism!r}; use 'human', 'mouse', 0, or 1.")
    if isinstance(organism, (int, np.integer)):
        idx = int(organism)
        if idx not in _IDX_TO_ORGANISM:
            raise ValueError(f"Unsupported organism index {idx}; expected 0 (human) or 1 (mouse).")
        return idx, _IDX_TO_ORGANISM[idx]
    key = str(organism).strip().lower()
    if key not in _ORGANISM_TO_IDX:
        raise ValueError(
            f"Unsupported organism {organism!r}; expected 'human', 'mouse', 'hg38', 'mm10', 0, or 1."
        )
    idx = _ORGANISM_TO_IDX[key]
    return idx, _IDX_TO_ORGANISM[idx]


def default_alphagenome_batch_size(in_window: int) -> int:
    """Choose a VRAM-safe interactive batch size for a given AlphaGenome input length."""
    w = int(in_window)
    if w >= 131_072:
        return 1
    if w >= 65_536:
        return 2
    if w >= 32_768:
        return 4
    return 8


def default_alphagenome_out_span(in_window: int) -> int:
    """Default centered output span (half of input window, aligned to 128 bp)."""
    w = int(in_window)
    if w <= 2048:
        return w
    half = (w // 2 // 128) * 128
    # Keep (w - out_span) // 2 a multiple of 128 so 1bp and 128bp crops align cleanly.
    while half > 128 and ((w - half) // 2) % 128 != 0:
        half -= 128
    return max(128, half)


def resolve_alphagenome_weights_path(path: str | os.PathLike[str] | None = None) -> str:
    """Resolve an AlphaGenome weights file or directory to a ``.safetensors`` / ``.pth`` file."""
    if path is None:
        env_p = os.environ.get("ALPHAGENOME_WEIGHTS")
        cands = [env_p, *_DEFAULT_WEIGHTS_CANDIDATES]
        for c in cands:
            if c and os.path.isfile(c):
                return os.path.abspath(c)
        raise FileNotFoundError(
            "No AlphaGenome weights path provided and default weights file was not found."
        )
    p = Path(os.fspath(path)).expanduser()
    if p.is_file():
        return str(p.resolve())
    if p.is_dir():
        for name in ("model_all_folds.safetensors", "model_all_folds.pth", "alphagenome.safetensors"):
            cand = p / name
            if cand.is_file():
                return str(cand.resolve())
        st = sorted(p.glob("*.safetensors"))
        if len(st) == 1:
            return str(st[0].resolve())
        pth = sorted(p.glob("*.pth"))
        if len(pth) == 1:
            return str(pth[0].resolve())
        raise FileNotFoundError(
            f"No unique AlphaGenome .safetensors/.pth weights file found in directory {p!r}."
        )
    raise FileNotFoundError(f"AlphaGenome weights file not found: {p!r}")


def resolve_alphagenome_metadata_path(
    organism: int | str,
    metadata_path: str | os.PathLike[str] | None = None,
    weights_path: str | os.PathLike[str] | None = None,
) -> str | None:
    """Locate ``track_metadata_{mouse,human}.parquet`` (or CSV/TSV) if available."""
    _, org_name = normalize_alphagenome_organism(organism)
    if metadata_path is not None:
        p = Path(os.fspath(metadata_path)).expanduser()
        if p.is_file():
            return str(p.resolve())
        if p.is_dir():
            for nm in (
                f"track_metadata_{org_name}.parquet",
                f"alphagenome_tracks_{org_name}.parquet",
                f"track_metadata_{org_name}.tsv",
                f"track_metadata_{org_name}.csv",
            ):
                cand = p / nm
                if cand.is_file():
                    return str(cand.resolve())
        raise FileNotFoundError(f"AlphaGenome metadata file not found: {p!r}")

    search_dirs: list[Path] = []
    env_dir = os.environ.get("ALPHAGENOME_METADATA_DIR")
    if env_dir:
        search_dirs.append(Path(env_dir).expanduser())
    if weights_path is not None:
        wp = Path(os.fspath(weights_path)).expanduser()
        wdir = wp.parent if wp.is_file() else wp
        search_dirs.extend([wdir, wdir.parent, wdir.parent / "ref"])
    for d in _DEFAULT_METADATA_DIRS:
        search_dirs.append(Path(d))

    fnames = (
        f"track_metadata_{org_name}.parquet",
        f"alphagenome_tracks_{org_name}.parquet",
        f"track_metadata_{org_name}.tsv",
        f"track_metadata_{org_name}.csv",
    )
    seen: set[str] = set()
    for d in search_dirs:
        key = str(d)
        if key in seen or not d.is_dir():
            continue
        seen.add(key)
        for nm in fnames:
            cand = d / nm
            if cand.is_file():
                return str(cand.resolve())
    return None


def _clean_str(val: Any) -> str:
    if val is None:
        return ""
    if isinstance(val, float) and np.isnan(val):
        return ""
    s = str(val).strip()
    return "" if s.lower() in ("nan", "none", "null") else s


def _make_track_label(row: Mapping[str, Any], modality: str, track_index: int) -> str:
    bio = _clean_str(row.get("biosample_name"))
    mark = _clean_str(row.get("histone_mark"))
    tf = _clean_str(row.get("transcription_factor"))
    gtex = _clean_str(row.get("gtex_tissue"))
    tname = _clean_str(row.get("track_name"))
    strand = _clean_str(row.get("strand"))
    strand_sfx = f" ({strand})" if strand in ("+", "-") else ""

    if modality == "splice_sites":
        base = tname or f"class_{track_index}"
        return f"{base}{strand_sfx}"
    if modality == "chip_histone":
        core = f"{mark} — {bio}" if (mark and bio) else (mark or bio or tname or f"ch{track_index}")
        return core
    if modality == "chip_tf":
        core = f"{tf} — {bio}" if (tf and bio) else (tf or bio or tname or f"ch{track_index}")
        return core
    if modality == "rna_seq":
        loc = gtex or bio or tname or f"ch{track_index}"
        assay = _clean_str(row.get("assay_title"))
        short_assay = "polyA" if "polya" in assay.lower() else ("total" if "total" in assay.lower() else "")
        tag = f" [{short_assay}]" if short_assay else ""
        return f"{loc}{tag}{strand_sfx}"
    if modality == "splice_site_usage":
        loc = gtex or bio or tname or f"ch{track_index}"
        return f"{loc}{strand_sfx}"
    if modality in ("cage", "procap"):
        loc = bio or tname or f"ch{track_index}"
        return f"{loc}{strand_sfx}"
    # dnase / atac
    loc = bio or tname or f"ch{track_index}"
    stage = _clean_str(row.get("biosample_life_stage"))
    if stage and stage.lower() not in ("unknown", "adult"):
        return f"{loc} ({stage})"
    return loc


def _make_track_description(row: Mapping[str, Any], modality: str, track_index: int) -> str:
    parts: list[str] = [f"{_MODALITY_LABELS.get(modality, modality)} #{track_index}"]
    for key in (
        "biosample_name",
        "histone_mark",
        "transcription_factor",
        "gtex_tissue",
        "biosample_type",
        "biosample_life_stage",
        "assay_title",
        "ontology_curie",
        "data_source",
    ):
        v = _clean_str(row.get(key))
        if v and v not in parts:
            parts.append(v)
    strand = _clean_str(row.get("strand"))
    if strand in ("+", "-"):
        parts.append(f"strand={strand}")
    tname = _clean_str(row.get("track_name"))
    if tname and tname not in parts:
        parts.append(tname)
    return " | ".join(parts)


def _read_metadata_df(metadata_path: str | os.PathLike[str]) -> pd.DataFrame:
    p = Path(os.fspath(metadata_path))
    suf = p.suffix.lower()
    if suf == ".parquet":
        return pd.read_parquet(p)
    if suf in (".tsv", ".txt"):
        return pd.read_csv(p, sep="\t")
    if suf == ".csv":
        return pd.read_csv(p)
    raise ValueError(f"Unsupported metadata extension {suf!r}; expected .parquet, .tsv, or .csv.")


def build_alphagenome_catalog(
    *,
    organism: int | str,
    metadata_path: str | os.PathLike[str] | None = None,
    model: Any | None = None,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]], dict[str, str]]:
    """Build the 1D track catalog, lookup map, and RC strand-swap map for an organism.

    Returns ``(catalog_list, head_map, rc_swap_pairs)``.
    """
    org_idx, org_name = normalize_alphagenome_organism(organism)
    raw_by_mod: dict[str, list[dict[str, Any]]] = {m: [] for m in ALPHAGENOME_1D_MODALITIES}

    if metadata_path is not None:
        df = _read_metadata_df(metadata_path)
        if "organism" in df.columns:
            org_col = df["organism"].astype(str).str.strip().str.lower()
            want_vals = {str(org_idx), org_name, "homo_sapiens" if org_idx == 0 else "mus_musculus"}
            if org_col.isin(want_vals).any():
                df = df[org_col.isin(want_vals)]
        ot_col = "output_type" if "output_type" in df.columns else "output_name"
        if ot_col not in df.columns:
            raise ValueError(f"Metadata file {metadata_path!r} is missing 'output_type'/'output_name' column.")
        for mod in ALPHAGENOME_1D_MODALITIES:
            sub = df[df[ot_col].astype(str).str.strip().str.lower() == mod]
            if sub.empty:
                continue
            for row in sub.to_dict(orient="records"):
                tname = _clean_str(row.get("track_name"))
                if not tname or tname.lower() == "padding":
                    continue
                ti = int(row["track_index"])
                strand = _clean_str(row.get("strand")) or "."
                head = f"{mod}:{ti}"
                label = _make_track_label(row, mod, ti)
                desc = _make_track_description(row, mod, ti)
                native_res = 128 if mod in _128BP_ONLY_MODALITIES else 1
                raw_by_mod[mod].append(
                    {
                        "name": head,
                        "modality": mod,
                        "group": mod,
                        "track_index": ti,
                        "track_name": tname,
                        "label": label,
                        "description": desc,
                        "biosample_name": _clean_str(row.get("biosample_name")),
                        "biosample_type": _clean_str(row.get("biosample_type")),
                        "biosample_life_stage": _clean_str(row.get("biosample_life_stage")),
                        "ontology_curie": _clean_str(row.get("ontology_curie")),
                        "histone_mark": _clean_str(row.get("histone_mark")),
                        "transcription_factor": _clean_str(row.get("transcription_factor")),
                        "gtex_tissue": _clean_str(row.get("gtex_tissue")),
                        "assay_title": _clean_str(row.get("assay_title")),
                        "strand": strand,
                        "native_resolution": native_res,
                        "is_aggregate": False,
                        "aggregate_indices": None,
                        "dna_only": False,
                        "scalar": False,
                    }
                )
    elif model is not None:
        # Synthetic fallback when no metadata parquet is present (e.g. unit tests).
        heads_dict = getattr(model, "heads", {})
        for mod in ("dnase", "atac", "chip_histone", "chip_tf", "rna_seq", "cage", "procap"):
            if mod not in heads_dict:
                continue
            n_ch = int(getattr(heads_dict[mod], "num_tracks", 0))
            native_res = 128 if mod in _128BP_ONLY_MODALITIES else 1
            for ti in range(n_ch):
                raw_by_mod[mod].append(
                    {
                        "name": f"{mod}:{ti}",
                        "modality": mod,
                        "group": mod,
                        "track_index": ti,
                        "track_name": f"{mod}_{ti}",
                        "label": f"{_MODALITY_LABELS.get(mod, mod)} #{ti}",
                        "description": f"{_MODALITY_LABELS.get(mod, mod)} channel {ti} ({org_name})",
                        "biosample_name": "",
                        "biosample_type": "",
                        "biosample_life_stage": "",
                        "ontology_curie": "",
                        "histone_mark": "",
                        "transcription_factor": "",
                        "gtex_tissue": "",
                        "assay_title": "",
                        "strand": ".",
                        "native_resolution": native_res,
                        "is_aggregate": False,
                        "aggregate_indices": None,
                        "dna_only": False,
                        "scalar": False,
                    }
                )
        if getattr(model, "splice_sites_classification_head", None) is not None:
            for ti, (nm, st) in enumerate((("donor", "+"), ("acceptor", "+"), ("donor", "-"), ("acceptor", "-"))):
                raw_by_mod["splice_sites"].append(
                    {
                        "name": f"splice_sites:{ti}",
                        "modality": "splice_sites",
                        "group": "splice_sites",
                        "track_index": ti,
                        "track_name": nm,
                        "label": f"{nm} ({st})",
                        "description": f"Splice site {nm} ({st})",
                        "biosample_name": "",
                        "biosample_type": "",
                        "biosample_life_stage": "",
                        "ontology_curie": "",
                        "histone_mark": "",
                        "transcription_factor": "",
                        "gtex_tissue": "",
                        "assay_title": "",
                        "strand": st,
                        "native_resolution": 1,
                        "is_aggregate": False,
                        "aggregate_indices": None,
                        "dna_only": False,
                        "scalar": False,
                    }
                )

    # Build RC strand-swap map for stranded modalities by matching (modality, track_name).
    rc_swap_pairs: dict[str, str] = {}
    for mod in _STRANDED_MODALITIES:
        pos_by_name: dict[str, str] = {}
        neg_by_name: dict[str, str] = {}
        for item in raw_by_mod[mod]:
            st = item["strand"]
            if st == "+":
                pos_by_name[item["track_name"]] = item["name"]
            elif st == "-":
                neg_by_name[item["track_name"]] = item["name"]
        for tname, pos_head in pos_by_name.items():
            neg_head = neg_by_name.get(tname)
            if neg_head is not None:
                rc_swap_pairs[pos_head] = neg_head
                rc_swap_pairs[neg_head] = pos_head

    # Synthesize high-value summary mean tracks (computed for free inside the modality head).
    summary_items: list[dict[str, Any]] = []
    for mod, label_base in (("dnase", "DNase"), ("atac", "ATAC")):
        idxs = [it["track_index"] for it in raw_by_mod[mod]]
        if idxs:
            summary_items.append(
                {
                    "name": f"{mod}:mean",
                    "modality": mod,
                    "group": "summary",
                    "track_index": None,
                    "track_name": f"{mod}_mean",
                    "label": f"{label_base} mean ({len(idxs)} {org_name} tracks)",
                    "description": f"Mean across all {len(idxs)} non-padding {org_name} {label_base} tracks",
                    "biosample_name": f"all {org_name} {label_base}",
                    "biosample_type": "aggregate",
                    "biosample_life_stage": "",
                    "ontology_curie": "",
                    "histone_mark": "",
                    "transcription_factor": "",
                    "gtex_tissue": "",
                    "assay_title": _MODALITY_LABELS[mod],
                    "strand": ".",
                    "native_resolution": 1,
                    "is_aggregate": True,
                    "aggregate_indices": tuple(idxs),
                    "dna_only": False,
                    "scalar": False,
                }
            )

    for mod, label_base in (("rna_seq", "RNA-seq"), ("cage", "CAGE"), ("procap", "PRO-cap")):
        pos_idxs = [it["track_index"] for it in raw_by_mod[mod] if it["strand"] == "+"]
        neg_idxs = [it["track_index"] for it in raw_by_mod[mod] if it["strand"] == "-"]
        if pos_idxs and neg_idxs:
            pos_head = f"{mod}:mean_pos"
            neg_head = f"{mod}:mean_neg"
            rc_swap_pairs[pos_head] = neg_head
            rc_swap_pairs[neg_head] = pos_head
            for hname, st, idxs in ((pos_head, "+", pos_idxs), (neg_head, "-", neg_idxs)):
                summary_items.append(
                    {
                        "name": hname,
                        "modality": mod,
                        "group": "summary",
                        "track_index": None,
                        "track_name": hname.replace(":", "_"),
                        "label": f"{label_base} mean ({st}, {len(idxs)} tracks)",
                        "description": f"Mean across all {len(idxs)} {org_name} {label_base} ({st}) tracks",
                        "biosample_name": f"all {org_name} {label_base}",
                        "biosample_type": "aggregate",
                        "biosample_life_stage": "",
                        "ontology_curie": "",
                        "histone_mark": "",
                        "transcription_factor": "",
                        "gtex_tissue": "",
                        "assay_title": _MODALITY_LABELS[mod],
                        "strand": st,
                        "native_resolution": 1,
                        "is_aggregate": True,
                        "aggregate_indices": tuple(idxs),
                        "dna_only": False,
                        "scalar": False,
                    }
                )

    catalog: list[dict[str, Any]] = list(summary_items)
    for mod in ALPHAGENOME_1D_MODALITIES:
        catalog.extend(raw_by_mod[mod])

    head_map = {item["name"]: item for item in catalog}
    return catalog, head_map, rc_swap_pairs


def build_alphagenome_contact_maps_catalog(
    *,
    organism: int | str,
    metadata_path: str | os.PathLike[str] | None = None,
    model: Any | None = None,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """Build the 2D ``contact_maps`` (Hi-C / Micro-C) catalog for an organism.

    Returns ``(catalog_list, head_map)`` where each entry has ``native_resolution=2048``.
    """
    org_idx, org_name = normalize_alphagenome_organism(organism)
    raw_items: list[dict[str, Any]] = []

    if metadata_path is not None:
        df = _read_metadata_df(metadata_path)
        if "organism" in df.columns:
            org_col = df["organism"].astype(str).str.strip().str.lower()
            want_vals = {str(org_idx), org_name, "homo_sapiens" if org_idx == 0 else "mus_musculus"}
            if org_col.isin(want_vals).any():
                df = df[org_col.isin(want_vals)]
        ot_col = "output_type" if "output_type" in df.columns else "output_name"
        if ot_col in df.columns:
            sub = df[df[ot_col].astype(str).str.strip().str.lower() == "contact_maps"]
            for row in sub.to_dict(orient="records"):
                tname = _clean_str(row.get("track_name"))
                if not tname or tname.lower() == "padding":
                    continue
                ti = int(row["track_index"])
                bio = _clean_str(row.get("biosample_name"))
                assay = _clean_str(row.get("assay_title"))
                base_lbl = f"{bio} — {assay}" if (bio and assay) else (bio or assay or tname or f"ch{ti}")
                raw_items.append(
                    {
                        "name": f"contact_maps:{ti}",
                        "modality": "contact_maps",
                        "group": "contact_maps",
                        "track_index": ti,
                        "track_name": tname,
                        "label": base_lbl,
                        "description": _make_track_description(row, "contact_maps", ti),
                        "biosample_name": bio,
                        "biosample_type": _clean_str(row.get("biosample_type")),
                        "biosample_life_stage": _clean_str(row.get("biosample_life_stage")),
                        "ontology_curie": _clean_str(row.get("ontology_curie")),
                        "assay_title": assay,
                        "strand": ".",
                        "native_resolution": ALPHAGENOME_PAIR_BIN_SIZE,
                        "is_aggregate": False,
                        "aggregate_indices": None,
                    }
                )
    elif model is not None and getattr(model, "contact_maps_head", None) is not None:
        n_ch = int(getattr(model.contact_maps_head, "num_tracks", 0))
        for ti in range(n_ch):
            raw_items.append(
                {
                    "name": f"contact_maps:{ti}",
                    "modality": "contact_maps",
                    "group": "contact_maps",
                    "track_index": ti,
                    "track_name": f"contact_maps_{ti}",
                    "label": f"Contact Map #{ti}",
                    "description": f"Hi-C / Micro-C contact map channel {ti} ({org_name})",
                    "biosample_name": "",
                    "biosample_type": "",
                    "biosample_life_stage": "",
                    "ontology_curie": "",
                    "assay_title": "Hi-C",
                    "strand": ".",
                    "native_resolution": ALPHAGENOME_PAIR_BIN_SIZE,
                    "is_aggregate": False,
                    "aggregate_indices": None,
                }
            )

    # Disambiguate duplicate biosample+assay labels (e.g. multiple H1-hESC / B-cell replicates).
    lbl_counts: dict[str, int] = {}
    for it in raw_items:
        lbl_counts[it["label"]] = lbl_counts.get(it["label"], 0) + 1
    for it in raw_items:
        if lbl_counts.get(it["label"], 0) > 1:
            short_id = it["track_name"].split(":")[-1]
            if short_id and short_id not in it["label"]:
                it["label"] = f"{it['label']} ({short_id})"

    catalog: list[dict[str, Any]] = []
    if raw_items:
        idxs = tuple(int(it["track_index"]) for it in raw_items)
        catalog.append(
            {
                "name": "contact_maps:mean",
                "modality": "contact_maps",
                "group": "contact_maps",
                "track_index": None,
                "track_name": "contact_maps_mean",
                "label": f"Hi-C / Micro-C mean ({len(idxs)} {org_name} tracks)",
                "description": f"Mean across all {len(idxs)} non-padding {org_name} contact map tracks",
                "biosample_name": f"all {org_name} contact maps",
                "biosample_type": "aggregate",
                "biosample_life_stage": "",
                "ontology_curie": "",
                "assay_title": "Hi-C / Micro-C",
                "strand": ".",
                "native_resolution": ALPHAGENOME_PAIR_BIN_SIZE,
                "is_aggregate": True,
                "aggregate_indices": idxs,
            }
        )
        catalog.extend(raw_items)

    head_map = {item["name"]: item for item in catalog}
    return catalog, head_map


def _default_recommended_heads(catalog: Sequence[dict[str, Any]], resolution: int) -> list[str]:
    avail = {
        h["name"]: h
        for h in catalog
        if not (resolution == 128 and h["modality"] in _1BP_ONLY_MODALITIES)
    }
    picked: list[str] = []
    for cand in ("dnase:mean", "atac:mean"):
        if cand in avail:
            picked.append(cand)

    # Pick 1-2 recognizable biosamples (e.g. ES-E14 / K562 / liver) for immediate inspection.
    preferred_bios = ("es-e14", "k562", "hepg2", "3134", "liver", "forebrain", "brain")
    for bio_q in preferred_bios:
        if len(picked) >= 4:
            break
        for h in catalog:
            if h["name"] not in avail or h["is_aggregate"] or h["modality"] != "dnase":
                continue
            if bio_q in h["biosample_name"].lower() and h["name"] not in picked:
                picked.append(h["name"])
                break

    for cand in ("rna_seq:mean_pos", "rna_seq:mean_neg"):
        if cand in avail and len(picked) < 6:
            picked.append(cand)

    if not picked:
        picked = list(avail.keys())[:4]
    return picked


def _pack_window_keys(x_t: torch.Tensor) -> tuple[list[bytes], list[bool]]:
    """Compute compact deterministic cache keys and all-N flags for each window in ``(B, 4, L)``."""
    all_n_flags = [not bool(x_t[i].any().item()) for i in range(int(x_t.shape[0]))]
    # Fast exact bitmask for standard 0/1 one-hot DNA (1 byte/bp -> ~131 KB per 131 kb window).
    is_binary = bool((((x_t == 0.0) | (x_t == 1.0))).all().item())
    if not is_binary:
        # Non-binary soft inputs: hash raw float32 bytes directly.
        arr = x_t.detach().float().cpu().numpy()
        keys = [
            hashlib.blake2b(np.ascontiguousarray(arr[i]).tobytes(), digest_size=16).digest()
            for i in range(arr.shape[0])
        ]
        return keys, all_n_flags
    bits = (
        (x_t[:, 0, :] > 0.5).to(torch.uint8)
        | ((x_t[:, 1, :] > 0.5).to(torch.uint8) << 1)
        | ((x_t[:, 2, :] > 0.5).to(torch.uint8) << 2)
        | ((x_t[:, 3, :] > 0.5).to(torch.uint8) << 3)
    ).cpu().numpy()
    keys = [
        hashlib.blake2b(np.ascontiguousarray(bits[i]).tobytes(), digest_size=16).digest()
        for i in range(bits.shape[0])
    ]
    return keys, all_n_flags


class _CroppedEmbeddingCache:
    """Three-tier CPU LRU cache for AlphaGenome trunk embeddings (1 bp, 128 bp, and 2048 bp pair).

    Keeps a separate side-slot for all-N windows (used by pymisha's ``model_geometry``
    probe whenever ``track_names`` grows) so geometry probes never evict real WT/Edited
    locus embeddings and never re-run the 450M transformer more than once.
    """

    def __init__(
        self,
        max_1bp: int = 8,
        max_128bp: int = 32,
        max_bytes_1bp: int = 1024 * 1024 * 1024,
        max_pair: int = 16,
        max_bytes_pair: int = 512 * 1024 * 1024,
    ) -> None:
        self.max_1bp = max(0, int(max_1bp))
        self.max_128bp = max(0, int(max_128bp))
        self.max_bytes_1bp = max(0, int(max_bytes_1bp))
        self.max_pair = max(0, int(max_pair))
        self.max_bytes_pair = max(0, int(max_bytes_pair))
        self._bytes_1bp = 0
        self._bytes_pair = 0
        self._c1: OrderedDict[tuple[Any, ...], torch.Tensor] = OrderedDict()
        self._c128: OrderedDict[tuple[Any, ...], torch.Tensor] = OrderedDict()
        self._cpair: OrderedDict[tuple[Any, ...], torch.Tensor] = OrderedDict()
        self._all_n_1: OrderedDict[tuple[Any, ...], torch.Tensor] = OrderedDict()
        self._all_n_128: OrderedDict[tuple[Any, ...], torch.Tensor] = OrderedDict()
        self._all_n_pair: OrderedDict[tuple[Any, ...], torch.Tensor] = OrderedDict()

    def get(
        self,
        key: tuple[Any, ...],
        *,
        need_1bp: bool,
        is_all_n: bool = False,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        c1 = self._all_n_1 if is_all_n else self._c1
        c128 = self._all_n_128 if is_all_n else self._c128
        e128 = c128.get(key)
        if e128 is None:
            return None, None
        if need_1bp:
            e1 = c1.get(key)
            if e1 is None:
                return None, None
            c1.move_to_end(key)
            c128.move_to_end(key)
            return e1, e128
        c128.move_to_end(key)
        return None, e128

    def get_pair(
        self,
        pair_key: tuple[Any, ...],
        *,
        is_all_n: bool = False,
    ) -> torch.Tensor | None:
        cp = self._all_n_pair if is_all_n else self._cpair
        ep = cp.get(pair_key)
        if ep is not None:
            cp.move_to_end(pair_key)
        return ep

    def put_pair(
        self,
        pair_key: tuple[Any, ...],
        epair: torch.Tensor | None,
        *,
        is_all_n: bool = False,
    ) -> None:
        if epair is None:
            return
        if is_all_n:
            self._all_n_pair[pair_key] = epair
            self._all_n_pair.move_to_end(pair_key)
            while len(self._all_n_pair) > 2:
                self._all_n_pair.popitem(last=False)
            return
        if self.max_pair <= 0:
            return
        prev = self._cpair.pop(pair_key, None)
        if prev is not None:
            self._bytes_pair -= prev.numel() * prev.element_size()
        self._cpair[pair_key] = epair
        self._cpair.move_to_end(pair_key)
        self._bytes_pair += epair.numel() * epair.element_size()
        while len(self._cpair) > 1 and (
            len(self._cpair) > self.max_pair
            or (self.max_bytes_pair > 0 and self._bytes_pair > self.max_bytes_pair)
        ):
            _, old = self._cpair.popitem(last=False)
            self._bytes_pair -= old.numel() * old.element_size()
        self._bytes_pair = max(0, self._bytes_pair)

    def put(
        self,
        key: tuple[Any, ...],
        e1: torch.Tensor | None,
        e128: torch.Tensor,
        *,
        is_all_n: bool = False,
        pair_key: tuple[Any, ...] | None = None,
        epair: torch.Tensor | None = None,
    ) -> None:
        if epair is not None and pair_key is not None:
            self.put_pair(pair_key, epair, is_all_n=is_all_n)
        if is_all_n:
            self._all_n_128[key] = e128
            self._all_n_128.move_to_end(key)
            while len(self._all_n_128) > 2:
                self._all_n_128.popitem(last=False)
            if e1 is not None:
                self._all_n_1[key] = e1
                self._all_n_1.move_to_end(key)
                while len(self._all_n_1) > 1:
                    self._all_n_1.popitem(last=False)
            return
        if self.max_128bp > 0:
            self._c128[key] = e128
            self._c128.move_to_end(key)
            while len(self._c128) > self.max_128bp:
                self._c128.popitem(last=False)
        if e1 is not None and self.max_1bp > 0:
            prev = self._c1.pop(key, None)
            if prev is not None:
                self._bytes_1bp -= prev.numel() * prev.element_size()
            self._c1[key] = e1
            self._c1.move_to_end(key)
            self._bytes_1bp += e1.numel() * e1.element_size()
            while len(self._c1) > 1 and (
                len(self._c1) > self.max_1bp
                or (self.max_bytes_1bp > 0 and self._bytes_1bp > self.max_bytes_1bp)
            ):
                _, old = self._c1.popitem(last=False)
                self._bytes_1bp -= old.numel() * old.element_size()
            self._bytes_1bp = max(0, self._bytes_1bp)

    def clear(self) -> None:
        self._c1.clear()
        self._c128.clear()
        self._cpair.clear()
        self._all_n_1.clear()
        self._all_n_128.clear()
        self._all_n_pair.clear()
        self._bytes_1bp = 0
        self._bytes_pair = 0


class AlphaGenomeRunner(ModelRunner):
    """``pymisha`` model source wrapping ``alphagenome_pytorch.AlphaGenome``.

    Parameters
    ----------
    weights_or_model : str | Path | nn.Module
        Path to ``model_all_folds.safetensors`` / ``.pth`` (or containing dir),
        or an already-instantiated ``AlphaGenome`` PyTorch module.
    organism : str | int, default ``"mouse"``
        ``"mouse"`` / ``1`` / ``"mm10"`` or ``"human"`` / ``0`` / ``"hg38"``.
    in_window : int, default ``131_072``
        Input DNA window in bp (must be a positive multiple of 2048; e.g.
        ``16_384``, ``131_072``, ``524_288``, ``1_048_576``).
    out_span : int | None, default ``None``
        Centered genomic output span in bp (multiple of 128, ``<= in_window``).
        Defaults to half of ``in_window`` (e.g. ``65_536`` for ``131_072``).
    resolution : int, default ``1``
        Output bin size in bp: ``1`` (full 1-bp resolution; 128-bp heads like
        ``chip_tf``/``chip_histone`` are step-upsampled to 1 bp, while skipping
        the 1-bp decoder when only 128-bp heads are queried) or ``128`` (native
        128-bp heads only; permanently skips the 1-bp U-Net decoder).
    metadata_path : str | Path | None, default ``None``
        Path to ``track_metadata_{mouse,human}.parquet`` (auto-discovered when
        omitted).
    device : str | torch.device, default ``"cuda"``
        Compute device.
    amp_dtype : str | torch.dtype | None, default ``"bf16"`` on CUDA else ``None``
        Mixed-precision dtype (AlphaGenome natively uses ``bf16`` compute on CUDA).
    rc_average : bool, default ``False``
        Average forward and reverse-complement predictions (auto-swapping ``+``/``-``
        strands for RNA-seq, CAGE, PRO-cap, and splice heads).
    batch_size : int | None, default ``None``
        Max windows per forward pass (auto-chosen safely from ``in_window``).
    stride : int | None, default ``None``
        Window tiling stride in bp (defaults to full ``out_span``).
    emb_cache_1bp : int, default ``2``
        Number of recent windows' cropped 1-bp embeddings cached in CPU RAM
        (2 keeps both WT and an edited window warm simultaneously).
    emb_cache_128bp : int, default ``16``
        Number of recent windows' cropped 128-bp embeddings cached in CPU RAM.
    """

    _accepts_device_tensor = True

    def __init__(
        self,
        weights_or_model: str | os.PathLike[str] | nn.Module,
        *,
        organism: int | str = "mouse",
        in_window: int = 131_072,
        out_span: int | None = None,
        resolution: int = 1,
        metadata_path: str | os.PathLike[str] | None = None,
        device: str | torch.device = "cuda",
        amp_dtype: str | torch.dtype | None = "auto",
        rc_average: bool = False,
        batch_size: int | None = None,
        stride: int | None = None,
        emb_cache_1bp: int = 8,
        emb_cache_128bp: int = 32,
        emb_cache_bytes_1bp: int = 1024 * 1024 * 1024,
        track_names: Sequence[str] | None = None,
        cache_key: Any = None,
    ) -> None:
        org_idx, org_name = normalize_alphagenome_organism(organism)
        in_w = _check_int_param(in_window, "in_window", minimum=2048)
        if in_w % 2048 != 0:
            raise ValueError(f"AlphaGenome in_window must be a multiple of 2048, got {in_w}.")
        res = _check_int_param(resolution, "resolution", minimum=1)
        if res not in (1, 128):
            raise ValueError(f"AlphaGenome resolution must be 1 or 128, got {res}.")

        out_s = default_alphagenome_out_span(in_w) if out_span is None else _check_int_param(out_span, "out_span", minimum=128)
        if out_s > in_w or out_s % 128 != 0:
            raise ValueError(
                f"AlphaGenome out_span={out_s} must be a positive multiple of 128 and <= in_window ({in_w})."
            )
        margin = (in_w - out_s) // 2
        if margin % 128 != 0:
            raise ValueError(
                f"AlphaGenome (in_window - out_span) // 2 = {margin} must be a multiple of 128 "
                f"(in_window={in_w}, out_span={out_s})."
            )

        # Resolve device & AMP early so AlphaGenome loads with matching DtypePolicy.
        eff_dev_str = str(device)
        if eff_dev_str.startswith("cuda") and not torch.cuda.is_available():
            eff_dev_str = "cpu"
        eff_dev = torch.device(eff_dev_str)

        if isinstance(amp_dtype, str) and amp_dtype.strip().lower() == "auto":
            if eff_dev.type == "cuda":
                eff_amp: torch.dtype | None = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            else:
                eff_amp = None
        else:
            eff_amp = _resolve_amp_dtype(amp_dtype)
            if eff_dev.type != "cuda" and eff_amp is not None:
                eff_amp = None

        eff_bs = default_alphagenome_batch_size(in_w) if batch_size is None else _check_int_param(batch_size, "batch_size", minimum=1)

        ckpt_path: str | None = None
        if isinstance(weights_or_model, nn.Module):
            model = weights_or_model
            model.to(eff_dev)
            model.eval()
        else:
            ckpt_path = resolve_alphagenome_weights_path(weights_or_model)
            try:
                from alphagenome_pytorch import AlphaGenome
                from alphagenome_pytorch.config import DtypePolicy
            except ImportError as exc:
                raise ImportError(
                    "alphagenome-pytorch is required to load AlphaGenome checkpoints. "
                    "Install it with `pip install alphagenome-pytorch`."
                ) from exc

            if eff_amp == torch.bfloat16:
                policy = DtypePolicy(
                    params_dtype=torch.float32,
                    compute_dtype=torch.bfloat16,
                    output_dtype=torch.float32,
                )
            elif eff_amp == torch.float16:
                policy = DtypePolicy(
                    params_dtype=torch.float32,
                    compute_dtype=torch.float16,
                    output_dtype=torch.float32,
                )
            else:
                policy = DtypePolicy.full_float32()

            model = AlphaGenome.from_pretrained(ckpt_path, dtype_policy=policy, device=eff_dev)
            model.eval()

        resolved_meta = resolve_alphagenome_metadata_path(
            org_name,
            metadata_path=metadata_path,
            weights_path=ckpt_path,
        )
        catalog, head_map, rc_swaps = build_alphagenome_catalog(
            organism=org_idx,
            metadata_path=resolved_meta,
            model=model,
        )
        cm_catalog, cm_map = build_alphagenome_contact_maps_catalog(
            organism=org_idx,
            metadata_path=resolved_meta,
            model=model,
        )

        super().__init__(
            in_window=in_w,
            out_window=out_s // res,
            out_bin_size=res,
            in_bin_size=1,
            device=eff_dev,
            amp_dtype=eff_amp,
            rc_swap_pairs=rc_swaps,
            track_names=track_names,
            rc_average=rc_average,
            batch_size=eff_bs,
            stride=stride,
            cache_key=cache_key,
        )
        self.model = model
        self.checkpoint_path = ckpt_path
        self._checkpoint_id = _file_identity(ckpt_path)
        self.metadata_path = resolved_meta
        self.organism_index = org_idx
        self.organism = org_name
        self.out_span = out_s
        self.resolution = res
        self._c1_start = margin
        self._c1_end = margin + out_s
        self._c128_start = margin // 128
        self._c128_end = (margin + out_s) // 128
        self.catalog = catalog
        self._head_map = head_map
        self.contact_maps_catalog = cm_catalog
        self._contact_maps_map = cm_map
        self.recommended_heads = _default_recommended_heads(catalog, res)
        self._emb_cache = _CroppedEmbeddingCache(
            max_1bp=emb_cache_1bp,
            max_128bp=emb_cache_128bp,
            max_bytes_1bp=emb_cache_bytes_1bp,
        )
        self.n_emb_cache_hits: int = 0

    def _cache_key_extra(self) -> tuple | None:
        return (self.organism_index, self.in_window, self.out_span, self.resolution)

    def reset_stats(self) -> None:
        super().reset_stats()
        self.n_emb_cache_hits = 0

    def clear_embedding_cache(self) -> None:
        """Drop all cached cropped trunk embeddings."""
        self._emb_cache.clear()

    def _with_config(
        self,
        *,
        organism: int | str | None = None,
        in_window: int | None = None,
        out_span: int | None = None,
        resolution: int | None = None,
        metadata_path: str | os.PathLike[str] | None = None,
        batch_size: int | None = None,
        stride: int | None = None,
        rc_average: bool | None = None,
    ) -> AlphaGenomeRunner:
        """Create a weight-sharing view with updated organism, window, or resolution."""
        org_idx, org_name = normalize_alphagenome_organism(
            self.organism if organism is None else organism
        )
        in_w = self.in_window if in_window is None else _check_int_param(in_window, "in_window", minimum=2048)
        if in_w % 2048 != 0:
            raise ValueError(f"AlphaGenome in_window must be a multiple of 2048, got {in_w}.")
        res = self.resolution if resolution is None else _check_int_param(resolution, "resolution", minimum=1)
        if res not in (1, 128):
            raise ValueError(f"AlphaGenome resolution must be 1 or 128, got {res}.")

        if out_span is None:
            out_s = default_alphagenome_out_span(in_w) if in_w != self.in_window else self.out_span
        else:
            out_s = _check_int_param(out_span, "out_span", minimum=128)
        if out_s > in_w or out_s % 128 != 0:
            raise ValueError(
                f"AlphaGenome out_span={out_s} must be a positive multiple of 128 and <= in_window ({in_w})."
            )
        margin = (in_w - out_s) // 2
        if margin % 128 != 0:
            raise ValueError(
                f"AlphaGenome (in_window - out_span) // 2 = {margin} must be a multiple of 128."
            )

        if org_idx == self.organism_index and metadata_path is None:
            resolved_meta = self.metadata_path
            catalog, head_map, rc_swaps = self.catalog, self._head_map, self.rc_swap_pairs
            cm_catalog, cm_map = self.contact_maps_catalog, self._contact_maps_map
        else:
            resolved_meta = resolve_alphagenome_metadata_path(
                org_name,
                metadata_path=metadata_path,
                weights_path=self.checkpoint_path,
            )
            catalog, head_map, rc_swaps = build_alphagenome_catalog(
                organism=org_idx,
                metadata_path=resolved_meta,
                model=self.model,
            )
            cm_catalog, cm_map = build_alphagenome_contact_maps_catalog(
                organism=org_idx,
                metadata_path=resolved_meta,
                model=self.model,
            )

        if batch_size is None:
            eff_bs = (
                min(self.batch_size, default_alphagenome_batch_size(in_w))
                if in_w != self.in_window
                else self.batch_size
            )
        else:
            eff_bs = _check_int_param(batch_size, "batch_size", minimum=1)

        eff_stride = stride
        if eff_stride is None:
            if out_s == self.out_span and self.stride is not None and self.stride % res == 0 and self.stride <= out_s:
                eff_stride = self.stride
            else:
                eff_stride = out_s

        view = object.__new__(AlphaGenomeRunner)
        ModelRunner.__init__(
            view,
            in_window=in_w,
            out_window=out_s // res,
            out_bin_size=res,
            in_bin_size=1,
            device=self.device,
            amp_dtype=self.amp_dtype,
            rc_swap_pairs=rc_swaps,
            rc_average=self.rc_average if rc_average is None else bool(rc_average),
            batch_size=eff_bs,
            stride=eff_stride,
        )
        view.model = self.model
        view.checkpoint_path = self.checkpoint_path
        view._checkpoint_id = self._checkpoint_id
        view._cache_key = self._cache_key
        view._cache_off = self._cache_off
        view.metadata_path = resolved_meta
        view.organism_index = org_idx
        view.organism = org_name
        view.out_span = out_s
        view.resolution = res
        view._c1_start = margin
        view._c1_end = margin + out_s
        view._c128_start = margin // 128
        view._c128_end = (margin + out_s) // 128
        view.catalog = catalog
        view._head_map = head_map
        view.contact_maps_catalog = cm_catalog
        view._contact_maps_map = cm_map
        view.recommended_heads = _default_recommended_heads(catalog, res)
        # Share CPU embedding cache (keys include organism, in_window, out_span, amp).
        view._emb_cache = self._emb_cache
        view.n_emb_cache_hits = 0
        return view

    def validate_head(self, head: str) -> dict[str, Any]:
        """Validate *head* against this runner's catalog and resolution, returning its spec."""
        spec = self._head_map.get(head)
        if spec is None:
            raise ValueError(
                f"Unknown AlphaGenome head {head!r} for organism={self.organism!r}. "
                f"Use runner.search_heads(...) or format '<modality>:<index>' (e.g. 'dnase:mean', 'dnase:0')."
            )
        if self.resolution == 128 and spec["modality"] in _1BP_ONLY_MODALITIES:
            raise ValueError(
                f"AlphaGenome head {head!r} ({spec['modality']}) requires resolution=1 bp "
                f"(runner is configured with resolution=128)."
            )
        return spec

    def search_heads(
        self,
        query: str = "",
        *,
        modality: str | None = None,
        limit: int | None = 50,
    ) -> list[dict[str, Any]]:
        """Search available tracks by substring across name, biosample, TF, mark, and ontology."""
        q_tokens = [tok for tok in str(query or "").strip().lower().split() if tok]
        mod_f = str(modality).strip().lower() if modality else None
        out: list[dict[str, Any]] = []
        for item in self.catalog:
            if self.resolution == 128 and item["modality"] in _1BP_ONLY_MODALITIES:
                continue
            if mod_f and item["modality"] != mod_f and item["group"] != mod_f:
                continue
            if q_tokens:
                hay = " ".join(
                    (
                        item["name"],
                        item["label"],
                        item["biosample_name"],
                        item["histone_mark"],
                        item["transcription_factor"],
                        item["gtex_tissue"],
                        item["ontology_curie"],
                        item["track_name"],
                        item["modality"],
                    )
                ).lower()
                if not all(tok in hay for tok in q_tokens):
                    continue
            out.append(item)
            if limit is not None and len(out) >= limit:
                break
        return out

    @property
    def supports_contact_maps(self) -> bool:
        return bool(
            self.contact_maps_catalog
            and getattr(self.model, "contact_maps_head", None) is not None
        )

    def validate_contact_map(self, head: str) -> dict[str, Any]:
        """Validate a 2D contact-map head name (e.g. ``'contact_maps:0'``, ``'contact_maps:mean'``)."""
        spec = self._contact_maps_map.get(head)
        if spec is None:
            raise ValueError(
                f"Unknown AlphaGenome contact map head {head!r} for organism={self.organism!r}. "
                "Use runner.search_contact_maps(...) or format 'contact_maps:<index>' / 'contact_maps:mean'."
            )
        if getattr(self.model, "contact_maps_head", None) is None:
            raise ValueError("Underlying AlphaGenome model does not expose a contact_maps_head.")
        return spec

    def search_contact_maps(
        self,
        query: str = "",
        *,
        limit: int | None = 50,
    ) -> list[dict[str, Any]]:
        """Search available 2D Hi-C / Micro-C contact-map tracks by substring."""
        q_tokens = [tok for tok in str(query or "").strip().lower().split() if tok]
        out: list[dict[str, Any]] = []
        for item in self.contact_maps_catalog:
            if q_tokens:
                hay = " ".join(
                    (
                        item["name"],
                        item["label"],
                        item["biosample_name"],
                        item["assay_title"],
                        item["ontology_curie"],
                        item["track_name"],
                    )
                ).lower()
                if not all(tok in hay for tok in q_tokens):
                    continue
            out.append(item)
            if limit is not None and len(out) >= limit:
                break
        return out

    def _encode_trunk(self, x_nlc: torch.Tensor, org_t: torch.Tensor, resolutions: tuple[int, ...]) -> dict[str, torch.Tensor]:
        """Run trunk encoder + transformer (+ decoder if 1bp requested), returning embeddings dict."""
        if hasattr(self.model, "encode"):
            return self.model.encode(x_nlc, org_t, resolutions=resolutions, channels_last=False)
        return self.model(
            x_nlc,
            org_t,
            embeddings_only=True,
            resolutions=resolutions,
            channels_last=False,
        )

    def _get_cropped_embeddings(
        self,
        x_t: torch.Tensor,
        *,
        need_1bp: bool,
    ) -> tuple[torch.Tensor | None, torch.Tensor]:
        """Return cropped ``(e1, e128)`` on ``self.device``, using the CPU LRU cache for hits."""
        B = int(x_t.shape[0])
        use_cache = (self._emb_cache.max_128bp > 0) and (not need_1bp or self._emb_cache.max_1bp > 0)
        amp_tag = str(self.amp_dtype)
        keys: list[tuple[Any, ...]] = []
        pair_keys: list[tuple[Any, ...]] = []
        all_n_flags: list[bool] = [False] * B
        cached_e1: list[torch.Tensor | None] = [None] * B
        cached_e128: list[torch.Tensor | None] = [None] * B
        miss_indices: list[int] = []

        if use_cache:
            digests, all_n_flags = _pack_window_keys(x_t)
            for i in range(B):
                k = (digests[i], self.organism_index, self.in_window, self.out_span, amp_tag)
                pk = (digests[i], self.organism_index, self.in_window, amp_tag)
                keys.append(k)
                pair_keys.append(pk)
                e1_h, e128_h = self._emb_cache.get(k, need_1bp=need_1bp, is_all_n=all_n_flags[i])
                if e128_h is not None and (not need_1bp or e1_h is not None):
                    cached_e1[i] = e1_h
                    cached_e128[i] = e128_h
                    if not all_n_flags[i]:
                        self.n_emb_cache_hits += 1
                else:
                    miss_indices.append(i)
        else:
            miss_indices = list(range(B))

        if miss_indices:
            x_miss = x_t[miss_indices] if len(miss_indices) < B else x_t
            x_nlc = x_miss.transpose(1, 2).contiguous()
            org_t = torch.full((x_nlc.shape[0],), self.organism_index, dtype=torch.long, device=self.device)
            resolutions = (1, 128) if need_1bp else (128,)
            with torch.inference_mode(), self._autocast_ctx():
                emb_out = self._encode_trunk(x_nlc, org_t, resolutions)
            non_probe_misses = sum(1 for bi in miss_indices if not all_n_flags[bi])
            if non_probe_misses > 0:
                self.n_forward_passes += 1
                self.n_windows_scored += non_probe_misses

            e128_miss = emb_out["embeddings_128bp"][:, :, self._c128_start : self._c128_end].contiguous()
            e1_miss = (
                emb_out["embeddings_1bp"][:, :, self._c1_start : self._c1_end].contiguous()
                if need_1bp
                else None
            )
            epair_miss = emb_out.get("embeddings_pair")
            del emb_out

            store_dtype = self.amp_dtype if self.amp_dtype is not None else torch.float32
            for j, bi in enumerate(miss_indices):
                e128_i = e128_miss[j : j + 1]
                e1_i = e1_miss[j : j + 1] if e1_miss is not None else None
                epair_i = epair_miss[j : j + 1] if epair_miss is not None else None
                cached_e128[bi] = e128_i
                cached_e1[bi] = e1_i
                if use_cache:
                    self._emb_cache.put(
                        keys[bi],
                        e1_i.detach().to(device="cpu", dtype=store_dtype) if e1_i is not None else None,
                        e128_i.detach().to(device="cpu", dtype=store_dtype),
                        is_all_n=all_n_flags[bi],
                        pair_key=pair_keys[bi],
                        epair=epair_i.detach().to(device="cpu", dtype=store_dtype) if epair_i is not None else None,
                    )

        # Assemble full batch on compute device (moving only CPU cache hits).
        dev_e128 = [t.to(self.device, non_blocking=True) if t.device != self.device else t for t in cached_e128]  # type: ignore[union-attr]
        e128_batch = dev_e128[0] if B == 1 else torch.cat(dev_e128, dim=0)
        if need_1bp:
            dev_e1 = [t.to(self.device, non_blocking=True) if t.device != self.device else t for t in cached_e1]  # type: ignore[union-attr]
            e1_batch: torch.Tensor | None = dev_e1[0] if B == 1 else torch.cat(dev_e1, dim=0)
        else:
            e1_batch = None
        return e1_batch, e128_batch

    def _get_pair_embeddings(self, x_t: torch.Tensor) -> torch.Tensor:
        """Return full ``(B, S_pair, S_pair, 128)`` pair embeddings on ``self.device`` using the LRU cache."""
        B = int(x_t.shape[0])
        use_cache = self._emb_cache.max_pair > 0
        amp_tag = str(self.amp_dtype)
        keys: list[tuple[Any, ...]] = []
        pair_keys: list[tuple[Any, ...]] = []
        all_n_flags: list[bool] = [False] * B
        cached_pair: list[torch.Tensor | None] = [None] * B
        miss_indices: list[int] = []

        if use_cache:
            digests, all_n_flags = _pack_window_keys(x_t)
            for i in range(B):
                k = (digests[i], self.organism_index, self.in_window, self.out_span, amp_tag)
                pk = (digests[i], self.organism_index, self.in_window, amp_tag)
                keys.append(k)
                pair_keys.append(pk)
                ep_h = self._emb_cache.get_pair(pk, is_all_n=all_n_flags[i])
                if ep_h is not None:
                    cached_pair[i] = ep_h
                    if not all_n_flags[i]:
                        self.n_emb_cache_hits += 1
                else:
                    miss_indices.append(i)
        else:
            miss_indices = list(range(B))

        if miss_indices:
            x_miss = x_t[miss_indices] if len(miss_indices) < B else x_t
            x_nlc = x_miss.transpose(1, 2).contiguous()
            org_t = torch.full((x_nlc.shape[0],), self.organism_index, dtype=torch.long, device=self.device)
            # Pair embeddings only require the trunk (resolutions=(128,) skips the 1bp decoder!).
            with torch.inference_mode(), self._autocast_ctx():
                emb_out = self._encode_trunk(x_nlc, org_t, (128,))
            non_probe_misses = sum(1 for bi in miss_indices if not all_n_flags[bi])
            if non_probe_misses > 0:
                self.n_forward_passes += 1
                self.n_windows_scored += non_probe_misses

            epair_miss = emb_out.get("embeddings_pair")
            if epair_miss is None:
                raise RuntimeError("AlphaGenome model.encode() did not return 'embeddings_pair'.")
            e128_miss = emb_out.get("embeddings_128bp")
            if e128_miss is not None:
                e128_miss = e128_miss[:, :, self._c128_start : self._c128_end].contiguous()
            del emb_out

            store_dtype = self.amp_dtype if self.amp_dtype is not None else torch.float32
            for j, bi in enumerate(miss_indices):
                epair_i = epair_miss[j : j + 1].contiguous()
                cached_pair[bi] = epair_i
                if use_cache:
                    e128_i = e128_miss[j : j + 1] if e128_miss is not None else None
                    if e128_i is not None:
                        self._emb_cache.put(
                            keys[bi],
                            None,
                            e128_i.detach().to(device="cpu", dtype=store_dtype),
                            is_all_n=all_n_flags[bi],
                            pair_key=pair_keys[bi],
                            epair=epair_i.detach().to(device="cpu", dtype=store_dtype),
                        )
                    else:
                        self._emb_cache.put_pair(
                            pair_keys[bi],
                            epair_i.detach().to(device="cpu", dtype=store_dtype),
                            is_all_n=all_n_flags[bi],
                        )

        dev_pair = [
            t.to(self.device, non_blocking=True) if t.device != self.device else t
            for t in cached_pair  # type: ignore[union-attr]
        ]
        pair_batch = dev_pair[0] if B == 1 else torch.cat(dev_pair, dim=0)
        return pair_batch.contiguous()

    def _run_contact_maps_once(
        self,
        x_t: torch.Tensor,
        heads: Sequence[str],
    ) -> dict[str, torch.Tensor]:
        specs = [self.validate_contact_map(h) for h in heads]
        pair_batch = self._get_pair_embeddings(x_t)
        B = int(x_t.shape[0])
        org_t = torch.full((B,), self.organism_index, dtype=torch.long, device=self.device)
        with torch.inference_mode(), self._autocast_ctx():
            # Returns (B, T, S_pair, S_pair) when channels_last=False
            pred_nchw = self.model.contact_maps_head(
                pair_batch, org_t, channels_last=False
            ).float()
        out: dict[str, torch.Tensor] = {}
        for sp in specs:
            if sp["is_aggregate"]:
                idxs = list(sp["aggregate_indices"])
                mat = pred_nchw[:, idxs, :, :].mean(dim=1)
            else:
                mat = pred_nchw[:, int(sp["track_index"]), :, :]
            out[sp["name"]] = mat.detach().float()
        del pred_nchw
        return out

    def predict_contact_maps(
        self,
        x_np: np.ndarray | torch.Tensor,
        heads: Sequence[str],
        *,
        rc_average: bool = False,
    ) -> dict[str, Any]:
        """Predict 2D contact-map matrices ``(B, S_pair, S_pair)`` at 2048 bp resolution."""
        for h in heads:
            self.validate_contact_map(h)
        if isinstance(x_np, torch.Tensor):
            x_t = x_np
            if x_t.device != self.device or x_t.dtype != torch.float32:
                x_t = x_t.to(device=self.device, dtype=torch.float32, non_blocking=True)
            if not x_t.is_contiguous():
                x_t = x_t.contiguous()
            want_tensor = True
        else:
            x_t = torch.from_numpy(np.ascontiguousarray(x_np, dtype=np.float32)).to(
                self.device, non_blocking=True
            )
            want_tensor = False

        if int(x_t.shape[-1]) != self.in_window:
            raise ValueError(
                f"Expected input length {self.in_window}, got {int(x_t.shape[-1])}."
            )

        fwd = self._run_contact_maps_once(x_t, heads)
        if not rc_average:
            res = {h: fwd[h] for h in heads}
        else:
            x_rc = x_t.flip(dims=(1, 2)).contiguous()
            rev = self._run_contact_maps_once(x_rc, heads)
            # Reversing DNA reverses both genomic axes of the symmetric contact matrix.
            res = {h: 0.5 * (fwd[h] + rev[h].flip(dims=(-2, -1))) for h in heads}

        if want_tensor:
            return res
        return {h: t.detach().cpu().numpy() for h, t in res.items()}

    def _run_once(self, x_t: torch.Tensor, heads: Sequence[str]) -> dict[str, torch.Tensor]:
        specs = [self.validate_head(h) for h in heads]
        by_mod: dict[str, list[dict[str, Any]]] = {}
        for sp in specs:
            by_mod.setdefault(sp["modality"], []).append(sp)

        need_1bp = (self.resolution == 1) and any(
            mod not in _128BP_ONLY_MODALITIES for mod in by_mod
        )
        e1_c, e128_c = self._get_cropped_embeddings(x_t, need_1bp=need_1bp)

        B = int(x_t.shape[0])
        org_t = torch.full((B,), self.organism_index, dtype=torch.long, device=self.device)
        out: dict[str, torch.Tensor] = {}

        with torch.inference_mode(), self._autocast_ctx():
            for mod, mod_specs in by_mod.items():
                if mod in _GENOME_TRACK_HEADS:
                    head_mod = self.model.heads[mod]
                    eval_res = 128 if (self.resolution == 128 or mod in _128BP_ONLY_MODALITIES) else 1
                    emb_in = {1: e1_c} if eval_res == 1 else {128: e128_c}
                    pred_ncl = head_mod(
                        emb_in,
                        org_t,
                        return_scaled=False,
                        channels_last=False,
                    )[eval_res].float()  # (B, C, S_eval)
                    for sp in mod_specs:
                        if sp["is_aggregate"]:
                            idxs = list(sp["aggregate_indices"])
                            t = pred_ncl[:, idxs, :].mean(dim=1)
                        else:
                            t = pred_ncl[:, int(sp["track_index"]), :]
                        if self.resolution == 1 and eval_res == 128:
                            t = t.repeat_interleave(128, dim=-1)
                        out[sp["name"]] = t.detach().float()
                    del pred_ncl
                elif mod == "splice_sites":
                    probs = self.model.splice_sites_classification_head(
                        e1_c, org_t, channels_last=False
                    )["probs"].float()  # (B, 5, S)
                    for sp in mod_specs:
                        out[sp["name"]] = probs[:, int(sp["track_index"]), :].detach().float()
                    del probs
                elif mod == "splice_site_usage":
                    preds = self.model.splice_sites_usage_head(
                        e1_c, org_t, channels_last=False
                    )["predictions"].float()  # (B, 734, S)
                    for sp in mod_specs:
                        out[sp["name"]] = preds[:, int(sp["track_index"]), :].detach().float()
                    del preds
                else:
                    raise ValueError(f"Unsupported AlphaGenome 1D modality {mod!r}.")

        return {h: out[h] for h in heads}

    def predict_windows(
        self,
        x_np: np.ndarray | torch.Tensor,
        heads: Sequence[str],
        *,
        rc_average: bool = False,
    ) -> dict[str, Any]:
        for h in heads:
            self.validate_head(h)
        needed = sorted(
            set(heads)
            | ({self.rc_swap_pairs[h] for h in heads if h in self.rc_swap_pairs} if rc_average else set())
        )
        if isinstance(x_np, torch.Tensor):
            x_t = x_np
            if x_t.device != self.device or x_t.dtype != torch.float32:
                x_t = x_t.to(device=self.device, dtype=torch.float32, non_blocking=True)
            if not x_t.is_contiguous():
                x_t = x_t.contiguous()
            want_tensor = True
        else:
            x_t = torch.from_numpy(np.ascontiguousarray(x_np, dtype=np.float32)).to(
                self.device, non_blocking=True
            )
            want_tensor = False

        fwd = self._run_once(x_t, needed)
        if not rc_average:
            res = {h: fwd[h] for h in heads}
        else:
            x_rc = x_t.flip(dims=(1, 2)).contiguous()
            rev = self._run_once(x_rc, needed)
            res = self._combine_rc_dict(fwd, rev, heads)

        if want_tensor:
            return res
        return {h: t.detach().cpu().numpy() for h, t in res.items()}


def gvtrack_create_alphagenome(
    prefix: str,
    weights_or_runner: str | os.PathLike[str] | AlphaGenomeRunner | nn.Module | None = None,
    *,
    heads: str | Sequence[str] = ("dnase:mean",),
    organism: int | str = "mouse",
    in_window: int = 131_072,
    out_span: int | None = None,
    resolution: int = 1,
    metadata_path: str | os.PathLike[str] | None = None,
    reduce: str | dict[str, str] = "mean",
    rc_average: bool | None = None,
    device: str | torch.device = "cuda",
    amp_dtype: str | torch.dtype | None = "auto",
    batch_size: int | None = None,
    stride: int | None = None,
    sshift: int = 0,
    eshift: int = 0,
    edits: pd.DataFrame | None = None,
    anchor: str | None = "center",
) -> tuple[AlphaGenomeRunner, list[str]]:
    """Register one or more AlphaGenome tracks as ``pymisha`` virtual tracks sharing one runner."""
    from .adapters import _register_heads

    if isinstance(weights_or_runner, AlphaGenomeRunner):
        runner = weights_or_runner
    else:
        src = resolve_alphagenome_weights_path(weights_or_runner) if not isinstance(weights_or_runner, nn.Module) else weights_or_runner
        runner = AlphaGenomeRunner(
            src,
            organism=organism,
            in_window=in_window,
            out_span=out_span,
            resolution=resolution,
            metadata_path=metadata_path,
            device=device,
            amp_dtype=amp_dtype,
            rc_average=False if rc_average is None else bool(rc_average),
            batch_size=batch_size,
            stride=stride,
        )

    head_list = [heads] if isinstance(heads, str) else list(heads)
    for h in head_list:
        runner.validate_head(h)

    def reduce_of(h: str) -> str:
        return reduce.get(h, "mean") if isinstance(reduce, dict) else reduce

    names = _register_heads(
        runner,
        prefix,
        heads,
        reduce_of,
        rc_average=rc_average,
        batch_size=batch_size,
        stride=stride,
        sshift=sshift,
        eshift=eshift,
        edits=edits,
        anchor=anchor,
    )
    return runner, names
