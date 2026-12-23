"""Unit & synthetic-DB tests for ``pymisha_nn.AlphaGenomeRunner``."""

from __future__ import annotations

from pathlib import Path
import tempfile
from typing import Any

import numpy as np
import pandas as pd
import pymisha as pm
import torch
import torch.nn as nn

import pymisha_nn as pmnn
from pymisha_nn.alphagenome import (
    AlphaGenomeRunner,
    build_alphagenome_catalog,
    gvtrack_create_alphagenome,
)


class _FakeGenomeTracksHead(nn.Module):
    def __init__(self, num_tracks: int, resolutions: tuple[int, ...], scale_offset: float = 0.0):
        super().__init__()
        self.num_tracks = num_tracks
        self.resolutions = sorted(resolutions)
        self.scale_offset = float(scale_offset)
        self.calls: list[tuple[int, tuple[int, ...]]] = []

    def forward(self, embeddings_dict, organism_index, return_scaled=False, channels_last=True):
        out = {}
        org_shift = organism_index.float().view(-1, 1, 1) * 10.0
        for res in self.resolutions:
            if res not in embeddings_dict:
                continue
            emb = embeddings_dict[res]  # (B, C, S) NCL
            self.calls.append((res, tuple(emb.shape)))
            B, _, S = emb.shape
            ch_bias = torch.arange(self.num_tracks, device=emb.device, dtype=torch.float32).view(1, -1, 1) * 0.01
            # Channel 0 tracks base signal from emb[:, 0], channel 1 from emb[:, 1] (strand-sensitive)
            base_pos = emb[:, 0:1, :].float()
            base_neg = emb[:, 1:2, :].float()
            y = base_pos.expand(B, self.num_tracks, S).clone()
            if self.num_tracks >= 2:
                # Odd channels reflect emb[:, 1] so stranded + vs - channels are distinguishable under RC
                y[:, 1::2, :] = base_neg
            y = y + ch_bias + org_shift + self.scale_offset
            out[res] = y.transpose(1, 2) if channels_last else y
        return out


class _FakeSpliceClassHead(nn.Module):
    def forward(self, embeddings_1bp, organism_index, channels_last=True):
        B, _, S = embeddings_1bp.shape
        probs = torch.zeros((B, 5, S), device=embeddings_1bp.device, dtype=torch.float32)
        probs[:, 0, :] = 0.25 + 0.1 * embeddings_1bp[:, 0, :].float()
        probs[:, 1, :] = 0.20
        probs[:, 2, :] = 0.25 + 0.1 * embeddings_1bp[:, 1, :].float()
        probs[:, 3, :] = 0.15
        probs[:, 4, :] = 0.15
        if channels_last:
            probs = probs.transpose(1, 2)
        return {"logits": probs, "probs": probs}


class _FakeSpliceUsageHead(nn.Module):
    def forward(self, embeddings_1bp, organism_index, channels_last=True):
        B, _, S = embeddings_1bp.shape
        preds = torch.sigmoid(embeddings_1bp[:, 0:1, :].float()).expand(B, 4, S).contiguous()
        if channels_last:
            preds = preds.transpose(1, 2)
        return {"logits": preds, "predictions": preds}


class FakeAlphaGenome(nn.Module):
    """Lightweight deterministic AlphaGenome stand-in matching alphagenome_pytorch's API."""

    def __init__(self) -> None:
        super().__init__()
        self.dummy_param = nn.Parameter(torch.zeros(1))
        self.trunk_calls: list[dict[str, Any]] = []
        self.heads = nn.ModuleDict(
            {
                "dnase": _FakeGenomeTracksHead(4, (1, 128), scale_offset=1.0),
                "atac": _FakeGenomeTracksHead(3, (1, 128), scale_offset=2.0),
                "chip_histone": _FakeGenomeTracksHead(3, (128,), scale_offset=3.0),
                "chip_tf": _FakeGenomeTracksHead(3, (128,), scale_offset=4.0),
                "rna_seq": _FakeGenomeTracksHead(4, (1, 128), scale_offset=5.0),
                "cage": _FakeGenomeTracksHead(2, (1, 128), scale_offset=6.0),
            }
        )
        self.splice_sites_classification_head = _FakeSpliceClassHead()
        self.splice_sites_usage_head = _FakeSpliceUsageHead()

    def forward(
        self,
        dna_sequence: torch.Tensor,
        organism_index: torch.Tensor,
        *,
        embeddings_only: bool = False,
        resolutions: tuple[int, ...] | None = None,
        channels_last: bool = True,
        **kwargs: Any,
    ) -> dict[str, torch.Tensor]:
        assert embeddings_only is True
        B, S, C = dna_sequence.shape
        assert C == 4
        need_1bp = resolutions is None or 1 in resolutions
        self.trunk_calls.append(
            {
                "shape": (B, S, C),
                "organism": organism_index.detach().cpu().tolist(),
                "resolutions": resolutions,
                "need_1bp": need_1bp,
            }
        )
        # Channel 0: G+C content (RC-invariant); Channel 1: A - T (flips sign under RC)
        gc = dna_sequence[:, :, 1] + dna_sequence[:, :, 2]  # (B, S)
        a_only = dna_sequence[:, :, 0]  # A -> T under RC
        t_only = dna_sequence[:, :, 3]  # T -> A under RC
        e1 = torch.stack([gc, a_only, t_only, gc * 0.5], dim=1)  # (B, 4, S) NCL
        e128 = e1.view(B, 4, S // 128, 128).mean(dim=-1)  # (B, 4, S//128) NCL
        # Make channel 0 = G+C, channel 1 = A (and on RC, A becomes T so pair swap checks out)
        # Actually to make + strand = A and - strand = T swap exactly under RC:
        # On forward: ch0(even) uses e[:,0]=A, ch1(odd) uses e[:,1]=T!
        e1_stranded = torch.stack([a_only, t_only, gc, gc], dim=1)
        e128_stranded = e1_stranded.view(B, 4, S // 128, 128).mean(dim=-1)
        out: dict[str, torch.Tensor] = {
            "embeddings_128bp": e128_stranded.transpose(1, 2).contiguous() if channels_last else e128_stranded
        }
        if need_1bp:
            out["embeddings_1bp"] = e1_stranded.transpose(1, 2).contiguous() if channels_last else e1_stranded
        return out


def _write_fake_metadata(path: Path, organism: str = "mouse") -> Path:
    rows = [
        # dnase: 2 real + 1 Padding
        {"track_index": 0, "track_name": "EFO:1 DNase-seq", "output_type": "dnase", "organism": organism, "strand": ".", "ontology_curie": "EFO:1", "biosample_name": "ES-E14", "biosample_type": "cell_line", "biosample_life_stage": "embryonic", "assay_title": "DNase-seq"},
        {"track_index": 1, "track_name": "UBERON:1 DNase-seq", "output_type": "dnase", "organism": organism, "strand": ".", "ontology_curie": "UBERON:1", "biosample_name": "liver", "biosample_type": "tissue", "biosample_life_stage": "adult", "assay_title": "DNase-seq"},
        {"track_index": 2, "track_name": "Padding", "output_type": "dnase", "organism": organism, "strand": ".", "ontology_curie": "", "biosample_name": "", "biosample_type": "", "biosample_life_stage": "", "assay_title": ""},
        # atac: 2 real
        {"track_index": 0, "track_name": "UBERON:1 ATAC-seq", "output_type": "atac", "organism": organism, "strand": ".", "ontology_curie": "UBERON:1", "biosample_name": "liver", "biosample_type": "tissue", "biosample_life_stage": "embryonic", "assay_title": "ATAC-seq"},
        {"track_index": 1, "track_name": "EFO:2 ATAC-seq", "output_type": "atac", "organism": organism, "strand": ".", "ontology_curie": "EFO:2", "biosample_name": "Patski", "biosample_type": "cell_line", "biosample_life_stage": "unknown", "assay_title": "ATAC-seq"},
        # chip_histone: 2 real
        {"track_index": 0, "track_name": "CL:1 Histone H3K27ac", "output_type": "chip_histone", "organism": organism, "strand": ".", "ontology_curie": "CL:1", "biosample_name": "myocyte", "histone_mark": "H3K27ac", "assay_title": "Histone ChIP-seq"},
        {"track_index": 1, "track_name": "CL:1 Histone H3K4me3", "output_type": "chip_histone", "organism": organism, "strand": ".", "ontology_curie": "CL:1", "biosample_name": "myocyte", "histone_mark": "H3K4me3", "assay_title": "Histone ChIP-seq"},
        # chip_tf: 1 real
        {"track_index": 0, "track_name": "CL:1 TF CTCF", "output_type": "chip_tf", "organism": organism, "strand": ".", "ontology_curie": "CL:1", "biosample_name": "myocyte", "transcription_factor": "CTCF", "assay_title": "TF ChIP-seq"},
        # rna_seq: 1 stranded pair (+ at 0, - at 1) + 1 unstranded at 2
        {"track_index": 0, "track_name": "CL:1 total RNA-seq", "output_type": "rna_seq", "organism": organism, "strand": "+", "ontology_curie": "CL:1", "biosample_name": "T-cell", "assay_title": "total RNA-seq"},
        {"track_index": 1, "track_name": "CL:1 total RNA-seq", "output_type": "rna_seq", "organism": organism, "strand": "-", "ontology_curie": "CL:1", "biosample_name": "T-cell", "assay_title": "total RNA-seq"},
        {"track_index": 2, "track_name": "CL:2 unstranded RNA-seq", "output_type": "rna_seq", "organism": organism, "strand": ".", "ontology_curie": "CL:2", "biosample_name": "B cell", "assay_title": "polyA plus RNA-seq"},
        # splice_sites: 4 real + 1 lowercase padding
        {"track_index": 0, "track_name": "donor", "output_type": "splice_sites", "organism": organism, "strand": "+"},
        {"track_index": 1, "track_name": "acceptor", "output_type": "splice_sites", "organism": organism, "strand": "+"},
        {"track_index": 2, "track_name": "donor", "output_type": "splice_sites", "organism": organism, "strand": "-"},
        {"track_index": 3, "track_name": "acceptor", "output_type": "splice_sites", "organism": organism, "strand": "-"},
        {"track_index": 4, "track_name": "padding", "output_type": "splice_sites", "organism": organism, "strand": "."},
        # splice_site_usage: 2 real + 2 lowercase padding
        {"track_index": 0, "track_name": "usage_CL:1", "output_type": "splice_site_usage", "organism": organism, "strand": "+", "biosample_name": "T-cell"},
        {"track_index": 1, "track_name": "usage_CL:1", "output_type": "splice_site_usage", "organism": organism, "strand": "-", "biosample_name": "T-cell"},
        {"track_index": 2, "track_name": "padding", "output_type": "splice_site_usage", "organism": organism, "strand": "."},
        {"track_index": 3, "track_name": "padding", "output_type": "splice_site_usage", "organism": organism, "strand": "."},
    ]
    pd.DataFrame(rows).to_csv(path, sep="\t", index=False)
    return path


def test_catalog_padding_rc_pairs_and_aggregates(tmp_path: Path) -> None:
    meta = _write_fake_metadata(tmp_path / "meta_mouse.tsv", "mouse")
    catalog, head_map, rc_swaps = build_alphagenome_catalog(organism="mouse", metadata_path=meta)

    # Padding (both 'Padding' and lowercase 'padding') must be stripped.
    assert "dnase:2" not in head_map
    assert "splice_sites:4" not in head_map
    assert "splice_site_usage:2" not in head_map
    assert "splice_site_usage:3" not in head_map

    # Aggregates exist with exact non-padding channel lists.
    assert head_map["dnase:mean"]["aggregate_indices"] == (0, 1)
    assert head_map["atac:mean"]["aggregate_indices"] == (0, 1)
    assert head_map["rna_seq:mean_pos"]["aggregate_indices"] == (0,)
    assert head_map["rna_seq:mean_neg"]["aggregate_indices"] == (1,)

    # Stranded RC pairs match cleanly.
    assert rc_swaps["rna_seq:0"] == "rna_seq:1"
    assert rc_swaps["rna_seq:1"] == "rna_seq:0"
    assert rc_swaps["rna_seq:mean_pos"] == "rna_seq:mean_neg"
    assert rc_swaps["splice_sites:0"] == "splice_sites:2"
    assert rc_swaps["splice_sites:1"] == "splice_sites:3"
    assert rc_swaps["splice_site_usage:0"] == "splice_site_usage:1"
    assert "dnase:0" not in rc_swaps
    assert len(catalog) == len(head_map)


def test_decoder_skip_and_embedding_cache(tmp_path: Path) -> None:
    meta = _write_fake_metadata(tmp_path / "meta_mouse.tsv", "mouse")
    fake = FakeAlphaGenome()
    runner = AlphaGenomeRunner(
        fake,
        organism="mouse",
        in_window=4096,
        out_span=2048,
        resolution=1,
        metadata_path=meta,
        device="cpu",
        amp_dtype=None,
    )
    assert runner.seq_len == 4096
    assert runner.out_window == 2048
    assert runner.bin_size == 1

    # Random binary one-hot window (1, 4, 4096)
    rng = np.random.default_rng(7)
    idx = rng.integers(0, 4, size=(1, 4096))
    x = np.eye(4, dtype=np.float32)[idx].transpose(0, 2, 1)

    # 1) 128bp-only query MUST skip the 1bp decoder (resolutions == (128,)).
    out_tf = runner.predict_windows(x, ["chip_tf:0"])
    assert out_tf["chip_tf:0"].shape == (1, 2048)
    assert fake.trunk_calls[-1]["resolutions"] == (128,)
    assert runner.n_forward_passes == 1

    # 2) Another 128bp-only head on the same window hits _emb_cache -> 0 new trunk passes!
    out_hist = runner.predict_windows(x, ["chip_histone:0"])
    assert out_hist["chip_histone:0"].shape == (1, 2048)
    assert len(fake.trunk_calls) == 1
    assert runner.n_forward_passes == 1
    assert runner.n_emb_cache_hits == 1

    # 3) Requesting a 1bp head upgrades the cached entry by computing (1, 128).
    out_dn = runner.predict_windows(x, ["dnase:mean", "dnase:0"])
    assert out_dn["dnase:mean"].shape == (1, 2048)
    assert len(fake.trunk_calls) == 2
    assert fake.trunk_calls[-1]["resolutions"] == (1, 128)
    assert runner.n_forward_passes == 2

    # 4) Requesting MORE 1bp + 128bp heads on the same window hits cache -> 0 new trunk passes!
    out_mix = runner.predict_windows(x, ["dnase:1", "atac:mean", "chip_tf:0", "splice_sites:0"])
    assert out_mix["dnase:1"].shape == (1, 2048)
    assert out_mix["splice_sites:0"].shape == (1, 2048)
    assert len(fake.trunk_calls) == 2
    assert runner.n_forward_passes == 2
    assert runner.n_emb_cache_hits == 2

    # 5) All-N probe uses dedicated side-cache and never evicts real window.
    x_n = np.zeros((1, 4, 4096), dtype=np.float32)
    _ = runner.predict_windows(x_n, ["dnase:0"])
    _ = runner.predict_windows(x_n, ["dnase:1"])  # hits all-N cache
    assert len(fake.trunk_calls) == 3  # only 1 trunk call for all-N
    _ = runner.predict_windows(x, ["atac:0"])  # real window is STILL hot in cache!
    assert len(fake.trunk_calls) == 3


def test_rc_averaging_swaps_stranded_tracks(tmp_path: Path) -> None:
    meta = _write_fake_metadata(tmp_path / "meta_mouse.tsv", "mouse")
    fake = FakeAlphaGenome()
    runner = AlphaGenomeRunner(
        fake,
        organism="mouse",
        in_window=4096,
        out_span=2048,
        resolution=1,
        metadata_path=meta,
        device="cpu",
        amp_dtype=None,
    )
    # Pure 'A' sequence: on forward A=1, T=0; on RC (T), A=0, T=1.
    # FakeAlphaGenome puts A on even channels (rna_seq:0 '+') and T on odd channels (rna_seq:1 '-').
    # Under RC with strand swap: rev["rna_seq:1"] sees T=1 (same as fwd["rna_seq:0"] sees A=1)!
    x_a = np.zeros((1, 4, 4096), dtype=np.float32)
    x_a[:, 0, :] = 1.0  # all A
    fwd = runner.predict_windows(x_a, ["rna_seq:0", "rna_seq:1"], rc_average=False)
    rc = runner.predict_windows(x_a, ["rna_seq:0", "rna_seq:1"], rc_average=True)
    # Without swap, rev["rna_seq:0"] would drop by ~1.0; with proper swap, ch0 bias diff is only 0.01/2 = 0.005.
    assert np.allclose(rc["rna_seq:0"], fwd["rna_seq:0"] + 0.005, atol=1e-4)
    assert np.allclose(rc["rna_seq:1"], fwd["rna_seq:1"] - 0.005, atol=1e-4)


def test_with_config_shares_weights_and_switches_resolution(tmp_path: Path) -> None:
    meta_m = _write_fake_metadata(tmp_path / "track_metadata_mouse.tsv", "mouse")
    _write_fake_metadata(tmp_path / "track_metadata_human.tsv", "human")
    fake = FakeAlphaGenome()
    r1 = AlphaGenomeRunner(
        fake,
        organism="mouse",
        in_window=4096,
        out_span=2048,
        resolution=1,
        metadata_path=meta_m,
        device="cpu",
        amp_dtype=None,
    )
    r128 = r1._with_config(resolution=128)
    assert r128.model is r1.model
    assert r128.bin_size == 128
    assert r128.out_window == 2048 // 128
    try:
        r128.validate_head("splice_sites:0")
    except ValueError as exc:
        assert "resolution=1" in str(exc)
    else:
        raise AssertionError("Expected ValueError for 1-bp-only splice head at resolution=128")

    r_hum = r1._with_config(organism="human", in_window=2048, out_span=2048, metadata_path=tmp_path / "track_metadata_human.tsv")
    assert r_hum.model is r1.model
    assert r_hum.organism == "human"
    assert r_hum.organism_index == 0
    assert r_hum.seq_len == 2048
    assert r_hum.out_window == 2048


def test_pymisha_gextract_and_edits_end_to_end(tmp_path: Path) -> None:
    db_dir = tmp_path / "db"
    (db_dir / "tracks").mkdir(parents=True)
    (db_dir / "seq").mkdir(parents=True)
    (db_dir / "chrom_sizes.txt").write_text("chr1\t8192\n", encoding="utf-8")
    # 0..4096: all T; 4096..8192: all A
    (db_dir / "seq" / "chr1.seq").write_bytes((b"T" * 4096) + (b"A" * 4096))
    (db_dir / "genome_info.yaml").write_text("name: mm10_toy\n", encoding="utf-8")

    meta = _write_fake_metadata(tmp_path / "meta.tsv", "mouse")
    fake = FakeAlphaGenome()

    pm.CONFIG["multitasking"] = False
    pm.gsetroot(str(db_dir))
    with pm.gwith_vtracks():
        runner, vts = gvtrack_create_alphagenome(
            "ag",
            fake,
            heads=("dnase:0", "chip_tf:0"),
            organism="mouse",
            in_window=4096,
            out_span=2048,
            resolution=1,
            metadata_path=meta,
            device="cpu",
            amp_dtype=None,
        )
        assert vts == ["ag_dnase_0", "ag_chip_tf_0"]
        iv = pm.gintervals("chr1", 3000, 5000)
        df = pm.gextract(vts, intervals=iv, iterator=256)
        assert len(df) > 0
        # Left side (T-rich) has lower dnase:0 (tracks A) than right side (A-rich).
        left_val = df[df["end"] <= 4096]["ag_dnase_0"].mean()
        right_val = df[df["start"] >= 4096]["ag_dnase_0"].mean()
        assert right_val > left_val + 0.5

        # In-silico edit: replace 256 bp of T with A at chr1:3584-3840 -> signal rises locally!
        ko = pm.gseq_edit_implant(pm.gintervals("chr1", 3584, 3840), ["A" * 256])
        gvtrack_create_alphagenome("ag_ed", runner, heads="dnase:0", edits=ko)
        df_ed = pm.gextract(["ag_dnase_0", "ag_ed"], intervals=pm.gintervals("chr1", 3584, 3840), iterator=256)
        assert float(df_ed["ag_ed"].iloc[0] - df_ed["ag_dnase_0"].iloc[0]) > 0.5
