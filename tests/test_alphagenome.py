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
    ALPHAGENOME_PAIR_BIN_SIZE,
    AlphaGenomeRunner,
    build_alphagenome_catalog,
    build_alphagenome_contact_maps_catalog,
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


class _FakeContactMapsHead(nn.Module):
    def __init__(self, num_tracks: int = 4) -> None:
        super().__init__()
        self.num_tracks = num_tracks

    def forward(self, pair_embeddings, organism_index, channels_last=True):
        # pair_embeddings: (B, S, S, D)
        B, S1, S2, _ = pair_embeddings.shape
        base = pair_embeddings[..., 0].float()  # (B, S, S)
        org_shift = organism_index.float().view(B, 1, 1, 1) * 2.0
        ch = torch.arange(self.num_tracks, device=pair_embeddings.device, dtype=torch.float32).view(1, 1, 1, -1) * 0.1
        out = base.unsqueeze(-1).expand(B, S1, S2, self.num_tracks) + ch + org_shift
        if not channels_last:
            return out.permute(0, 3, 1, 2).contiguous()
        return out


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
        self.contact_maps_head = _FakeContactMapsHead(num_tracks=4)

    def encode(
        self,
        dna_sequence: torch.Tensor,
        organism_index: torch.Tensor,
        *,
        resolutions: tuple[int, ...] | None = None,
        channels_last: bool = True,
    ) -> dict[str, torch.Tensor]:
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
        gc = dna_sequence[:, :, 1] + dna_sequence[:, :, 2]
        a_only = dna_sequence[:, :, 0]
        t_only = dna_sequence[:, :, 3]
        e1_stranded = torch.stack([a_only, t_only, gc, gc], dim=1)
        e128_stranded = e1_stranded.view(B, 4, S // 128, 128).mean(dim=-1)
        # Pair embedding at 2048 bp bins: symmetric outer product of bin-wise (A + 0.25*G+C)
        s_pair = S // 2048
        a_2k = a_only.view(B, s_pair, 2048).mean(dim=-1)
        gc_2k = gc.view(B, s_pair, 2048).mean(dim=-1)
        sig = a_2k + 0.25 * gc_2k  # (B, s_pair)
        pair_mat = 0.5 * (sig.unsqueeze(2) + sig.unsqueeze(1)) + (sig.unsqueeze(2) * sig.unsqueeze(1))
        epair = pair_mat.unsqueeze(-1).expand(B, s_pair, s_pair, 8).contiguous()

        out: dict[str, torch.Tensor] = {
            "embeddings_128bp": e128_stranded.transpose(1, 2).contiguous() if channels_last else e128_stranded,
            "embeddings_pair": epair,
        }
        if need_1bp:
            out["embeddings_1bp"] = e1_stranded.transpose(1, 2).contiguous() if channels_last else e1_stranded
        return out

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
        enc = self.encode(dna_sequence, organism_index, resolutions=resolutions, channels_last=channels_last)
        enc.pop("embeddings_pair", None)
        return enc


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
        # contact_maps: 3 real (2 sharing biosample+assay to verify disambiguation) + 1 Padding
        {"track_index": 0, "track_name": "4dn:4DNFI0001", "output_type": "contact_maps", "organism": organism, "strand": ".", "ontology_curie": "EFO:1", "biosample_name": "ES-E14", "assay_title": "Micro-C"},
        {"track_index": 1, "track_name": "4dn:4DNFI0002", "output_type": "contact_maps", "organism": organism, "strand": ".", "ontology_curie": "EFO:1", "biosample_name": "ES-E14", "assay_title": "Micro-C"},
        {"track_index": 2, "track_name": "4dn:4DNFI0003", "output_type": "contact_maps", "organism": organism, "strand": ".", "ontology_curie": "EFO:2", "biosample_name": "HCT116", "assay_title": "in situ Hi-C"},
        {"track_index": 3, "track_name": "Padding", "output_type": "contact_maps", "organism": organism, "strand": "."},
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


def test_contact_maps_catalog_pair_cache_and_rc_average(tmp_path: Path) -> None:
    meta_m = _write_fake_metadata(tmp_path / "track_metadata_mouse.tsv", "mouse")
    _write_fake_metadata(tmp_path / "track_metadata_human.tsv", "human")
    cm_cat, cm_map = build_alphagenome_contact_maps_catalog(organism="mouse", metadata_path=meta_m)

    assert "contact_maps:3" not in cm_map  # Padding stripped
    assert cm_map["contact_maps:mean"]["aggregate_indices"] == (0, 1, 2)
    assert "(4DNFI0001)" in cm_map["contact_maps:0"]["label"]
    assert "(4DNFI0002)" in cm_map["contact_maps:1"]["label"]
    assert cm_map["contact_maps:2"]["label"] == "HCT116 — in situ Hi-C"
    assert len(cm_cat) == 4

    fake = FakeAlphaGenome()
    runner = AlphaGenomeRunner(
        fake,
        organism="mouse",
        in_window=8192,
        out_span=4096,
        resolution=1,
        metadata_path=meta_m,
        device="cpu",
        amp_dtype=None,
    )
    assert runner.supports_contact_maps is True
    assert len(runner.search_contact_maps("hct116")) == 1

    # Window 1: 1D forward pass populates pair cache -> subsequent Hi-C costs 0 extra trunk passes!
    x1 = np.zeros((1, 4, 8192), dtype=np.float32)
    x1[:, 0, :2048] = 1.0  # bin 0: A
    x1[:, 1, 2048:4096] = 1.0  # bin 1: C
    x1[:, 3, 4096:] = 1.0  # bins 2-3: T

    _ = runner.predict_windows(x1, ["dnase:0"])
    assert len(fake.trunk_calls) == 1
    cm1 = runner.predict_contact_maps(x1, ["contact_maps:0", "contact_maps:mean"])
    assert len(fake.trunk_calls) == 1, "Hi-C should hit pair cache warmed by 1D forward pass!"
    assert cm1["contact_maps:0"].shape == (1, 4, 4)
    assert np.allclose(cm1["contact_maps:0"][0], cm1["contact_maps:0"][0].T)
    # Mean across channels 0, 1, 2 (biases 0.0, 0.1, 0.2) == ch0 + 0.1
    assert np.allclose(cm1["contact_maps:mean"], cm1["contact_maps:0"] + 0.1, atol=1e-5)

    # Window 2: Cold Hi-C skips 1bp decoder (resolutions==(128,)) AND warms 128bp cache for 1D ChIP!
    x2 = np.zeros((1, 4, 8192), dtype=np.float32)
    x2[:, 0, :4096] = 1.0
    x2[:, 3, 4096:] = 1.0
    _ = runner.predict_contact_maps(x2, ["contact_maps:0"])
    assert len(fake.trunk_calls) == 2
    assert fake.trunk_calls[-1]["resolutions"] == (128,)
    _ = runner.predict_windows(x2, ["chip_tf:0"])
    assert len(fake.trunk_calls) == 2, "128bp 1D query should hit cache warmed by Hi-C!"

    # RC averaging flips both spatial axes of the reverse-complement matrix.
    fwd = runner.predict_contact_maps(x1, ["contact_maps:0"], rc_average=False)["contact_maps:0"]
    x1_rc = x1[:, ::-1, ::-1].copy()
    rev = runner.predict_contact_maps(x1_rc, ["contact_maps:0"], rc_average=False)["contact_maps:0"]
    rc_avg = runner.predict_contact_maps(x1, ["contact_maps:0"], rc_average=True)["contact_maps:0"]
    assert np.allclose(rc_avg, 0.5 * (fwd + rev[:, ::-1, ::-1]), atol=1e-5)

    # Weight-sharing _with_config preserves contact_maps support across organism switches.
    r_hum = runner._with_config(organism="human", metadata_path=tmp_path / "track_metadata_human.tsv")
    assert r_hum.supports_contact_maps is True
    assert r_hum.model is runner.model
