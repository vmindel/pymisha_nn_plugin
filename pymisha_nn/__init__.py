"""pymisha_nn: PyTorch CNN model sources and helpers for pymisha virtual tracks."""

from .adapters import (
    CherimoyaRunner,
    CutHeadV4Runner,
    GenericPyTorchRunner,
    calibrate_cuthead_bias_center,
    discover_cuthead_runs,
    gvtrack_create_cherimoya,
    gvtrack_create_cuthead,
    gvtrack_create_cuthead_models,
    gvtrack_create_model,
)
from .engine import ModelRunner
from .hook import install
from .inputs import (
    encode_sequences_to_onehot,
    extract_seq_tile_onehot,
    extract_seq_windows_onehot,
    extract_track_windows_tensor,
    invalidate_chrom_size_cache,
)
from .materialize import gtrack_create_from_model

__all__ = [
    "install",
    "ModelRunner",
    "GenericPyTorchRunner",
    "CutHeadV4Runner",
    "CherimoyaRunner",
    "calibrate_cuthead_bias_center",
    "discover_cuthead_runs",
    "gvtrack_create_model",
    "gvtrack_create_cuthead",
    "gvtrack_create_cuthead_models",
    "gvtrack_create_cherimoya",
    "gtrack_create_from_model",
    "encode_sequences_to_onehot",
    "extract_seq_windows_onehot",
    "extract_seq_tile_onehot",
    "extract_track_windows_tensor",
    "invalidate_chrom_size_cache",
]

__version__ = "0.5.0"
