"""Local PyTorch research tools for sparse features and MLP interventions."""

from .clt import CLTLoss, CrossLayerTranscoder, JumpReLU
from .hooks import (
    MLPActivations,
    ablate_sae_features,
    capture_mlp_activations,
    feature_attributions,
    replace_mlps,
)
from .sae import SAELoss, SparseCode, TopKSparseAutoencoder

__all__ = [
    "CLTLoss",
    "CrossLayerTranscoder",
    "JumpReLU",
    "MLPActivations",
    "SAELoss",
    "SparseCode",
    "TopKSparseAutoencoder",
    "ablate_sae_features",
    "capture_mlp_activations",
    "feature_attributions",
    "replace_mlps",
]
