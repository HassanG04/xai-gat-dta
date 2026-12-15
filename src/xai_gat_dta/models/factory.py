"""Central model and input-schema selection for the implemented architectures."""

from __future__ import annotations

from torch import nn

from .attentiondta import AttentionDTA
from .gatv2_dta import GATv2DTA
from .graphdta import GraphDTAGAT


def representation_schema(model_name: str) -> str:
    """Return the dataset schema expected by a public model name."""
    if model_name == "graphdta-gat":
        return "graphdta"
    if model_name == "gatv2":
        return "gatv2"
    if model_name == "attentiondta":
        return "attentiondta"
    raise ValueError(f"Unknown DTA model: {model_name}")


def build_dta_model(model_name: str, model_config: dict | None = None) -> nn.Module:
    """Build a model using the same public architecture identifier used by CLIs."""
    config = model_config or {}
    if model_name == "graphdta-gat":
        return GraphDTAGAT(**config)
    if model_name == "gatv2":
        return GATv2DTA(**config)
    if model_name == "attentiondta":
        return AttentionDTA(**config)
    raise ValueError(f"Unknown DTA model: {model_name}")
