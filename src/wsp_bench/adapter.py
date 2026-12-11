"""Pluggable adapter protocol for evaluating any Weight-Space Foundation Model on WSP-Bench."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn


@dataclass
class EncodedRepresentation:
    """Standardized weight-space latent container returned by any WeightSpaceAdapter."""

    latents: list[torch.Tensor]
    pooled: torch.Tensor
    metadata: dict[str, Any]


class WeightSpaceAdapter(ABC):
    """Minimal protocol to evaluate a weight-space model (Theta, SANE, GeoSANE, etc.) on WSP-Bench."""

    name: str

    @abstractmethod
    def encode(
        self,
        model: nn.Module,
        lape: dict[str, torch.Tensor] | None = None,
    ) -> EncodedRepresentation:
        """Encode a PyTorch model's parameters into latent tokens and a pooled model embedding."""

    @abstractmethod
    def decode(
        self,
        encoded: EncodedRepresentation,
        reference_state_dict: dict[str, torch.Tensor],
        description: torch.Tensor | None = None,
        lape: dict[str, torch.Tensor] | None = None,
    ) -> dict[str, torch.Tensor]:
        """Decode latent tokens back into a PyTorch state_dict."""


class ThetaAdapter(WeightSpaceAdapter):
    """Reference WSP-Bench adapter wrapping Weight Space Labs' official Theta pipeline."""

    def __init__(
        self,
        repo_id: str = "weightspacelabs/theta-200M",
        device: str = "cuda",
        use_amp: bool = True,
        batch_size: int = 8,
    ) -> None:
        from theta import WeightSpacePipeline

        self.name = repo_id.split("/")[-1]
        self.repo_id = repo_id
        self.device = device
        self.batch_size = batch_size
        self.pipeline = WeightSpacePipeline.from_pretrained(repo_id).to(device)
        self.pipeline.config["use_amp"] = use_amp
        self.pipeline.config["amp_dtype"] = "bfloat16"
        orig_be = self.pipeline.model.autoencoder.batch_encode
        self.pipeline.model.autoencoder.batch_encode = lambda *a, **kw: orig_be(
            *a, **{**kw, "batch_size": batch_size}
        )

    def encode(
        self,
        model: nn.Module,
        lape: dict[str, torch.Tensor] | None = None,
    ) -> EncodedRepresentation:
        with torch.no_grad():
            enc = self.pipeline.encode(model, lape=lape)
        windows = self.pipeline.prepare_state(enc.state_dict, lape=lape)
        valid = [w.mask.any(dim=-1) for w in windows]
        flat = torch.cat([z[keep.to(z.device)].float().cpu() for z, keep in zip(enc.latents, valid)], dim=0)
        return EncodedRepresentation(
            latents=[z.detach().cpu() for z in enc.latents],
            pooled=flat.mean(dim=0),
            metadata={"encoded": enc, "windows": windows},
        )

    def decode(
        self,
        encoded: EncodedRepresentation,
        reference_state_dict: dict[str, torch.Tensor],
        description: torch.Tensor | None = None,
        lape: dict[str, torch.Tensor] | None = None,
    ) -> dict[str, torch.Tensor]:
        with torch.no_grad():
            dec = self.pipeline.decode(
                encoded.metadata["encoded"],
                lape=lape,
                description=description,
            )
        return {k: v.detach().cpu() for k, v in dec.state_dict.items()}
