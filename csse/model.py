"""Standalone CSSE forward path.

This file intentionally contains only the released main architecture:
SAM-H + attention LoRA, six class-selective structural responses, dynamic class
prototypes, and pixel-wise prototype readout.
"""

import json

import torch
import torch.nn as nn
import torch.nn.functional as F

from .backbone import SAMViTHBackbone
from .sand_layers import LayerNorm2d
from .operators import ClassSelectiveStructureExpertBank


class CSSEModel(nn.Module):
    def __init__(self, num_classes, embedding_dim=256, proto_dim=128,
                 top_k=3, lora_rank=8, lora_alpha=16.0,
                 lora_dropout=0.05, lora_target="attn", pretrained=False,
                 sam_checkpoint=None, enable_context=True,
                 enable_local_router=False):
        super().__init__()
        self.num_classes = int(num_classes)
        self.embedding_dim = int(embedding_dim)
        self.proto_dim = int(proto_dim)
        self.num_structure_experts = self.num_classes
        self.backbone = SAMViTHBackbone(
            embedding_dim=self.embedding_dim,
            pretrained=pretrained,
            sam_checkpoint=sam_checkpoint,
            lora_rank=lora_rank,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            lora_target=lora_target,
        )

        self.structure_basis = nn.Parameter(
            torch.empty(self.num_classes, self.proto_dim))
        nn.init.orthogonal_(self.structure_basis)
        self.class_embed = nn.Parameter(
            torch.randn(self.num_classes, self.proto_dim))
        self.class_struct_scale = nn.Parameter(
            torch.zeros(self.num_classes, self.num_classes))
        self.modulator = nn.Sequential(
            nn.Linear(self.embedding_dim * 2, self.embedding_dim), nn.GELU(),
            nn.Linear(self.embedding_dim, self.num_classes * self.proto_dim))
        nn.init.zeros_(self.modulator[-1].weight)
        nn.init.zeros_(self.modulator[-1].bias)

        # Kept for checkpoint compatibility. The classwise readout below does
        # not use this spatial gate in the released main configuration.
        self.gate_head = nn.Sequential(
            nn.Conv2d(self.embedding_dim, self.embedding_dim // 2, 3,
                      padding=1, bias=False),
            nn.BatchNorm2d(self.embedding_dim // 2), nn.GELU(),
            nn.Conv2d(self.embedding_dim // 2, self.num_classes, 1))
        nn.init.zeros_(self.gate_head[-1].weight)
        nn.init.zeros_(self.gate_head[-1].bias)

        self.upsampler = nn.Sequential(
            nn.PixelShuffle(2), LayerNorm2d(self.embedding_dim // 4), nn.GELU(),
            nn.PixelShuffle(2), nn.GELU())
        self.pixel_proj = nn.Conv2d(
            self.embedding_dim // 16, self.proto_dim, kernel_size=1)
        self.logit_scale = nn.Parameter(torch.tensor(10.0))
        self.expert_bank = ClassSelectiveStructureExpertBank(
            channels=self.embedding_dim,
            num_classes=self.num_classes,
            top_k=top_k,
            enable_context=enable_context,
            enable_local_router=enable_local_router,
        )

    def _base_prototypes(self):
        class_part = self.class_embed.unsqueeze(1)
        structure_part = self.structure_basis.unsqueeze(0)
        scale = (1.0 + self.class_struct_scale).unsqueeze(-1)
        return class_part * structure_part * scale

    def _dynamic_prototypes(self, deep):
        base = self._base_prototypes().unsqueeze(0)
        gmp = F.adaptive_max_pool2d(deep, 1).flatten(1)
        gap = F.adaptive_avg_pool2d(deep, 1).flatten(1)
        modulation = torch.tanh(self.modulator(torch.cat([gmp, gap], dim=1)))
        modulation = modulation.view(-1, self.num_classes, self.proto_dim)
        return base * (1.0 + modulation.unsqueeze(1))

    def _pixel_features(self, feat):
        pixel = self.pixel_proj(self.upsampler(feat))
        return F.normalize(pixel, dim=1)

    def _classwise_readout(self, class_features, prototypes):
        b, c, d, h, w = class_features.shape
        flat = class_features.reshape(b * c, d, h, w)
        pixels = self._pixel_features(flat)
        hp, wp = pixels.shape[2:]
        pixels = pixels.reshape(b, c, self.proto_dim, hp, wp)
        indices = torch.arange(c, device=prototypes.device)
        class_prototypes = F.normalize(
            prototypes[:, indices, indices, :], dim=-1)
        logits = torch.einsum("bcdhw,bcd->bchw", pixels, class_prototypes)
        return logits * self.logit_scale

    def forward(self, images):
        input_size = images.shape[2:]
        fused, deep = self.backbone(images)
        class_features = self.expert_bank.forward_individual(fused)
        prototypes = self._dynamic_prototypes(deep)
        logits = self._classwise_readout(class_features, prototypes)
        return F.interpolate(
            logits, size=input_size, mode="bilinear", align_corners=False)


def build_csse(num_classes, **kwargs):
    return CSSEModel(num_classes=num_classes, **kwargs)


def load_checkpoint(model, checkpoint_path, map_location="cpu", strict=False):
    """Load a training checkpoint and return its stored configuration."""
    checkpoint = torch.load(checkpoint_path, map_location=map_location)
    state = checkpoint.get("model", checkpoint.get("state_dict", checkpoint))
    state = {k[7:] if k.startswith("module.") else k: v
             for k, v in state.items()}
    missing, unexpected = model.load_state_dict(state, strict=strict)
    if missing or unexpected:
        print("[CSSE] checkpoint missing={} unexpected={}".format(
            len(missing), len(unexpected)))
        if missing:
            print("[CSSE] missing keys:", missing[:20])
        if unexpected:
            print("[CSSE] unexpected keys:", unexpected[:20])
        if strict:
            raise RuntimeError("strict checkpoint loading failed")
    return checkpoint.get("cfg", {})


def load_config(path):
    with open(path, "r") as handle:
        return json.load(handle)
