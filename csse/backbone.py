"""SAM ViT-H feature adapter used by the released CSSE model.

The image encoder is created through timm and exposes four intermediate stages.
Each stage is projected to a common width and fused at stride four. The deepest
projected stage is returned separately for dynamic prototype modulation.
"""

import os
import warnings

import torch
import torch.nn as nn
import torch.nn.functional as F


class FeatureMLP(nn.Module):
    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.proj = nn.Linear(int(input_dim), int(output_dim))

    def forward(self, x):
        return self.proj(x.flatten(2).transpose(1, 2))


class LoRALinear(nn.Module):
    """Frozen linear layer plus a low-rank trainable residual."""

    def __init__(self, base, rank=8, alpha=16.0, dropout=0.0):
        super().__init__()
        if not isinstance(base, nn.Linear):
            raise TypeError("LoRALinear expects nn.Linear")
        self.base = base
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scaling = self.alpha / float(max(1, self.rank))
        self.dropout = nn.Dropout(float(dropout)) if dropout > 0 else nn.Identity()
        for p in self.base.parameters():
            p.requires_grad = False
        self.lora_A = nn.Parameter(torch.empty(self.rank, base.in_features))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, self.rank))
        nn.init.kaiming_uniform_(self.lora_A, a=5 ** 0.5)

    def forward(self, x):
        delta = F.linear(F.linear(self.dropout(x), self.lora_A), self.lora_B)
        return self.base(x) + self.scaling * delta


def _replace_module(root, name, module):
    parent = root
    parts = name.split(".")
    for part in parts[:-1]:
        parent = getattr(parent, part)
    setattr(parent, parts[-1], module)


def apply_vit_lora(model, rank=0, alpha=16.0, dropout=0.0, target="attn"):
    """Replace selected SAM attention projections with LoRA layers."""
    rank = int(rank or 0)
    if rank <= 0:
        return 0
    target = str(target or "attn").lower()
    suffixes = ["attn.qkv", "attn.proj"]
    if target in ("qkv", "qkv_only"):
        suffixes = ["attn.qkv"]
    elif target in ("all", "attn_mlp", "mlp"):
        suffixes = ["attn.qkv", "attn.proj", "mlp.fc1", "mlp.fc2"]
    candidates = [
        (name, module) for name, module in list(model.named_modules())
        if isinstance(module, nn.Linear)
        and any(name.endswith(suffix) for suffix in suffixes)
    ]
    for name, module in candidates:
        _replace_module(model, name, LoRALinear(module, rank, alpha, dropout))
    return len(candidates)


def load_sam_checkpoint(path, timm_model):
    """Load an official SAM checkpoint into a timm SAM image encoder."""
    if not path:
        raise ValueError("sam_checkpoint is required when pretrained=True")
    state = torch.load(path, map_location="cpu")
    if "state_dict" in state:
        state = state["state_dict"]
    target = timm_model.state_dict()
    mapped = {}
    for key, value in state.items():
        if not key.startswith("image_encoder."):
            continue
        name = key[len("image_encoder."):]
        if name.startswith("neck."):
            continue
        name = name.replace("mlp.lin1.", "mlp.fc1.")
        name = name.replace("mlp.lin2.", "mlp.fc2.")
        if name in target and tuple(target[name].shape) == tuple(value.shape):
            mapped[name] = value
    missing, unexpected = timm_model.load_state_dict(mapped, strict=False)
    if len(mapped) == 0:
        raise RuntimeError("No compatible tensors found in SAM checkpoint: {}".format(path))
    print("[CSSE] loaded SAM tensors={} missing={} unexpected={}".format(
        len(mapped), len(missing), len(unexpected)))


class SAMViTHBackbone(nn.Module):
    """Frozen SAM ViT-H with attention LoRA and a four-stage feature adapter."""

    def __init__(self, embedding_dim=256, pretrained=False,
                 sam_checkpoint=None, lora_rank=8, lora_alpha=16.0,
                 lora_dropout=0.05, lora_target="attn"):
        super().__init__()
        try:
            import timm
        except ImportError as exc:
            raise ImportError("CSSE requires timm; install requirements.txt") from exc

        self.embedding_dim = int(embedding_dim)
        self.deep_channels = self.embedding_dim
        self.frozen = True
        self.trunk = timm.create_model(
            "samvit_huge_patch16.sa1b",
            pretrained=False,
            features_only=True,
            out_indices=(7, 15, 23, 31),
        )
        inner = self.trunk.model if hasattr(self.trunk, "model") else self.trunk
        if pretrained:
            load_sam_checkpoint(sam_checkpoint, inner)
        for p in self.trunk.parameters():
            p.requires_grad = False
        apply_vit_lora(inner, lora_rank, lora_alpha, lora_dropout, lora_target)
        self.frozen = int(lora_rank or 0) <= 0

        channels = list(self.trunk.feature_info.channels())
        self.linear_c = nn.ModuleList(
            [FeatureMLP(c, self.embedding_dim) for c in channels])
        self.aggregator = nn.Conv2d(
            self.embedding_dim * len(channels), self.embedding_dim, 1, bias=False)
        self.last_stage_states = None

    def train(self, mode=True):
        super().train(mode)
        if self.frozen:
            self.trunk.eval()
        return self

    def forward(self, x):
        h0, w0 = x.shape[2:]
        with torch.no_grad() if self.frozen else torch.enable_grad():
            feats = self.trunk(x)
        target_size = (max(1, (h0 + 3) // 4), max(1, (w0 + 3) // 4))
        states = []
        for feat, proj in zip(feats, self.linear_c):
            b, _, h, w = feat.shape
            state = proj(feat).transpose(1, 2).reshape(
                b, self.embedding_dim, h, w)
            states.append(F.interpolate(
                state, size=target_size, mode="bilinear", align_corners=False))
        self.last_stage_states = states
        fused = self.aggregator(torch.cat(states[::-1], dim=1))
        return fused, states[-1]
