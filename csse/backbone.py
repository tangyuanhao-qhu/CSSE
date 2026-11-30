"""Image encoders and feature projections used by fixed-three CSSE."""

from contextlib import nullcontext

import torch
from torch import nn
from torch.nn import functional as F


class FeatureMLP(nn.Module):
    """Pointwise projection from an encoder map to CSSE feature channels."""

    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.proj = nn.Linear(input_dim, output_dim)

    def forward(self, features):
        return self.proj(features.flatten(2).transpose(1, 2))


def _project_stages(features, projections, target_size):
    states = []
    for feature, project in zip(features, projections):
        batch, _, height, width = feature.shape
        state = project(feature).transpose(1, 2).reshape(batch, -1, height, width)
        states.append(F.interpolate(
            state, size=target_size, mode="bilinear", align_corners=False))
    return states


class LoRALinear(nn.Module):
    """Frozen attention projection with a trainable low-rank residual."""

    def __init__(self, base, rank, alpha, dropout):
        super().__init__()
        self.base = base
        self.base.requires_grad_(False)
        self.scaling = alpha / rank
        self.dropout = nn.Dropout(dropout) if dropout else nn.Identity()
        self.lora_A = nn.Parameter(torch.empty(rank, base.in_features))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.lora_A, a=5 ** 0.5)

    def forward(self, inputs):
        base = self.base(inputs)
        delta = F.linear(F.linear(self.dropout(inputs), self.lora_A), self.lora_B)
        return base + delta * self.scaling


def _apply_attention_lora(encoder, rank, alpha, dropout):
    if rank == 0:
        return
    projections = [
        (name, module)
        for name, module in encoder.named_modules()
        if isinstance(module, nn.Linear) and name.endswith(("attn.qkv", "attn.proj"))
    ]
    if len(projections) != 64:
        raise RuntimeError(
            f"Expected 64 SAM ViT-H attention projections, found {len(projections)}"
        )
    for name, projection in projections:
        parent, _, layer = name.rpartition(".")
        setattr(encoder.get_submodule(parent), layer,
                LoRALinear(projection, rank, alpha, dropout))


def _load_sam_checkpoint(path, encoder):
    """Convert official SAM image-encoder keys to the timm SAM ViT-H layout."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    if "state_dict" in state:
        state = state["state_dict"]
    encoder_state = encoder.state_dict()
    mapped = {}
    for key, value in state.items():
        if not key.startswith("image_encoder."):
            continue
        name = key.removeprefix("image_encoder.")
        if name.startswith("neck."):
            continue
        name = name.replace("mlp.lin1.", "mlp.fc1.").replace("mlp.lin2.", "mlp.fc2.")
        if name in encoder_state and value.shape == encoder_state[name].shape:
            mapped[name] = value
    if len(mapped) != len(encoder_state):
        raise ValueError(
            f"SAM checkpoint covers {len(mapped)} of {len(encoder_state)} "
            "encoder tensors. Supply the official SAM ViT-H checkpoint "
            "or use the timm pretrained encoder."
        )
    encoder.load_state_dict(mapped, strict=True)


class SAMViTHBackbone(nn.Module):
    """SAM ViT-H encoder with LoRA in qkv and output projections."""

    def __init__(self, pretrained=False, sam_checkpoint=None, lora_rank=32,
                 lora_alpha=None, lora_dropout=0.05, *, embedding_dim=256):
        super().__init__()
        import timm

        if lora_rank < 0:
            raise ValueError("LoRA rank must be nonnegative")
        if lora_alpha is None:
            lora_alpha = 2 * lora_rank
        self.deep_channels = embedding_dim
        self.frozen = lora_rank == 0
        self.trunk = timm.create_model(
            "samvit_huge_patch16.sa1b",
            pretrained=pretrained and sam_checkpoint is None,
            features_only=True,
            out_indices=(7, 15, 23, 31),
        )
        encoder = getattr(self.trunk, "model", self.trunk)
        if sam_checkpoint is not None:
            _load_sam_checkpoint(sam_checkpoint, encoder)
        self.trunk.requires_grad_(False)
        _apply_attention_lora(encoder, lora_rank, lora_alpha, lora_dropout)

        channels = self.trunk.feature_info.channels()
        self.linear_c = nn.ModuleList(FeatureMLP(c, embedding_dim) for c in channels)
        self.aggregator = nn.Conv2d(
            embedding_dim * len(channels), embedding_dim, 1, bias=False)
        self.last_stage_states = None

    def train(self, mode=True):
        super().train(mode)
        if self.frozen:
            self.trunk.eval()
        return self

    def forward(self, images):
        height, width = images.shape[-2:]
        target_size = ((height + 3) // 4, (width + 3) // 4)
        with torch.no_grad() if self.frozen else nullcontext():
            features = self.trunk(images)
        states = _project_stages(features, self.linear_c, target_size)
        self.last_stage_states = states
        fused = self.aggregator(torch.cat(states[::-1], dim=1))
        return fused, states[-1]


class ConvNeXtBackbone(nn.Module):
    """Fully fine-tuned ConvNeXt-B used for the main Cloud result."""

    def __init__(self, pretrained=False, *, embedding_dim=256):
        super().__init__()
        from torchvision.models import ConvNeXt_Base_Weights, convnext_base

        weights = ConvNeXt_Base_Weights.IMAGENET1K_V1 if pretrained else None
        model = convnext_base(weights=weights)
        # Keep the archived checkpoint layout: backbone.0 contains features.
        self.backbone = nn.Sequential(*list(model.children())[:-1])
        channels = (128, 256, 512, 1024)
        self.deep_channels = channels[-1]
        self.linear_c = nn.ModuleList(FeatureMLP(c, embedding_dim) for c in channels)
        self.aggregator = nn.Conv2d(
            embedding_dim * len(channels), embedding_dim, 1, bias=False)
        self.last_stage_states = None

    def forward(self, images):
        stages = []
        features = images
        for index, layer in enumerate(self.backbone[0]):
            features = layer(features)
            if index % 2 == 1:
                stages.append(features)
        states = _project_stages(stages, self.linear_c, stages[0].shape[-2:])
        self.last_stage_states = states
        fused = self.aggregator(torch.cat(states[::-1], dim=1))
        return fused, stages[-1]
