"""The fixed-three CSSE decoder used in the manuscript."""

import torch
from torch import nn
from torch.nn import functional as F


RESPONSE_NAMES = ("Rw", "Rc", "Rm")


class LayerNorm2d(nn.Module):
    def __init__(self, channels, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))
        self.eps = eps

    def forward(self, features):
        centered = features - features.mean(1, keepdim=True)
        normalized = centered / torch.sqrt(centered.square().mean(1, keepdim=True) + self.eps)
        return self.weight[:, None, None] * normalized + self.bias[:, None, None]


class SpatialResponses(nn.Module):
    """Compute Rw, Rc, Rm and the spatial context once per image."""

    def __init__(self, channels=256, hidden=64):
        super().__init__()
        self.pre = nn.Sequential(
            nn.BatchNorm2d(channels),
            nn.Conv2d(channels, hidden, 1, bias=False),
            nn.GELU(),
        )
        # Keep the training implementation's tensor names for weight conversion.
        for name, dilation in (
            ("texture", 4), ("small", 1), ("gradient", 1), ("gradient_wide", 2),
            ("context_local", 3), ("context_region", 1),
        ):
            self.add_module(name, nn.Conv2d(
                hidden, hidden, 3, padding=dilation, dilation=dilation,
                groups=hidden, bias=False,
            ))

    def forward(self, fused):
        z = self.pre(fused)
        low3, low5, low7 = (
            F.avg_pool2d(z, size, stride=1, padding=size // 2)
            for size in (3, 5, 7)
        )
        rw = self.texture(z - low5)
        rc = self.small(low3 - low7)
        rm = self.gradient(low3 - low5) + self.gradient_wide(low5 - low7)
        context = self.context_local(z - low7) + self.context_region(low7)
        return torch.stack((rw, rc, rm), dim=1), context


class ClassRefinement(nn.Module):
    def __init__(self, num_classes, channels=256, hidden=64):
        super().__init__()
        self.op_bank = SpatialResponses(channels, hidden)
        self.selection_logits = nn.Parameter(
            torch.empty(num_classes, 3).normal_(std=1e-3), requires_grad=False,
        )
        self.context_shared = nn.Sequential(
            nn.BatchNorm2d(hidden), nn.GELU(),
            nn.Conv2d(hidden, channels, 1, bias=False),
        )
        self.shared_adapter = nn.Sequential(
            nn.BatchNorm2d(hidden), nn.GELU(),
            nn.Conv2d(hidden, channels, 1, bias=False),
        )
        self.context = nn.ModuleList(
            nn.Sequential(
                nn.AdaptiveAvgPool2d(1), nn.Conv2d(channels, hidden, 1), nn.GELU(),
                nn.Conv2d(hidden, channels, 1), nn.Sigmoid(),
            )
            for _ in range(num_classes)
        )
        self.gamma = nn.Parameter(torch.full((num_classes,), 0.1))

    def forward(self, fused, response_indices):
        responses, context = self.op_bank(fused)
        context = self.context_shared(context)
        responses = responses[:, response_indices]
        weights = self.selection_logits[:, response_indices].softmax(dim=1)
        weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(1e-6)
        refined = []
        for weight, gate, strength in zip(weights, self.context, self.gamma):
            mixed = (responses * weight.view(1, -1, 1, 1, 1)).sum(dim=1)
            delta = self.shared_adapter(mixed) * (2 * gate(fused))
            refined.append(fused + (strength * delta + context))
        return torch.stack(refined, dim=1)


class CSSE(nn.Module):
    """Class-Conditioned Feature Refinement with image-adaptive prototypes.

    The backbone returns a 256-channel fused map and a deep feature map.
    Forward returns logits at input resolution in [B, K, H, W] order.
    """

    def __init__(self, num_classes, backbone):
        super().__init__()
        if not 2 <= num_classes <= 255:
            raise ValueError("num_classes must be between 2 and 255")
        self.num_classes = num_classes
        self.backbone = backbone
        self.structure_basis = nn.Parameter(torch.empty(num_classes, 128))
        nn.init.orthogonal_(self.structure_basis)
        self.class_embed = nn.Parameter(torch.randn(num_classes, 128))
        self.class_struct_scale = nn.Parameter(torch.zeros(num_classes, num_classes))
        self.modulator = nn.Sequential(
            nn.Linear(backbone.deep_channels * 2, 256), nn.GELU(),
            nn.Linear(256, num_classes * 128),
        )
        nn.init.zeros_(self.modulator[-1].weight)
        nn.init.zeros_(self.modulator[-1].bias)
        self.upsampler = nn.Sequential(
            nn.PixelShuffle(2), LayerNorm2d(64), nn.GELU(),
            nn.PixelShuffle(2), nn.GELU(),
        )
        self.pixel_proj = nn.Conv2d(16, 128, 1)
        self.logit_scale = nn.Parameter(torch.tensor(10.0))
        self.expert_bank = ClassRefinement(num_classes)

    def _prototypes(self, deep):
        pooled = torch.cat((
            F.adaptive_max_pool2d(deep, 1).flatten(1),
            F.adaptive_avg_pool2d(deep, 1).flatten(1),
        ), dim=1)
        modulation = self.modulator(pooled).tanh().reshape(-1, self.num_classes, 128)
        base = self.class_embed * self.structure_basis
        base = base * (1 + self.class_struct_scale.diag()).unsqueeze(1)
        return F.normalize(base.unsqueeze(0) * (1 + modulation), dim=-1)

    def forward(self, images, *, responses=RESPONSE_NAMES):
        if not responses or not set(responses) <= set(RESPONSE_NAMES):
            raise ValueError("responses must be a nonempty subset of Rw, Rc, Rm")
        response_indices = tuple(i for i, name in enumerate(RESPONSE_NAMES) if name in responses)
        fused, deep = self.backbone(images)
        class_features = self.expert_bank(fused, response_indices)
        batch, classes, channels, height, width = class_features.shape
        pixels = self.upsampler(class_features.reshape(batch * classes, channels, height, width))
        pixels = F.normalize(self.pixel_proj(pixels), dim=1)
        pixels = pixels.reshape(batch, classes, 128, *pixels.shape[-2:])
        logits = self.logit_scale * torch.einsum("bcdhw,bcd->bchw", pixels, self._prototypes(deep))
        return F.interpolate(logits, size=images.shape[-2:], mode="bilinear", align_corners=False)
