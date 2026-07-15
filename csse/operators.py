"""The six shared structural responses and class-selective Top-k experts."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SharedStructuralOperatorBank(nn.Module):
    NUM_STRUCTURES = 6

    def __init__(self, channels, reduction=4, op_mode="grad_ctx"):
        super().__init__()
        if op_mode not in ("grad_ctx",):
            raise ValueError("The release model uses op_mode='grad_ctx'.")
        hidden = max(32, int(channels) // int(reduction))
        self.op_mode = op_mode
        self.hidden = hidden
        self.pre = nn.Sequential(
            nn.BatchNorm2d(channels), nn.Conv2d(channels, hidden, 1, bias=False),
            nn.GELU())
        self.boundary = nn.Conv2d(hidden, hidden, 3, padding=1, groups=hidden, bias=False)
        self.connect_h = nn.Conv2d(hidden, hidden, (1, 7), padding=(0, 3), groups=hidden, bias=False)
        self.connect_v = nn.Conv2d(hidden, hidden, (7, 1), padding=(3, 0), groups=hidden, bias=False)
        self.region = nn.Conv2d(hidden, hidden, 3, padding=2, dilation=2, groups=hidden, bias=False)
        self.texture = nn.Conv2d(hidden, hidden, 3, padding=4, dilation=4, groups=hidden, bias=False)
        self.small = nn.Conv2d(hidden, hidden, 3, padding=1, groups=hidden, bias=False)
        self.context_local = nn.Conv2d(hidden, hidden, 3, padding=3, dilation=3, groups=hidden, bias=False)
        self.context_region = nn.Conv2d(hidden, hidden, 3, padding=1, groups=hidden, bias=False)
        self.gradient = nn.Conv2d(hidden, hidden, 3, padding=1, groups=hidden, bias=False)
        self.gradient_wide = nn.Conv2d(hidden, hidden, 3, padding=2, dilation=2, groups=hidden, bias=False)

    def forward(self, x):
        z = self.pre(x)
        low3 = F.avg_pool2d(z, 3, 1, 1)
        low5 = F.avg_pool2d(z, 5, 1, 2)
        low7 = F.avg_pool2d(z, 7, 1, 3)
        context = self.context_local(z - low7) + self.context_region(low7)
        responses = (
            self.boundary(z - low3),
            0.5 * (self.connect_h(z) + self.connect_v(z)),
            self.region(low5),
            self.texture(z - low5),
            self.small(low3 - low7),
            self.gradient(low3 - low5) + self.gradient_wide(low5 - low7),
        )
        return torch.stack(responses, dim=1), z, context


class ClassSelectiveStructureExpertBank(nn.Module):
    """Shared responses plus one sparse, class-conditioned residual per class."""

    def __init__(self, channels, num_classes, top_k=3, reduction=4,
                 init_scale=0.1, selection_init="uniform", selection_std=1e-3,
                 enable_context=True, enable_local_router=False):
        super().__init__()
        self.C = int(channels)
        self.E = int(num_classes)
        self.S = 6
        self.top_k = int(top_k)
        self.enable_context = bool(enable_context)
        self.enable_local_router = bool(enable_local_router)
        self.op_bank = SharedStructuralOperatorBank(self.C, reduction, "grad_ctx")
        hidden = self.op_bank.hidden
        self.context_shared = nn.Sequential(
            nn.BatchNorm2d(hidden), nn.GELU(), nn.Conv2d(hidden, self.C, 1, bias=False))
        self.selection_logits = nn.Parameter(torch.zeros(self.E, self.S))
        if selection_init == "uniform" and selection_std > 0:
            with torch.no_grad():
                self.selection_logits.normal_(0.0, selection_std)
        self.local_router = nn.Conv2d(hidden, self.E * self.S, 1)
        nn.init.zeros_(self.local_router.weight)
        nn.init.zeros_(self.local_router.bias)
        # Both modules are retained so original checkpoints remain loadable.
        # The released main configuration uses the single shared refinement.
        self.class_adapters = nn.ModuleList([
            nn.Sequential(nn.BatchNorm2d(hidden), nn.GELU(),
                          nn.Conv2d(hidden, self.C, 1, bias=False))
            for _ in range(self.E)
        ])
        self.shared_adapter = nn.Sequential(
            nn.BatchNorm2d(hidden), nn.GELU(), nn.Conv2d(hidden, self.C, 1, bias=False))
        self.adapter_mode = "shared"
        self.context = nn.ModuleList([
            nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(self.C, hidden, 1),
                          nn.GELU(), nn.Conv2d(hidden, self.C, 1), nn.Sigmoid())
            for _ in range(self.E)
        ])
        self.gamma = nn.Parameter(torch.full((self.E,), float(init_scale)))

    def _topk_mask(self):
        soft = torch.softmax(self.selection_logits, dim=1)
        idx = self.selection_logits.topk(min(self.top_k, self.S), dim=1).indices
        hard = torch.zeros_like(soft).scatter_(1, idx, 1.0)
        return hard + soft - soft.detach()

    def forward_individual(self, fused, return_aux=False):
        ops, z, context = self.op_bank(fused)
        context_residual = self.context_shared(context) if self.enable_context else None
        b, _, _, h, w = ops.shape
        local = self.local_router(z).view(b, self.E, self.S, h, w) \
            if self.enable_local_router else z.new_zeros(b, self.E, self.S, h, w)
        weights = torch.softmax(self.selection_logits.view(1, self.E, self.S, 1, 1) + local, dim=2)
        mask = self._topk_mask().view(1, self.E, self.S, 1, 1)
        weights = weights * mask
        weights = weights / weights.sum(dim=2, keepdim=True).clamp_min(1e-6)
        outputs = []
        for c in range(self.E):
            mixed = (weights[:, c].unsqueeze(2) * ops).sum(dim=1)
            residual = (self.shared_adapter(mixed) if self.adapter_mode == "shared"
                        else self.class_adapters[c](mixed))
            gate = self.context[c](fused)
            residual = residual * (2.0 * gate)
            residual = self.gamma[c].view(1, 1, 1, 1) * residual
            if context_residual is not None:
                residual = residual + context_residual
            outputs.append(fused + residual)
        individual = torch.stack(outputs, dim=1)
        if return_aux:
            return individual, responses if False else weights, ops
        return individual
