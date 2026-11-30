"""Build CSSE and save or load weights with a limited configuration schema."""

import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch

from .backbone import ConvNeXtBackbone, SAMViTHBackbone
from .model import CSSE


FORMAT = "csse-fixed-three-v1"
MODEL_FIELDS = ("backbone", "classes", "lora_rank", "lora_alpha", "lora_dropout")
PUBLIC_FIELDS = MODEL_FIELDS + (
    "dataset", "ignore_index", "metric_classes", "class_weights", "crop_size",
    "learning_rate", "batch_size", "epochs", "seed",
)


def public_config(config):
    """Retain model settings and dataset labels without serializing run metadata."""
    output = {key: config[key] for key in PUBLIC_FIELDS if key in config}
    output.setdefault("backbone", "sam_h")
    output.setdefault("ignore_index", 255)
    output["classes"] = list(output["classes"])
    if output["backbone"] == "sam_h":
        output.setdefault("lora_rank", 32)
        output.setdefault("lora_alpha", 2 * output["lora_rank"])
        output.setdefault("lora_dropout", 0.05)
    return output


def build_model(config, *, pretrained=False, sam_checkpoint=None):
    config = public_config(config)
    if config["backbone"] == "sam_h":
        encoder = SAMViTHBackbone(
            pretrained=pretrained, sam_checkpoint=sam_checkpoint,
            lora_rank=config["lora_rank"], lora_alpha=config["lora_alpha"],
            lora_dropout=config["lora_dropout"],
        )
    elif config["backbone"] == "convnext_b":
        if sam_checkpoint is not None:
            raise ValueError("a SAM checkpoint requires the sam_h backbone")
        encoder = ConvNeXtBackbone(pretrained=pretrained)
    else:
        raise ValueError("backbone must be sam_h or convnext_b")
    return CSSE(len(config["classes"]), encoder)


def save_checkpoint(path, model, config):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "format": FORMAT,
        "config": public_config(config),
        "model": {key: value.detach().cpu() for key, value in model.state_dict().items()},
    }
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as temp:
        temp_path = Path(temp.name)
    try:
        torch.save(checkpoint, temp_path)
        os.replace(temp_path, path)
    finally:
        temp_path.unlink(missing_ok=True)


def load_checkpoint(path, config=None):
    """Read a release-format checkpoint on CPU and check the model settings."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if checkpoint.get("format") != FORMAT:
        raise ValueError("convert a matching local experiment checkpoint with tools/convert_checkpoint.py")
    stored = public_config(checkpoint["config"])
    if config is not None:
        requested = public_config(config)
        changed = [key for key in MODEL_FIELDS if requested.get(key) != stored.get(key)]
        if changed:
            raise ValueError("checkpoint configuration differs in " + ", ".join(changed))
        stored.update(requested)
    model = build_model(stored)
    model.load_state_dict(checkpoint["model"], strict=True, assign=True)
    return model, stored


def convert_experiment_checkpoint(source, destination):
    """Export the active model from a local fixed-three experiment checkpoint."""
    import numpy as np
    from numpy.core.multiarray import _reconstruct

    # Archived metrics contain a NumPy float64 confusion matrix.
    allowed = [_reconstruct, np.ndarray, np.dtype, type(np.dtype("float64"))]
    with torch.serialization.safe_globals(allowed):
        checkpoint = torch.load(source, weights_only=True, map_location="cpu", mmap=True)
    cfg = checkpoint["cfg"]
    required = {
        "routing_mode": "class_expert",
        "class_selective_ops": True,
        "class_selective_op_mode": "grad_ctx",
        "classwise_expert_readout": True,
        "class_expert_use_gate": False,
        "class_selective_learnable_topk": False,
        "class_selective_enable_local": False,
        "class_selective_enable_adapter": False,
        "class_selective_enable_context": True,
        "class_selective_response_norm": False,
        "class_selective_enable_topk": True,
        "class_structure_topk": 3,
        "prior_mode": "none",
        "pre_expert_attnres": False,
        "evidence_readout_mode": "legacy",
        "static_prototypes": False,
        "evidence_class_modulation": False,
        "evidence_shared_gate": False,
        "logit_residual": False,
    }
    if checkpoint.get("ablation") != "fixed_topk" or any(
        cfg.get(key) != value for key, value in required.items()
    ):
        raise ValueError("the checkpoint does not use the manuscript's fixed-three decoder")
    if (cfg.get("class_selective_response_basis", "difference") != "difference"
            or cfg.get("class_selective_conditioning", "class") != "class"
            or cfg.get("class_selective_adapter_mode") not in (None, "shared")):
        raise ValueError("the checkpoint uses a diagnostic response or conditioning variant")

    state = checkpoint["model"]
    expected_mask = torch.tensor([0, 0, 0, 1, 1, 1], dtype=state["expert_bank.op_enabled"].dtype)
    if not torch.equal(state["expert_bank.op_enabled"], expected_mask):
        raise ValueError("the checkpoint does not retain exactly Rw, Rc, Rm")
    config = {
        "dataset": cfg["dataset"], "classes": list(cfg["classes"]),
        "ignore_index": cfg["ignore_index"], "crop_size": cfg["crop_size"],
        "metric_classes": list(range(cfg["num_classes"] - int(cfg["eval_drop_last"]))),
    }
    if cfg["backbone"] == "sam_vit_h":
        if cfg["vfm_lora_target"] != "attn":
            raise ValueError("only SAM-H attention LoRA checkpoints are supported")
        config.update(
            backbone="sam_h", lora_rank=cfg["vfm_lora_rank"],
            lora_alpha=cfg["vfm_lora_alpha"], lora_dropout=cfg["vfm_lora_dropout"],
        )
    elif cfg["backbone"] == "convnext":
        config["backbone"] = "convnext_b"
    else:
        raise ValueError("expected a SAM-H or ConvNeXt-B experiment checkpoint")

    model = build_model(config)
    active = {key: state[key] for key in model.state_dict()}
    key = "expert_bank.selection_logits"
    active[key] = active[key][:, 3:].contiguous()
    model.load_state_dict(active, strict=True, assign=True)
    save_checkpoint(destination, model, config)
