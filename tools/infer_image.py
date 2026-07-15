#!/usr/bin/env python3
"""Run CSSE on one RGB image and save a colorized prediction."""

import argparse
import json
import os
import sys

import numpy as np
import torch
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from csse import build_csse, load_checkpoint  # noqa: E402


IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def read_config(path):
    with open(path, "r") as handle:
        return json.load(handle)


def preprocess(path):
    image = Image.open(path).convert("RGB")
    array = np.asarray(image).astype("float32") / 255.0
    array = (array - IMAGENET_MEAN) / IMAGENET_STD
    tensor = torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0)
    return image, tensor


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--sam-checkpoint", default=None)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    cfg = read_config(args.config)
    model = build_csse(
        num_classes=cfg["num_classes"],
        embedding_dim=cfg.get("embedding_dim", 256),
        proto_dim=cfg.get("proto_dim", 128),
        top_k=cfg.get("top_k", 3),
        lora_rank=cfg.get("lora_rank", 8),
        lora_alpha=cfg.get("lora_alpha", 16.0),
        lora_dropout=cfg.get("lora_dropout", 0.05),
        lora_target=cfg.get("lora_target", "attn"),
        pretrained=False,
        sam_checkpoint=args.sam_checkpoint,
        enable_context=cfg.get("enable_context", True),
        enable_local_router=cfg.get("enable_local_router", False),
    )
    load_checkpoint(model, args.checkpoint, map_location="cpu", strict=False)
    device = torch.device(args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu")
    model.to(device).eval()
    original, image = preprocess(args.image)
    with torch.inference_mode():
        prediction = model(image.to(device)).argmax(1)[0].cpu().numpy().astype("uint8")

    palette = np.array([
        [255, 255, 255], [0, 0, 255], [0, 255, 255], [0, 255, 0],
        [255, 204, 0], [255, 0, 0], [128, 128, 128], [255, 128, 0],
    ], dtype=np.uint8)
    color = palette[prediction % len(palette)]
    Image.fromarray(color).save(args.output)
    print("saved {} ({}x{})".format(args.output, original.width, original.height))


if __name__ == "__main__":
    main()
