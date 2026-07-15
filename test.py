#!/usr/bin/env python3
"""Unified evaluation entry point for the five CSSE datasets."""

import argparse
import json
import os
import sys

import numpy as np
import torch
from PIL import Image

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from csse import build_csse, load_checkpoint  # noqa: E402


MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def load_json(path):
    with open(path, "r") as handle:
        return json.load(handle)


def image_tensor(path):
    image = Image.open(path).convert("RGB")
    array = np.asarray(image).astype("float32") / 255.0
    array = (array - MEAN) / STD
    return image, torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0).float()


def samples(root, cfg, split=None, domain=None):
    layout = cfg["layout"]
    split = split or cfg.get("val_split") or cfg.get("test_split")
    pairs = []
    if layout == "loveda":
        domains = [domain] if domain else cfg["domains"]
        for current_domain in domains:
            image_dir = os.path.join(root, split, current_domain, cfg["image_dir"])
            mask_dir = os.path.join(root, split, current_domain, cfg["mask_dir"])
            for name in sorted(os.listdir(image_dir)):
                if name.lower().endswith(cfg["image_suffix"]):
                    image_path = os.path.join(image_dir, name)
                    mask_path = os.path.join(mask_dir, os.path.splitext(name)[0] + cfg["mask_suffix"])
                    if os.path.isfile(mask_path):
                        pairs.append((image_path, mask_path))
    elif layout == "isprs_processed":
        image_dir = os.path.join(root, split, cfg["image_dir"])
        mask_dir = os.path.join(root, split, cfg["mask_dir"])
        for name in sorted(os.listdir(image_dir)):
            if name.lower().endswith(cfg["image_suffix"]):
                stem = os.path.splitext(name)[0]
                mask_path = os.path.join(mask_dir, stem + cfg["mask_suffix"])
                if os.path.isfile(mask_path):
                    pairs.append((os.path.join(image_dir, name), mask_path))
    else:
        image_dir = os.path.join(root, cfg["image_dir"], split)
        mask_dir = os.path.join(root, cfg["mask_dir"], split)
        for name in sorted(os.listdir(mask_dir)):
            if name.lower().endswith(cfg["mask_suffix"]):
                stem = os.path.splitext(name)[0]
                image_path = os.path.join(image_dir, stem + cfg["image_suffix"])
                if os.path.isfile(image_path):
                    pairs.append((image_path, os.path.join(mask_dir, name)))
    if not pairs:
        raise RuntimeError("no image-mask pairs found under {}".format(root))
    return pairs


def tta_logits(model, image, mode):
    cases = [(image, lambda x: x)]
    if mode in ("hflip", "d4"):
        cases.append((torch.flip(image, (-1,)), lambda x: torch.flip(x, (-1,))))
    if mode == "d4":
        cases.append((torch.flip(image, (-2,)), lambda x: torch.flip(x, (-2,))))
        cases.append((torch.flip(image, (-1, -2)), lambda x: torch.flip(x, (-1, -2))))
    probs = []
    for augmented, undo in cases:
        probs.append(torch.softmax(model(augmented), dim=1).detach().cpu())
    # The inverse transforms are applied to logits/probabilities after the
    # forward pass. This keeps the ensemble in image coordinates.
    fixed = []
    for index, prob in enumerate(probs):
        if mode == "hflip" and index == 1:
            prob = torch.flip(prob, (-1,))
        elif mode == "d4" and index == 1:
            prob = torch.flip(prob, (-1,))
        elif mode == "d4" and index == 2:
            prob = torch.flip(prob, (-2,))
        elif mode == "d4" and index == 3:
            prob = torch.flip(prob, (-1, -2))
        fixed.append(prob)
    return torch.stack(fixed).mean(0)


def update_confusion(confusion, pred, target, num_classes, ignore_index):
    valid = (target != ignore_index) & (target >= 0) & (target < num_classes)
    index = target[valid] * num_classes + pred[valid]
    confusion += np.bincount(index, minlength=num_classes * num_classes).reshape(
        num_classes, num_classes)


def metrics(confusion, report_indices):
    intersection = np.diag(confusion).astype("float64")
    union = confusion.sum(1) + confusion.sum(0) - intersection
    iou = intersection / np.maximum(union, 1.0)
    precision = intersection / np.maximum(confusion.sum(0), 1.0)
    recall = intersection / np.maximum(confusion.sum(1), 1.0)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    indices = report_indices or list(range(len(iou)))
    total = max(1, confusion.sum())
    return {
        "mIoU": float(iou[indices].mean()),
        "mF1": float(f1[indices].mean()),
        "OA": float(intersection.sum() / total),
        "per_class_iou": {str(i): float(iou[i]) for i in range(len(iou))},
        "per_class_f1": {str(i): float(f1[i]) for i in range(len(f1))},
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=["loveda", "potsdam", "vaihingen", "grass", "cloud"])
    parser.add_argument("--root", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", default=None)
    parser.add_argument("--domain", default=None)
    parser.add_argument("--tta", choices=["none", "hflip", "d4"], default="none")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output-json", default=None)
    args = parser.parse_args()
    cfg = load_json(os.path.join(ROOT, "configs", args.dataset + ".json"))
    model = build_csse(
        num_classes=cfg["num_classes"], embedding_dim=cfg["embedding_dim"],
        proto_dim=cfg["proto_dim"], top_k=cfg["top_k"],
        lora_rank=cfg["lora_rank"], lora_alpha=cfg["lora_alpha"],
        lora_dropout=cfg["lora_dropout"], lora_target=cfg["lora_target"],
        pretrained=False)
    load_checkpoint(model, args.checkpoint, strict=False)
    device = torch.device(args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu")
    model.to(device).eval()
    report_indices = [cfg["classes"].index(name) for name in cfg.get("report_classes", [])]
    confusion = np.zeros((cfg["num_classes"], cfg["num_classes"]), dtype=np.int64)
    with torch.inference_mode():
        for image_path, mask_path in samples(args.root, cfg, args.split, args.domain):
            _, image = image_tensor(image_path)
            probability = tta_logits(model, image.to(device), args.tta)
            prediction = probability.argmax(1)[0].numpy()
            target = np.asarray(Image.open(mask_path).convert("L"))
            update_confusion(confusion, prediction, target, cfg["num_classes"], cfg["ignore_index"])
    result = metrics(confusion, report_indices)
    result.update({"dataset": args.dataset, "split": args.split or cfg.get("val_split"), "tta": args.tta})
    print(json.dumps(result, indent=2))
    if args.output_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.output_json)), exist_ok=True)
        with open(args.output_json, "w") as handle:
            json.dump(result, handle, indent=2)


if __name__ == "__main__":
    main()
