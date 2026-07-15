#!/usr/bin/env python3
"""Small generic trainer for CSSE.

Expected layout:
  data/images/<id>.(png|jpg|tif)
  data/masks/<id>.png

Masks must contain contiguous integer class ids in [0, num_classes-1]. This
entry point is intentionally dataset-agnostic; benchmark-specific evaluation
and TTA should be implemented in a separate adapter.
"""

import argparse
import json
import os
import random

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from csse import build_csse


MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
EXTENSIONS = (".png", ".jpg", ".jpeg", ".tif", ".tiff")


class SegmentationFolder(Dataset):
    def __init__(self, root, crop_size=512, train=True):
        self.root = root
        self.image_dir = os.path.join(root, "images")
        self.mask_dir = os.path.join(root, "masks")
        self.crop_size = int(crop_size)
        self.train = bool(train)
        self.ids = sorted(
            os.path.splitext(name)[0]
            for name in os.listdir(self.image_dir)
            if name.lower().endswith(EXTENSIONS)
        )
        if not self.ids:
            raise RuntimeError("No images found in {}".format(self.image_dir))

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        sample_id = self.ids[index]
        image_path = next(
            os.path.join(self.image_dir, sample_id + ext)
            for ext in EXTENSIONS
            if os.path.isfile(os.path.join(self.image_dir, sample_id + ext))
        )
        image = Image.open(image_path).convert("RGB")
        mask = Image.open(os.path.join(self.mask_dir, sample_id + ".png"))
        image = np.asarray(image)
        mask = np.asarray(mask)
        h, w = mask.shape[:2]
        size = self.crop_size
        if h < size or w < size:
            pad_h, pad_w = max(0, size - h), max(0, size - w)
            image = np.pad(image, ((0, pad_h), (0, pad_w), (0, 0)))
            mask = np.pad(mask, ((0, pad_h), (0, pad_w)), constant_values=255)
            h, w = mask.shape[:2]
        if h > size or w > size:
            y = random.randint(0, h - size) if self.train else (h - size) // 2
            x = random.randint(0, w - size) if self.train else (w - size) // 2
            image, mask = image[y:y + size, x:x + size], mask[y:y + size, x:x + size]
        if self.train:
            if random.random() < 0.5:
                image, mask = image[:, ::-1], mask[:, ::-1]
            if random.random() < 0.5:
                image, mask = image[::-1], mask[::-1]
        image = ((image.astype("float32") / 255.0 - MEAN) / STD).copy()
        return (torch.from_numpy(image).permute(2, 0, 1).float(),
                torch.from_numpy(mask.copy()).long())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", default="csse_checkpoint.pth")
    parser.add_argument("--sam-checkpoint", required=True)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--crop-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=8e-5)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    with open(args.config, "r") as handle:
        cfg = json.load(handle)
    seed = int(cfg.get("seed", 42))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device(args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu")
    model = build_csse(
        num_classes=cfg["num_classes"],
        embedding_dim=cfg.get("embedding_dim", 256),
        proto_dim=cfg.get("proto_dim", 128),
        top_k=cfg.get("top_k", 3),
        lora_rank=cfg.get("lora_rank", 8),
        lora_alpha=cfg.get("lora_alpha", 16.0),
        lora_dropout=cfg.get("lora_dropout", 0.05),
        lora_target=cfg.get("lora_target", "attn"),
        pretrained=True,
        sam_checkpoint=args.sam_checkpoint,
        enable_context=cfg.get("enable_context", True),
        enable_local_router=cfg.get("enable_local_router", False),
    ).to(device)
    loader = DataLoader(
        SegmentationFolder(args.data_root, args.crop_size, train=True),
        batch_size=args.batch_size, shuffle=True, num_workers=args.workers,
        pin_memory=device.type == "cuda")
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)
    model.train()
    for epoch in range(args.epochs):
        running = 0.0
        for images, masks in loader:
            images, masks = images.to(device), masks.to(device)
            logits = model(images)
            loss = torch.nn.functional.cross_entropy(logits, masks, ignore_index=255)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            running += float(loss.detach())
        print("epoch {:03d} loss {:.5f}".format(epoch + 1, running / max(1, len(loader))))
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    torch.save({"model": model.state_dict(), "cfg": cfg, "epoch": args.epochs}, args.output)
    print("saved", args.output)


if __name__ == "__main__":
    main()
