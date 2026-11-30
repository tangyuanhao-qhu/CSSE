"""Train, evaluate, or predict using dataset-agnostic CSSE entry points."""

import argparse
from contextlib import nullcontext
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F
from torch.utils.data import DataLoader

from .checkpoint import build_model, load_checkpoint, save_checkpoint
from .data import PairedSegmentationDataset, image_tensor, paired_paths, read_image, read_pair
from .model import RESPONSE_NAMES


def _positive_int(value):
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("Expected a positive integer")
    return parsed


def _nonnegative_int(value):
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("Expected a nonnegative integer")
    return parsed


def _square_size(value):
    size = int(value)
    if size < 32 or size % 32:
        raise ValueError("crop_size and tile-size must be positive multiples of 32")
    return size


def _read_config(path):
    if path is None:
        return None
    with path.open(encoding="utf-8") as stream:
        config = json.load(stream)
    if not isinstance(config, dict):
        raise ValueError("The config JSON must contain an object")
    return config


def _device(value):
    if value == "auto":
        value = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(value)


def _segmentation_loss(logits, target, ignore_index, weights=None):
    """Label-smoothed cross-entropy plus multiclass soft Dice on valid labels."""
    valid = target != ignore_index
    indices = torch.where(valid, target, 0)
    log_prob = F.log_softmax(logits.float(), dim=1)
    log_target = log_prob.gather(1, indices.unsqueeze(1)).squeeze(1)
    cross_entropy = (-0.95 * log_target - 0.05 * log_prob.mean(dim=1)) * valid
    if weights is None:
        cross_entropy = cross_entropy.mean()
    else:
        pixel_weight = weights[indices] * valid
        cross_entropy = (cross_entropy * pixel_weight).sum() / pixel_weight.sum().clamp_min(1e-6)

    one_hot = torch.zeros_like(log_prob).scatter_(1, indices.unsqueeze(1), 1.0)
    one_hot *= valid.unsqueeze(1)
    probability = log_prob.exp() * valid.unsqueeze(1)
    dims = (0, 2, 3)
    present = one_hot.sum(dims)
    intersection = (one_hot * probability).sum(dims)
    dice = (2.0 * intersection + 0.05) / (present + probability.sum(dims) + 0.05)
    return cross_entropy + ((1.0 - dice) * (present > 0)).mean()


@torch.inference_mode()
def predict_ids(model, image, device, tile_size, responses=RESPONSE_NAMES):
    """Predict each pixel at native resolution, processing one square tile at a time."""
    height, width = image.shape[:2]
    pred = np.empty((height, width), dtype=np.uint8)
    for row in range(0, height, tile_size):
        end_row = min(row + tile_size, height)
        start_row = max(0, end_row - tile_size)
        for col in range(0, width, tile_size):
            end_col = min(col + tile_size, width)
            start_col = max(0, end_col - tile_size)
            tile = image[start_row:end_row, start_col:end_col]
            tile_h, tile_w = tile.shape[:2]
            if tile_h < tile_size or tile_w < tile_size:
                tile = np.pad(tile, ((0, tile_size - tile_h), (0, tile_size - tile_w), (0, 0)))
            inputs = image_tensor(tile).unsqueeze(0).to(device)
            labels = model(inputs, responses=responses).argmax(dim=1)[0]
            pred[row:end_row, col:end_col] = labels[
                row - start_row:tile_h, col - start_col:tile_w
            ].cpu().numpy()
    return pred


def _evaluate(model, pairs, config, device, tile_size, responses=RESPONSE_NAMES):
    model.eval()
    classes = config["classes"]
    count = len(classes)
    ignore_index = config["ignore_index"]
    confusion = np.zeros((count, count), dtype=np.int64)
    for image_path, mask_path in pairs:
        image, target = read_pair(image_path, mask_path, count, ignore_index)
        labels = predict_ids(model, image, device, tile_size, responses)
        valid = target != ignore_index
        codes = target[valid] * count + labels[valid]
        confusion += np.bincount(codes, minlength=count * count).reshape(count, count)

    total = confusion.sum()
    if not total:
        raise ValueError("Evaluation requires at least one labeled pixel")
    diagonal = np.diag(confusion)
    expected, predicted = confusion.sum(axis=1), confusion.sum(axis=0)
    eps = 1e-8
    iou = diagonal / (expected + predicted - diagonal + eps)
    precision = diagonal / (predicted + eps)
    recall = diagonal / (expected + eps)
    f1 = 2 * precision * recall / (precision + recall + eps)
    reported = config.get("metric_classes", list(range(count)))
    return {
        "mIoU": float(iou[reported].mean()),
        "mF1": float(f1[reported].mean()),
        "OA": float(diagonal.sum() / total),
        "per_class_iou": dict(zip(classes, iou.tolist())),
        "per_class_f1": dict(zip(classes, f1.tolist())),
        "samples": len(pairs),
        "tile_size": tile_size,
        "responses": list(responses),
    }


def _train(args):
    config = _read_config(args.config)
    if args.epochs is not None:
        config["epochs"] = args.epochs
    if args.batch_size is not None:
        config["batch_size"] = args.batch_size

    seed = int(config["seed"])
    torch.manual_seed(seed)
    device = _device(args.device)
    if args.amp and device.type != "cuda":
        raise ValueError("--amp requires a CUDA device")

    size = _square_size(config["crop_size"])
    dataset = PairedSegmentationDataset(
        args.train_images, args.train_masks, len(config["classes"]), config["ignore_index"], size
    )
    validation = paired_paths(args.val_images, args.val_masks)
    loader = DataLoader(
        dataset, batch_size=int(config["batch_size"]), shuffle=True,
        num_workers=args.workers, pin_memory=device.type == "cuda",
    )
    model = build_model(config, pretrained=True, sam_checkpoint=args.sam_checkpoint).to(device)
    optim = torch.optim.AdamW(
        (param for param in model.parameters() if param.requires_grad),
        lr=float(config["learning_rate"]), weight_decay=0.01,
    )
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optim, T_max=int(config["epochs"]), eta_min=min(1e-6, float(config["learning_rate"]))
    )
    scaler = torch.cuda.amp.GradScaler(enabled=True) if args.amp else None
    weights = config.get("class_weights")
    if weights is not None:
        weights = torch.tensor(weights, device=device, dtype=torch.float32)
    score_name = args.selection_metric or (
        "mF1" if config["dataset"].lower() in {"potsdam", "vaihingen"} else "mIoU"
    )

    best_score = -1.0
    for epoch in range(int(config["epochs"])):
        model.train()
        running_loss = 0.0
        for images, targets in loader:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            optim.zero_grad(set_to_none=True)
            with torch.autocast("cuda") if scaler else nullcontext():
                loss = _segmentation_loss(model(images), targets, config["ignore_index"], weights)
            if scaler:
                scaler.scale(loss).backward()
                scaler.step(optim)
                scaler.update()
            else:
                loss.backward()
                optim.step()
            running_loss += loss.item()
        schedule.step()
        metrics = _evaluate(model, validation, config, device, size)
        print(f"Epoch {epoch + 1}/{config['epochs']} | loss {running_loss / len(loader):.5f} "
              f"| val mIoU {metrics['mIoU']:.5f} | val mF1 {metrics['mF1']:.5f}", flush=True)
        if metrics[score_name] > best_score:
            best_score = metrics[score_name]
            args.output.parent.mkdir(parents=True, exist_ok=True)
            save_checkpoint(args.output, model, config)
    print(f"Best validation {score_name}: {best_score:.5f}. Checkpoint: {args.output}")


def _eval_or_predict(args):
    if args.command == "predict" and args.output.suffix.lower() != ".png":
        raise ValueError("--output must end in .png to preserve raw class IDs")
    device = _device(args.device)
    model, config = load_checkpoint(args.checkpoint, _read_config(args.config))
    model.to(device).eval()
    size = _square_size(args.tile_size or config["crop_size"])
    responses = tuple(args.responses) if args.responses else RESPONSE_NAMES
    if args.command == "predict":
        classes = predict_ids(model, read_image(args.image), device, size, responses)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(classes).save(args.output)
        return

    evaluation = paired_paths(args.images, args.masks)
    metrics = _evaluate(model, evaluation, config, device, size, responses)
    output = json.dumps(metrics, indent=2) + "\n"
    print(output, end="")
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(output, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train", help="Train on paired local RGB images and ID masks")
    train.add_argument("--config", required=True, type=Path)
    train.add_argument("--train-images", required=True, type=Path)
    train.add_argument("--train-masks", required=True, type=Path)
    train.add_argument("--val-images", required=True, type=Path)
    train.add_argument("--val-masks", required=True, type=Path)
    train.add_argument("--output", required=True, type=Path, help="Best validation checkpoint")
    train.add_argument("--sam-checkpoint", type=Path, help="Optional official SAM ViT-H initialization")
    train.add_argument("--device", default="auto")
    train.add_argument("--workers", default=0, type=_nonnegative_int)
    train.add_argument("--epochs", type=_positive_int)
    train.add_argument("--batch-size", type=_positive_int)
    train.add_argument("--selection-metric", choices=("mIoU", "mF1"))
    train.add_argument("--amp", action="store_true", help="Enable CUDA mixed precision")

    evaluation = commands.add_parser("eval", help="Compute scores from paired local images and masks")
    evaluation.add_argument("--images", required=True, type=Path)
    evaluation.add_argument("--masks", required=True, type=Path)
    evaluation.add_argument("--output-json", type=Path)
    predict = commands.add_parser("predict", help="Produce a PNG containing raw class IDs")
    predict.add_argument("--image", required=True, type=Path)
    predict.add_argument("--output", required=True, type=Path)
    for command in (evaluation, predict):
        command.add_argument("--checkpoint", required=True, type=Path)
        command.add_argument("--config", type=Path, help="Optional checkpoint config override")
        command.add_argument("--device", default="auto")
        command.add_argument("--tile-size", type=_positive_int)
        command.add_argument("--responses", nargs="+", choices=RESPONSE_NAMES,
                             help="Retain a subset at inference time")

    args = parser.parse_args()
    if args.command == "train":
        _train(args)
    else:
        _eval_or_predict(args)


if __name__ == "__main__":
    main()
