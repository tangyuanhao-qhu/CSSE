"""Render aligned aerial images and class-index masks as comparison panels."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
from PIL import Image


COLORS = [
    (0, 114, 178),
    (230, 159, 0),
    (0, 158, 115),
    (204, 121, 167),
    (86, 180, 233),
    (213, 94, 0),
    (240, 228, 66),
]
IGNORE_COLOR = (75, 75, 75)


def read_mask(path, expected_size, classes, ignore_index):
    with Image.open(path) as mask:
        if mask.size != expected_size:
            raise ValueError(f"Mask size {mask.size} differs from image size {expected_size}")
        ids = np.asarray(mask)
    if ids.ndim != 2 or not np.issubdtype(ids.dtype, np.integer):
        raise ValueError("Masks must contain one integer class index per pixel")
    valid_classes = (ids >= 0) & (ids < classes)
    ignored = ids == ignore_index
    if not np.all(valid_classes | ignored):
        raise ValueError("Mask contains values outside the class list and ignore index")
    rgb = np.empty((*ids.shape, 3), dtype=np.uint8)
    rgb[valid_classes] = np.asarray(COLORS, dtype=np.uint8)[ids[valid_classes]]
    rgb[ignored] = IGNORE_COLOR
    return rgb


def render(args):
    config = json.loads(args.config.read_text(encoding="utf-8"))
    classes = config["classes"]
    if not isinstance(classes, list) or not 1 <= len(classes) <= len(COLORS):
        raise ValueError("Config must contain a classes list with 1 to 7 entries")
    ignore = config.get("ignore_index", 255)
    with Image.open(args.image) as source:
        width, height = source.size
        image = np.asarray(source.convert("RGB"))
    x0, y0, x1, y1 = args.crop or (0, 0, width, height)
    if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
        raise ValueError("Crop must be a nonempty rectangle inside the image")

    inputs = [("Ground truth", args.label)] if args.label else []
    inputs.extend(args.pred)
    panels = [("Image", image)]
    for title, path in inputs:
        panels.append((title, read_mask(path, (width, height), len(classes), ignore)))

    fig, axes = plt.subplots(1, len(panels), figsize=(3 * len(panels), 3.5))
    for ax, (title, pixels) in zip(axes, panels):
        ax.imshow(pixels[y0:y1, x0:x1], interpolation="nearest")
        ax.set_title(title)
        ax.set_axis_off()
    legend_colors = [*COLORS[:len(classes)], IGNORE_COLOR]
    legend = [Patch(facecolor=np.asarray(color) / 255, label=name)
              for color, name in zip(legend_colors, [*classes, "Ignore"])]
    fig.legend(handles=legend, loc="lower center", ncol=min(4, len(legend)), frameon=False)
    fig.tight_layout(rect=(0, 0.16, 1, 1))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="Dataset JSON with class order")
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--label", type=Path, help="Optional ground-truth index mask")
    parser.add_argument("--pred", required=True, action="append", nargs=2, metavar=("NAME", "MASK"),
                        help="Prediction title and index mask. Repeat for each model.")
    parser.add_argument("--crop", type=int, nargs=4, metavar=("X0", "Y0", "X1", "Y1"),
                        help="Optional crop with exclusive right and lower bounds")
    parser.add_argument("--output", type=Path, required=True)
    try:
        render(parser.parse_args())
    except (KeyError, OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
