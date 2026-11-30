"""Dataset-agnostic RGB images and integer segmentation masks."""

from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
MASK_EXTENSIONS = {".png", ".tif", ".tiff"}
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _index_files(directory, extensions):
    directory = Path(directory)
    if not directory.is_dir():
        raise ValueError(f"Directory does not exist: {directory}")
    files = {}
    for path in sorted(directory.iterdir()):
        if not path.is_file() or path.name.startswith(".") or path.suffix.lower() not in extensions:
            continue
        if path.stem in files:
            raise ValueError(f"Duplicate stem {path.stem!r} in {directory}")
        files[path.stem] = path
    return files


def paired_paths(images, masks):
    """Match flat directories by filename stem, rejecting missing or duplicate pairs."""
    image_files = _index_files(images, IMAGE_EXTENSIONS)
    mask_files = _index_files(masks, MASK_EXTENSIONS)
    if not image_files:
        raise ValueError(f"No supported image files found in {images}")
    missing_masks = sorted(image_files.keys() - mask_files.keys())
    missing_images = sorted(mask_files.keys() - image_files.keys())
    if missing_masks or missing_images:
        raise ValueError(
            f"Image and mask stems must match. Missing masks: {missing_masks[:5]}. "
            f"Missing images: {missing_images[:5]}."
        )
    return [(image, mask_files[stem]) for stem, image in image_files.items()]


def read_image(path):
    with Image.open(path) as image:
        return np.array(image.convert("RGB"))


def read_pair(image_path, mask_path, num_classes, ignore_index):
    image = read_image(image_path)
    with Image.open(mask_path) as file:
        mask = np.asarray(file)
        if mask.ndim != 2 or mask.dtype.kind not in ("b", "u", "i"):
            raise ValueError(f"Mask must contain integer class IDs: {mask_path}")
        mask = mask.astype(np.int64)
    if mask.shape != image.shape[:2]:
        raise ValueError(f"Image and mask sizes differ: {image_path} and {mask_path}")
    invalid = (mask != ignore_index) & ((mask < 0) | (mask >= num_classes))
    if invalid.any():
        ids = np.unique(mask[invalid])[:10].tolist()
        raise ValueError(f"Invalid class IDs {ids} in {mask_path}")
    return image, mask


def image_tensor(image):
    normalized = (image.astype(np.float32) / 255.0 - MEAN) / STD
    return torch.from_numpy(normalized).permute(2, 0, 1)


class PairedSegmentationDataset(Dataset):
    """Random crops and flips for the dataset-agnostic trainer."""

    def __init__(self, images, masks, num_classes, ignore_index, crop_size):
        self.pairs = paired_paths(images, masks)
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.crop_size = crop_size

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        image_path, mask_path = self.pairs[index]
        image, mask = read_pair(image_path, mask_path, self.num_classes, self.ignore_index)
        size = self.crop_size
        height, width = mask.shape
        top = torch.randint(max(1, height - size + 1), ()).item()
        left = torch.randint(max(1, width - size + 1), ()).item()
        image = image[top:top + size, left:left + size]
        mask = mask[top:top + size, left:left + size]

        pad_h, pad_w = size - mask.shape[0], size - mask.shape[1]
        if pad_h or pad_w:
            image = np.pad(image, ((0, pad_h), (0, pad_w), (0, 0)))
            mask = np.pad(mask, ((0, pad_h), (0, pad_w)), constant_values=self.ignore_index)

        if torch.rand(()) < 0.5:
            image, mask = image[:, ::-1], mask[:, ::-1]
        if torch.rand(()) < 0.5:
            image, mask = image[::-1], mask[::-1]
        return image_tensor(image), torch.from_numpy(np.ascontiguousarray(mask))
