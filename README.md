# CSSE

Class-Conditioned Feature Refinement for Remote Sensing Segmentation

CSSE starts with a fused encoder feature map and constructs three shared spatial responses. A class-specific channel gate controls the contribution of those responses to each class feature. The segmentation head compares each refined feature with its image-adaptive class prototype.

- `Rw` computes a wide-field residual.
- `Rc` computes a difference across scales.
- `Rm` combines two differences between adjacent scales.

The fixed mixture uses near-uniform weights. The SAM-H configuration uses LoRA rank 32 and alpha 64 by default. The Cloud main result uses ConvNeXt-B, and the Cloud response-subset run uses SAM-H.

## Install

Use Python 3.9 or newer and select the [PyTorch build](https://pytorch.org/get-started/locally/) for your accelerator. Then install from the repository root.

```bash
python -m pip install -e .
```

Install the plotting dependencies with `python -m pip install -e ".[analysis]"`.

## Prepare data

Supply prepared 8-bit, three-channel imagery and spatially aligned masks. The CLI pairs files by stem, such as `tile_01.tif` and `tile_01.png`. Masks store zero-based integer IDs in a single channel or indexed PNG. Color-rendered masks require conversion to IDs before evaluation.

```text
data/
  train/images/
  train/masks/
  val/images/
  val/masks/
```

[Dataset configurations](configs/) define the class order, ignore ID, crop size, and training settings. The archived Vaihingen runs use native IR–R–G patches in that channel order. Potsdam and Vaihingen report means over the first five classes, excluding Clutter. For raw LoveDA labels, map IDs 1–7 to 0–6 and map ID 0 (unlabeled) to 7. LoveDA's hidden test score comes from the [official benchmark](https://github.com/Junjue-Wang/LoveDA).

## Train and evaluate

```bash
python -m csse.cli train --config configs/vaihingen.json \
  --train-images data/train/images --train-masks data/train/masks \
  --val-images data/val/images --val-masks data/val/masks \
  --output outputs/vaihingen_csse.pth

python -m csse.cli eval --checkpoint outputs/vaihingen_csse.pth \
  --images data/val/images --masks data/val/masks \
  --output-json outputs/vaihingen_metrics.json

python -m csse.cli predict --checkpoint outputs/vaihingen_csse.pth \
  --image data/val/images/tile_01.tif --output outputs/tile_01.png
```

Training downloads encoder initialization through timm or TorchVision. For SAM-H, you can supply the official [SAM ViT-H weights](https://github.com/facebookresearch/segment-anything#model-checkpoints) with `--sam-checkpoint`. Evaluation and prediction use the trained checkpoint without downloading an encoder. Use `--device cpu` or `--device cuda` to choose a device and `--amp` for CUDA mixed-precision training.

The portable trainer uses paired folders, random crops and flips, label-smoothed cross-entropy plus soft Dice, and AdamW with a cosine schedule. Evaluation uses single-scale tiles. The archived benchmark runs use dataset-specific preparation, augmentation, split and evaluation settings. The scores below refer to those archived runs.

To retain a subset at inference, pass the response names, for example `--responses Rw Rc`. The mixture weights are renormalized over the retained responses. To convert a local matching checkpoint from the original fixed-three experiments, run

```bash
python tools/convert_checkpoint.py checkpoints/original_best.pth outputs/csse.pth
```

The converter validates the decoder settings and exports the active model tensors and public configuration fields. Use it with trusted local experiment files. The prediction command writes a PNG containing raw category IDs.

## Results and visualization

| Dataset | Encoder | mIoU (%) | mF1 (%) |
| --- | --- | ---: | ---: |
| LoveDA | SAM-H | 56.32 | — |
| Potsdam | SAM-H | 88.17 | 93.60 |
| Vaihingen | SAM-H | 86.61 | 92.68 |
| Grass | SAM-H | 53.40 | 67.83 |
| Cloud | ConvNeXt-B | 82.97 | 90.22 |

LoveDA reports the official hidden-test mIoU. The historical Potsdam, Vaihingen, and Cloud runs selected checkpoints on their local test splits. Grass reports the monitored validation split.

The analysis includes cross-domain results for Potsdam→Vaihingen, Vaihingen→Potsdam, and LoveDA Urban→Rural. It also includes scripts for plotting the response-subset, LoRA-rank, and Vaihingen controls, and for comparing segmentation masks from local images. [Analysis guide](analysis/README.md)

![Per-class IoU differences between CSSE and the ordinary filtering and shared calibration controls on Vaihingen.](analysis/figures/calibration_controls.png)

```bash
python analysis/plot_results.py --output-dir outputs/analysis
```

## License

The CSSE source code is released under the MIT License. [License](LICENSE)
