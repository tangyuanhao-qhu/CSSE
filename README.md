<div align="center">

# CSSE

**Class-Conditioned Feature Refinement for Remote Sensing Segmentation**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

[Installation](#installation) · [Prepare Data](#prepare-data) · [Training](#training) · [Evaluation](#evaluation) · [Inference](#inference) · [Visualization](#visualization) · [Results](#results)

[![CSSE framework with three spatial responses, class-specific refinement, and image-adaptive prototype matching](assets/csse-framework.webp)](assets/csse-framework.webp)

</div>

CSSE refines features by class before matching pixels to image-adaptive class prototypes. It computes three shared spatial responses from the fused encoder feature, mixes them with fixed near-uniform weights, and calibrates the residual through class-specific channel gates. The three responses are a wide-field residual (`Rw`), a cross-scale difference (`Rc`), and a multi-scale difference (`Rm`). The framework depicts the input with a schematic thumbnail.

## Installation

Use Python 3.9 or newer and install the [PyTorch build](https://pytorch.org/get-started/locally/) for your accelerator.

```bash
git clone https://github.com/tangyuanhao-qhu/CSSE.git
cd CSSE
python -m pip install -e .
```

To install the plotting tools, run `python -m pip install -e ".[analysis]"`.

## Prepare Data

Prepare 8-bit, three-channel images and aligned single-channel or indexed masks containing integer class IDs. The CLI pairs files by stem, for example `tile_01.tif` and `tile_01.png`.

```text
data/
  train/images/
  train/masks/
  val/images/
  val/masks/
```

The dataset configurations specify class order, ignore IDs, crop size, and training settings. Use native IR–R–G channel order for Vaihingen to match the archived model. For raw LoveDA masks, map IDs 1–7 to 0–6 and map ID 0 (unlabeled) to 7. [Configurations](configs/) · [LoveDA dataset](https://github.com/Junjue-Wang/LoveDA)

## Training

The SAM-H configurations use attention LoRA with rank 32 and alpha 64. The main Cloud configuration uses ConvNeXt-B. Its SAM-H response-subset experiment has a separate configuration.

```bash
python -m csse.cli train \
  --config configs/vaihingen.json \
  --train-images data/train/images --train-masks data/train/masks \
  --val-images data/val/images --val-masks data/val/masks \
  --output outputs/vaihingen_csse.pth
```

Training initializes the encoder through timm or TorchVision. To initialize SAM-H from an official local checkpoint, pass `--sam-checkpoint` with its path. Pass `--device cpu` or `--device cuda` to choose a device, and `--amp` for CUDA mixed precision. [Official SAM weights](https://github.com/facebookresearch/segment-anything#model-checkpoints)

## Evaluation

```bash
python -m csse.cli eval \
  --checkpoint outputs/vaihingen_csse.pth \
  --images data/val/images --masks data/val/masks \
  --output-json outputs/vaihingen_metrics.json
```

Evaluation uses single-scale tiles. ISPRS class means exclude Clutter. Use `--responses Rw Rc` to evaluate a subset of responses with the remaining mixture weights renormalized.

## Inference

```bash
python -m csse.cli predict \
  --checkpoint outputs/vaihingen_csse.pth \
  --image data/val/images/tile_01.tif \
  --output outputs/tile_01.png
```

The output PNG contains raw class IDs. Evaluation and inference load the encoder from the trained checkpoint. To convert a trusted local checkpoint from the original fixed-three experiments, run

```bash
python tools/convert_checkpoint.py checkpoints/original_best.pth outputs/csse.pth
```

## Visualization

### Segmentation Comparisons

[![Potsdam predictions by CSSE and D2LS for a paved strip, and by CSSE and SFA-Net for adjacent cars and roofs](assets/potsdam-comparison.webp)](assets/potsdam-comparison.webp)

On Potsdam, CSSE preserves a narrow paved strip that D2LS labels as building and resolves two cars and adjacent roof edges in the SFA-Net comparison.

[![Grass validation image, ground truth, and predictions by CSSE and UNetFormer with an enlarged boundary](assets/grass-comparison.webp)](assets/grass-comparison.webp)

On Grass, the CSSE high-cover boundary follows the label more closely in the boxed region. The boxes mark the same region in each comparison.

[![LoveDA Urban test image and segmentation predictions by CSSE, D2LS, and UNetFormer](assets/loveda-comparison.webp)](assets/loveda-comparison.webp)

[![Vaihingen predictions by CSSE and D2LS with an enlarged building edge](assets/vaihingen-comparison.webp)](assets/vaihingen-comparison.webp)

[![Cloud test image, ground truth, and predictions by ConvNeXt-B CSSE and SFA-Net](assets/cloud-comparison.webp)](assets/cloud-comparison.webp)

The additional examples use the LoveDA hidden Test, the Vaihingen local test split, and the Cloud test split. The LoveDA panel shows predictions on a test image, for which ground truth is held by the benchmark. The Cloud CSSE panel uses ConvNeXt-B with single-scale inference. Baseline predictions in both figures come from local reproductions.

### Response Construction and Class Calibration

[![Vaihingen visual ablation and full-test per-class IoU changes versus ordinary filtering and shared calibration](assets/vaihingen-visual-ablation.webp)](assets/vaihingen-visual-ablation.webp)

The independently trained Vaihingen controls keep the prototype readout fixed. In the boxed region, full CSSE recovers low vegetation that both controls label as tree. Across the test split, low-vegetation IoU rises by 1.32 percentage points versus ordinary filters and 1.48 points versus shared calibration.

Regenerate the aggregate plots with the bundled CSVs. Use the local mask comparison script to make side-by-side panels from your own data. [Analysis guide](analysis/README.md)

```bash
python analysis/plot_results.py --output-dir outputs/analysis
```

## Results

| Dataset | Encoder | mIoU (%) | mF1 (%) |
| --- | --- | ---: | ---: |
| LoveDA | SAM-H | 56.32 | — |
| Potsdam | SAM-H | 88.17 | 93.60 |
| Vaihingen | SAM-H | 86.61 | 92.68 |
| Grass | SAM-H | 53.40 | 67.83 |
| Cloud | ConvNeXt-B | 82.97 | 90.22 |

LoveDA reports the official hidden-test mIoU. The archived Potsdam, Vaihingen, and Cloud runs selected checkpoints on their reported local test splits. Grass reports the monitored validation split. The public CLI uses paired folders, random crops and flips, and single-scale evaluation. The archived benchmark runs use dataset-specific preparation, augmentation, and evaluation settings.

The cross-domain table includes Potsdam→Vaihingen, Vaihingen→Potsdam, and LoveDA Urban→Rural. [Cross-domain results](analysis/data/cross_domain.csv) · [Full analysis](analysis/README.md)

## License

The CSSE source code is released under the MIT License. [MIT license](LICENSE)

### Figure Credits

The Potsdam and Vaihingen panels show model predictions on the ISPRS 2D Semantic Labeling Benchmark. Potsdam imagery was provided by BSF Swissphoto. The Vaihingen data set was provided by the German Society for Photogrammetry, Remote Sensing and Geoinformation (DGPF). [ISPRS benchmark](https://doi.org/10.5194/isprsannals-I-3-293-2012) · [Benchmark terms](https://www2.isprs.org/media/komfssn5/complexscenes_revision_v4.pdf)

The LoveDA panel adapts imagery from RSIDEA, Wuhan University, under CC BY-NC-SA 4.0. Underlying Google Earth imagery is subject to the Geo usage terms. [LoveDA dataset](https://github.com/Junjue-Wang/LoveDA) · [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) · [Google Geo guidelines](https://about.google/brand-resource-center/products-and-services/geo-guidelines/)

The Grass and Cloud panels use resized and annotated imagery and labels from the KTDA dataset release under CC BY-NC 4.0. Cloud source imagery is from the USGS Landsat 8 cloud validation dataset. [KTDA datasets](https://huggingface.co/datasets/XavierJiezou/ktda-datasets) · [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) · [Cloud validation dataset](https://doi.org/10.1016/j.rse.2017.03.026)
