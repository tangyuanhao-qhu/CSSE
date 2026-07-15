# Dataset Preparation

The repository follows the compact processed layouts used by the D2LS release,
but keeps CSSE-specific label metadata in `configs/`. D2LS documents the
original downloads and patch-splitting commands in its public README:
<https://github.com/XavierJiezou/D2LS>.

## LoveDA

```text
LoveDA/
  Train/Urban/{images_png,masks_png_convert}/
  Train/Rural/{images_png,masks_png_convert}/
  Val/Urban/{images_png,masks_png_convert}/
  Val/Rural/{images_png,masks_png_convert}/
  Test/Urban/images_png/
  Test/Rural/images_png/
```

LoveDA has seven classes and uses `ignore_index=7`. For Urban-to-Rural transfer,
train on `Train/Urban` and evaluate on `Val/Rural` or the official Rural test
submission split without using target labels for optimization.

## Potsdam and Vaihingen

```text
ISPRS_ROOT/
  train/images_1024/*.tif
  train/masks_1024/*.png
  test/images_1024/*.tif
  test/masks_1024/*.png
```

Both datasets use the six-class index order in their JSON files. The headline
ISPRS mF1 omits `Clutter`, while the model still predicts all six classes.
Potsdam images are RGB; native Vaihingen images are IRRG. Keep this distinction
explicit when preparing cross-domain experiments.

## Grass and Cloud

```text
DATASET_ROOT/
  img_dir/train/*.tif
  img_dir/val/*.tif
  ann_dir/train/*.png
  ann_dir/val/*.png
```

Cloud may additionally contain `img_dir/test` and `ann_dir/test`. Grass has five
ordinal categories and uses 256-pixel crops; Cloud has four categories and uses
512-pixel crops.

## Validation

```bash
python tools/check_dataset.py --dataset potsdam --root /path/to/potsdam
python tools/check_dataset.py --dataset vaihingen --root /path/to/vaihingen
python tools/check_dataset.py --dataset loveda --root /path/to/LoveDA
python tools/check_dataset.py --dataset grass --root /path/to/grass
python tools/check_dataset.py --dataset cloud --root /path/to/cloud
```

The checker only validates directories. It does not download data or silently
rewrite labels.
