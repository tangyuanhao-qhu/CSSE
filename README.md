# CSSE: Class-Selective Structural Reasoning

Official-style release layout for the CSSE remote-sensing segmentation model.
The repository organization follows the practical conventions used by the
public D2LS implementation, while the model and experiments here are CSSE
code.

## Supported datasets

| Dataset | Classes | Input crop | Main metric | Config |
|---|---:|---:|---|---|
| LoveDA | 7 | 512 | mIoU | `configs/loveda.json` |
| Potsdam | 6 | 768 | mF1 over first 5 classes | `configs/potsdam.json` |
| Vaihingen | 6 | 768 | mF1 over first 5 classes | `configs/vaihingen.json` |
| Grass | 5 | 256 | mF1 | `configs/grass.json` |
| Cloud | 4 | 512 | mF1 | `configs/cloud.json` |

The dataset directory contracts and label definitions are documented in
[`docs/DATASETS.md`](docs/DATASETS.md). The five dataset configs are separate
on purpose: LoveDA has seven labels, ISPRS has six labels with `Clutter`
excluded from the headline mF1, and Grass uses `top_k=4` while the other four
CSSE settings use `top_k=3`.

This directory is the minimal release of the current CSSE main model. It keeps
the actual inference path used by the main SAM-H checkpoint and removes the
legacy routing, prior, DINO, Qwen, and experiment-grid branches.

## Model path

1. A frozen SAM ViT-H image encoder with attention LoRA produces four projected
   intermediate features.
2. Their fused feature is processed by six shared responses: Boundary,
   Directional, Regional, Texture, Small, and Gradient.
3. A learnable class-slot matrix selects `top_k=3` operators for every class.
4. One shared refinement and a class gate form a residual class feature. The
   context basis is always added and is not part of the Top-k competition.
5. The deepest projected feature conditions a dynamic class dictionary.
6. Two PixelShuffle-2 stages produce pixel embeddings, which are matched to
   the diagonal class prototypes.

The model returns logits with shape `[batch, num_classes, height, width]`.

## Installation

```bash
cd csse_release
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The repository can be installed in editable mode:

```bash
pip install -e .
```

The released code does not contain any absolute path from the original
development machine. For training from the official SAM initialization, pass
the SAM checkpoint explicitly. For inference from a complete CSSE checkpoint,
the checkpoint already contains the SAM encoder weights and `--sam-checkpoint`
is unnecessary.

## Inference

```bash
python tools/infer_image.py \
  --image /path/to/image.png \
  --checkpoint /path/to/best.pth \
  --config configs/csse_sam_h_vaihingen.json \
  --output prediction.png \
  --device cuda
```

The example configuration matches the current main ISPRS model:
SAM-H, LoRA rank 8, LoRA alpha 16, Top-3 class-selective operators, dynamic
prototypes, and an always-on context basis.

## Dataset evaluation

The same entry point evaluates all five configured datasets:

```bash
python test.py --dataset potsdam \
  --root /path/to/potsdam \
  --checkpoint /path/to/best.pth \
  --tta d4 \
  --output-json results/potsdam.json
```

Use `--dataset loveda --domain Urban` or `--domain Rural` for a single LoveDA
domain. The public configs define the class order, ignore label, crop size and
expected directory layout. Run `python tools/check_dataset.py --help` before
training to catch path or split mistakes.

## Repository layout

```text
csse_release/
  csse/                 # SAM-H adapter, structural bank, CSSE forward path
  configs/              # five dataset configs and cross-domain tasks
  docs/                 # data preparation and label conventions
  tools/                # dataset checker and single-image inference
  train.py              # generic reference trainer
  test.py               # unified five-dataset evaluator
```

## Loading the model from Python

```python
from csse import build_csse, load_checkpoint

model = build_csse(
    num_classes=6,
    embedding_dim=256,
    proto_dim=128,
    top_k=3,
    lora_rank=8,
    lora_alpha=16,
    lora_dropout=0.05,
    pretrained=False,
)
cfg = load_checkpoint(model, "best.pth")
```

## Minimal training

For a quick independent smoke run, arrange data as `images/` and `masks/`
under one directory and run:

```bash
python train.py \
  --data-root /path/to/dataset \
  --config configs/csse_sam_h_vaihingen.json \
  --sam-checkpoint /path/to/sam_vit_h_4b8939.pth \
  --output checkpoints/csse.pth
```

The generic trainer uses cross-entropy and simple flips/crops. It is provided
as a clean reference entry point; the original benchmark-specific loaders and
metrics are intentionally kept outside this release directory.

## Publish to GitHub

This directory is already initialized as a local Git repository on branch
`main`, with release files staged and dataset/weight artifacts excluded. After
creating an empty GitHub repository, set your author identity and push it with:

```bash
git config user.name "Your Name"
git config user.email "you@example.com"
git commit -m "Initial CSSE release"
git remote add origin https://github.com/<account>/<repository>.git
git push -u origin main
```

## Checkpoint note

The release loader accepts the original training checkpoint format with a
`model` state-dict entry. It uses non-strict loading because the development
checkpoint contains a few ablation-only buffers that are intentionally absent
from this minimal package. Missing or unexpected keys are printed so that a
release checkpoint can be audited instead of silently accepted.

## Reproducibility

The original dataset loaders and evaluation scripts remain in the parent
repository because their licensing and dataset-layout assumptions differ. This
directory is the clean model core and inference entry point; dataset adapters
can be added separately without changing the model.
