# Visualization and analysis

Run the commands from the repository root after installing the package with its analysis dependencies.

```bash
python -m pip install -e ".[analysis]"
```

## Plot the aggregate evaluations

```bash
python analysis/plot_results.py --output-dir outputs/analysis
```

The script plots response-subset performance, the relationship between LoRA rank and trainable parameters, and the per-class IoU differences for the Vaihingen controls. Each response-subset panel uses its own horizontal scale.

| Data | Evaluation |
|---|---|
| [Main results](data/main_results.csv) | The fixed-three model uses SAM-H for LoveDA, Potsdam, Vaihingen, and Grass, and ConvNeXt-B for Cloud. LoveDA mIoU comes from the official hidden test. Potsdam, Vaihingen, and Cloud use local test selection, and Grass uses the monitored validation split. |
| [Cross-domain results](data/cross_domain.csv) | Local baseline runs and CSSE on Potsdam→Vaihingen, Vaihingen→Potsdam, and LoveDA Urban→Rural. |
| [Response subsets](data/response_subsets.csv) | Seven subsets of the three fixed responses on Potsdam, Grass, and Cloud. Each dataset uses one SAM-H rank-32 checkpoint. Single-scale inference masks the omitted responses and renormalizes the remaining weights. |
| [LoRA rank](data/lora_rank.csv) | Independent fixed-three SAM-H runs on Vaihingen at ranks 4, 8, 16, and 32, with scale-to-rank ratio 2 and seed 42. These runs use local test selection. |
| [Vaihingen controls](data/vaihingen_controls.csv) and [class IoU](data/vaihingen_per_class_iou.csv) | Independent training with a tile-held-out validation split and seed 42. The comparison crosses ordinary multiscale filtering and the three responses with shared and class-conditional calibration. The aggregate mIoU and mF1 omit Clutter. |

The CSVs contain aggregate scores and parameter counts from completed evaluations. Percentage columns use a 0–100 scale. The full response set improves mF1 by 0.01, 0.06, and 0.71 percentage points over the strongest pair on Potsdam, Grass, and Cloud, respectively. The independently trained Vaihingen controls use a different training and checkpoint-selection split from the main Vaihingen and rank runs.

Urban→Rural uses 1,833 Urban Train+Val images for training and 992 Rural Val images for evaluation. D2LS selects the checkpoint on Rural Val. SFA-Net and both SAM-H decoders select on Urban Val, which is also part of training. SFA-Net uses channel augmentation on the ISPRS transfers. Both SAM-H decoders use rank 32, dynamic prototypes, and channel augmentation with shuffle and dropout probabilities of 0.5 and 0.3. Their comparison also changes prototype averaging and readout.

## Compare masks from local images

Pass your own aligned image and class-index masks. The optional ground-truth mask uses the same label format as the predictions. Use the dataset configuration to supply the class order and ignore index.

```bash
python analysis/compare_masks.py \
  --config configs/vaihingen.json \
  --image data/example/image.tif \
  --label data/example/label.png \
  --pred "Ordinary filters" outputs/ordinary_filters.png \
  --pred CSSE outputs/csse.png \
  --output outputs/analysis/comparison.png
```

Use a single-channel integer label map or an indexed PNG with zero-based class IDs. Use the original categorical predictions as inputs. To focus on a shared region, add `--crop X0 Y0 X1 Y1` in pixel coordinates with exclusive right and lower bounds.
