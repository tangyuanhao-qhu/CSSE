"""Plot the bundled aggregate metrics for the fixed-three-response CSSE model."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


DATA = Path(__file__).resolve().parent / "data"
RESPONSE_LABELS = {
    "Rw": r"$R_w$",
    "Rc": r"$R_c$",
    "Rm": r"$R_m$",
    "Rw+Rc": r"$R_w + R_c$",
    "Rw+Rm": r"$R_w + R_m$",
    "Rc+Rm": r"$R_c + R_m$",
    "Rw+Rc+Rm": r"$R_w + R_c + R_m$",
}


def read_csv(name):
    with (DATA / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def response_subsets():
    rows = read_csv("response_subsets.csv")
    datasets = ("Potsdam", "Grass", "Cloud")
    fig, axes = plt.subplots(1, len(datasets), sharey=True, figsize=(10, 3.4),
                             constrained_layout=True)
    codes = list(RESPONSE_LABELS)
    for ax, dataset in zip(axes, datasets):
        values = {row["responses"]: float(row["mf1_pct"])
                  for row in rows if row["dataset"] == dataset}
        full = values[codes[-1]]
        loss = [full - values[code] for code in codes]
        ax.scatter(loss[:-1], codes[:-1], color="#0072b2")
        ax.scatter(loss[-1], codes[-1], color="#d55e00")
        ax.set_title(dataset)
        ax.axvline(0, color="0.65", linewidth=0.8)
        ax.margins(x=0.12)
        ax.grid(axis="x", alpha=0.2)
    axes[0].set_yticks(range(len(codes)), list(RESPONSE_LABELS.values()))
    axes[0].invert_yaxis()
    fig.supxlabel("mF1 drop relative to all three responses (percentage points)")
    return fig


def rank_ablation():
    rows = read_csv("lora_rank.csv")
    parameters = [float(row["trainable_parameters"]) / 1e6 for row in rows]
    scores = [float(row["miou_pct"]) for row in rows]
    fig, ax = plt.subplots(figsize=(5.5, 3.5), constrained_layout=True)
    ax.plot(parameters, scores, "o-", color="#0072b2")
    for x, y, row in zip(parameters, scores, rows):
        ax.annotate(f"Rank {row['rank']}", (x, y), xytext=(0, 8),
                    textcoords="offset points", ha="center")
    ax.margins(x=0.14, y=0.2)
    ax.set(xlabel="Trainable parameters (millions)", ylabel="mIoU (%)",
           title="LoRA rank on Vaihingen")
    ax.grid(alpha=0.2)
    return fig


def calibration_controls():
    rows = read_csv("vaihingen_per_class_iou.csv")
    fig, ax = plt.subplots(figsize=(6.5, 3.8), constrained_layout=True)
    y = list(range(len(rows)))
    for comparison, name, color, marker, offset in [
        ("ordinary_class_iou_pct", "Ordinary filters", "#0072b2", "o", -0.12),
        ("responses_shared_iou_pct", "Shared calibration", "#d55e00", "s", 0.12),
    ]:
        difference = [float(row["csse_iou_pct"]) - float(row[comparison]) for row in rows]
        ax.scatter(difference, [index + offset for index in y], label=name, color=color,
                   marker=marker)
    ax.axvline(0, color="0.6", linewidth=0.9)
    ax.set_yticks(y, [row["class"] for row in rows])
    ax.invert_yaxis()
    ax.set_xlabel("CSSE IoU minus control IoU (percentage points)")
    ax.set_title("Vaihingen independently trained controls")
    ax.legend(frameon=False)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for plot in (response_subsets, rank_ablation, calibration_controls):
        figure = plot()
        figure.savefig(args.output_dir / f"{plot.__name__}.png", dpi=180)
        plt.close(figure)


if __name__ == "__main__":
    main()
