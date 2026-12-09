"""Export validation comparisons and epoch curves from existing MovieLens runs."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
COLORS = ["#52728a", "#bf651e", "#007a71", "#3b63af", "#924881"]
METRICS = {"ndcg@20": "NDCG@20", "recall@20": "Recall@20 (%)", "coverage@20": "Độ phủ@20 (%)"}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def benchmark_runs():
    outputs = ROOT / "outputs"
    groups = [(label, outputs / folder) for label, folder in [
        ("Most Popular", "popularity_run_001"), ("MF-BPR", "mf_run_001"), ("EASE", "ease_run_001")
    ]]
    comparison = read_json(outputs / "lightgcn_depth/validation_comparison.json")
    for row in comparison["runs"]:
        groups.append((f"LightGCN · {row['layers']} tầng", ROOT / row["run"]))
    return groups


def load_runs(groups):
    records, curves = [], {}
    population = None
    for label, run in groups:
        report = read_json(run / "validation_metrics.json")
        key = (report["split"], report["candidate_policy"], report["counts"])
        if key[0] != "val" or (population is not None and key != population):
            raise ValueError(f"Incompatible validation protocol or population in {run}")
        population = key
        records.append({"model": label, **{metric: report["metrics"][metric] for metric in METRICS}})
        log = run / "train_log.csv"
        if log.exists():
            history = pd.read_csv(log)
            if history["loss"].notna().any():
                curves.setdefault(label, []).append((report["seed"], report["best_epoch"], history))
        print(f"Read: {run}")
    return pd.DataFrame(records), curves, population[2]


def save_comparison(records, counts, folder):
    groups = records.groupby("model", sort=False)
    averages = groups[list(METRICS)].mean()
    labels = [f"{label}  (n={size})" for label, size in groups.size().items()]
    figure, panels = plt.subplots(1, 3, figsize=(13, max(4.5, 1.9 + 0.55 * len(labels))))
    for index, ((metric, title), ax) in enumerate(zip(METRICS.items(), panels)):
        scale = 1 if metric == "ndcg@20" else 100
        values = averages[metric].to_numpy() * scale
        y = np.arange(len(labels))
        bars = ax.barh(y, values, height=0.54, color=[COLORS[i % len(COLORS)] for i in y])
        ax.bar_label(bars, fmt="%.4f" if scale == 1 else "%.2f", padding=4, fontsize=9)
        ax.set(yticks=y, yticklabels=labels if index == 0 else [], title=title, xlim=(0, max(values.max()*1.29, 0.01)))
        ax.invert_yaxis()
        ax.grid(axis="x", alpha=0.18)
    figure.suptitle("So sánh mô hình trên tập validation", fontsize=17, fontweight="bold")
    figure.text(0.02, 0.035, f"{counts['evaluated_users']} người dùng · {counts['catalog_size']} phim ứng viên.  "
                "n = số lượt chạy. Mỗi thanh là trung bình của các lượt đã chọn.", fontsize=10)
    figure.tight_layout(rect=(0.01, 0.09, 1, 0.93))
    figure.savefig(folder / "validation_comparison.png", dpi=180)
    plt.close(figure)


def save_curves(curves, folder):
    if not curves:
        return
    fig, axes = plt.subplots(2, len(curves), squeeze=False, figsize=(max(6, 4.5*len(curves)), 6.7), sharey="row")
    for col, (label, runs) in enumerate(curves.items()):
        axes[0, col].set_title(label)
        for i, (seed, best_epoch, history) in enumerate(runs):
            color = COLORS[i % len(COLORS)]
            for row, field in enumerate(("loss", "ndcg@20")):
                ax = axes[row, col]
                observed = history.dropna(subset=[field])
                ax.plot(observed.epoch, observed[field], color=color, lw=1.8, label=f"Seed {seed}")
                ax.grid(alpha=0.2)
            best = history.loc[history.epoch == best_epoch]
            axes[1, col].scatter(best.epoch, best["ndcg@20"], color=color, s=42, edgecolors="white", zorder=3)
        axes[0, col].legend(frameon=False, fontsize=9)
        axes[1, col].set_xlabel("Epoch")
    axes[0, 0].set_ylabel("BPR loss trên train")
    axes[1, 0].set_ylabel("NDCG@20 trên validation")
    fig.suptitle("Diễn biến huấn luyện theo epoch", fontsize=17, fontweight="bold")
    fig.text(0.02, 0.025, "Chấm tròn đánh dấu checkpoint có NDCG@20 cao nhất của từng lượt chạy.", fontsize=10)
    fig.tight_layout(rect=(0.01, 0.07, 1, 0.94))
    fig.savefig(folder / "training_curves.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs="+", type=Path, help="Plot selected completed run directories individually")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/figures")
    args = parser.parse_args()
    groups = [(p.name, p) for p in args.runs] if args.runs else benchmark_runs()
    records, curves, counts = load_runs(groups)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    save_comparison(records, counts, args.output_dir)
    save_curves(curves, args.output_dir)
    print(f"Saved figures to {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
