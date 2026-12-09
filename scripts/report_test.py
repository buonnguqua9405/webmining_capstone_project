"""Evaluate the preselected MovieLens checkpoints and plot the held-out test results."""
import json
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "outputs"


def main():
    runs = [
        ("Most Popular", OUTPUT / "popularity_run_001", None),
        ("MF-BPR", OUTPUT / "mf_run_001", 42),
        ("EASE", OUTPUT / "ease_run_001", None),
    ]
    depth_report = json.loads((OUTPUT / "lightgcn_depth/validation_comparison.json").read_text(encoding="utf-8"))
    paired = sorted(depth_report["runs"], key=lambda row: (row["layers"], row["seed"]))
    if [(row["layers"], row["seed"]) for row in paired] != [
        (layers, seed) for layers in (1, 2) for seed in (42, 43, 44)
    ]:
        raise ValueError("Expected both LightGCN depths for seeds 42, 43 and 44")
    runs.extend((f"LightGCN {row['layers']} tầng", ROOT / row["run"], row["seed"]) for row in paired)
    rows = []
    counts = None
    for model, run, seed in runs:
        command = ["scripts/run_ease.py", "evaluate"] if model == "EASE" else ["scripts/evaluate.py"]
        result = subprocess.check_output([sys.executable, *command, "--run-dir", str(run), "--split", "test"], cwd=ROOT)
        report = json.loads(result)
        if report["split"] != "test" or report["candidate_policy"] != "train_positive_items":
            raise ValueError(f"Unexpected protocol in {run}")
        if counts is not None and counts != report["counts"]:
            raise ValueError(f"Test populations differ in {run}")
        counts = report["counts"]
        (run / "test_metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        rows.append({"model": model, "run": run.relative_to(ROOT).as_posix(), "seed": seed,
                     "epoch": report.get("best_epoch"), **report["metrics"]})
        print(f"Evaluated {run.name}", flush=True)

    out = OUTPUT / "figures"
    out.mkdir(exist_ok=True)
    table = pd.DataFrame(rows)
    table.to_csv(out / "test_metrics_by_run.csv", index=False)
    groups = table.groupby("model", sort=False)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for ax, key, scale, title in zip(axes, ("ndcg@20", "recall@20"), (1, 100), ("NDCG@20", "Recall@20 (%)")):
        summary = groups[key].agg(["mean", "std"]) * scale
        colors = ["#52728a", "#bf651e", "#007a71", "#3b63af", "#924881"]
        bars = ax.barh(summary.index, summary["mean"], color=colors, height=0.55)
        for bar, (_, row) in zip(bars, summary.iterrows()):
            x = row["mean"]
            y = bar.get_y() + bar.get_height() / 2
            value = f"{x:.4f}" if scale == 1 else f"{x:.2f}"
            if pd.notna(row["std"]):
                sd = row["std"]
                ax.errorbar(x, y, xerr=sd, color="#172634", capsize=4)
                value += f" ± {sd:.4f}" if scale == 1 else f" ± {sd:.2f}"
                x += sd
            ax.annotate(value, (x, y), xytext=(6, 0), textcoords="offset points", va="center", fontsize=9)
        ax.set_xlim(0, (summary["mean"] + summary["std"].fillna(0)).max() * 1.48)
        ax.invert_yaxis()
        ax.set_title(title)
        ax.grid(axis="x", alpha=0.18)
        ax.set_axisbelow(True)
    fig.suptitle("Chất lượng gợi ý Top-20 trên tập test MovieLens 1M", fontsize=16, fontweight="bold")
    fig.text(0.055, 0.045, f"{counts['evaluated_users']:,} người dùng warm-start · {counts['catalog_size']:,} phim ứng viên.  "
             "LightGCN: trung bình ± độ lệch chuẩn qua 3 seed.", fontsize=10)
    fig.tight_layout(rect=(0.01, 0.1, 0.99, 0.93))
    fig.savefig(out / "test_comparison.png", dpi=180)
    plt.close(fig)
    print(f"Saved {out / 'test_comparison.png'}")
    print(counts)


if __name__ == "__main__":
    main()
