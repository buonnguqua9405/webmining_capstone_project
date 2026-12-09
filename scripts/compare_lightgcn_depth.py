"""Run paired one- and two-layer LightGCN experiments on validation."""

import argparse
import copy
import json
import signal
from pathlib import Path
from statistics import mean, stdev

import torch
import yaml

from movie_recommender.training.baselines import load_dataset, train_model


BASE = Path("configs/lightgcn.yaml")
OUTPUT = Path("outputs/lightgcn_depth")
SEEDS = (42, 43, 44)


def matching_result(run, config, dataset_id):
    """Accept a completed run only when its config, best weights and report agree."""
    files = [run / name for name in ("config.yaml", "best_model.pt", "validation_metrics.json")]
    if not all(path.is_file() for path in files):
        return None
    saved = yaml.safe_load(files[0].read_text(encoding="utf-8"))
    if {**saved, "output_dir": ""} != {**config, "output_dir": ""}:
        return None
    checkpoint = torch.load(files[1], map_location="cpu", weights_only=True)
    report = json.loads(files[2].read_text(encoding="utf-8"))
    if (checkpoint["dataset_id"] == dataset_id and checkpoint["model"] == config["model"]
            and report["split"] == "val" and report["seed"] == config["seed"]
            and checkpoint["epoch"] == report["best_epoch"]):
        return report
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="Verify data and preview all six runs")
    args = parser.parse_args()
    base = yaml.safe_load(BASE.read_text(encoding="utf-8"))
    base["training"]["popularity_mix"] = 0.0
    _, _, dataset_id = load_dataset(base, "val")
    interrupted = False

    def stop_after_epoch(signum, frame):
        nonlocal interrupted
        interrupted = True
        print("Stop requested. The active trainer will save at the epoch boundary.", flush=True)

    signal.signal(signal.SIGINT, stop_after_epoch)
    rows = []
    for seed in SEEDS:
        for depth in (1, 2):
            if interrupted:
                return
            config = copy.deepcopy(base)
            config["seed"] = seed
            config["model"]["num_layers"] = depth
            run = OUTPUT / f"layers_{depth}_seed_{seed}"
            config["output_dir"] = run.as_posix()
            result = matching_result(run, config, dataset_id)
            if not result and not run.exists() and (depth, seed) == (2, 42):
                previous = Path("outputs/lightgcn_run_001")
                result = matching_result(previous, config, dataset_id)
                if result:
                    run = previous
            resume = result is None and (run / "last_checkpoint.pt").is_file()
            action = "reuse" if result else ("resume" if resume else "train")
            print(f"{action:6} | layers={depth} seed={seed} | {run}", flush=True)
            if not result and run.exists() and not resume:
                parser.exit(1, f"Incomplete or incompatible directory: {run}. Inspect it before retrying.\n")
            if args.dry_run:
                continue
            if not result:
                result = train_model(config, run, resume=resume, should_stop=lambda: interrupted)
                if "paused_epoch" in result:
                    print(f"Paused after epoch {result['paused_epoch']}. Run this same command to continue.")
                    return
            rows.append({"seed": seed, "layers": depth, "run": run.as_posix(),
                         "best_epoch": result["best_epoch"], **result["metrics"]})
    if args.dry_run:
        return
    summary = {}
    for depth in (1, 2):
        runs = [row for row in rows if row["layers"] == depth]
        summary[str(depth)] = {}
        for metric in ("ndcg@20", "recall@20", "coverage@20"):
            values = [row[metric] for row in runs]
            summary[str(depth)][metric] = {"mean": mean(values), "sample_sd": stdev(values)}
        ndcg = summary[str(depth)]["ndcg@20"]
        print(f"{depth} layer(s): validation NDCG@20 = {ndcg['mean']:.6f} (SD {ndcg['sample_sd']:.6f})")
    path = OUTPUT / "validation_comparison.json"
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps({"dataset_id": dataset_id, "split": "val", "runs": rows,
                                     "summary": summary}, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)
    print(path)


if __name__ == "__main__":
    main()
