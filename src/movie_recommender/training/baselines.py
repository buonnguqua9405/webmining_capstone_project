"""Fit and evaluate recommendation models on the chronological MovieLens split."""

import csv
import copy
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from filelock import FileLock, Timeout
from torch.nn.functional import softplus

from movie_recommender.data.preprocess import sha256
from movie_recommender.data.graph import load_train_graph
from movie_recommender.data.sampler import BPRSampler
from movie_recommender.evaluation.evaluator import evaluate, load_evaluation_data
from movie_recommender.models.matrix_factorization import MatrixFactorization
from movie_recommender.models.lightgcn import LightGCN
from movie_recommender.models.popularity import MostPopular


def load_dataset(config, split):
    directory = Path(config["data"]["processed_dir"])
    manifest_path = directory / "split_info.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for key in ("positive_threshold", "split_method", "split_ratios"):
        if config["data"][key] != manifest[key]:
            raise ValueError(f"Config data.{key} differs from the processed dataset")
    if config["evaluation"]["candidate_policy"] != "train_positive_items":
        raise ValueError("Supported candidate_policy: train_positive_items")
    files = ["train.csv", "val.csv", "user_mapping.json", "movie_mapping.json"]
    if split == "test":
        files.append("test.csv")
    for name in files:
        if sha256(directory / name) != manifest["artifact_sha256"][name]:
            raise ValueError(f"Processed artifact does not match split_info.json: {name}")
    return directory, manifest, sha256(manifest_path)


def build_model(settings, manifest, processed_dir=None):
    if settings["name"] == "most_popular":
        return MostPopular(manifest["n_items"])
    if settings["name"] == "mf_bpr":
        return MatrixFactorization(manifest["n_users"], manifest["n_items"], settings["embedding_dim"])
    if settings["name"] == "lightgcn":
        if processed_dir is None:
            raise ValueError("LightGCN requires a processed directory containing its train graph")
        return LightGCN(load_train_graph(processed_dir), n_users=manifest["n_users"], n_items=manifest["n_items"],
                        embedding_dim=settings["embedding_dim"], num_layers=settings["num_layers"])
    raise ValueError(f"Unsupported model: {settings['name']}")


@torch.inference_mode()
def evaluate_model(model, data, settings):
    device = next(iter(model.state_dict().values())).device
    model.eval()

    scoring_args = {"embeddings": model.compute_embeddings()} if isinstance(model, LightGCN) else {}

    def score_candidates(users, items):
        users = torch.as_tensor(users, device=device)
        items = torch.as_tensor(items, device=device)
        return model.score_candidates(users, items, **scoring_args).cpu().numpy()

    return evaluate(score_candidates, data, top_k=settings["top_k"], user_batch_size=settings["user_batch_size"])


def train_bpr_epoch(model, optimizer, sampler, rng, settings, device):
    model.train()
    total_loss = total_samples = 0
    for batch in sampler.batches(settings["batch_size"], rng, settings.get("negatives_per_positive", 1)):
        users, positive, negative = (torch.as_tensor(values, device=device) for values in batch)
        user_vectors = model.users(users)
        positive_vectors = model.items(positive)
        negative_vectors = model.items(negative)
        if isinstance(model, LightGCN):
            embeddings = model.compute_embeddings()
            positive_scores = model.score(users, positive, embeddings=embeddings)
            negative_scores = model.score(users, negative, embeddings=embeddings)
            difference = positive_scores - negative_scores
        else:
            difference = (user_vectors * (positive_vectors - negative_vectors)).sum(dim=1)
        regularization = sum(vectors.square().sum() for vectors in (user_vectors, positive_vectors, negative_vectors))
        loss = softplus(-difference).mean() + settings["l2_reg"] * regularization / len(users)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        total_loss += loss.detach() * len(users)
        total_samples += len(users)
    return total_loss.item() / total_samples


def save_weights(path, payload):
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def write_history(output_dir, rows, metric_keys):
    temporary = output_dir / "train_log.tmp"
    with temporary.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["epoch", "loss", *metric_keys])
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(output_dir / "train_log.csv")


def resume_config(config):
    # The epoch limit and the location of a copied run may change on resume.
    comparable = copy.deepcopy(config)
    comparable.pop("output_dir", None)
    comparable.get("training", {}).pop("epochs", None)
    return comparable


def train_model(config, output_dir, *, resume=False, should_stop=None):
    if resume and not (output_dir / "last_checkpoint.pt").is_file():
        raise ValueError("Missing last_checkpoint.pt. Older best_model.pt files contain no optimizer state.")
    if not resume:
        output_dir.mkdir(parents=True, exist_ok=False)
    try:
        with FileLock(output_dir / ".train.lock", timeout=0):
            return _train_locked(config, output_dir, resume, should_stop)
    except Timeout as exc:
        raise ValueError("Another trainer is using this run directory") from exc


def _train_locked(config, output_dir, resume, should_stop):
    processed, manifest, dataset_id = load_dataset(config, "val")
    validation = load_evaluation_data(processed, "val")
    torch.manual_seed(config["seed"])
    rng = np.random.default_rng(config["seed"])
    device = config["device"]
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_model(config["model"], manifest, processed).to(device)
    evaluation = config["evaluation"]
    monitor = evaluation["monitor"]
    if monitor not in {f"{metric}@{k}" for metric in ("ndcg", "recall") for k in evaluation["top_k"]}:
        raise ValueError("evaluation.monitor must be a configured Recall or NDCG metric")

    train = pd.read_csv(processed / "train.csv", usecols=["user_id", "movie_id", "rating"])
    movie_mapping = {movie: idx for idx, movie in enumerate(validation.movie_ids)}
    train["item"] = train["movie_id"].map(movie_mapping)
    positive = train.loc[train["rating"].ge(manifest["positive_threshold"])]

    best_report = None
    best_score = float("-inf")
    skipped_positives = 0
    eval_every = 1
    if isinstance(model, MostPopular):
        model.fit(torch.as_tensor(positive["item"].to_numpy(dtype=np.int64)))
        epochs = 1
    else:
        settings = config["training"]
        for key in ("eval_every", "negatives_per_positive"):
            if type(settings.get(key, 1)) is not int or settings.get(key, 1) < 1:
                raise ValueError(f"training.{key} must be a positive integer")
        eval_every = settings.get("eval_every", 1)
        for key in ("epochs", "batch_size", "early_stopping_patience"):
            if type(settings[key]) is not int or settings[key] < 1:
                raise ValueError(f"training.{key} must be a positive integer")
        if settings["learning_rate"] <= 0 or settings["l2_reg"] < 0:
            raise ValueError("Expected positive learning_rate and nonnegative l2_reg")
        user_mapping = {int(key): value for key, value in json.loads(
            (processed / "user_mapping.json").read_text(encoding="utf-8")).items()}
        train["user"] = train["user_id"].map(user_mapping)
        positive_pairs = train.loc[positive.index, ["user", "item"]].to_numpy(dtype=np.int64)
        history = train[["user", "item"]].dropna().to_numpy(dtype=np.int64)
        sampler = BPRSampler(positive_pairs, history, manifest["n_users"], manifest["n_items"],
                             popularity_mix=settings.get("popularity_mix", 0.0))
        skipped_positives = sampler.skipped_positives
        optimizer = torch.optim.Adam(model.parameters(), lr=settings["learning_rate"])
        epochs = settings["epochs"]

    metric_keys = [f"{metric}@{k}" for k in evaluation["top_k"] for metric in ("recall", "ndcg", "coverage")]
    stale_evaluations = 0
    rows = []
    best_weights = None
    best_epoch = None
    completed_epoch = 0
    latest = output_dir / "last_checkpoint.pt"
    if resume:
        state = torch.load(latest, map_location="cpu", weights_only=True)
        if state["dataset_id"] != dataset_id or state["config"] != resume_config(config):
            raise ValueError("Resume requires the same dataset and training configuration")
        if state["device"] != device:
            raise ValueError("Resume requires the original training device")
        model.load_state_dict(state["state_dict"])
        optimizer.load_state_dict(state["optimizer"])
        rng.bit_generator.state = state["sampler_rng"]
        torch.set_rng_state(state["torch_rng"])
        if state["cuda_rng"] is not None:
            torch.cuda.set_rng_state(state["cuda_rng"], device)
        rows, completed_epoch = state["rows"], state["epoch"]
        best_weights, best_report = state["best_weights"], state["best_report"]
        best_score, best_epoch = state["best_score"], state["best_epoch"]
        stale_evaluations = state["stale_evaluations"]
        if epochs < completed_epoch:
            raise ValueError(f"--epochs must be at least the completed epoch ({completed_epoch})")
        # Repair derived artifacts if the process stopped just after committing the checkpoint.
        write_history(output_dir, rows, metric_keys)
        if best_weights is not None:
            save_weights(output_dir / "best_model.pt", best_weights)
        del state

    temporary_config = output_dir / "config.tmp"
    temporary_config.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    temporary_config.replace(output_dir / "config.yaml")
    for epoch in range(completed_epoch + 1, epochs + 1):
        if not isinstance(model, MostPopular) and stale_evaluations >= settings["early_stopping_patience"]:
            break
        loss = None if isinstance(model, MostPopular) else train_bpr_epoch(model, optimizer, sampler, rng, settings, device)
        if loss is not None and not math.isfinite(loss):
            raise ValueError(f"Nonfinite loss at epoch {epoch}")
        report = None
        if epoch % eval_every == 0 or epoch == epochs:
            report = evaluate_model(model, validation, evaluation)
        rows.append({"epoch": epoch, "loss": loss, **(report["metrics"] if report else {})})
        if report is not None:
            score = report["metrics"][monitor]
            if score > best_score:
                stale_evaluations = 0
                best_score, best_epoch, best_report = score, epoch, report
                best_weights = {"state_dict": {k: v.cpu().clone() for k, v in model.state_dict().items()},
                                "model": config["model"], "dataset_id": dataset_id, "epoch": epoch}
            else:
                stale_evaluations += 1
        if not isinstance(model, MostPopular):
            save_weights(latest, {
                "state_dict": model.state_dict(), "optimizer": optimizer.state_dict(), "epoch": epoch,
                "dataset_id": dataset_id, "config": resume_config(config), "device": device,
                "sampler_rng": rng.bit_generator.state, "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state(device) if torch.device(device).type == "cuda" else None,
                "best_weights": best_weights, "best_report": best_report, "best_epoch": best_epoch,
                "best_score": best_score, "stale_evaluations": stale_evaluations, "rows": rows,
            })
        if best_epoch == epoch:
            save_weights(output_dir / "best_model.pt", best_weights)
        write_history(output_dir, rows, metric_keys)
        fields = [f"epoch {epoch:02d}"]
        if report is not None:
            fields.append(f"{monitor}: {score:.6f}")
        if loss is not None:
            fields.append(f"loss: {loss:.5f}")
        print(" | ".join(fields), flush=True)
        if should_stop and should_stop() and not isinstance(model, MostPopular) and epoch < epochs:
            return {"paused_epoch": epoch}
    result = {"model": config["model"]["name"], "seed": config["seed"], "device": device,
              "best_epoch": best_epoch, "monitor": monitor, "skipped_train_positives": skipped_positives,
              **best_report}
    (output_dir / "validation_metrics.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


# Preserve existing Python entry points for baseline experiments.
train_baseline = train_model
train_mf_epoch = train_bpr_epoch
