"""Exercise the CLI's SIGINT path and compare with uninterrupted CPU training."""
import runpy
import signal
import sys
from pathlib import Path

import pytest
import torch
import yaml

from movie_recommender.data.preprocess import prepare_data
from movie_recommender.data.sampler import BPRSampler


@pytest.mark.parametrize("name", ["mf", "lightgcn"])
def test_resume_after_interrupt_restores_adam_and_sampling(tmp_path, monkeypatch, name):
    root = Path(__file__).resolve().parents[1]
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "users.dat").write_text("1::F::1::1::00001\n2::M::1::1::00002\n3::F::1::1::00003\n")
    (raw / "movies.dat").write_text("1::A::Drama\n2::B::Comedy\n3::C::Drama\n4::D::Comedy\n")
    records = [(1, 1), (2, 2), (3, 3), (1, 4), (2, 3), (3, 4),
               (1, 2), (2, 1), (3, 2), (1, 3)]
    (raw / "ratings.dat").write_text("".join(f"{u}::{i}::5::{t}\n" for t, (u, i) in enumerate(records)))
    processed = tmp_path / "processed"
    ratios = [0.6, 0.2, 0.2]
    prepare_data(raw, processed, threshold=4, ratios=ratios)
    config = yaml.safe_load((root / "configs" / f"{name}.yaml").read_text())
    config.update(device="cpu")
    config["data"].update(processed_dir=str(processed), split_ratios=ratios)
    config["training"].update(epochs=4, batch_size=2, eval_every=2)
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config))

    def cli(*args):
        script = str(root / "scripts/train.py")
        monkeypatch.setattr(sys, "argv", [script, *map(str, args)])
        runpy.run_path(script, run_name="__main__")

    reference = tmp_path / "reference"
    paused = tmp_path / "paused"
    cli("--config", path, "--output-dir", reference)
    original = BPRSampler.batches

    def interrupted(*args, **kwargs):
        batches = original(*args, **kwargs)
        yield next(batches)
        signal.raise_signal(signal.SIGINT)
        yield from batches

    with monkeypatch.context() as patch:
        patch.setattr(BPRSampler, "batches", interrupted)
        cli("--config", path, "--output-dir", paused)
    state = torch.load(paused / "last_checkpoint.pt", weights_only=True)
    assert state["epoch"] == 1
    assert state["optimizer"]["state"] and state["best_epoch"] is None
    cli("--resume", paused)
    actual = torch.load(paused / "last_checkpoint.pt", weights_only=True)
    expected = torch.load(reference / "last_checkpoint.pt", weights_only=True)
    assert (reference / "train_log.csv").read_bytes() == (paused / "train_log.csv").read_bytes()
    assert actual["epoch"] == expected["epoch"] == 4
    for key in ("state_dict", "optimizer", "torch_rng"):
        torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)
    for key in ("sampler_rng", "best_report", "best_epoch", "stale_evaluations"):
        assert actual[key] == expected[key]
    torch.testing.assert_close(actual["best_weights"]["state_dict"], expected["best_weights"]["state_dict"],
                               rtol=0, atol=0)
