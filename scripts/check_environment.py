"""Check dependencies and the sparse gradient operation needed by LightGCN."""
import importlib
import json
import sys
from pathlib import Path

import torch


def main():
    root = Path(__file__).resolve().parents[1]
    versions = {}
    for name in ["numpy", "pandas", "scipy", "yaml", "tqdm", "matplotlib", "sklearn", "pytest", "jupyterlab", "ipykernel", "movie_recommender"]:
        module = importlib.import_module(name)
        versions[name] = getattr(module, "__version__", "import OK")
    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    for device in devices:
        indices = torch.tensor([[0, 1], [1, 0]], device=device)
        graph = torch.sparse_coo_tensor(indices, torch.ones(2, device=device), (2, 2), check_invariants=True).coalesce()
        embedding = torch.randn(2, 4, device=device, requires_grad=True)
        propagated = torch.sparse.mm(graph, embedding)
        assert torch.allclose(propagated, embedding.flip(0))
        propagated.square().sum().backward()
        assert embedding.grad is not None and torch.isfinite(embedding.grad).all()
    for name in ["ratings.dat", "movies.dat", "users.dat"]:
        assert (root / "data/raw" / name).is_file(), name
    print(json.dumps({"python": sys.version, "executable": sys.executable,
        "torch": torch.__version__, "cuda_runtime": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "sparse_forward_backward_passed": devices, "packages": versions}, indent=2))


if __name__ == "__main__":
    main()
