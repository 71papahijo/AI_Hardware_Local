"""Run the two-stage PyTorch demo on a laptop and export it for SmallTVM v1."""
import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn


class TileModel(nn.Module):
    """Fixed integer inference model; SmallTVM chooses placement separately."""

    def __init__(self, weights, repeats=(2, 64), shift=2):
        super().__init__()
        self.register_buffer("weights", weights)
        self.repeats = repeats
        self.shift = shift

    def forward(self, x):
        a = x.to(torch.int32)
        for stage, count in enumerate(self.repeats):
            w = self.weights[stage].to(torch.int32)
            for step in range(count):
                raw = a @ w
                if stage == len(self.repeats) - 1 and step == count - 1:
                    return raw
                a = torch.clamp(raw >> self.shift, min=0, max=127)
        raise ValueError("At least one GEMM is required")


def export(output):
    # Branch 4 draws weights first. Match its seed, dtype and sample order.
    rng = np.random.default_rng(19)
    weights = torch.from_numpy(rng.integers(-4, 5, (2, 8, 8), dtype=np.int8))
    x = torch.from_numpy(rng.integers(-32, 33, (8, 8), dtype=np.int8))
    model = TileModel(weights).eval()
    with torch.inference_mode():
        expected = model(x)
    with output.open("wb") as fp:
        np.savez_compressed(fp, input=x.numpy(), weights=model.weights.numpy(),
                            repeats=np.asarray(model.repeats), shift=model.shift,
                            relu=True, expected=expected.numpy(),
                            torch_version=str(torch.__version__))
    print(f"Exported {output}: 2 stages, repeats {model.repeats}, PyTorch {torch.__version__}")
    print("PyTorch reference (first row):", expected[0].tolist())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("torch_tile_model.npz"))
    export(parser.parse_args().output)
