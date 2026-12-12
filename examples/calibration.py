"""Compare three independent calibrated copies on identical synthetic inputs."""

from copy import deepcopy

import torch

from coai import CausalLM, DecoderConfig
from coai.tuning import calibrate_linears


@torch.no_grad()
def main() -> None:
    torch.manual_seed(17)
    torch.set_num_threads(1)
    model = CausalLM(DecoderConfig(
        64, dim=64, heads=4, kv_heads=2, hidden_dim=128, layers=2, patterns=("dense", "window")
    )).eval()
    calibration = torch.randint(64, (3, 48))
    evaluation = torch.randint(64, (2, 24))
    expected = model(evaluation)
    for method in ("awq", "gptq", "fp8"):
        copy = deepcopy(model)
        reports = calibrate_linears(
            copy, calibration, method=method, targets=("query", "key", "value"), group_size=32
        )
        original = sum(item.original_bytes for item in reports)
        packed = sum(item.packed_bytes for item in reports)
        actual = copy(evaluation)
        error = (actual - expected).square().mean().sqrt().item()
        assert packed < original and actual.isfinite().all()
        _, prefix = copy.decode(evaluation[:, :13])
        suffix, _ = copy.decode(evaluation[:, 13:], prefix)
        torch.testing.assert_close(actual[:, 13:], suffix, atol=1e-5, rtol=1e-4)
        print(f"{method}: projection bytes {original} -> {packed}, held-out logits RMSE {error:.6f}")


if __name__ == "__main__":
    main()
