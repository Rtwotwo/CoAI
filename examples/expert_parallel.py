"""Compare two local Gloo expert shards with an unsharded PyTorch model."""

from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import torch.distributed as distributed
from torch.multiprocessing import spawn

from coai.nn import MixtureOfExperts


def worker(rank: int, rendezvous: str) -> None:
    """Evaluate unequal local batch sizes, including forward and reverse exchange."""
    torch.set_num_threads(1)
    distributed.init_process_group(
        "gloo", rank=rank, world_size=2, init_method=rendezvous,
        timeout=timedelta(seconds=30),
    )
    try:
        torch.manual_seed(10)
        reference = MixtureOfExperts(16, 32, experts=4, active=2, shared=True)
        shard = MixtureOfExperts(
            16, 32, experts=4, active=2, shared=True, group=distributed.group.WORLD
        )
        shard.router.load_state_dict(reference.router.state_dict())
        shard.shared.load_state_dict(reference.shared.state_dict())
        for index, expert in enumerate(shard.experts):
            expert.load_state_dict(reference.experts[2 * rank + index].state_dict())

        torch.manual_seed(100 + rank)
        inputs = torch.randn(rank + 1, 9, 16, requires_grad=True)
        expected = reference(inputs)
        actual = shard(inputs)
        baseline = torch.autograd.grad(expected.square().sum(), inputs)[0]
        actual.square().sum().backward()
        forward_error = (actual.detach() - expected.detach()).abs().max()
        gradient_error = (baseline - inputs.grad).abs().max()
        print(f"rank={rank} output_error={forward_error:.3g} input_gradient_error={gradient_error:.3g}")
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(inputs.grad, baseline)
    finally:
        distributed.destroy_process_group()


if __name__ == "__main__":
    with TemporaryDirectory() as directory:
        rendezvous = (Path(directory) / "coai-rendezvous").as_uri()
        spawn(worker, args=(rendezvous,), nprocs=2, join=True)
