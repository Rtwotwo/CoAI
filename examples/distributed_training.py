"""Compare four two-rank Gloo algorithms against ordinary full-model computations."""

from copy import deepcopy
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import torch.distributed as dist
from torch import nn
from torch.multiprocessing import spawn
from torch.nn import functional as functional

from coai.distributed import TensorParallelFFN, ZeroStage1, context_parallel_attention, pipeline_backward
from coai.nn import FeedForward


def tensor_parallel(rank: int) -> None:
    reference = FeedForward(16, 32)
    sharded = TensorParallelFFN(reference)
    inputs = torch.randn(3, 7, 16, requires_grad=True)
    local = inputs.detach().clone().requires_grad_()
    expected, actual = reference(inputs), sharded(local)
    expected.square().mean().backward()
    actual.square().mean().backward()
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(local.grad, inputs.grad)
    for name, parameter in sharded.named_parameters():
        axis = 1 if name == "down.weight" else 0
        original = reference.get_parameter(name).grad
        torch.testing.assert_close(parameter.grad, original.chunk(2, axis)[rank])


def context_parallel(rank: int) -> None:
    for window in (None, 5):
        originals = [torch.randn(2, 3, 14, 8, requires_grad=True) for _ in range(3)]
        shards = [item.detach().chunk(2, 2)[rank].contiguous().requires_grad_() for item in originals]
        positions = torch.arange(14)
        distance = positions[:, None] - positions
        allowed = distance >= 0
        if window:
            allowed &= distance < window
        expected = functional.scaled_dot_product_attention(*originals, attn_mask=allowed)
        actual = context_parallel_attention(*shards, window=window)
        torch.testing.assert_close(actual, expected.chunk(2, 2)[rank])
        expected.square().sum().backward()
        actual.square().sum().backward()
        for original, local in zip(originals, shards):
            torch.testing.assert_close(local.grad, original.grad.chunk(2, 2)[rank], atol=1e-5, rtol=1e-4)


def pipeline(rank: int) -> None:
    reference = nn.Sequential(nn.Sequential(nn.Linear(8, 12), nn.GELU()), nn.Linear(12, 3))
    stage = deepcopy(reference[rank])
    inputs, labels = torch.randn(11, 8), torch.randn(11, 3)
    expected = functional.mse_loss(reference(inputs), labels)
    expected.backward()
    loss = pipeline_backward(stage, inputs, labels, functional.mse_loss, microbatches=4, input_shape=(12,))
    torch.testing.assert_close(loss, expected)
    for actual, original in zip(stage.parameters(), reference[rank].parameters()):
        torch.testing.assert_close(actual.grad, original.grad)


def zero(rank: int) -> None:
    reference = nn.Sequential(nn.Linear(7, 12), nn.SiLU(), nn.Linear(12, 3))
    replica = deepcopy(reference)
    optimizer = torch.optim.AdamW(reference.parameters(), lr=0.002)
    sharded = ZeroStage1(replica.parameters(), lr=0.002)
    for _ in range(3):
        inputs = torch.randn(2, 6, 7)
        optimizer.zero_grad()
        sharded.zero_grad()
        reference(inputs).square().mean().backward()
        replica(inputs[rank]).square().mean().backward()
        optimizer.step()
        sharded.step()
        sharded.load_state_dict(sharded.state_dict())
        for actual, original in zip(replica.parameters(), reference.parameters()):
            torch.testing.assert_close(actual, original, rtol=1e-4, atol=1e-6)
    assert len(sharded.local_optimizer.state) < len(optimizer.state)


def worker(rank: int, rendezvous: str) -> None:
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", rank=rank, world_size=2, init_method=rendezvous, timeout=timedelta(seconds=60)
    )
    try:
        for compare in (tensor_parallel, context_parallel, pipeline, zero):
            torch.manual_seed(13)
            compare(rank)
            dist.barrier()
            if not rank:
                print(f"{compare.__name__}: reference matched", flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    with TemporaryDirectory() as directory:
        address = (Path(directory) / "parallel").as_uri()
        spawn(worker, args=(address,), nprocs=2, join=True)
