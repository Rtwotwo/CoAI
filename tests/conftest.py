"""Deterministic CPU fixtures for the small reference tensors."""

import pytest
import torch


@pytest.fixture(scope="session", autouse=True)
def single_threaded_references():
    """Avoid thread-pool overhead on tiny tensor products and restore the setting."""
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture(autouse=True)
def reproducible_inputs():
    """Keep every test invariant to collection order."""
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(391)
        yield
