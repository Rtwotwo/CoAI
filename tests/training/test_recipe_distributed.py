"""Check DDP token weighting against one full update on the same examples."""

from datetime import timedelta
import os
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from coai.training import RecipeTrainer, TokenRecord, TrainingRecipe, collate_tokens, token_updates


def _records():
    return [TokenRecord([1, 4, 5, 2], 1), TokenRecord([1, 7, 2], 2),
            TokenRecord([1, 6, 5, 2], 2), TokenRecord([1, 3, 5, 2], 3)]


def _worker(rank, folder):
    torch.set_num_threads(1)
    root = Path(folder)
    # Windows FileStore may reject Unicode and long pytest paths. Each
    # spawned worker can change its directory without touching the parent.
    os.chdir(root)
    store = dist.FileStore("rendezvous", 2)
    dist.init_process_group("gloo", store=store, rank=rank, world_size=2, timeout=timedelta(seconds=90))
    try:
        for name in ("llama-debug", "qwen3-moe-debug"):
            recipe = TrainingRecipe(name, accumulation_steps=2, total_steps=2)
            trainer = RecipeTrainer(recipe)
            data = token_updates(_records() * 2, recipe, rank=rank, world_size=2)
            batch = next(data)
            metrics = trainer.step(batch)
            assert metrics.targets == 7
            trainer.save(root / f"{name}.pt")
            restored = RecipeTrainer(recipe)
            restored.restore(root / f"{name}.pt")
            assert restored.completed == 1 and restored.seen_targets == 7
            for actual, saved in zip(trainer.model.parameters(), restored.model.parameters()):
                torch.testing.assert_close(actual, saved, atol=0, rtol=0)
            # Both ranks must see an invalid batch before either enters DDP backward.
            with pytest.raises(ValueError):
                trainer.step([] if rank else batch)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_available() or not dist.is_gloo_available(), reason="Gloo required")
def test_global_gradient_and_collective_restart(tmp_path):
    mp.spawn(_worker, args=(str(tmp_path),), nprocs=2, join=True)
    for name in ("llama-debug", "qwen3-moe-debug"):
        state = torch.load(tmp_path / f"{name}.pt", weights_only=True, map_location="cpu")
        trainer = RecipeTrainer(TrainingRecipe(name, micro_batch_size=4, total_steps=2))
        trainer.step([collate_tokens(_records(), sequence_length=128)])
        assert state["seen_targets"] == 7 and len(state["generators"]) == 2
        # Compare the accumulated, clipped first moments, including unused experts.
        single = trainer.optimizer.state_dict()["state"]
        actual = state["optimizer"]["state"]
        assert single and actual
        for index in set(single) | set(actual):
            for key in set(single.get(index, {})) | set(actual.get(index, {})):
                ref = single.get(index, {}).get(key)
                got = actual.get(index, {}).get(key)
                if not isinstance(ref, torch.Tensor) and not isinstance(got, torch.Tensor):
                    continue
                sample = got if ref is None else ref
                if sample.ndim:
                    torch.testing.assert_close(got if got is not None else torch.zeros_like(sample),
                                               ref if ref is not None else torch.zeros_like(sample),
                                               atol=3e-6, rtol=1e-3)
