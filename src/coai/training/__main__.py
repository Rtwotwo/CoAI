"""Run a local recipe, or inspect a released model without materializing its weights."""

import argparse
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist

from . import RecipeTrainer, TrainingRecipe, get_scale, list_scales, read_jsonl, token_updates


def _digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for part in iter(lambda: handle.read(1 << 20), b""):
            digest.update(part)
    return digest.hexdigest()


def _run(args, recipe):
    """Consume identical ordered data on every rank and keep update boundaries aligned."""
    if get_scale(recipe.model).task != "causal_lm":
        raise ValueError("Use RecipeTrainer.step with the family processor for image-text batches")
    device = torch.device(args.device)
    ranks = int(os.environ.get("WORLD_SIZE", "1"))
    if device.type == "cuda":
        if ranks > 1:
            device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
        torch.cuda.set_device(device.index or 0)
    owns_group = ranks > 1 and not dist.is_initialized()
    if owns_group:
        dist.init_process_group("nccl" if device.type == "cuda" else "gloo")
    try:
        trainer = RecipeTrainer(recipe, device=device, model=args.initial_weights,
                                max_parameters=args.max_parameters)
        data_id = _digest(args.data)
        if args.resume:
            trainer.restore(args.checkpoint, data_id=data_id)
            if args.stop_after is not None and args.stop_after <= trainer.completed:
                raise ValueError("stop-after must follow the restored update")
        elif args.checkpoint.exists():
            raise FileExistsError("Choose a new checkpoint path or use --resume")
        steps = token_updates(read_jsonl(args.data), recipe, start_step=trainer.completed,
                              world_size=trainer.world_size, rank=trainer.rank)
        for batches in steps:
            metrics = trainer.step(batches)
            if trainer.rank == 0:
                print(json.dumps(asdict(metrics), allow_nan=False), flush=True)
            stop = metrics.step == recipe.total_steps or metrics.step == args.stop_after
            if stop or metrics.step % args.save_every == 0:
                trainer.save(args.checkpoint, data_id=data_id)
            if stop:
                break
        if args.export and trainer.rank == 0:
            trainer.model.save_pretrained(args.export)
    finally:
        if owns_group:
            dist.destroy_process_group()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    register = sub.add_parser("list", help="List offline size names and sources")
    register.add_argument("--family")
    plan = sub.add_parser("plan", help="Inspect the native architecture on the meta device")
    inputs = plan.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--model")
    inputs.add_argument("--recipe", type=Path)
    plan.add_argument("--world-size", type=int, default=1)
    plan.add_argument("--config-dir", type=Path, help="Check local config.json before constructing the graph")
    run = sub.add_parser("run", help="Train on pretokenized JSON Lines")
    run.add_argument("--recipe", type=Path, required=True)
    run.add_argument("--data", type=Path, required=True)
    run.add_argument("--checkpoint", type=Path, required=True)
    run.add_argument("--device", default="cpu")
    run.add_argument("--max-parameters", type=int, default=50_000_000)
    run.add_argument("--save-every", type=int, default=100)
    run.add_argument("--stop-after", type=int, help="Stop at this absolute update without changing the schedule")
    start = run.add_mutually_exclusive_group()
    start.add_argument("--resume", action="store_true")
    start.add_argument("--initial-weights", type=Path, help="Start a fresh run from a local native model")
    run.add_argument("--export", type=Path)
    args = parser.parse_args(argv)
    if args.command == "list":
        print(json.dumps([dict(name=s.name, family=s.model_type, task=s.task, source=s.source)
                          for s in list_scales(args.family)], indent=2))
    elif args.command == "plan":
        recipe = TrainingRecipe.load(args.recipe) if args.recipe else TrainingRecipe(args.model)
        if args.config_dir is not None:
            get_scale(recipe.model).validate_config(args.config_dir)
        print(json.dumps(asdict(recipe.plan(args.world_size)), indent=2))
    else:
        recipe = TrainingRecipe.load(args.recipe)
        if args.save_every < 1 or args.stop_after is not None and not 1 <= args.stop_after <= recipe.total_steps:
            parser.error("Invalid checkpoint cadence or stop step")
        if args.data.resolve() == args.checkpoint.resolve() or args.recipe.resolve() == args.checkpoint.resolve():
            parser.error("Checkpoint must be separate from the dataset and recipe")
        _run(args, recipe)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
