"""Verify the installed CoAI model catalog offline.

How to run
----------
From outside the checkout, use a Python environment with coai-core installed.
Pass the path to this script and a fresh report path.

    python -I /path/to/tools/verify_catalog.py --output catalog.json
    python -I /path/to/tools/verify_catalog.py --family gpt --max-parameters 0

JSON goes to stdout even when --output is used. Any failed check exits nonzero.

Assumptions
-----------
The local registry is trusted and backbone constructors honor torch.device.
Only required arguments receive placeholders. All other dimensions retain
their defaults. Implementation classes are imported, but only AutoModel
backbones are constructed. The CPU limit counts unique parameters, not bytes
or buffers, and can only be lowered. No downloads, checkpoints, forward passes
or accelerators are needed.
"""

import argparse
from importlib import import_module
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from coai import AutoConfig, AutoModel, list_architectures


CPU_LIMIT = 25_000_000
PLACEHOLDERS = {"vocab_size": 256, "num_actions": 7, "mask_token_id": 255}


def _roundtrip(entry, options):
    config = AutoConfig.for_model(entry.model_type, **options)
    if type(config).__name__ != entry.config or config.model_type != entry.model_type:
        raise TypeError(f"Expected {entry.config} for {entry.model_type}, got {type(config).__name__}")
    expected = config.to_dict()
    with TemporaryDirectory() as directory:
        config.save_pretrained(directory)
        restored = AutoConfig.from_pretrained(directory)
    if type(restored) is not type(config):
        raise TypeError(f"Config type changed from {entry.config} to {type(restored).__name__}")
    actual = restored.to_dict()
    if actual != expected:
        changed = sorted(key for key in expected.keys() | actual.keys()
                         if key not in expected or key not in actual or expected[key] != actual[key])
        raise ValueError(f"Config options changed: {changed}")
    return restored


def _backbone(config, device):
    """Keep only metadata between constructions. Count tied parameters once."""
    with torch.device(device):
        model = AutoModel.from_config(config)
    count = 0
    for name, parameter in model.named_parameters():
        if parameter.device.type != device:
            raise ValueError(f"Expected {name} on {device}, got {parameter.device}")
        count += parameter.numel()
        if device == "cpu" and not torch.isfinite(parameter.detach()).all().item():
            raise ValueError(f"Non-finite parameter: {name}")
    return count, {key: tensor.shape for key, tensor in model.state_dict().items()}


def _check_cpu(config, count, shapes):
    # Use the same CPU seed for a family in isolation and in a full run.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(0)
        cpu_count, actual = _backbone(config, "cpu")
    if actual != shapes:
        for key in sorted(shapes.keys() | actual.keys()):
            if shapes.get(key) != actual.get(key):
                raise ValueError(f"Shape mismatch for {key}: meta {shapes.get(key)}, CPU {actual.get(key)}")
    if cpu_count != count:
        raise ValueError(f"Parameter count mismatch: meta {count}, CPU {cpu_count}")


def verify(entry, *, max_parameters=CPU_LIMIT):
    """Report all implementation failures and the last completed construction step."""
    if not 0 <= max_parameters <= CPU_LIMIT:
        raise ValueError(f"Expected a CPU limit between 0 and {CPU_LIMIT}")
    row = dict(model_type=entry.model_type, config=entry.config, implementations=[],
               config_roundtrip=False, meta=False, cpu="not_run", errors=[])
    for name in dict.fromkeys(entry.implementations):
        try:
            module, attribute = name.rsplit(".", 1)
            cls = getattr(import_module(module), attribute)
            if not isinstance(cls, type) or not issubclass(cls, torch.nn.Module):
                raise TypeError("Expected an nn.Module class")
            row["implementations"].append(name)
        except Exception as error:
            row["errors"].append(f"{name}: {type(error).__name__}: {error}")

    step = "config"
    try:
        missing = set(entry.required) - PLACEHOLDERS.keys()
        if missing:
            raise ValueError(f"No placeholders for required options: {sorted(missing)}")
        row["options"] = {key: PLACEHOLDERS[key] for key in entry.required}
        config = _roundtrip(entry, row["options"])
        row["config_roundtrip"] = True

        step = "meta"
        count, shapes = _backbone(config, "meta")
        row.update(meta=True, parameters=count)
        if max_parameters == 0 or count > max_parameters:
            row.update(cpu="skipped", skip_reason="meta_only" if max_parameters == 0 else "over_limit")
        else:
            step = "cpu"
            _check_cpu(config, count, shapes)
            row["cpu"] = "ok"
    except Exception as error:
        if step == "cpu":
            row["cpu"] = "failed"
        row["errors"].append(f"{step}: {type(error).__name__}: {error}")
    row["ok"] = not row["errors"]
    return row


def _catalog(families, max_parameters):
    entries = list_architectures()
    if families:
        known = {entry.model_type for entry in entries}
        known.update(group for entry in entries for group in entry.families)
        unknown = set(families) - known
        if unknown:
            raise ValueError(f"Unknown family or model type: {sorted(unknown)}")
        entries = [entry for entry in entries
                   if entry.model_type in families or set(families).intersection(entry.families)]
    if not entries:
        raise ValueError("No architectures found")
    rows = [verify(entry, max_parameters=max_parameters) for entry in entries]
    summary = dict(
        architectures=len(rows),
        unique_implementations=len({name for row in rows for name in row["implementations"]}),
        config_roundtrips=sum(row["config_roundtrip"] for row in rows),
        meta=sum(row["meta"] for row in rows),
        cpu=sum(row["cpu"] == "ok" for row in rows),
        cpu_skipped=sum(row["cpu"] == "skipped" for row in rows),
        failed=sum(not row["ok"] for row in rows),
    )
    return dict(ok=not summary["failed"], summary=summary, architectures=rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0], allow_abbrev=False)
    parser.add_argument("--family", action="append", help="Catalog group or model type. Repeat to select several.")
    parser.add_argument("--max-parameters", type=int, default=CPU_LIMIT,
                        help=f"CPU parameter limit (default and maximum {CPU_LIMIT}, 0 for meta only)")
    parser.add_argument("--output", type=Path, help="Also write the JSON report to this file")
    args = parser.parse_args(argv)
    if not 0 <= args.max_parameters <= CPU_LIMIT:
        parser.error(f"--max-parameters must be between 0 and {CPU_LIMIT}")

    report = dict(families=args.family or [], max_parameters=args.max_parameters)
    try:
        report.update(_catalog(args.family, args.max_parameters))
    except Exception as error:
        report.update(ok=False, error=f"{type(error).__name__}: {error}")
    text = json.dumps(report, indent=2, allow_nan=False)
    if args.output:
        try:
            with args.output.open("x", encoding="utf-8") as stream:
                stream.write(text + "\n")
        except OSError as error:
            report.update(ok=False, error=f"Cannot write report: {error}")
            text = json.dumps(report, indent=2, allow_nan=False)
    print(text)
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    torch.set_num_threads(1)
    raise SystemExit(main())
