"""Run a JSONL evaluation suite without importing arbitrary configuration code."""

import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import torch

from ..models import AutoModelForCausalLM, DecoderConfig
from .evaluation import Case, DecoderBackend, EvaluationHarness, compare_reports, read_cases


def load_config(path: Path) -> DecoderConfig:
    """Reconstruct nested dataclass options from a plain JSON decoder configuration."""
    options = json.loads(path.read_text(encoding="utf-8-sig"))
    return DecoderConfig.from_dict(options)


def fingerprint(path: Path) -> str:
    """Hash large checkpoints without allocating a second in-memory copy."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", type=Path, help="JSONL of tokenized cases")
    parser.add_argument("--config", type=Path, help="DecoderConfig JSON")
    parser.add_argument("--model", type=Path, help="Local save_pretrained directory")
    parser.add_argument("--weights", type=Path, help="Plain CausalLM state dict")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--tolerance", type=float, default=0.0)
    parser.add_argument("--output", type=Path, help="New report file; existing files are never overwritten")
    args = parser.parse_args()
    if args.model and (args.config or args.weights):
        parser.error("Use either --model or --config plus optional --weights")
    if args.weights and not args.config:
        parser.error("--weights requires --config")
    if args.output and args.output.exists():
        parser.error("Choose a new output path")
    torch.manual_seed(args.seed)
    if args.model:
        model = AutoModelForCausalLM.from_pretrained(args.model, device=args.device)
        config = model.config
        args.weights = args.model / "model.pt"
    else:
        config = load_config(args.config) if args.config else DecoderConfig(
            32, dim=32, hidden_dim=64, heads=4, layers=2, patterns=("window", "gla"), window=8
        )
        model = AutoModelForCausalLM.from_config(config)
        if args.weights:
            model.load_state_dict(torch.load(args.weights, map_location="cpu", weights_only=True), strict=True)
        model.to(args.device)
    cases = read_cases(args.suite) if args.suite else [
        Case("demo-score", "likelihood", (1, 2), target=(3, 4)),
        Case("demo-choice", "choice", (1, 2), choices=((3,), (4, 5)), answer=0, normalize=True),
        Case("demo-generate", "generate", (1,), target=(2, 3)),
    ]
    report = EvaluationHarness(DecoderBackend(model)).run(cases)
    report["run"] = {
        "config": asdict(config), "seed": args.seed, "torch": str(torch.__version__),
        "device": args.device, "weights_sha256": fingerprint(args.weights) if args.weights else None,
        "random_initialization": args.weights is None, "demo_suite": args.suite is None,
    }
    if args.baseline:
        baseline = json.loads(args.baseline.read_text(encoding="utf-8-sig"))
        report["comparison"] = compare_reports(report, baseline, args.tolerance)
    payload = json.dumps(report, allow_nan=False, indent=2)
    if args.output:
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(payload + "\n")
    print(payload)
    return 0 if report.get("comparison", {}).get("passed", True) else 1


if __name__ == "__main__":
    raise SystemExit(main())
