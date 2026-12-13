"""Run a JSONL evaluation suite without importing arbitrary configuration code."""

import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import torch

from ..models import AutoConfig, AutoModelForCausalLM, DecoderConfig, GPT2Config, JambaConfig, Mamba2Config
from ..models import GPT1Config, GPT3Config, GptOssConfig
from ..checkpoint_utils import checkpoint_files
from ..nn.rotary_decoder import RotaryDecoderConfig
from .backends import CheckedBackend, DecoderBackend, SGLangBackend, TeacherForcingBackend
from .evaluation import EvaluationHarness
from .reports import compare_reports, merge_shards
from .tasks import Case, read_cases


def load_config(path: Path) -> (
    DecoderConfig | GPT1Config | GPT2Config | GPT3Config | GptOssConfig
    | Mamba2Config | JambaConfig | RotaryDecoderConfig
):
    """Resolve a local causal model, retaining support for legacy untyped CoAI JSON."""
    options = json.loads(path.read_text(encoding="utf-8-sig"))
    options.setdefault("model_type", "coai")
    return AutoConfig.for_model(**options)


def fingerprint(path: Path) -> str:
    """Hash large checkpoints without allocating a second in-memory copy."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def evaluate(args: argparse.Namespace, cases: list[Case]) -> dict:
    """Construct one model and score its assigned rows with the selected backend."""
    if args.backend == "sglang":
        backend = SGLangBackend(args.endpoint, timeout=args.timeout)
        report = EvaluationHarness(backend).run(
            cases, shard_index=args.shard_index, shard_count=args.shard_count,
        )
        report["run"] = {"backend": "sglang", "model_id": args.model_id}
        return report
    torch.manual_seed(args.seed)
    if args.model:
        model = AutoModelForCausalLM.from_pretrained(args.model, device=args.device)
        config = model.config
        files = checkpoint_files(args.model)
        args.weights = files[0]
    else:
        config = load_config(args.config) if args.config else DecoderConfig(
            32, dim=32, hidden_dim=64, heads=4, layers=2, patterns=("window", "gla"), window=8
        )
        model = AutoModelForCausalLM.from_config(config)
        if args.weights:
            model.load_state_dict(torch.load(args.weights, map_location="cpu", weights_only=True), strict=True)
        model.to(args.device)
    backend = {"cached": DecoderBackend, "teacher": TeacherForcingBackend, "checked": CheckedBackend}[args.backend]
    report = EvaluationHarness(backend(model)).run(
        cases, shard_index=args.shard_index, shard_count=args.shard_count,
    )
    report["run"] = {
        "backend": args.backend, "config": asdict(config), "seed": args.seed, "torch": str(torch.__version__),
        "device": args.device, "weights_sha256": fingerprint(args.weights) if args.weights else None,
        "random_initialization": args.weights is None, "demo_suite": args.suite is None,
    }
    if args.model and len(files) > 1:
        report["run"]["shards_sha256"] = {f.name: fingerprint(f) for f in files[1:]}
    return report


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
    parser.add_argument("--backend", choices=("cached", "teacher", "checked", "sglang"), default="cached")
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--merge", type=Path, nargs="+", help="Combine complete partitions without loading weights")
    parser.add_argument("--endpoint", help="Explicit SGLang server root for token-ID requests")
    parser.add_argument("--model-id", help="Stable server model and revision identifier for reports")
    parser.add_argument("--timeout", type=float, default=30.0)
    args = parser.parse_args()
    if args.backend == "sglang":
        if not args.endpoint or not args.model_id or args.weights or args.model or args.config or args.merge:
            parser.error("SGLang requires --endpoint and --model-id without local weight or merge options")
    elif args.endpoint or args.model_id:
        parser.error("Server options require --backend sglang")
    if args.merge and (not args.suite or args.config or args.model or args.weights
                       or args.shard_count != 1 or args.shard_index):
        parser.error("--merge needs --suite and partition files only")
    if args.shard_count != 1 and args.baseline:
        parser.error("Compare the merged report against a baseline")
    if args.model and (args.config or args.weights):
        parser.error("Use either --model or --config plus optional --weights")
    if args.weights and not args.config:
        parser.error("--weights requires --config")
    if args.output and args.output.exists():
        parser.error("Choose a new output path")
    cases = read_cases(args.suite) if args.suite else [
        Case("demo-score", "likelihood", (1, 2), target=(3, 4)),
        Case("demo-choice", "choice", (1, 2), choices=((3,), (4, 5)), answer=0, normalize=True),
        Case("demo-generate", "generate", (1,), target=(2, 3)),
    ]
    if args.merge:
        parts = [json.loads(path.read_text(encoding="utf-8-sig")) for path in args.merge]
        report = merge_shards(cases, parts)
    else:
        report = evaluate(args, cases)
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
