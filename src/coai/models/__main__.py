"""Browse CoAI by domain, model task, input modality or algorithm series."""

import argparse
from dataclasses import asdict
import json
import sys

from .auto.catalog import FAMILIES, TASKS, list_architectures, list_domains
from ..compat import LEGACY_DOMAINS
from ..lineage import SERIES, list_lineage


def _inspect_text(argv) -> int:
    """Print a machine-readable local preflight without constructing real parameters."""
    from .auto.modeling_auto import AutoModelForCausalLM

    parser = argparse.ArgumentParser(prog="coai-models inspect-text")
    parser.add_argument("directory", help="Local Qwen multimodal checkpoint folder")
    parser.add_argument("--index-only", action="store_true", help="Check names using only the two JSON files")
    args = parser.parse_args(argv)
    try:
        report = AutoModelForCausalLM.inspect_text_checkpoint(args.directory, index_only=args.index_only)
    except (FileNotFoundError, ImportError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps({**asdict(report), "compatible": report.compatible}, indent=2))
    return int(not report.compatible)


def main() -> int:
    if sys.argv[1:2] == ["inspect-text"]:
        return _inspect_text(sys.argv[2:])
    parser = argparse.ArgumentParser(
        description=__doc__, epilog="Use coai-models inspect-text --help for local multimodal weight checks.",
    )
    parser.add_argument("--list-domains", action="store_true", help="Group matching model types by domain")
    parser.add_argument("--family", choices=sorted(FAMILIES), help="Cross-domain collection of local models")
    parser.add_argument("--domain", choices=(*list_domains(), *LEGACY_DOMAINS), help="Primary source directory")
    parser.add_argument("--task", choices=sorted(TASKS))
    parser.add_argument("--series", choices=SERIES, help="Show milestones, implementation scope and sources")
    parser.add_argument("--checkpoint-format", choices=["model.pt", "safetensors", "native_safetensors"])
    parser.add_argument("--modality", help="Input tag such as text, image, video or vector")
    parser.add_argument("--mechanism", help="Mechanism tag such as ssd, moe or diffusion")
    parser.add_argument("--json", action="store_true", help="Print full machine-readable records")
    args = parser.parse_args()
    if args.series:
        if any((args.family, args.domain, args.list_domains, args.task, args.modality, args.mechanism, args.checkpoint_format)):
            parser.error("--series cannot be combined with local model filters")
        records = list_lineage(args.series)
        if args.json:
            print(json.dumps([asdict(entry) for entry in records], indent=2))
        else:
            print(f"{'YEAR':<6} {'SCOPE':<10} {'MILESTONE':<32} ENTRY POINT")
            for record in records:
                identifier = record.model_type or record.api_model or record.entrypoint
                print(f"{record.year:<6} {record.kind:<10} {record.name:<32} {identifier}")
        return 0
    entries = list_architectures(
        family=args.family, domain=args.domain, task=args.task, modality=args.modality,
        mechanism=args.mechanism, checkpoint_format=args.checkpoint_format,
    )
    if args.list_domains:
        groups = {}
        for entry in entries:
            groups.setdefault(entry.domain, []).append(entry.model_type)
        if args.json:
            print(json.dumps(groups, indent=2, sort_keys=True))
        else:
            print(f"{'DOMAIN':<22} {'COUNT':>5}  MODEL TYPES")
            for name, types in sorted(groups.items()):
                print(f"{name:<22} {len(types):>5}  {', '.join(types)}")
    elif args.json:
        print(json.dumps([asdict(entry) for entry in entries], indent=2))
    else:
        print(f"{'DOMAIN':<22} {'MODEL TYPE':<18} {'CONFIGURATION':<28} TASKS")
        for entry in entries:
            print(f"{entry.domain:<22} {entry.model_type:<18} {entry.config:<28} {', '.join(entry.tasks)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
