"""List CoAI configurations, required arguments and supported task heads."""

import argparse
from dataclasses import asdict
import json

from .auto.catalog import TASKS, list_architectures
from ..lineage import SERIES, list_lineage


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=sorted(TASKS))
    parser.add_argument("--series", choices=SERIES, help="Show milestones, implementation scope and sources")
    parser.add_argument("--checkpoint-format", choices=["model.pt", "safetensors", "native_safetensors"])
    parser.add_argument("--modality", help="Input tag such as text, image, video or vector")
    parser.add_argument("--mechanism", help="Mechanism tag such as ssd, moe or diffusion")
    parser.add_argument("--json", action="store_true", help="Print full machine-readable records")
    args = parser.parse_args()
    if args.series:
        if any((args.task, args.modality, args.mechanism, args.checkpoint_format)):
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
        task=args.task, modality=args.modality, mechanism=args.mechanism, checkpoint_format=args.checkpoint_format,
    )
    if args.json:
        print(json.dumps([asdict(entry) for entry in entries], indent=2))
    else:
        print(f"{'MODEL TYPE':<18} {'CONFIGURATION':<28} TASKS")
        for entry in entries:
            print(f"{entry.model_type:<18} {entry.config:<28} {', '.join(entry.tasks)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
