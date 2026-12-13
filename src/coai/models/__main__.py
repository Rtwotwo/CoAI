"""List CoAI configurations, required arguments and supported task heads."""

import argparse
from dataclasses import asdict
import json

from .auto.catalog import TASKS, list_architectures


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=sorted(TASKS))
    parser.add_argument("--checkpoint-format", choices=["model.pt", "safetensors", "native_safetensors"])
    parser.add_argument("--modality", help="Input tag such as text, image, video or vector")
    parser.add_argument("--mechanism", help="Mechanism tag such as ssd, moe or diffusion")
    parser.add_argument("--json", action="store_true", help="Print full machine-readable records")
    args = parser.parse_args()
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
