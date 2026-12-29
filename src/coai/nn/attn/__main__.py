"""Inspect standalone attention algorithms and constructor arguments offline."""

import argparse
from dataclasses import asdict
import json

from .catalog import ATTENTION_GROUPS, list_attention


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", choices=ATTENTION_GROUPS)
    parser.add_argument("--json", action="store_true", help="Include presets, symbols and references")
    args = parser.parse_args()
    rows = list_attention(args.group)
    if args.json:
        print(json.dumps([{**asdict(row), "preset": dict(row.preset), "required": row.required,
                           "module": row.constructor.__module__} for row in rows], indent=2))
    else:
        print(f"{'GROUP':<17} {'KEY':<19} {'CONSTRUCTOR':<32} REQUIRED PARAMETERS")
        for row in rows:
            print(f"{row.group:<17} {row.key:<19} {row.symbol:<32} {', '.join(row.required)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
