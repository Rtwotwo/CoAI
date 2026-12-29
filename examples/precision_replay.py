"""Run the offline visual replay CLI with a tiny synthetic trace.

python examples/precision_replay.py --family internvl --groups 1 --seeds 17 29 --first-only
https://github.com/huggingface/transformers/tree/v4.57.3/src/transformers/models/internvl
"""

from coai.harness.kv.precision_replay import main


if __name__ == "__main__":
    raise SystemExit(main())
