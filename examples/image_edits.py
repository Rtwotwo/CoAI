"""Compare input-gated expert decoding on a fixed pair of live image sessions.

https://github.com/huggingface/transformers/tree/v4.57.3/src/transformers/models/llama4
https://docs.vllm.ai/en/latest/design/prefix_caching/
"""

import argparse
import json
from pathlib import Path

import torch

from coai.harness import benchmark_image_edits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--seed", type=int, default=713)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.output and args.output.exists():
        parser.error("Choose a new output file")

    torch.set_num_threads(1)
    runs = {}
    device = torch.device(args.device)
    backends = ("eager", "cuda") if device.type == "cuda" and not torch.version.hip else ("eager",)
    for backend in backends:
        run = benchmark_image_edits(
            device=device, expert_backend=backend, repeats=args.repeats, seed=args.seed,
        )
        runs[backend] = run
        for name, stats in run["policies"].items():
            if stats["trace"] != runs["eager"]["policies"][name]["trace"]:
                raise AssertionError(f"Expert backend changed the {name} trace")
            peak = [s["peak_increment_bytes"] for s in stats["samples"]]
            memory = "unmeasured" if peak[0] is None else f"{max(peak)} B"
            audit = stats["audit"]
            print(
                f"{backend:5s} {name:7s} {stats['median_ms']:8.2f} ms  "
                f"CUDA peak increment {memory}  replay {stats['trace']['replay_tokens']} tokens  "
                f"logit error {audit['max_logit_error']:.2e}  KV error {audit['max_kv_error']:.2e}",
                flush=True,
            )

    if args.output:
        data = json.dumps(runs, indent=2, allow_nan=False)
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(data + "\n")


if __name__ == "__main__":
    main()
