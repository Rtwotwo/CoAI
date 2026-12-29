"""Replay ordered visual edits with the tiny native decoders.

python examples/video_prefix.py --family smolvlm --frames 8 --windows 3 --stride 2
https://arxiv.org/abs/2504.05299
https://arxiv.org/abs/2408.12637
"""

from coai.harness.vlm.video_prefix import main


if __name__ == "__main__":
    raise SystemExit(main())
