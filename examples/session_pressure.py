"""Replay two synthetic Skydive sessions against a shared video prefix cache.

python examples/session_pressure.py --family qwen3_vl --device cpu --output pressure.json

Scheduling and cache references
https://openai.com/index/meet-skydive/
https://docs.vllm.ai/en/latest/design/prefix_caching/
"""

from coai.harness.kv.session_pressure import main


if __name__ == "__main__":
    main()
