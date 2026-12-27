"""Check Scout and Maverick against pinned metadata with the installed CoAI package.

https://github.com/huggingface/transformers/tree/v4.57.3/src/transformers/models/llama4
"""

from coai.training.verify_llama4 import main


if __name__ == "__main__":
    raise SystemExit(main())
