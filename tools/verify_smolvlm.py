"""Verify real SmolVLM weights and a revised prompt in a local Skydive session.

https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct/tree/d039ab0d4b9311b617e8ffec1d06c8464364aeb3
https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/idefics3/modeling_idefics3.py

Provide the original three files in a local directory. No network or remote
model code is used. The public release retains the Idefics3 architecture tag.
"""

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

import torch

from coai import SmolVLMForConditionalGeneration, SmolVLMProcessor
from coai.generation import MultimodalPrefixCache
from coai.harness import LocalStreamAdapter, SkydiveHarness


REVISION = "d039ab0d4b9311b617e8ffec1d06c8464364aeb3"
DIGESTS = {
    "config.json": "b70fb4bfde88df9eeebc9d8ff523733b8bf70d6c9b06c610325960e06ae9db52",
    "tokenizer.json": "5ece781dc8d2b2f3e2f289ca0ae50b17cfc27dd27bfe7971bb8241e0b964331a",
    "model.safetensors": "74dea5904032e5ae99a2e0eef5179e6ac0f1dedc3ab0c7c2a5d4d387c843203e",
}


def verify_files(directory):
    for name, digest in DIGESTS.items():
        checksum = hashlib.sha256()
        with (directory / name).open("rb") as stream:
            for chunk in iter(lambda: stream.read(1 << 20), b""):
                checksum.update(chunk)
        if checksum.hexdigest() != digest:
            raise ValueError(f"Unexpected {name} for the pinned revision")


@torch.no_grad()
def verify(directory: Path, device="cpu", tokens=6):
    """Compare every input logit, cache continuation and live visible ID."""
    from tokenizers import Tokenizer
    import transformers

    if transformers.__version__ != "4.57.3":
        raise RuntimeError("Use transformers==4.57.3 for this reference experiment")
    verify_files(directory)
    tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
    model = SmolVLMForConditionalGeneration.from_pretrained(directory, device=device).float().eval()
    reference = transformers.Idefics3ForConditionalGeneration.from_pretrained(
        directory, local_files_only=True, use_safetensors=True, dtype=torch.float32, attn_implementation="sdpa",
    ).to(device).eval()
    processor = SmolVLMProcessor(model.config, tokenizer=tokenizer)
    cache = MultimodalPrefixCache(
        model, block_size=8, max_bytes=64 << 20, max_feature_bytes=2 << 20,
    )
    images = {}
    for channel, label in enumerate(("red", "green", "blue")):
        pixels = torch.full((3, 512, 512), -1.0)
        pixels[channel] = 1.0
        images[label] = pixels

    def pack(image, question):
        return processor([["User: ", image, question + "<end_of_utterance>\nAssistant:"]], device=device)

    question = "What color is the image?"
    expected = {}
    cases = []
    for label, image in images.items():
        prompt = pack(image, question)
        actual = model(**prompt)
        baseline = reference(**prompt, use_cache=True)
        error = (actual - baseline.logits).abs().max().item()
        torch.testing.assert_close(actual, baseline.logits, atol=0.0005, rtol=0.0001)
        state = baseline.past_key_values
        scores = baseline.logits[:, -1]
        fresh, snapshot = model.prefill(**prompt)
        continuation = []
        worst = 0.
        for index in range(tokens):
            worst = max(worst, (fresh - scores).abs().max().item())
            torch.testing.assert_close(fresh, scores, atol=0.0005, rtol=0.0001)
            chosen = scores.argmax(-1, keepdim=True)
            if not torch.equal(chosen, fresh.argmax(-1, keepdim=True)):
                raise AssertionError(f"Changed greedy ID for {label} at position {index}")
            continuation.append(chosen.item())
            if index + 1 == tokens:
                break
            out = reference(input_ids=chosen, past_key_values=state, use_cache=True)
            scores, state = out.logits[:, -1], out.past_key_values
            following, snapshot = model.decode(chosen, snapshot)
            fresh = following[:, -1]
        expected[label] = continuation
        cases.append(dict(color=label, prompt_tokens=actual.size(1), ids=continuation,
                          text=tokenizer.decode(continuation), input_max_abs=error, next_max_abs=worst))

    def encode(snapshot):
        return pack(snapshot.frame.payload, snapshot.text)

    adapter = LocalStreamAdapter(model, encode, prefix_cache=cache, namespace="offline",
                                 max_new_tokens=tokens, eos_token_ids=[])
    with SkydiveHarness(adapter) as live:
        live.frame("red", images["red"])
        live.asr("What color", at_ms=live.now_ms(), segment_id="voice", final=False)
        previous = live.tick()[0]
        live.asr(question, at_ms=live.now_ms(), segment_id="voice", final=True)
        assert not live.is_current(previous)
        for label in ("red", "blue", "green", "red"):
            live.frame(label, images[label])
            generated = []
            for _ in range(tokens + 2):
                if not live.pending:
                    break
                for event in live.tick():
                    if event.kind == "token":
                        if event.frame_key != label or not live.is_current(event):
                            raise AssertionError("Stale output escaped the session")
                        generated.append(event.token_id)
            if generated != expected[label]:
                raise AssertionError(f"Live output disagrees with Transformers for {label}")
        counters = live.metrics
        if counters.completed != 4 or counters.interruptions != 1 or cache.info().hits != 1:
            raise AssertionError("Unexpected response lifecycle or missing exact cache hit")
    return dict(
        revision=REVISION, sha256=DIGESTS, parameters=sum(p.numel() for p in model.parameters()),
        torch=str(torch.__version__), transformers=transformers.__version__, dtype="float32", device=device,
        prompt=question, cases=cases, live_matches=4 * tokens, metrics=asdict(counters),
        cache=asdict(cache.info()), projections=asdict(cache.feature_info()),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path)
    options = parser.parse_args()
    torch.set_num_threads(1)
    report = verify(options.checkpoint, options.device)
    text = json.dumps(report, indent=2, allow_nan=False)
    if options.output:
        options.output.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
