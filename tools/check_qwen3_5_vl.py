"""Check a local Qwen3.5-0.8B checkpoint without network access.

Reference https://huggingface.co/Qwen/Qwen3.5-0.8B/tree/2fc06364715b967f1860aea9cf38778875588b17
Use Transformers 5.5.4 for optional FP32 logits parity. MTP is separate.
"""

import argparse
import gc
import json
from pathlib import Path

import torch

from coai import AutoModelForImageTextToText, Qwen3_5Config, Qwen3_5Processor
from coai.models.vision_language.qwen3_5_vl import Video


def fixtures(directory):
    """Produce deterministic, already normalized packed patches."""
    process = Qwen3_5Processor(Qwen3_5Config.from_pretrained(directory))
    image = torch.linspace(-1., 1., 3 * 64 * 96).view(3, 64, 96)
    clip = torch.stack((image, image.flip(1), -image, image.flip(2)))
    queries = {
        "text": [[13, 92, 173, 121, 42]],
        "image": [[13], image, [50, 98, 112]],
        "video_and_image": [[13], Video(clip, [[8], [9, 7]]), [50], image, [98, 112]],
    }
    return {name: process([row], return_mm_token_type_ids=True) for name, row in queries.items()}


def reference_logits(directory, prompts):
    import transformers as hf

    if hf.__version__ != "5.5.4":
        raise RuntimeError("Use the isolated Transformers 5.5.4 parity environment")
    # Keep one large model alive at a time, even on hosts without a GPU.
    upstream = hf.Qwen3_5ForConditionalGeneration.from_pretrained(
        directory, local_files_only=True, attn_implementation="eager", dtype=torch.float32,
    ).eval()
    with torch.no_grad():
        return {key: upstream(**batch, use_cache=False).logits.clone() for key, batch in prompts.items()}


def check(directory, *, reference=False, device="cpu"):
    """Measure every logit and verify all cache layers on an appended suffix."""
    batches = fixtures(directory)
    target = reference_logits(directory, batches) if reference else {}
    gc.collect()
    model = AutoModelForImageTextToText.from_pretrained(directory, device=device)
    if reference:
        model.float()
    result = {"parameters": sum(p.numel() for p in model.parameters()), "device": device,
              "dtype": str(model.embedding.weight.dtype)}
    suffix = torch.tensor([[17, 91, 223]], device=device)
    with torch.no_grad():
        for name, prompt in batches.items():
            batch = {key: value.to(device) for key, value in prompt.items()}
            report = result[name] = {}
            full = model(**batch).float()
            if reference:
                expected = target[name].to(device)
                diff = (full - expected).abs()
                report.update(max_error=diff.max().item(), mean_error=diff.mean().item(),
                              positions=full.shape[1], top1_matches=int(
                                  (full.argmax(-1) == expected.argmax(-1)).sum()))
            initial, cache = model.prefill(**batch)
            first, prefix = model.decode(suffix[:, :1], cache)
            last, step = model.decode(suffix[:, 1:], prefix)
            for key in ("input_ids", "attention_mask", "mm_token_type_ids"):
                tail = suffix if key == "input_ids" else torch.full_like(suffix, int(key == "attention_mask"))
                batch[key] = torch.cat((batch[key], tail.to(batch[key].dtype)), dim=1)
            direct = model.model.inspect(**batch, use_cache=True)
            tail_logits = model.lm_head(direct.last_hidden_state[:, -4:]).float()
            actual = torch.cat((initial[:, None], first, last), dim=1).float()
            report["cache_max_error"] = (tail_logits - actual).abs().max().item()
            report["cache_top1_matches"] = int((actual.argmax(-1) == tail_logits.argmax(-1)).sum())
            for field in ("next_position", "key_mask"):
                torch.testing.assert_close(getattr(step, field), getattr(direct.past_key_values, field))
            for a, b in zip(step.kv.layers, direct.past_key_values.kv.layers, strict=True):
                assert a.keys() == b.keys()
                for key in a:
                    error = (a[key].float() - b[key].float()).abs().max().item()
                    report[key] = max(report.get(key, 0.), error)
            if not torch.isfinite(actual).all() or not torch.isfinite(full).all():
                raise AssertionError(f"Nonfinite logits for {name}")
            if reference:
                torch.testing.assert_close(full, expected, atol=5e-4, rtol=1e-4)
                torch.testing.assert_close(actual, tail_logits, atol=1e-4, rtol=1e-4)
                for a, b in zip(step.kv.layers, direct.past_key_values.kv.layers, strict=True):
                    torch.testing.assert_close(a, b, atol=1e-4, rtol=1e-4)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--reference", action="store_true")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    result = check(args.directory, reference=args.reference, device=args.device)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
