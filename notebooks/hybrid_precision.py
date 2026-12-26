"""Localize greedy disagreements on the changed-image request in the CoAI trace.

This diagnostic targets CoAI Qwen3.5 image-to-text models. It isolates the
vision batch, decoder partitions and cross-request feature reuse while
holding answer IDs, encoded pixels and rotary positions fixed.

References
----------
https://huggingface.co/Qwen/Qwen3.5-0.8B/tree/2fc06364715b967f1860aea9cf38778875588b17
https://github.com/huggingface/transformers/blob/v5.5.4/src/transformers/models/qwen3_5/modeling_qwen3_5.py
"""

import argparse
from dataclasses import replace
import json
from pathlib import Path

import torch

from coai import AutoConfig, AutoModelForImageTextToText
from coai.checkpoint_utils import checkpoint_files, read_weights
from coai.generation import MultimodalPrefixCache
from coai.harness import build_hybrid_workload
from coai.harness.hybrid_benchmark import _full
from coai.models.vision_language.qwen3_vl.vision import VisualFeatures
from coai.models.vision_language.qwen3_5_vl import Qwen3_5ForConditionalGeneration


def max_abs(left, right):
    """Reduce in FP32, including logits that did not win."""
    if left.shape != right.shape:
        raise AssertionError("Only aligned tensors may be compared")
    return (left.float() - right.float()).abs().max().item()


def describe(logits, reference):
    """Use argmax for the winner because topk need not preserve ties."""
    if not torch.isfinite(logits).all():
        raise AssertionError("Invalid logits")
    top = logits.argmax(-1)
    runner = logits.clone().scatter_(-1, top.unsqueeze(-1), -torch.inf).argmax(-1)
    score = logits.gather(-1, top.unsqueeze(-1)).squeeze(-1)
    second = logits.gather(-1, runner.unsqueeze(-1)).squeeze(-1)
    return dict(
        winners=top[0].tolist(), runner_up=runner[0].tolist(),
        margin=(score - second)[0].tolist(),
        changed=(top != reference.argmax(-1))[0].nonzero().flatten().tolist(),
        logit_error=max_abs(logits, reference),
    )


def answer_logits(model, request, first, cache):
    """Use the same answer tokens even if greedy scores disagree."""
    later, _ = model.decode(request.answer[:, :-1], cache)
    return torch.cat((first[:, None], later), dim=1).float()


def partitions(model, request, projected, spans):
    """Feed the same visual vectors to a joint or partitioned decoder.

    Each span ends at an image delimiter or the last question token.
    Running the backbone directly lets the test pin visual vectors without
    sharing any language states between experiments.
    """
    prompt = request.prompt
    cache = None
    start = seen = images = 0
    histories, positions = [], []
    for end, count in spans:
        ids = prompt["input_ids"][:, start:end]
        slots = int((ids == model.config.image_token_id).sum())
        kwargs = {}
        if count:
            kwargs = dict(
                image_grid_thw=prompt["image_grid_thw"][images:images + count],
                image_features=VisualFeatures(projected[seen:seen + slots], ()),
            )
        output = model.model._inspect(
            ids, use_cache=True, past_key_values=cache, append_media=True,
            output_hidden_states=True, **kwargs,
        )
        histories.append(output.hidden_states)
        positions.append(output.position_ids)
        cache = output.past_key_values
        start = end
        images += count
        seen += slots
    assert seen == len(projected) and start == prompt["input_ids"].size(1)
    history = [torch.cat(parts, dim=1) for parts in zip(*histories, strict=True)]
    first = model.lm_head(history[-1][:, -1])
    return answer_logits(model, request, first, cache), history, torch.cat(positions, dim=-1)


def exercise_store(model, before, changed, policy, mode):
    """Measure a cold insert, a changed first image and an exact repeat."""
    store = MultimodalPrefixCache(
        model, block_size=128, max_prefill_tokens=512, hybrid_policy=policy,
        max_bytes=256 << 20, max_feature_bytes=0 if mode == "off" else 4 << 20,
    )
    if mode == "warm":
        store.prefill(before.prompt, namespace=before.namespace)
    result = store.prefill(changed.prompt, namespace=changed.namespace)
    assert result.usage.matched_tokens == (0,)
    assert result.usage.projected_hits == int(mode == "warm")
    logits = answer_logits(model, changed, result.logits, result.cache)
    repeat = store.prefill(changed.prompt, namespace=changed.namespace)
    assert repeat.usage.matched_tokens == result.usage.valid_tokens
    repeated = answer_logits(model, changed, repeat.logits, repeat.cache)
    return logits, dict(projected_hits=result.usage.projected_hits,
                        exact_repeat_error=max_abs(logits, repeated))


@torch.no_grad()
def diagnose(model, rows):
    """Build paired controls that each change one part of the execution."""
    before, changed = rows["short_images"], rows["image_change"]
    prompt = changed.prompt
    grid = prompt["image_grid_thw"]
    pixels = prompt["pixel_values"]
    ids = prompt["input_ids"]
    lengths = grid.prod(-1).tolist()
    assert len(lengths) == 2
    ends = (ids[0] == model.config.vision_end_token_id).nonzero().flatten().add(1).tolist()
    assert len(ends) == 2 and ends[-1] < ids.size(1)
    joint = model.model.visual(pixels, grid).embeddings
    separate = torch.cat([
        model.model.visual(part, grid[i:i + 1]).embeddings
        for i, part in enumerate(pixels.split(lengths))
    ])
    reference, _ = _full(model, changed)
    direct = answer_logits(model, changed, *model.prefill(**prompt))
    cases = {"full": describe(reference, reference), "direct": describe(direct, reference)}
    variants = {"full": reference, "direct": direct}
    layouts = {
        "joint": [(ids.size(1), 2)],
        "after_first": [(ends[0], 1), (ids.size(1), 1)],
        "after_second": [(ends[1], 2), (ids.size(1), 0)],
        "both": [(ends[0], 1), (ends[1], 1), (ids.size(1), 0)],
    }
    for source, features in (("joint", joint), ("separate", separate)):
        for name, spans in layouts.items():
            logits, history, positions = partitions(model, changed, features, spans)
            if name == "joint":
                original, geometry = history, positions
            assert torch.equal(geometry, positions)
            errors = [max_abs(a, b) for a, b in zip(history, original, strict=True)]
            assert errors[0] == 0.0
            key = f"vision_{source}_decoder_{name}"
            variants[key] = logits
            cases[key] = dict(describe(logits, reference), hidden_error_by_depth=errors)
    torch.testing.assert_close(variants["vision_joint_decoder_joint"], direct, atol=0, rtol=0)
    for policy in ("all", "adaptive", "media", "terminal"):
        for mode in ("off", "cold", "warm"):
            logits, usage = exercise_store(model, before, changed, policy, mode)
            key = f"{policy}_{mode}"
            variants[key] = logits
            cases[key] = dict(describe(logits, reference), **usage)
            if usage["exact_repeat_error"] != 0:
                raise AssertionError(f"Exact cache reuse changed the logits for {key}")
            if mode == "warm":
                cases[key]["cold_error"] = max_abs(logits, variants[f"{policy}_cold"])
    return dict(vision_error=max_abs(joint, separate), cases=cases), variants


def print_report(result):
    """Show the most sensitive position and disagreement counts for each case."""
    cases = result["stored"]["cases"]
    baseline = cases["full"]
    column = min(range(len(baseline["margin"])), key=baseline["margin"].__getitem__)
    print(f'{result["model_type"]} | {result["device"]} | {result["attention_backend"]}')
    print(f'Closest stored reference race at answer position {column + 1}')
    print("Case                                  ID   margin  FP32 ID   margin  flips   max error")
    for name, row in cases.items():
        precise = result["fp32"]["cases"][name]
        print(
            f'{name:35} {row["winners"][column]:6} {row["margin"][column]:8.5f}'
            f' {precise["winners"][column]:8} {precise["margin"][column]:8.5f}'
            f' {len(row["changed"]):6} {row["logit_error"]:11.4g}'
        )
    print("Flips and max error compare stored scores to the full stored pass over all positions.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--backend", choices=("eager", "sdpa"), default="eager")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.device == "cpu":
        torch.set_num_threads(1)
    torch.manual_seed(35)
    if args.checkpoint:
        config = AutoConfig.from_pretrained(args.checkpoint)
        if config.model_type != "qwen3_5":
            parser.error("Supply a dense Qwen3.5 multimodal checkpoint")
        model = Qwen3_5ForConditionalGeneration.from_state_dict(
            replace(config, attention_backend=args.backend),
            read_weights(checkpoint_files(args.checkpoint)), device=args.device,
        )
    else:
        config = AutoConfig.for_model("qwen3_5", attention_backend=args.backend)
        model = AutoModelForImageTextToText.from_config(config).to(args.device)
    assert model.config.attention_backend == model.config.text_config.attention_backend == args.backend
    model.eval()
    # The short images and answer IDs do not depend on the long context.
    rows = {r.name: r for r in build_hybrid_workload(model, context_tokens=64, seed=35)}
    device = model.embedding.weight.device
    result = dict(
        device=torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
        torch=str(torch.__version__), checkpoint_supplied=bool(args.checkpoint), seed=35,
        model_type=model.config.model_type, attention_backend=model.config.attention_backend,
        embedding_dtype=str(model.embedding.weight.dtype),
        matmul_tf32=torch.backends.cuda.matmul.allow_tf32, conv_tf32=torch.backends.cudnn.allow_tf32,
    )
    result["stored"], stored = diagnose(model, rows)
    # Release all prefix stores before promoting the model in place.
    result["fp32"], fp32 = diagnose(model.float(), rows)
    for name, logits in stored.items():
        result["stored"]["cases"][name]["vs_fp32_full"] = dict(
            changed=(logits.argmax(-1) != fp32["full"].argmax(-1))[0].nonzero().flatten().tolist(),
            logit_error=max_abs(logits, fp32["full"]),
        )
    output = json.dumps(result, indent=2, allow_nan=False)
    if args.output:
        args.output.write_text(output + "\n", encoding="utf-8")
    print_report(result)


if __name__ == "__main__":
    main()
