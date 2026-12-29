"""Replay partial visual overlap with Mllama and a fixed set of answers.

Every path is checked against raw-pixel teacher forcing before timing.
Report separate costs for the retained bank, logical image KV, address
metadata, prefill workspace and scoring multiple answers from one prefix.
"""

import argparse
import json
from pathlib import Path

import torch

from ...inference import MllamaImageCache
from ...models import AutoConfig, AutoModelForImageTextToText, MllamaProcessor
from ..kv.precision_replay import _fp32_math
from .cross_benchmark import _check
from .multimodal_benchmark import _measure


def _rows(images, question):
    """The union has six tiles. The longest row has five including repeats."""
    a, b, c, d, e = images
    return [
        [a, b, question], [c, [5], a, question], [a, d, a, question],
        [b, e, question], [a, c, b, question], [d, [9], e, c, question], [[10], question],
    ]


def _teacher(model, rows, candidates):
    """Compute each answer independently, with no prefix or image cache."""
    processor = MllamaProcessor(model.config)
    logits = []
    device = candidates.device
    for answer in candidates.transpose(0, 1):
        complete = [row + [tokens] for row, tokens in zip(rows, answer.tolist(), strict=True)]
        inputs = {key: value.to(device) for key, value in processor(complete).items()}
        logits.append(model(**inputs)[:, -answer.size(-1) - 1:].clone())
        visible = inputs["cross_attention_mask"][:, -1].flatten(1).sum(-1)
    return torch.stack(logits, dim=1), visible


def _run(model, images, question, answers, gold, visible, block, warmup, repeats):
    """Measure one layout after warming the store and checking visibility."""
    cache = MllamaImageCache(
        model, max_bytes=128 << 20, max_prepared_image_bytes=128 << 20,
        share_rows=True, indexed_tile_block=block,
    )
    handles = cache.prepare_images(images, namespace="replay")
    requests = _rows(handles, question)

    def prefill():
        return cache.prefill(requests, namespace="replay")

    first, state = prefill()
    memory = state.memory
    index = memory.tile_index
    if memory.shared_rows or (index is None) != (block is None):
        raise AssertionError("Partial overlap did not select the requested layout")
    if not torch.equal(state.last_route.sum(-1), visible):
        raise AssertionError("Final tile visibility changed")
    if index is not None and index.tiles != 6:
        raise AssertionError("The projected bank did not deduplicate image occurrences")
    result = dict(
        tile_block=block, logical_kv_bytes=memory.kv_bytes, storage_bytes=memory.storage_bytes,
        index_bytes=0 if index is None else index.nbytes,
        bank_tiles=memory.slot_ids.numel() if index is None else index.tiles,
        logical_tiles=memory.slot_ids.numel(), boundary_error=_check(first, gold[:, 0, 0]),
    )
    step, branch = model.decode(answers[:, 0, :1], state)
    tail, advanced = model.decode(answers[:, 0, 1:], branch)
    if branch.memory is not memory or advanced.memory is not memory:
        raise AssertionError("Continuation replaced the issued image bank")
    result["decode_error"] = _check(torch.cat((step, tail), dim=1), gold[:, 0, 1:])
    result["branch_error"] = _check(model.branch_logits(answers, state), gold[:, :, 1:])
    del first, step, branch, tail, advanced
    misses = cache.info().misses
    result["branches"] = _measure(lambda: model.branch_logits(answers, state), answers.device, warmup, repeats)
    del state, memory, index
    result["prefill"] = _measure(prefill, answers.device, warmup, repeats)
    if cache.info().misses != misses:
        raise AssertionError("Timing included cold vision encoding")
    return result


@torch.no_grad()
def benchmark_image_index(
    *, device="cpu", tile_size=32, patch_size=4, tokens=32, blocks=(1, 2, 5),
    warmup=1, repeats=3, seed=173,
):
    """Compare the existing private fallback, streamed reads and full gathers.

    The model is randomly initialized. Positive image gates ensure that the
    logits can reveal incorrect media routing. Each block size describes
    the number of logical tiles read per key/value chunk, independently of
    the text query chunk size. Timings exclude CPU image registration.
    """
    if (not isinstance(blocks, (tuple, list)) or not blocks
            or any(type(b) is not int or b <= 0 for b in blocks) or len(blocks) != len(set(blocks))):
        raise ValueError("Choose distinct positive tile block sizes")
    if (any(type(x) is not int for x in (tile_size, patch_size, tokens, warmup, repeats, seed))
            or not 8 <= tile_size <= 1024 or patch_size < 1 or tile_size % patch_size
            or tile_size // patch_size > 32 or not 1 <= tokens <= 8181 or warmup < 0 or repeats < 1):
        raise ValueError("Invalid image geometry, token count or timing options")
    target = torch.device(device)
    if target.type not in ("cpu", "cuda") or (target.type == "cuda" and not torch.cuda.is_available()):
        raise ValueError("Choose CPU or an available CUDA device")
    with _fp32_math(target), torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        config = AutoConfig.for_model(
            "mllama", vision_config=dict(image_size=tile_size, patch_size=patch_size),
            text_query_chunk_size=128, cross_query_chunk_size=128,
        )
        model = AutoModelForImageTextToText.from_config(config).to(device=target, dtype=torch.float32).eval()
        for name, parameter in model.named_parameters():
            if "gate" in name and parameter.ndim == 1:
                parameter.fill_(0.41)
        images = [torch.randn(3, tile_size, w * tile_size, dtype=torch.float32) for w in (2, 1, 1, 1, 1)]
        question = torch.randint(3, 119, (tokens,)).tolist()
        rows = _rows(images, question)
        answers = torch.randint(3, 119, (len(rows), 3, 4)).to(target)
        gold, visible = _teacher(model, rows, answers)
        cases = {}
        for block in (None, *blocks):
            layout = "private" if block is None else f"block_{block}"
            cases[layout] = _run(model, images, question, answers, gold, visible, block, warmup, repeats)
            measured = cases[layout]
            if (measured["logical_kv_bytes"] != cases["private"]["logical_kv_bytes"]
                    or measured["storage_bytes"] * measured["logical_tiles"]
                    != measured["logical_kv_bytes"] * measured["bank_tiles"]):
                raise AssertionError("Unexpected image projection accounting")
        return dict(
            model_type="mllama", synthetic=True, torch=str(torch.__version__), device=str(target),
            gpu=torch.cuda.get_device_name(target) if target.type == "cuda" else None,
            dtype="float32", tf32=False, seed=seed, threads=torch.get_num_threads(),
            tile_size=tile_size, patch_size=patch_size, question_tokens=tokens, rows=len(rows),
            choices=answers.size(1), answer_tokens=answers.size(2), warmup=warmup, repeats=repeats,
            visible_tiles=visible.tolist(), layouts=cases,
        )


def main(argv=None):
    """Run the replay without changing the caller's CPU thread count."""
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--blocks", nargs="+", type=int, default=argparse.SUPPRESS)
    for key in ("tile-size", "patch-size", "tokens", "warmup", "repeats", "seed"):
        parser.add_argument("--" + key, type=int, default=argparse.SUPPRESS)
    parser.add_argument("--output", type=Path)
    options = vars(parser.parse_args(argv))
    path = options.pop("output")
    threads = torch.get_num_threads()
    try:
        if path and path.exists():
            raise ValueError("Choose a new output file")
        torch.set_num_threads(1)
        payload = json.dumps(benchmark_image_index(**options), allow_nan=False, indent=2)
        if path:
            with path.open("x", encoding="utf-8") as stream:
                stream.write(payload + "\n")
    except (ValueError, OSError) as error:
        parser.error(str(error))
    finally:
        torch.set_num_threads(threads)
    print(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
