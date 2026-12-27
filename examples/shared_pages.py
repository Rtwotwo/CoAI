"""Share one picture and question, edit the suffix, and interrupt a reader."""

import argparse

import torch

from coai import AutoConfig, AutoModelForImageTextToText
from coai.inference import ContinuousBatcher, ContinuousLimits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(314)
    config = AutoConfig.for_model("qwen3_vl")
    model = AutoModelForImageTextToText.from_config(config).eval().to(args.device)
    engine = ContinuousBatcher(
        model, ContinuousLimits(2 << 20, max_active=3, resident_bytes=1 << 20),
        decode_backend="paged_cuda" if model.embedding.weight.is_cuda else "paged",
        page_size=8, share_prefix_pages=True,
    )
    image = torch.rand(3, 16, 32)

    def enqueue(name, last=35):
        engine.submit(name, [image, [33, 34] * 12 + [last]], namespace="album",
                      max_new_tokens=5, stop_token_ids=())

    enqueue("original")
    enqueue("duplicate")
    enqueue("edit", 36)
    first = engine.step()
    print("First step", engine.page_info())
    if not (first[1].matched_tokens == first[0].prompt_tokens
            and 0 < first[2].matched_tokens < first[2].prompt_tokens):
        raise RuntimeError("Expected an exact hit and a partial match")
    if not engine.cancel("original"):
        raise RuntimeError("The original request must still be active")
    enqueue("late")
    paths = {"duplicate": [], "late": []}
    events = list(first)
    while not engine.idle:
        events.extend(engine.step())
    for event in events:
        if event.request_id == "original" and event.index:
            raise RuntimeError("Received output after cancellation")
        if event.request_id in paths:
            paths[event.request_id].append(event.token_id)
    if paths["duplicate"] != paths["late"] or len(paths["late"]) != 5:
        raise RuntimeError("Readers diverged after the original request left")
    print("Completed", paths, engine.page_info())
    engine.clear_namespace("album")
    if engine.info().resident_bytes or engine.info().active_kv_bytes:
        raise RuntimeError("Leaked pages after clearing the namespace")


if __name__ == "__main__":
    main()
