"""Stream visual answers, interrupt a live request and reuse its prompt."""

import argparse

import torch

from coai import AutoConfig, AutoModelForImageTextToText
from coai.inference import ContinuousBatcher, ContinuousLimits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(341)
    config = AutoConfig.for_model("llama4")
    model = AutoModelForImageTextToText.from_config(config).to(args.device).eval()
    limits = ContinuousLimits(max_kv_bytes=2 << 20, max_active=2, resident_bytes=1 << 20)
    engine = ContinuousBatcher(model, limits)
    image = torch.rand(3, 16, 32)
    prompt = [image, [41, 42]]

    def submit(name, row):
        engine.submit(name, row, namespace="demo", max_new_tokens=4, stop_token_ids=())

    submit("first", prompt)
    submit("second", [[31] * 13])
    first = engine.step()
    for event in first:
        print(event.request_id, event.index, event.token_id)
    if not engine.cancel("first"):
        raise RuntimeError("Expected an active request")
    submit("replay", prompt)
    while not engine.idle:
        for event in engine.step():
            if event.request_id == "first":
                raise RuntimeError("Received a stale token after cancellation")
            if event.request_id == "replay" and event.index == 0:
                if event.matched_tokens != event.prompt_tokens or event.token_id != first[0].token_id:
                    raise RuntimeError("Prefix replay disagrees with the original request")
            print(event.request_id, event.index, event.token_id, event.finish_reason)
    print(engine.info())
    engine.clear_namespace("demo")


if __name__ == "__main__":
    main()
