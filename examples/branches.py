"""Share one image and video prompt, then continue a chosen text branch."""

import torch

from coai import AutoConfig, AutoModelForImageTextToText, Qwen3VLProcessor
from coai.generation import MultimodalPrefixCache
from coai.harness import MultimodalHarness
from coai.models.vision_language.qwen3_vl import Video


@torch.no_grad()
def main():
    torch.manual_seed(172)
    torch.set_num_threads(1)
    cfg = AutoConfig.for_model("qwen3_vl")
    model = AutoModelForImageTextToText.from_config(cfg).eval()
    image = torch.randn(3, 16, 24)
    clip = Video(torch.randn(3, 3, 16, 16), [[19], [22]])
    batch = Qwen3VLProcessor(cfg)([[[1], image, clip, [2, 3]], [[1, 4, 5]]])
    harness = MultimodalHarness(model, chunk_size=4)
    tree = MultimodalPrefixCache(model, max_bytes=1 << 20, max_feature_bytes=1 << 20)
    prompt = harness.prepare(batch, prefix_cache=tree, namespace="example")
    ids = torch.tensor([[11, 12, 13], [8, 9, -100], [10, -100, -100], [6, 7, -100]])
    branches = harness.fork(prompt, ids, lengths=[3, 2, 1, 2], owners=[0, 1, 0, 0], max_tokens=12)
    print("prompt cursors", prompt.statistics.next_positions)
    print("branch groups", branches.groups)
    print("private KV bytes", branches.private_kv_bytes)

    chosen = 2
    cache = branches.materialize(model, chosen)
    # This tiny model is randomly initialized. Mask media markers before
    # taking an argmax so that only text is passed into ordinary decode.
    scores = branches.logits[chosen].clone()
    scores[list(cfg.media_ids)] = -torch.inf
    token = scores.argmax().reshape(1, 1)
    logits, state = model.decode(token, cache)
    control = prompt.cache.select(torch.tensor([branches.owners[chosen]]))
    reference, _ = model.decode(torch.cat((ids[chosen:chosen + 1, :branches.lengths[chosen]], token), 1), control)
    torch.testing.assert_close(logits[:, 0], reference[:, -1], atol=1e-5, rtol=3e-5)
    print("generated", token.item(), "next position", state.next_position.item())


if __name__ == "__main__":
    main()
