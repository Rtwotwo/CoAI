"""Exercise shared prefixes, partial tail copies and capacity limits on CPU."""

import torch

from coai import CausalLM, DecoderConfig
from coai.inference import PagedDecoder
from coai.nn import NGramConfig


@torch.no_grad()
def main() -> None:
    torch.manual_seed(7)
    torch.set_num_threads(1)
    for heads in (1, 2, 4):
        model = CausalLM(DecoderConfig(
            64, dim=32, hidden_dim=64, heads=4, kv_heads=heads, layers=2,
            patterns=("dense", "nope"), attention_steps=2, depth_steps=2,
            ngram=NGramConfig(buckets=37), output_gate=True,
        )).eval()
        pool = PagedDecoder(model, page_size=4, capacity=6)
        prefix = torch.randint(64, (1, 7))
        torch.testing.assert_close(pool.append("root", prefix), model(prefix))
        pool.fork("root", "branch")
        assert pool.free_pages == 4
        largest = 0.0
        for name, count in (("branch", 6), ("root", 3)):
            suffix = torch.randint(64, (1, count))
            actual = pool.append(name, suffix)
            expected = model(torch.cat((prefix, suffix), dim=1))[:, -count:]
            torch.testing.assert_close(actual, expected, rtol=2e-4, atol=2e-5)
            largest = max(largest, (actual - expected).abs().max().item())
        try:
            pool.append("root", torch.zeros(1, 12, dtype=torch.long))
        except MemoryError:
            assert pool.length("root") == 10 and pool.free_pages == 0
        else:
            raise AssertionError("Expected capacity limit")
        print(f"KV heads={heads}, maximum error={largest:.3g}, live bytes={pool.live_bytes}")
        pool.release("root")
        pool.release("branch")
        assert pool.free_pages == 6


if __name__ == "__main__":
    main()
