"""Train HRM-Text and verify the KV layout under chunked prefill."""

import torch

from coai import AutoConfig, AutoModelForCausalLM
from coai.harness import LongContextHarness


def main():
    torch.manual_seed(42)
    config = AutoConfig.for_model("hrm_text", L_bp_cycles=(0, 3))
    model = AutoModelForCausalLM.from_config(config)
    ids = torch.randint(3, config.vocab_size, (2, 34))
    segments = torch.zeros_like(ids)
    segments[:, :16] = 1
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    loss = model.loss(ids, token_type_ids=segments, vocab_chunk_size=32)
    loss.backward()
    optimizer.step()
    model.eval()
    # The generic long-context benchmark uses ordinary causal prompts.
    report = LongContextHarness(model, chunk_size=8, warmup=0, repeats=1).run(ids[:1], lengths=[7, 8, 9, 32])
    if not report["passed"]:
        raise RuntimeError(report)
    print("schedule", config.schedule, "training loss", float(loss.detach()))
    for row in report["results"]:
        print(row["length"], "tokens use", row["kv_bytes"], "KV bytes")
    # For a bidirectional question the entire prefix has to be visible at once.
    logits, snapshot = model.prefill(ids[:, :16], token_type_ids=segments[:, :16])
    next_id = logits.argmax(-1, keepdim=True)
    _, updated = model.decode(next_id, snapshot)
    print("answer starts", next_id.tolist(), "new length", updated.length)


if __name__ == "__main__":
    main()
