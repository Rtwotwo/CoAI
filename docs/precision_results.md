# When should a visual decoder replay a prediction in FP32?

[Run the harness](precision_replay.md) · [Raw measurements](benchmarks/precision-replay-3060.json) · [Compare with live decoding](live.md)

On this fixture, prefix reuse preserved every BF16 winner. Comparing those
winners with an uncached FP32 pass changed 38 of 432 decisions. Replaying
only exact ties recovered four. A 0.01 cutoff recovered 19 and required
50 additional forwards across 108 requests. None of these counts measures
whether the answers are correct.

## Reproduce

```sh
coai-bench precision-replay --family smolvlm --device cuda --groups 4 --output smol.json
coai-bench precision-replay --family internvl --device cuda --groups 4 --output intern.json
coai-bench precision-replay --family mistral3 --device cuda --groups 4 --output mistral.json
```

The archive contains those three reports in order. Each family used tiny
random models and synthetic prompts with seeds 17, 29 and 43. Four triples
per seed cover an initial prompt, a follow-up and one edited frame.
Score four positions per request with fixed histories so a changed winner
cannot shift later comparisons. The device was an RTX 3060 Laptop GPU with
PyTorch 2.5.1+cu121. Latency fields describe this run only.

| Family | Private vs shared BF16 disagreements | BF16 vs FP32 disagreements | Recovered at ties | Recovered at gap ≤ 0.01 | Requests replayed at 0.01 |
| --- | ---: | ---: | ---: | ---: | ---: |
| SmolVLM | 0/144 | 34/144 | 2 | 15 | 16/36 |
| InternVL | 0/144 | 1/144 | 1 | 1 | 15/36 |
| Mistral3 | 0/144 | 3/144 | 1 | 3 | 19/36 |

The 0.01 policy still missed 19 changes on SmolVLM. InternVL recovered
the same single change with one call at ties and 15 calls at 0.01.
The reported gaps depend on the scale of each model's logits. Calibrate
a policy on separate prompts and weights before deploying it. The FP32
control also changes how the sequence is evaluated, so this comparison
does not isolate a particular rounding operation.
