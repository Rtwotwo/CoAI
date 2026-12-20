"""Warm up a tiny Qwen policy on a local lookup task, then train from tool traces.

The integer grammar avoids tokenizer downloads. IDs 5 and 6 identify keys.
Only the local lookup capability is granted. Observations stay in attention
while assistant tokens alone contribute to both supervised and GRPO losses.
"""

import torch
from torch.nn import functional as F

from coai import Qwen3Config, Qwen3ForCausalLM
from coai.harness import Action, AgentHarness, AgentProtocol, generate_agent
from coai.rl import AgentGRPOTrainer, GRPOConfig


TURN, EOS, LOOKUP, RESULT = 1, 2, 3, 4
TABLE = {5: 8, 6: 9}


def parse_turn(tokens):
    if len(tokens) == 2 and tokens[0] == LOOKUP and tokens[1] in TABLE:
        return Action("lookup", {"key": tokens[1]})
    return str(tokens[0]) if len(tokens) == 1 else "invalid"


def reward(traces):
    """Pay for the requested lookup and the correct final answer together."""
    values = []
    for trace in traces:
        expected = str(TABLE[trace.prompt[-1]])
        observed = any(e.outcome == "ok" and e.observation == expected for e in trace.result.events)
        values.append(float(observed and trace.result.answer == expected))
    return torch.tensor(values)


def main():
    torch.manual_seed(6)
    model = Qwen3ForCausalLM(Qwen3Config(
        vocab_size=12, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8,
    ))
    prompts = torch.tensor([[10, key] for key in TABLE])
    demonstrations = torch.tensor([
        [10, k, LOOKUP, k, TURN, RESULT, v, v, EOS] for k, v in TABLE.items()
    ])
    labels = demonstrations[:, 1:].clone()
    labels[:, [0, 4, 5]] = -100
    optimizer = torch.optim.AdamW(model.parameters(), lr=.008)
    for _ in range(20):
        logits = model(demonstrations[:, :-1])
        loss = F.cross_entropy(logits.flatten(0, 1), labels.flatten())
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    agent = AgentHarness({"lookup": lambda key: str(TABLE[key])}, max_calls=1, max_steps=2)
    protocol = AgentProtocol(TURN, parse_turn, lambda e: [RESULT, int(e.observation)], max_context_tokens=16)
    traces = generate_agent(model, prompts, agent, protocol, max_new_tokens=8, eos_token_id=EOS)
    for trace in traces:
        print("Answer", trace.result.answer, "tool calls", trace.result.calls)
        print("Transcript", trace.response, "actions", trace.action_mask)

    settings = GRPOConfig(group_size=6, max_new_tokens=8, epochs=1, batch_size=12,
                          temperature=1.6, eos_token_id=EOS)
    trainer = AgentGRPOTrainer(model, torch.optim.AdamW(model.parameters(), lr=.0001), settings)
    batch = trainer.collect_agent(prompts, agent, protocol, reward,
                                  generator=torch.Generator().manual_seed(19))
    print("Rewards", batch.rollout.rewards.tolist())
    print("Update", trainer.update(batch.rollout))


if __name__ == "__main__":
    main()
