"""Run a small joint language-model update and hierarchical planning trial offline."""

import argparse

import torch

import coai
from coai.components.llm_jepa import LLMJEPA
from coai.models.world_models.hjepa import (
    Episode, EpisodeClips, Transition, WorldTrainer, evaluate_forecasts, evaluate_planning, summarize_planning,
)


def train_decoder(device: str) -> None:
    """Use the same paired sequences with four different causal backbones."""
    tokens = torch.randint(0, 61, (3, 12), device=device)
    common = dict(vocab_size=64, dim=32, hidden_dim=64, layers=2, heads=4, max_positions=32)
    for config in (
        coai.GPT1Config(**common),
        coai.GPT2Config(**common),
        coai.GPT3Config(**common, window=4, block_size=3),
        coai.GptOssConfig(64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                          num_attention_heads=4, num_key_value_heads=2, num_local_experts=4,
                          head_dim=8, sliding_window=4),
    ):
        decoder = coai.AutoModelForCausalLM.from_config(config)
        objective = LLMJEPA(decoder, predictor_ids=(62, 63), weight=0.2).to(device)
        optimizer = torch.optim.AdamW(objective.parameters(), lr=3e-4)
        output = objective(tokens, tokens[:, :6], tokens[:, 6:])
        output.loss.backward()
        optimizer.step()
        decoder.eval()
        prompt = tokens[:, :6]
        generated = decoder.generate(prompt, max_new_tokens=2)
        assert torch.equal(generated[:, :6], prompt)
        print(config.model_type, "LM", round(output.generation.item(), 4),
              "alignment", round(output.alignment.item(), 4), "output", tuple(generated.shape))


def make_episode(length: int) -> Episode:
    """Generate a 2D random walk with an exact action-observation pairing."""
    actions = torch.rand(length - 1, 2) * 2 - 1
    states = torch.cat([torch.zeros(1, 2), actions.cumsum(0) * 0.1])
    return Episode(states, actions)


def train_world(device: str) -> None:
    config = coai.HJEPAConfig(
        observation_dim=2, action_dim=2, dim=32, hidden_dim=64, predictor_layers=1,
        macro_dim=4, projections=16, inverse_weight=0.1, strides=(2, 2), windows=(1, 1),
    )
    model = coai.AutoModelForWorldModeling.from_config(config).to(device)
    data = EpisodeClips([make_episode(24) for _ in range(5)], config)
    trainer = WorldTrainer(model, torch.optim.AdamW(model.parameters()), seed=5)
    report = trainer.train_step(data, 4)
    print("H-JEPA transitions", [level.transitions for level in report.levels])
    sample = make_episode(13)
    forecasts = evaluate_forecasts(model, [Episode(sample.observations[None], sample.actions[None])])
    print("MSE at primitive offsets", [(f.offsets.tolist(), f.open_loop.tolist()) for f in forecasts])

    start = torch.zeros(2, 2, device=device)
    goal = torch.tensor([[0.2, 0.1], [-0.3, 0.2]], device=device)

    def move(rows, position, action):
        observed = position + action * 0.1
        success = (observed - goal[rows]).norm(dim=1) <= 0.05
        return Transition(observed, torch.zeros_like(success), success)

    trace = evaluate_planning(
        model, start, goal, move, max_steps=3, candidates=8, elites=2, iterations=2, horizon=3,
    )
    print("Toy simulator smoke test", summarize_planning([trace]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(42)
    print("Local models", len(coai.list_architectures()), "milestones", len(coai.list_lineage()))
    train_decoder(args.device)
    train_world(args.device)
