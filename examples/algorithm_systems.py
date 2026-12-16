"""Train tiny CoAI models on synthetic data and check each numerical path.

Run with --device cuda to use the NVRTC AdamW update, online attention and
fused feed-forward activation. This script never downloads model weights.
"""

import argparse
from dataclasses import replace

import torch

from coai import (
    AutoModelForCausalLM, AutoModelForImageGeneration, AutoModelForPreTraining,
    DiTConfig, Gemma2Config, IJepaConfig, VJEPAConfig,
)
from coai.harness import JEPAHarness, JEPASettings, verify_decoder
from coai.models.self_supervised.vjepa import ActionConditionedPredictor
from coai.optim import build_optimizer
from coai.rl import ControlConfig, ControlTrainer, PrioritizedReplay, multi_step_batch


def decoder(device):
    """Train with standard attention, then switch only the inference backend."""
    cfg = Gemma2Config(
        vocab_size=97, hidden_size=48, num_hidden_layers=2, intermediate_size=96,
        num_attention_heads=4, num_key_value_heads=2, head_dim=12,
        sliding_window=8, query_pre_attn_scalar=12,
    )
    model = AutoModelForCausalLM.from_config(cfg).to(device)
    ids = torch.randint(1, 97, (2, 17), device=device)
    backend = "cuda" if device.type == "cuda" else "torch"
    optimizer = build_optimizer(model, "adamw", backend=backend)
    model.loss(ids).backward()
    optimizer.step()
    variant = replace(cfg, attention_backend="cuda" if device.type == "cuda" else "eager")
    inference = AutoModelForCausalLM.from_config(variant).to(device).eval()
    inference.load_state_dict(model.state_dict())
    print("Gemma 2", verify_decoder(inference, ids, oracle=model))


def images(device):
    """Train masked feature prediction and denoising on the same rectangular images."""
    images = torch.randn(3, 3, 16, 24, device=device)
    cfg = IJepaConfig(dim=32, heads=4, layers=1, hidden_dim=64, patch_size=4,
                      predictor_dim=16, predictor_heads=2, predictor_layers=1, target_blocks=2)
    net = AutoModelForPreTraining.from_config(cfg).to(device)
    trainer = JEPAHarness(net, build_optimizer(net, "lamb"), JEPASettings(total_updates=10))
    print("I-JEPA", trainer.step(images.split(2)))
    labels = torch.tensor([1, 2, 0], device=device)
    diffusion = DiTConfig(dim=32, heads=4, layers=2, hidden_dim=64, patch_size=4,
                          channels=3, classes=3, steps=100, prediction="velocity")
    net = AutoModelForImageGeneration.from_config(diffusion).to(device)
    optimizer = build_optimizer(net, "adabelief")
    for _ in range(3):
        optimizer.zero_grad(set_to_none=True)
        loss = net.loss(images, labels)
        loss.backward()
        optimizer.step()
    samples = net.eval().sample(torch.randn_like(images), labels, steps=8, guidance=1.5)
    assert samples.shape == images.shape and samples.isfinite().all()
    print("DiT", float(loss.detach()), tuple(samples.shape))


def video(device):
    """Score alternative plans with a frozen video feature encoder."""
    config = VJEPAConfig(dim=24, heads=3, layers=1, hidden_dim=48, patch_size=4,
                         predictor_dim=16, predictor_heads=2, predictor_layers=1)
    encoder = AutoModelForPreTraining.from_config(config).teacher.to(device)
    predictor = ActionConditionedPredictor(config, action_dim=2).to(device)
    optimizer = build_optimizer(predictor, "yogi")
    clip = torch.randn(2, 8, 3, 8, 8, device=device)
    actions = torch.randn(2, 3, 2, device=device)
    predictor.objective(encoder, clip, actions).loss.backward()
    optimizer.step()
    features = predictor.encode(encoder, clip)
    plans = torch.randn(2, 6, 3, 2, device=device)
    order, distances = predictor.rank_actions(features[:, 0], features[:, -1], plans)
    print("V-JEPA best candidate", order[:, 0].tolist(), distances.min(1).values.tolist())


def control(device):
    """Demonstrate episode-aware replay and delayed actor updates."""
    states = torch.randn(33, 4, device=device)
    actions = torch.randn(32, 2, device=device).tanh()
    rewards = -states[1:].square().sum(-1)
    terminal = torch.zeros(32, dtype=torch.bool, device=device)
    truncated = terminal.clone()
    terminal[15], truncated[-1] = True, True
    data = multi_step_batch(states[:-1], actions, rewards, states[1:], terminal, truncated)
    for method in ("sac", "iql", "td3", "td3_bc"):
        replay = PrioritizedReplay(128)
        replay.append(data)
        trainer = ControlTrainer(ControlConfig(4, 2, algorithm=method, hidden_dim=32), device=device)
        for _ in range(2):
            metrics = trainer.train_from_replay(replay, 16)
        print(method, metrics)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    opts = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(7)
    for run in (decoder, images, video, control):
        run(torch.device(opts.device))


if __name__ == "__main__":
    main()
