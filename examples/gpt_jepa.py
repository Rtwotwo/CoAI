"""Train a GPT story classifier and JEPA models with synthetic inputs.

Run locally with python examples/gpt_jepa.py --device cpu or --device cuda.
The original papers and source layouts are listed in docs/gpt_jepa.md.
"""

import argparse

import torch

import coai
from coai.components.jepa import AttentiveClassifier, FrozenEncoderProbe
from coai.harness import JEPAHarness, JEPASettings
from coai.models.language.gpt1 import pack_story_choices


def train_story_classifier(device):
    ids, valid, positions = pack_story_choices(
        [[1, 2, 3], [6, 4]], [[[1], [2, 3]], [[4, 5], [6]]],
        start_id=29, delimiter_id=30, classify_id=31, pad_id=0, max_length=11, device=device,
    )
    config = coai.GPT1Config(32, dim=24, heads=3, layers=2, hidden_dim=48, max_positions=11)
    model = coai.AutoModelForMultipleChoice.from_config(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    labels = torch.tensor([1, 0], device=device)
    out = model(ids, valid=valid, choice_positions=positions, labels=labels)
    out.loss.backward()
    optimizer.step()
    print("GPT joint loss", out.loss.item(), "choice", out.choice_loss.item(), "LM", out.lm_loss.item())


def train_predictor(config, inputs, options):
    model = coai.AutoModelForPreTraining.from_config(config).to(inputs.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    harness = JEPAHarness(model, optimizer, JEPASettings(total_updates=4))
    metrics = harness.step(inputs.split(2), mask_options=options)
    print(config.model_type, metrics)
    return model


def train_probe(backbone, clips):
    classifier = AttentiveClassifier(backbone.config.dim, 2, 3, depth=2, checkpointing=True)
    # This example ends pretraining before it freezes the target encoder.
    probe = FrozenEncoderProbe(backbone, classifier).to(clips.device).train()
    optimizer = torch.optim.AdamW(classifier.parameters(), lr=1e-4)
    labels = torch.arange(len(clips), device=clips.device) % 3
    loss = torch.nn.functional.cross_entropy(probe(clips), labels)
    loss.backward()
    optimizer.step()
    print("Attentive classifier", loss.item())


def main(device):
    torch.manual_seed(17)
    train_story_classifier(device)
    options = dict(dim=32, hidden_dim=64, heads=4, layers=2, predictor_dim=16,
                   predictor_heads=2, predictor_layers=1, patch_size=4, reference_vit=True)
    images = torch.randn(3, 3, 24, 24, device=device)
    clips = torch.randn(3, 4, 3, 24, 24, device=device)
    train_predictor(coai.IJepaConfig(**options), images, {"blocks": 3})
    video = train_predictor(coai.VJEPAConfig(**options, mask_tokens=2), clips, {"blocks": 2})
    loss = video.multiscale_loss(clips, [
        {"blocks": 4, "spatial_scale": (.1, .15)},
        {"blocks": 1, "spatial_scale": (.5, .7)},
    ])
    print("Multiscale prediction", loss.item())
    train_probe(video.teacher, clips)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    main(parser.parse_args().device)
