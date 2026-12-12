"""Select a public task API and verify local checkpoint reconstruction."""

from tempfile import TemporaryDirectory

import torch

from coai import (
    AutoConfig, AutoModel, AutoModelForCausalLM, AutoModelForImageClassification,
    CoAIConfig, EncoderConfig, ResNetConfig, ViTConfig,
)


def main() -> None:
    torch.manual_seed(17)
    torch.set_num_threads(1)
    text = CoAIConfig(64, dim=32, hidden_dim=64, heads=4, layers=2, patterns=("window", "gla"))
    tokens = torch.randint(64, (2, 11))
    images = torch.randn(2, 3, 32, 32)
    vit = ViTConfig(dim=32, hidden_dim=64, heads=4, layers=2, image_size=32, patch_size=8, num_labels=7)
    resnet = ResNetConfig(num_labels=7, depths=(1, 1), width=8)
    cases = [
        (AutoModel, text, tokens),
        (AutoModelForCausalLM, text, tokens),
        (AutoModel, EncoderConfig(32, 4, 64, 2), torch.randn(2, 11, 32)),
        (AutoModel, vit, images),
        (AutoModelForImageClassification, vit, images),
        (AutoModel, resnet, images),
        (AutoModelForImageClassification, resnet, images),
    ]
    for factory, config, inputs in cases:
        with TemporaryDirectory() as directory:
            model = factory.from_config(config).eval()
            model.save_pretrained(directory)
            assert AutoConfig.from_pretrained(directory) == config
            restored = factory.from_pretrained(directory)
            expected = model(inputs)
            torch.testing.assert_close(restored(inputs), expected, rtol=0, atol=0)
            print(f"{type(model).__name__}: {tuple(expected.shape)}")


if __name__ == "__main__":
    main()
