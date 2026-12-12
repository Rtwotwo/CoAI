"""Build, train and restore three token model families through task factories."""

from tempfile import TemporaryDirectory

import torch

from coai import (
    AutoConfig, AutoModelForCausalLM, AutoModelForMaskedLM, AutoModelForSeq2SeqLM,
    AutoModelForSequenceClassification, AutoModelForTokenClassification,
    BertConfig, GPT2Config, T5Config,
)
from coai.optim import build_optimizer


def main() -> None:
    torch.manual_seed(29)
    torch.set_num_threads(1)
    ids = torch.randint(3, 47, (2, 9))
    classes = torch.tensor([1, 0])
    tags = torch.randint(3, (2, 9))
    # Replace the supervised token with a caller-selected mask symbol.
    masked = ids.clone()
    masked[:, 2] = 2
    labels = torch.full_like(ids, -100)
    labels[:, 2] = ids[:, 2]
    text = dict(vocab_size=47, dim=24, heads=4, hidden_dim=48, dropout=0.0)
    gpt = GPT2Config(**text, layers=2, max_positions=48)
    bert = BertConfig(**text, layers=2, num_labels=3)
    t5 = T5Config(**text, encoder_layers=2, decoder_layers=1)
    for factory, config, inputs, targets in (
        (AutoModelForCausalLM, gpt, ids, ids),
        (AutoModelForMaskedLM, bert, masked, labels),
        (AutoModelForSequenceClassification, bert, ids, classes),
        (AutoModelForTokenClassification, bert, ids, tags),
        (AutoModelForSeq2SeqLM, t5, ids, ids[:, :4]),
    ):
        model = factory.from_config(config)
        optimizer = build_optimizer(model, "adamw", lr=0.0003)
        loss = model.loss(inputs, targets)
        loss.backward()
        optimizer.step()
        model.eval()
        with TemporaryDirectory() as folder:
            model.save_pretrained(folder)
            assert AutoConfig.from_pretrained(folder) == config
            restored = factory.from_pretrained(folder)
            arguments = (inputs, model.shift_right(targets)) if config is t5 else (inputs,)
            torch.testing.assert_close(model(*arguments), restored(*arguments))
            if factory in (AutoModelForCausalLM, AutoModelForSeq2SeqLM):
                torch.testing.assert_close(model.generate(inputs, 3), restored.generate(inputs, 3))
        print(type(model).__name__, "loss", round(loss.item(), 4))


if __name__ == "__main__":
    main()
