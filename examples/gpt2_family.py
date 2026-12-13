"""Train and inspect a tiny GPT-2 without a tokenizer or downloaded checkpoint."""

from tempfile import TemporaryDirectory

import torch

from coai import AutoModelForCausalLM, AutoModelForQuestionAnswering, GPT2Config


def main() -> None:
    """Exercise both training and request-local inference on synthetic token IDs."""
    torch.manual_seed(12)
    torch.set_num_threads(1)
    config = GPT2Config(
        vocab_size=97,
        dim=32,
        heads=4,
        layers=2,
        hidden_dim=64,
        max_positions=64,
        attention_backend="sdpa",
    )
    model = AutoModelForCausalLM.from_config(config)
    model.gradient_checkpointing_enable()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    tokens = torch.randint(0, config.vocab_size, (2, 16))
    labels = tokens.clone()
    labels[:, :4] = -100
    loss = model.loss(tokens, labels)
    loss.backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    print(f"Training loss {loss.item():.6f}")

    model.gradient_checkpointing_disable()
    model.eval()
    with torch.no_grad():
        # Asking for attention maps selects the explicit attention path.
        result = model.inspect(tokens, output_attentions=True, output_hidden_states=True)
        assert len(result.attentions) == config.layers
        assert not result.attentions[0].triu(1).any()
        print("Layer 0 attention", tuple(result.attentions[0].shape))

        # A second suffix can reuse the original prefix independently.
        prefix, cache = model.decode(tokens[:, :9])
        suffix, _ = model.decode(tokens[:, 9:], cache)
        torch.testing.assert_close(torch.cat((prefix, suffix), dim=1), result.logits)
        alternative = tokens[:, 9:].flip(1)
        branch, _ = model.decode(alternative, cache)
        joined = torch.cat((tokens[:, :9], alternative), dim=1)
        torch.testing.assert_close(branch, model(joined)[:, 9:])
        print("Generated IDs", model.generate(tokens[:1, :5], max_new_tokens=3).tolist())

        with TemporaryDirectory() as folder:
            model.save_pretrained(folder)
            restored = AutoModelForCausalLM.from_pretrained(folder)
            torch.testing.assert_close(restored(tokens), result.logits)

    # Transfer only the trained backbone. The span projection starts from scratch.
    qa = AutoModelForQuestionAnswering.from_config(config)
    qa.transformer.load_state_dict(model.transformer.state_dict())
    span_loss = qa.loss(tokens, torch.tensor([2, 3]), torch.tensor([6, 9]))
    span_loss.backward()
    print(f"Span loss {span_loss.item():.6f}")


if __name__ == "__main__":
    main()
