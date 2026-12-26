"""Train and stream a tiny Moshi model with synthetic codec IDs.

https://github.com/kyutai-labs/moshi/blob/main/moshi/moshi/models/lm.py
"""

import torch

from coai.models.audio_language.moshi import MoshiConfig, MoshiForConditionalGeneration


def main():
    torch.manual_seed(23)
    cfg = MoshiConfig()
    model = MoshiForConditionalGeneration(cfg)
    text = torch.randint(cfg.vocab_size, (1, 6))
    # In a dialogue application, encode each speaker separately with a causal codec.
    user, moshi = torch.randint(cfg.audio_vocab_size, (2, 1, cfg.num_codebooks, 6))
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    loss = model.loss(text, user, moshi)
    loss.backward()
    optimizer.step()
    print(f"Joint training loss {loss.item():.4f}")

    model.eval()
    state = None
    for tick, user_frame in enumerate(user.unbind(-1)):
        frame = model.generate_frame(user_frame, state)
        state = frame.state
        if frame.audio_codes is not None:
            # Only complete [batch, codebooks, 1] frames belong in a codec decoder.
            print(f"Tick {tick}  text {frame.text_ids.item()}  codes {frame.audio_codes[0, :, 0].tolist()}")


if __name__ == "__main__":
    main()
