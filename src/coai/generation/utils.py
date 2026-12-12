"""Generation shared by models exposing the CoAI decoder contract."""

import torch
from torch import Tensor

from .sampling import sample_next


class GenerationMixin:
    """Greedy and stochastic decoding over request-local snapshots."""

    @torch.no_grad()
    def generate(
        self, tokens: Tensor, max_new_tokens: int, temperature: float = 0.0, *,
        use_cache: bool = True, top_k: int | None = None, top_p: float = 1.0,
        eos_token_id: int | None = None, generator: torch.Generator | None = None,
    ) -> Tensor:
        """Extend unpadded prompts. Completed rows repeat EOS until the batch finishes."""
        if max_new_tokens < 0 or temperature < 0:
            raise ValueError("Generation length and temperature must be nonnegative")
        if eos_token_id is not None and not 0 <= eos_token_id < self.config.vocab_size:
            raise ValueError("EOS must be in the vocabulary")
        cache = None
        suffix = tokens
        finished = torch.zeros((tokens.size(0), 1), device=tokens.device, dtype=torch.bool)
        for _ in range(max_new_tokens):
            if use_cache:
                states, cache = self.decode_hidden(suffix, cache)
                logits = self.output(states[:, -1])
            else:
                logits = self.output(self.encode(tokens)[:, -1])
            next_token = sample_next(logits, temperature, top_k=top_k, top_p=top_p, generator=generator)
            if eos_token_id is not None:
                next_token = next_token.masked_fill(finished, eos_token_id)
                finished |= next_token == eos_token_id
            tokens = torch.cat((tokens, next_token), dim=1)
            suffix = next_token
            if eos_token_id is not None and finished.all():
                break
        return tokens
