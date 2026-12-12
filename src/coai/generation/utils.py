"""Generation entry points for models exposing the CoAI causal LM contract."""

from collections.abc import Iterator

import torch
from torch import Tensor

from .autoregressive import AutoregressiveDecoder
from .beam_search import BeamSearchOutput, beam_search
from .configuration_utils import GenerationConfig
from .logits_process import process_logits
from .sampling import sample_next
from .stopping_criteria import should_stop, update_finished


class GenerationMixin:
    """Dispatch decoding strategies independently from model construction."""

    @torch.no_grad()
    def generate(
        self, tokens: Tensor, max_new_tokens: int | None = None, temperature: float | None = None, *,
        generation_config: GenerationConfig | None = None, generator: torch.Generator | None = None,
        use_cache: bool | None = None, top_k: int | None = None, top_p: float | None = None,
        eos_token_id: int | None = None, **overrides,
    ) -> Tensor:
        """Return the prompt and the best continuation for each unpadded batch row.

        Named arguments override generation_config for this call. Request
        beam_search directly to inspect lower-ranked hypotheses and scores.
        """
        config = (generation_config or GenerationConfig()).resolve(
            self.config.vocab_size, max_new_tokens=max_new_tokens, temperature=temperature,
            use_cache=use_cache, top_k=top_k, top_p=top_p, eos_token_id=eos_token_id, **overrides,
        )
        if not config.max_new_tokens:
            return tokens
        if config.num_beams > 1:
            output = self.beam_search(
                tokens, config.max_new_tokens, num_beams=config.num_beams, use_cache=config.use_cache,
                length_penalty=config.length_penalty, eos_token_id=config.eos_token_id,
                min_new_tokens=config.min_new_tokens, repetition_penalty=config.repetition_penalty,
            )
            return output.sequences[:, 0]
        emitted = list(self.stream_generate(tokens, generation_config=config, generator=generator))
        return torch.cat([tokens, *emitted], dim=1)

    @torch.no_grad()
    def stream_generate(
        self, tokens: Tensor, max_new_tokens: int | None = None, temperature: float | None = None, *,
        generation_config: GenerationConfig | None = None, generator: torch.Generator | None = None,
        **overrides,
    ) -> Iterator[Tensor]:
        """Yield one stable token column at a time, stopping before any unused read."""
        config = (generation_config or GenerationConfig()).resolve(
            self.config.vocab_size, max_new_tokens=max_new_tokens, temperature=temperature, **overrides,
        )
        if config.num_beams != 1:
            raise ValueError("Streaming requires one beam because beam parents may change")
        if not config.max_new_tokens:
            return
        decoder = AutoregressiveDecoder(self, use_cache=config.use_cache)
        state = decoder.prefill(tokens)
        finished = torch.zeros((tokens.size(0), 1), device=tokens.device, dtype=torch.bool)
        for step in range(config.max_new_tokens):
            scores = process_logits(state.tokens, state.logits, step, config)
            next_token = sample_next(
                scores, config.temperature, top_k=config.top_k, top_p=config.top_p, generator=generator,
            )
            if config.eos_token_id is not None:
                next_token = next_token.masked_fill(finished, config.eos_token_id)
            finished = update_finished(finished, next_token, config.eos_token_id)
            yield next_token.clone()
            if should_stop(step, config.max_new_tokens, finished, config.eos_token_id):
                return
            state = decoder.append(state, next_token)

    def beam_search(self, tokens: Tensor, max_new_tokens: int, **kwargs) -> BeamSearchOutput:
        """Return ranked hypotheses, normalized scores and generated lengths."""
        return beam_search(self, tokens, max_new_tokens, **kwargs)
