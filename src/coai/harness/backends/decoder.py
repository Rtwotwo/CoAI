"""Shared-prefill scoring and greedy generation with mode restoration."""

from contextlib import contextmanager

import torch
from torch import Tensor

from ...models import CausalLM, GPT2ForCausalLM, JambaForCausalLM, Mamba2ForCausalLM
from ...modeling_causal import CausalLanguageModel
from ...models import (
    GemmaForCausalLM, Gemma2ForCausalLM,
    DeepseekV3ForCausalLM, LlamaForCausalLM, MistralForCausalLM,
    MixtralForCausalLM, Qwen2ForCausalLM, Qwen3ForCausalLM,
)
from ..tasks.cases import Tokens

Decoder = (
    CausalLM | GPT2ForCausalLM | Mamba2ForCausalLM | JambaForCausalLM
    | CausalLanguageModel
    | DeepseekV3ForCausalLM | LlamaForCausalLM | MistralForCausalLM | MixtralForCausalLM
    | GemmaForCausalLM | Gemma2ForCausalLM
    | Qwen2ForCausalLM | Qwen3ForCausalLM
)


@contextmanager
def evaluation_mode(model: Decoder):
    """Preserve mixed training/evaluation flags, including on inference failure."""
    modes = [(module, module.training) for module in model.modules()]
    try:
        model.eval()
        with torch.no_grad():
            yield
    finally:
        for module, training in modes:
            module.training = training


class DecoderBackend:
    """Reuse a single prefill for alternative completions of a shared prompt."""

    def __init__(self, model: Decoder):
        self.model = model

    def _tensor(self, values: Tokens) -> Tensor:
        if not values or min(values) < 0 or max(values) >= self.model.config.vocab_size:
            raise ValueError("Token ID outside the configured vocabulary")
        return torch.tensor(values, device=self.model.embedding.weight.device, dtype=torch.long)

    def scores(self, prompt: Tokens, completions: tuple[Tokens, ...]) -> list[float]:
        """Score each first answer token from the last prompt state, never from itself."""
        with evaluation_mode(self.model):
            states, cache = self.model.decode_hidden(self._tensor(prompt)[None])
            first = self.model.output(states[:, -1]).float().log_softmax(-1)[0]
            results = []
            for completion in completions:
                ids = self._tensor(completion)
                total = first[ids[0]]
                if ids.numel() > 1:
                    logits, _ = self.model.decode(ids[None, :-1], cache)
                    selected = logits[0].float().log_softmax(-1).gather(1, ids[1:, None])
                    total = total + selected.sum()
                results.append(total.item())
            return results

    def generate(self, prompt: Tokens, length: int, eos: int | None) -> Tokens:
        with evaluation_mode(self.model):
            output = self.model.generate(self._tensor(prompt)[None], length, eos_token_id=eos)
            return tuple(output[0, len(prompt):].tolist())
