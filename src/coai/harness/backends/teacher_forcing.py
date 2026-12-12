"""A full-forward scoring oracle independent of incremental KV append logic."""

import torch

from ..tasks.cases import Tokens
from .decoder import DecoderBackend, evaluation_mode


class TeacherForcingBackend(DecoderBackend):
    """Recompute each choice on its own prefix and decode without a cache.

    This independent path deliberately uses more computation. It can reveal
    errors in shared-prefix reuse, suffix alignment and cache restoration.
    """

    def scores(self, prompt: Tokens, completions: tuple[Tokens, ...]) -> list[float]:
        """Shift once at the prompt boundary and reduce selected action scores."""
        results = []
        with evaluation_mode(self.model):
            for completion in completions:
                tokens = self._tensor(prompt + completion)
                logits = self.model(tokens[None, :-1])[0, len(prompt) - 1:]
                targets = tokens[len(prompt):, None]
                selected = logits.float().log_softmax(-1).gather(1, targets)
                results.append(selected.sum().item())
        return results

    def generate(self, prompt: Tokens, length: int, eos: int | None) -> Tokens:
        """Greedily append each argmax and stop immediately after the first EOS."""
        with evaluation_mode(self.model):
            tokens = self._tensor(prompt)[None]
            output = []
            for _ in range(length):
                choice = self.model(tokens)[:, -1].argmax(-1, keepdim=True)
                output.append(choice.item())
                if output[-1] == eos:
                    break
                tokens = torch.cat((tokens, choice), dim=1)
            return tuple(output)
