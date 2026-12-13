"""Gated recurrent baselines with explicit state for sequence modeling."""

from typing import Literal

import torch
from torch import Tensor, nn

State = tuple[Tensor, Tensor] | Tensor


class RecurrentEncoder(nn.Module):
    """Single recurrent layer with fused gate projections and optional state carry.

    LSTM variants carry (hidden, cell); GRU carries only the hidden tensor.
    Coupled LSTM uses one minus the forget gate for writing. Peephole gates
    read the previous cell for input/forget and the updated cell for output.
    """

    def __init__(
        self, input_dim: int, hidden_dim: int,
        variant: Literal["lstm", "peephole", "coupled", "gru"] = "lstm",
    ):
        super().__init__()
        if variant not in ("lstm", "peephole", "coupled", "gru"):
            raise ValueError("Unknown recurrent variant")
        self.variant, self.hidden_dim = variant, hidden_dim
        width = (3 if variant in ("gru", "coupled") else 4) * hidden_dim
        self.inputs = nn.Linear(input_dim, width)
        self.recurrent = nn.Linear(hidden_dim, width)
        if variant == "peephole":
            self.peephole = nn.Parameter(torch.zeros(3, hidden_dim))

    def _lstm(self, projected: Tensor, hidden: Tensor, cell: Tensor) -> tuple[Tensor, Tensor]:
        """Compute forget, candidate and read gates in one affine transformation."""
        gates = projected + self.recurrent(hidden)
        if self.variant == "coupled":
            forget, candidate, output = gates.chunk(3, dim=-1)
            write = 1 - forget.sigmoid()
        else:
            update, forget, candidate, output = gates.chunk(4, dim=-1)
            if self.variant == "peephole":
                update = update + self.peephole[0] * cell
                forget = forget + self.peephole[1] * cell
            write = update.sigmoid()
        cell = forget.sigmoid() * cell + write * candidate.tanh()
        if self.variant == "peephole":
            output = output + self.peephole[2] * cell
        return output.sigmoid() * cell.tanh(), cell

    def _gru(self, projected: Tensor, hidden: Tensor) -> Tensor:
        """Apply the reset gate after the recurrent candidate affine transform."""
        reset, retain, proposal = projected.chunk(3, dim=-1)
        reset_state, retain_state, candidate = self.recurrent(hidden).chunk(3, dim=-1)
        reset = (reset + reset_state).sigmoid()
        retain = (retain + retain_state).sigmoid()
        return torch.lerp((proposal + reset * candidate).tanh(), hidden, retain)

    def forward(self, inputs: Tensor, state: State | None = None) -> tuple[Tensor, State]:
        """Process [batch, time, features] without detaching prior chunk states."""
        if inputs.ndim != 3 or not inputs.size(1):
            raise ValueError("Expected a nonempty batch-first sequence")
        if state is None:
            initial = inputs.new_zeros(inputs.size(0), self.hidden_dim)
            state = initial if self.variant == "gru" else (initial, initial)
        if isinstance(state, tuple) == (self.variant == "gru"):
            raise ValueError("State format does not match the recurrent variant")
        outputs = []
        for projected in self.inputs(inputs).unbind(1):
            if self.variant == "gru":
                state = self._gru(projected, state)
                outputs.append(state)
            else:
                state = self._lstm(projected, *state)
                outputs.append(state[0])
        return torch.stack(outputs, dim=1), state
