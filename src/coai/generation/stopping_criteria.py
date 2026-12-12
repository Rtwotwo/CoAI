"""Per-request completion rules for deterministic and sampled generation."""

from torch import Tensor


def update_finished(finished: Tensor, selected: Tensor, eos_token_id: int | None) -> Tensor:
    """Preserve finished rows and mark the first generated EOS in each live row."""
    if selected.shape != finished.shape:
        raise ValueError("One completion flag is required for each selected token")
    if eos_token_id is None:
        return finished
    return finished | selected.eq(eos_token_id)


def should_stop(step: int, limit: int, finished: Tensor, eos_token_id: int | None) -> bool:
    """End at the token horizon or after every row reaches EOS.

    Avoid a device-to-host synchronization at every token when EOS stopping
    is disabled. The step index starts at zero and refers to the new token.
    """
    return step + 1 >= limit or (eos_token_id is not None and bool(finished.all()))
