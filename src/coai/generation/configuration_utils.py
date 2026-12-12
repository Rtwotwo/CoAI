"""Generation options shared by streaming, greedy selection and beam search."""

from dataclasses import asdict, dataclass, replace
import json
import math
from pathlib import Path


@dataclass(frozen=True)
class GenerationConfig:
    """Serializable decode settings independent of the learned architecture.

    The horizon counts newly emitted tokens. A temperature of zero selects
    greedy decoding. Beam search retains normalized log scores and therefore
    disallows stochastic sampling filters. Explicit keyword overrides apply
    to one request without changing a caller's reusable configuration.
    """

    max_new_tokens: int = 20
    min_new_tokens: int = 0
    temperature: float = 0.0
    top_k: int | None = None
    top_p: float = 1.0
    eos_token_id: int | None = None
    use_cache: bool = True
    repetition_penalty: float = 1.0
    num_beams: int = 1
    length_penalty: float = 1.0

    def __post_init__(self) -> None:
        if any(type(i) is not int for i in (self.min_new_tokens, self.max_new_tokens, self.num_beams)):
            raise ValueError("Token limits and beam count must be integers")
        if not 0 <= self.min_new_tokens <= self.max_new_tokens or self.num_beams < 1:
            raise ValueError("Invalid generation limits or beam count")
        if not math.isfinite(self.temperature) or self.temperature < 0 or not 0 < self.top_p <= 1:
            raise ValueError("Invalid sampling settings")
        if self.top_k is not None and (type(self.top_k) is not int or self.top_k < 1):
            raise ValueError("top_k must be positive")
        if self.eos_token_id is not None and (type(self.eos_token_id) is not int or self.eos_token_id < 0):
            raise ValueError("Expected a nonnegative integer EOS")
        if not math.isfinite(self.repetition_penalty) or self.repetition_penalty <= 0:
            raise ValueError("Repetition penalty must be finite and positive")
        if not math.isfinite(self.length_penalty) or self.length_penalty < 0:
            raise ValueError("Length penalty must be finite and nonnegative")
        if self.num_beams > 1 and (self.temperature or self.top_k is not None or self.top_p < 1):
            raise ValueError("Beam search requires deterministic token scores")

    def resolve(self, vocab_size: int, **overrides) -> "GenerationConfig":
        """Validate vocabulary-dependent fields and inherit omitted request options."""
        config = replace(self, **{k: v for k, v in overrides.items() if v is not None})
        if config.eos_token_id is not None and config.eos_token_id >= vocab_size:
            raise ValueError("EOS outside vocabulary")
        if (config.top_k or 1) > vocab_size or config.num_beams > vocab_size:
            raise ValueError("Selection width exceeds vocabulary")
        if config.min_new_tokens and config.eos_token_id is not None and config.num_beams >= vocab_size:
            raise ValueError("EOS suppression leaves too few first-step candidates")
        return config

    def save_pretrained(self, directory: str | Path) -> None:
        """Write only generation_config.json alongside any model configuration."""
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        (path / "generation_config.json").write_text(
            json.dumps(asdict(self), indent=2, allow_nan=False) + "\n", encoding="utf-8",
        )

    @classmethod
    def from_pretrained(cls, directory: str | Path) -> "GenerationConfig":
        """Load a local settings file without interpreting arbitrary Python code."""
        data = json.loads((Path(directory) / "generation_config.json").read_text(encoding="utf-8"))
        return cls(**data)
