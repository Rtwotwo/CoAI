"""Local configuration contracts shared by model families."""

import json
from dataclasses import asdict
from pathlib import Path
from typing import ClassVar


class PretrainedConfig:
    """Serialize a dataclass configuration without importing code from a checkpoint."""

    model_type: ClassVar[str]

    def to_dict(self) -> dict:
        """Include the stable registry identifier alongside constructor options."""
        return {"model_type": self.model_type, **asdict(self)}

    @classmethod
    def from_dict(cls, values: dict):
        """Reject a mismatched family and let the constructor validate model options."""
        options = dict(values)
        model_type = options.pop("model_type", cls.model_type)
        if model_type != cls.model_type:
            raise ValueError(f"Expected model type {cls.model_type}, got {model_type}")
        return cls(**options)

    @classmethod
    def from_pretrained(cls, directory: str | Path):
        path = Path(directory) / "config.json"
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8-sig")))

    def save_pretrained(self, directory: str | Path) -> None:
        """Write a portable UTF-8 configuration to a local model directory."""
        root = Path(directory)
        root.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(self.to_dict(), indent=2, allow_nan=False)
        (root / "config.json").write_text(payload + "\n", encoding="utf-8")
