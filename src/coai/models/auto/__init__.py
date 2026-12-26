"""Factories for registered configuration, backbone and task classes."""

from .configuration_auto import AutoConfig
from .modeling_auto import (
    AutoModelForImageGeneration,
    AutoModelForImageTextToText,
    AutoModelForAudioTextToAudio,
    AutoModelForQuestionAnswering, AutoModelForMultipleChoice,
    AutoModelForPreTraining,
    AutoModelForWorldModeling,
    AutoModel, AutoModelForCausalLM, AutoModelForImageClassification, AutoModelForMaskedLM,
    AutoModelForSeq2SeqLM, AutoModelForSequenceClassification, AutoModelForTokenClassification,
)

__all__ = [
    "AutoModelForImageGeneration",
    "AutoModelForImageTextToText",
    "AutoModelForAudioTextToAudio",
    "AutoModelForQuestionAnswering",
    "AutoModelForMultipleChoice",
    "AutoModelForPreTraining",
    "AutoModelForWorldModeling",
    "AutoConfig", "AutoModel", "AutoModelForCausalLM", "AutoModelForImageClassification",
    "AutoModelForMaskedLM", "AutoModelForSeq2SeqLM", "AutoModelForSequenceClassification",
    "AutoModelForTokenClassification",
]
