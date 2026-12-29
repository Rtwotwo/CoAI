"""BERT

Bidirectional attention supports masked tokens, sentence pairs, classification and span
extraction.

Reference: https://arxiv.org/abs/1810.04805
"""

from .configuration_bert import BertConfig
from .modeling_bert import (
    BertForPreTraining, BertForQuestionAnswering, BertForMultipleChoice,
    BertPreTrainingOutput, BertMaskedBatch, BertSpanOutput, mask_for_pretraining,
    BertEmbeddings, BertForMaskedLM, BertForSequenceClassification, BertForTokenClassification,
    BertLayer, BertModel,
)

__all__ = [
    "BertForPreTraining", "BertForQuestionAnswering", "BertForMultipleChoice",
    "BertPreTrainingOutput", "BertMaskedBatch", "BertSpanOutput", "mask_for_pretraining",
    "BertConfig", "BertEmbeddings", "BertForMaskedLM", "BertForSequenceClassification",
    "BertForTokenClassification", "BertLayer", "BertModel",
]
