"""BERT corruption, sentence pair and answer span contracts."""

import pytest
import torch

from coai import AutoModelForMultipleChoice, AutoModelForPreTraining, AutoModelForQuestionAnswering, BertConfig
from coai.models.language.bert import mask_for_pretraining


CFG = BertConfig(32, dim=16, heads=2, hidden_dim=32, layers=2, dropout=0.)


def test_joint_masked_and_sentence_loss():
    ids = torch.randint(1, 31, (2, 8))
    allowed = torch.ones_like(ids, dtype=torch.bool)
    allowed[:, 0] = False
    batch = mask_for_pretraining(ids, 32, 31, probability=1., eligible=allowed)
    assert torch.equal(batch.selected, allowed)
    assert torch.equal(batch.input_ids[:, 0], ids[:, 0])
    model = AutoModelForPreTraining.from_config(CFG)
    loss = model.loss(batch.input_ids, batch.labels, torch.tensor([0, 1]))
    loss.backward()
    assert model.relationship.weight.grad.norm() > 0
    assert model.embeddings.word.weight.grad.norm() > 0


def test_answer_selection_matches_enumeration(tmp_path):
    model = AutoModelForQuestionAnswering.from_config(CFG).eval()
    ids = torch.randint(32, (2, 9))
    passage = torch.tensor([[False, True, True, True, False, True, True, False, True]] * 2)
    left, right = model(ids)
    lo, hi, score = model.best_span(ids, 3, passage_mask=passage)
    for row in range(2):
        candidates = [
            left[row, i] + right[row, j] for i in range(9) for j in range(i, min(i + 3, 9))
            if passage[row, i:j + 1].all()
        ]
        torch.testing.assert_close(max(candidates), score[row])
        assert passage[row, lo[row]:hi[row] + 1].all()
    model.loss(ids, lo, hi).backward()
    model.save_pretrained(tmp_path)
    restored = AutoModelForQuestionAnswering.from_pretrained(tmp_path)
    torch.testing.assert_close(model(ids), restored(ids))
    with pytest.raises(ValueError):
        model.best_span(ids, 2, passage_mask=torch.zeros_like(passage))


def test_multiple_choice_equivariance():
    ids = torch.randint(32, (3, 4, 5))
    order = torch.tensor([2, 1, 3, 0])
    model = AutoModelForMultipleChoice.from_config(CFG)
    torch.testing.assert_close(model(ids)[:, order], model(ids[:, order]))
    model.loss(ids, torch.tensor([0, 3, 1])).backward()
