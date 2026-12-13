"""Verify distillation against direct distributions and exact score gradients."""

import pytest
import torch

from coai import GPT1Config, GPT1ForCausalLM
from coai.rl import OPDConfig, OPDTrainer, OPSDTrainer, distillation_loss
from coai.rl.distillation import response_logits

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def make(device):
    return GPT1ForCausalLM(GPT1Config(19, dim=16, layers=1, hidden_dim=32, heads=2,
                                     max_positions=32, dropout=0.2)).to(device)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("method", ["forward_kl", "reverse_kl", "jsd", "sampled", "vopd", "beta_opsd"])
def test_distributions_and_credit(method, device):
    s = torch.randn(2, 3, 5, dtype=torch.double, device=device, requires_grad=True)
    t = torch.randn_like(s, requires_grad=True)
    actions = torch.tensor([[1, 3, 2], [0, 4, -100]], device=device)
    valid = actions != -100
    result = distillation_loss(s, t, actions, valid, method=method, chunk_size=2, beta=2, gamma=.3)
    p, q = s.softmax(-1), t.softmax(-1).detach()
    kl = lambda a, b: (a * (a.log() - b.log())).sum(-1)
    if method in ("forward_kl", "reverse_kl", "jsd"):
        mixture = (p + q) / 2
        reference = {"forward_kl": kl(q, p), "reverse_kl": kl(p, q),
                     "jsd": .5 * (kl(p, mixture) + kl(q, mixture))}[method]
        reference = (reference.masked_fill(~valid, 0).sum(1) / valid.sum(1)).mean()
        torch.testing.assert_close(result.loss, reference)
        expected, = torch.autograd.grad(reference, s)
    else:
        labels = torch.nn.functional.one_hot(actions.clamp_min(0), 5).double()
        teacher = ((s + t) / 2).softmax(-1) if method == "beta_opsd" else q
        credit = ((p.log() - teacher.log()) * labels).sum(-1)
        if method == "vopd":
            credit = credit - kl(p, q)
        credit = credit.detach().masked_fill(~valid, 0)
        if method == "beta_opsd":
            credit[:, 1] += .3 * credit[:, 2]
            credit[:, 0] += .3 * credit[:, 1]
        torch.testing.assert_close(result.credit, credit)
        expected = (labels - p) * credit[..., None] / valid.sum(1)[:, None, None] / 2
    result.loss.backward()
    torch.testing.assert_close(s.grad, expected)
    assert t.grad is None and result.tokens == 5


@pytest.mark.parametrize("device", DEVICES)
def test_training_and_prompt_alignment(device):
    student = make(device)
    teacher = make(device).eval()
    x = torch.tensor([[1, 2], [3, 4]], device=device)
    privileged = torch.cat([x, x + 5], 1)
    optimizer = torch.optim.AdamW(student.parameters())
    runner = OPDTrainer(student, teacher, optimizer, OPDConfig(max_new_tokens=4))
    sample = runner.collect(x)
    actual = response_logits(teacher, privileged, sample.responses)
    for i in range(4):
        prefix = torch.cat([privileged, sample.responses[:, :i]], 1)
        torch.testing.assert_close(actual[:, i], teacher(prefix)[:, -1], atol=1e-5, rtol=1e-4)
    runner.step(x)
    assert student.training and not teacher.training
    assert all(p.grad is None for p in teacher.parameters())
    self_run = OPSDTrainer(student, optimizer, OPDConfig(method="beta_opsd", max_new_tokens=4))
    with pytest.raises(ValueError):
        self_run.objective(x, sample)
    before = student.embedding.weight.detach().clone()
    metrics = self_run.step(x, teacher_prompts=privileged)
    assert metrics["tokens"] == 8 and not torch.equal(student.embedding.weight, before)
    assert student.training
    with pytest.raises(ValueError):
        OPDTrainer(student, student, optimizer)


def test_no_gradients_through_reference_or_ignored_rows():
    logits = torch.randn(1, 3, 7, requires_grad=True)
    target = torch.randn_like(logits, requires_grad=True)
    reference = torch.randn_like(logits, requires_grad=True)
    ids = torch.tensor([[4, 2, -1]])
    with torch.no_grad():
        target[:, -1] = torch.nan
    report = distillation_loss(logits, target, ids, ids >= 0, method="beta_opsd", reference=reference)
    report.loss.backward()
    assert logits.grad[:, -1].count_nonzero() == 0 and reference.grad is None and target.grad is None
