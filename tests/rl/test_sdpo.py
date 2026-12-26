"""Analytic and causal checks for https://arxiv.org/html/2601.20802v2."""

import math

import pytest
import torch

from coai import GPT1Config, GPT1ForCausalLM
from coai.rl.distillation.sdpo import SDPOConfig, SDPOFeedback, SDPOTrainer, sdpo_loss
from coai.rl.distillation.trainer import StudentTrajectory


@pytest.mark.parametrize("method", ["reverse_kl", "sampled", "jsd"])
@pytest.mark.parametrize("chunk", [1, 7])
def test_token_mean_credit_and_closed_form_gradient(method, chunk):
    p = torch.tensor([[.6, .1, .3], [.2, .5, .3], [.1, .8, .1]], dtype=torch.double)
    q = torch.tensor([[.2, .5, .3], [.6, .1, .3], [.2, .2, .6]], dtype=torch.double)
    ids = torch.tensor([[0, -100, 2], [1, -100, -100], [-100, -100, -100]])
    valid, temp = ids >= 0, .7
    s = torch.full((*ids.shape, 3), math.nan, dtype=torch.double)
    t = s.clone()
    s[valid], t[valid] = temp * p.log(), temp * q.log()
    result = sdpo_loss(s.requires_grad_(), t.requires_grad_(), ids, valid, method=method,
                       temperature=temp, chunk_size=chunk)
    actions = torch.nn.functional.one_hot(ids[valid], 3).double()
    ratio = (p / q).log()
    kl = (p * ratio).sum(-1)
    credit = -(actions * ratio).sum(-1)
    if method == "sampled":
        values = -credit * (actions * p.log()).sum(-1)
        gradient = -credit[:, None] * (actions - p)
    elif method == "reverse_kl":
        values = kl
        gradient = p * (ratio - kl[:, None])
    else:
        mixture = (p + q) / 2
        a, b = (p / mixture).log(), (q / mixture).log()
        values = (p * a + q * b).sum(-1) / 2
        gradient = p * (a - (p * a).sum(-1, keepdim=True)) / 2
    assert result.tokens == 3
    torch.testing.assert_close(result.loss, values.mean())
    torch.testing.assert_close(result.reverse_kl, kl.mean())
    torch.testing.assert_close(result.token_loss[valid], values)
    torch.testing.assert_close(result.credit[valid], credit)
    assert not result.credit[~valid].any() and not result.token_loss[~valid].any()
    assert not any(x.requires_grad for x in (result.credit, result.token_loss, result.reverse_kl))
    result.loss.backward()
    torch.testing.assert_close(s.grad[valid], gradient / (3 * temp))
    assert t.grad is None and not s.grad[~valid].any()


def test_sampled_gradient_averages_to_exact_for_fixed_teacher():
    s = torch.tensor([[[.7, -.4, .8]]], dtype=torch.double, requires_grad=True)
    t = torch.tensor([[[-.1, .2, .9]]], dtype=torch.double)
    exact = torch.autograd.grad(sdpo_loss(s, t).loss, s)[0]
    expected = sum(weight * sdpo_loss(s, t, torch.tensor([[i]]), method="sampled").loss
                   for i, weight in enumerate(s.detach().softmax(-1).flatten()))
    torch.testing.assert_close(torch.autograd.grad(expected, s)[0], exact)


def test_top_k_uses_student_support_and_collects_complement():
    p = torch.tensor([[[.1, .4, .2, .3]]], dtype=torch.double)
    q = torch.tensor([[[.5, .1, .3, .1]]], dtype=torch.double)
    s = p.log().requires_grad_()
    out = sdpo_loss(s, q.log(), top_k=2)
    ratios = torch.tensor([[[.3 / .8, 4., .3 / .8, 3.]]], dtype=torch.double).log()
    expected = (p * ratios).sum()
    torch.testing.assert_close(out.loss, expected)
    torch.testing.assert_close(out.reverse_kl, (p * (p / q).log()).sum())
    torch.testing.assert_close(sdpo_loss(s, q.log(), top_k=4).loss, out.reverse_kl)
    out.loss.backward()
    torch.testing.assert_close(s.grad, p * (ratios - expected))
    extreme = torch.tensor([[[1000., 0., -1000.]]], dtype=torch.float16, requires_grad=True)
    loss = sdpo_loss(extreme, -extreme, top_k=1).loss
    loss.backward()
    assert loss.dtype == torch.float32 and torch.isfinite(loss) and torch.isfinite(extreme.grad).all()


def test_empty_and_invalid_logits_and_ids():
    s = torch.full((1, 2, 4), math.nan, requires_grad=True)
    mask = torch.zeros(1, 2, dtype=torch.bool)
    out = sdpo_loss(s, s, valid=mask)
    out.loss.backward()
    assert out.tokens == 0 and out.loss == 0 and not s.grad.any()
    with pytest.raises(FloatingPointError):
        sdpo_loss(s, s)
    for kwargs in (dict(valid=mask.long()), dict(valid=mask.T), dict(tokens=mask.long() + 4),
                   dict(method="sampled"), dict(top_k=5), dict(temperature=math.inf)):
        with pytest.raises(ValueError):
            sdpo_loss(s, s, **kwargs)
    with pytest.raises(ValueError):
        sdpo_loss(s, s[:, :1])


def trainer(**options):
    torch.manual_seed(37)
    model = GPT1ForCausalLM(GPT1Config(23, dim=16, layers=1, hidden_dim=32, heads=2,
                                       max_positions=32, dropout=.3))
    model.blocks[0].eval()
    config = SDPOConfig(max_new_tokens=3, **options)
    return SDPOTrainer(model, torch.optim.AdamW(model.parameters(), lr=.01), config)


def test_peer_priority_ragged_contexts_and_causal_alignment():
    run = trainer(eos_token_id=2, solution_prefix=(18,), feedback_prefix=(19,), reprompt_suffix=(20,))
    prompts = torch.tensor([[1, 4], [1, 5], [1, 4], [1, 4], [1, 4]])
    actions = torch.tensor([[3, 2, -100], [6, 8, 2], [7, 9, 2], [2, -100, -100], [9, 2, -100]])
    sample = StudentTrajectory(actions, actions >= 0)
    hints = torch.tensor([[11, -100], [12, 13], [-100, -100], [-100, -100], [14, -100]])
    loss_mask = sample.valid.clone()
    loss_mask[1, 1] = False
    feedback = SDPOFeedback(hints, hints >= 0, torch.tensor([False, False, True, False, False]),
                            torch.tensor([0, 0, 0, 1, 2]), loss_mask)
    # Row 0 takes the successful peer. Row 1 shares a group ID but has
    # a different question. Row 2 cannot teach itself. Rows 3-4 are isolated.
    contexts = {0: [1, 4, 18, 7, 9, 20], 1: [1, 5, 19, 12, 13, 20], 4: [1, 4, 19, 14, 20]}
    model = run.student
    flags = [m.training for m in model.modules()]
    calls = []
    handle = model.register_forward_pre_hook(
        lambda m, args: calls.append((m.training, torch.is_grad_enabled())))
    result = run.objective(prompts, sample, feedback)
    handle.remove()
    assert calls == [(False, False), (False, True)]
    assert [m.training for m in model.modules()] == flags
    assert result.tokens == 6
    result.loss.backward()
    assert model.embedding.weight.grad.abs().sum() > 0
    model.eval()
    expected = torch.zeros_like(result.token_loss)
    with torch.no_grad():
        for i, context in contexts.items():
            for j in loss_mask[i].nonzero().flatten().tolist():
                history = actions[i, :j].tolist()
                p = model(torch.tensor([prompts[i].tolist() + history]))[0, -1].softmax(-1)
                q = model(torch.tensor([context + history]))[0, -1].softmax(-1)
                expected[i, j] = (p * (p / q).log()).sum()
    torch.testing.assert_close(result.token_loss, expected, atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize("method", ["reverse_kl", "sampled"])
def test_fresh_callback_ema_and_no_weight_decay_on_empty_batch(method):
    run = trainer(method=method, ema_rate=.25)
    prompts = torch.tensor([[1, 4], [1, 5]])
    seed = torch.Generator().manual_seed(6)
    expected = run.collect(prompts, generator=seed)
    previous = [p.detach().clone() for p in run.student.parameters()]
    flags = [m.training for m in run.student.modules()]

    def environment(questions, sample):
        assert not torch.is_grad_enabled()
        assert torch.equal(questions, prompts) and torch.equal(sample.responses, expected.responses)
        questions.fill_(-100)
        sample.responses.fill_(-100)
        return torch.tensor([[10, 11], [12, 13]])

    metrics = run.step(prompts, environment, generator=seed.manual_seed(6))
    assert metrics["tokens"] == 6 and metrics["updates"] == 1 and metrics["grad_norm"] > 0
    assert [m.training for m in run.student.modules()] == flags
    assert all(p.grad is None for p in run.student.parameters())
    assert prompts.min() == 1
    for old, new, teacher in zip(previous, run.student.parameters(), run.teacher.parameters()):
        torch.testing.assert_close(teacher, .75 * old + .25 * new.detach())
        assert not teacher.requires_grad and teacher.grad is None
    before = [p.detach().clone() for model in (run.student, run.teacher) for p in model.parameters()]
    skipped = run.step(prompts, lambda x, y: SDPOFeedback(success=torch.tensor([False, False])))
    assert skipped["updates"] == 1 and skipped["tokens"] == 0 and skipped["grad_norm"] == 0
    after = [p for model in (run.student, run.teacher) for p in model.parameters()]
    assert all(torch.equal(a, b) for a, b in zip(before, after))


def test_no_scoring_for_empty_mask_and_combined_feedback_order():
    run = trainer(allow_self_solution=True, feedback_only_without_solution=False,
                  solution_prefix=(10,), feedback_prefix=(11,), reprompt_suffix=(12,), eos_token_id=2)
    prompt = torch.tensor([[1, 3]])
    actions = torch.tensor([[4, 2, -100]])
    sample = StudentTrajectory(actions, actions >= 0)
    calls = []
    handle = run.student.register_forward_pre_hook(lambda model, args: calls.append(args[0].tolist()))
    empty = run.objective(prompt, sample, SDPOFeedback())
    assert empty.tokens == 0 and empty.loss.requires_grad and not calls
    both = SDPOFeedback(tokens=torch.tensor([[7, 8]]), success=torch.tensor([True]))
    result = run.objective(prompt, sample, both)
    handle.remove()
    assert result.tokens == 2
    assert calls == [[[1, 3, 10, 4, 11, 7, 8, 12, 4]], [[1, 3, 4, 2]]]


def test_failed_forward_restores_submodule_flags_and_clears_gradients():
    run = trainer()
    model = run.student
    model.embedding.weight.grad = torch.ones_like(model.embedding.weight)
    flags = [m.training for m in model.modules()]

    def fail_teacher(module, args):
        if args[0].size(1) > 4:
            raise RuntimeError("teacher failure")

    handle = model.register_forward_pre_hook(fail_teacher)
    with pytest.raises(RuntimeError, match="teacher failure"):
        run.step(torch.tensor([[1, 3]]), lambda x, y: torch.tensor([[4, 5]]))
    handle.remove()
    assert run.updates == 0 and not run.optimizer.state
    assert all(p.grad is None for p in model.parameters())
    assert [m.training for m in model.modules()] == flags


def test_reject_invalid_feedback_and_trajectory():
    run = trainer(eos_token_id=2)
    prompt = torch.tensor([[1, 3]])
    actions = torch.tensor([[4, 2, 6]])
    valid = torch.tensor([[True, True, False]])
    sample = StudentTrajectory(actions, valid)
    for bad in (SDPOFeedback(valid=valid), SDPOFeedback(success=valid), SDPOFeedback(group_ids=valid),
                SDPOFeedback(loss_mask=valid.long()), torch.tensor([[-1]]), torch.ones(1, 2)):
        with pytest.raises(ValueError):
            run.objective(prompt, sample, bad)
    for bad in (valid.flip(1), ~valid, torch.ones_like(valid)):
        with pytest.raises(ValueError):
            run.objective(prompt, StudentTrajectory(actions, bad), prompt)
    for option in (dict(ema_rate=0), dict(top_k=2, method="sampled"), dict(chunk_size=False),
                   dict(solution_prefix=(-1,)), dict(temperature=0), dict(method="other")):
        with pytest.raises(ValueError):
            SDPOConfig(**option)
