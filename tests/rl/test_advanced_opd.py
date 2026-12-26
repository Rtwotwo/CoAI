"""Independent value and score-gradient checks for https://arxiv.org/html/2603.07079v2."""

import math

import pytest
import torch

from coai import GPT1Config, GPT1ForCausalLM
from coai.rl.distillation.advanced_opd import EOPDConfig, EOPDTrajectory, EOPDTrainer, eopd_loss

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("chunk_size", [1, 3, 128])
def test_token_mean_top_k_and_analytic_gradient(device, chunk_size):
    # Positive and negative advantages both inside and outside their clipping region.
    temp, alpha = 0.7, 1.3
    p = torch.tensor([[[.50, .30, .20], [.70, .05, .25], [.10, .15, .75]],
                      [[.17, .33, .50], [.35, .25, .40], [math.nan] * 3]], dtype=torch.double, device=device)
    q = torch.tensor([[[.46, .32, .22], [.98, .01, .01], [.40, .50, .10]],
                      [[.92, .055, .025], [.23, .45, .32], [math.nan] * 3]], dtype=torch.double, device=device)
    actions = torch.tensor([[0, 1, 2], [0, 1, -100]], device=device)
    mask = actions >= 0
    old = torch.tensor([[.20, .30, .50], [.35, .24, math.nan]], dtype=torch.double, device=device)
    s, t = (temp * p.log()).requires_grad_(), (temp * q.log()).requires_grad_()
    behavior = old.log().requires_grad_()
    out = eopd_loss(s, t, actions, mask, old_log_probs=behavior, temperature=temp, chunk_size=chunk_size,
                    top_k=2, alpha=alpha)
    assert out.tokens == 5
    assert out.clipped.tolist() == [[True, True, False], [False, False, False]]
    assert out.high_entropy.tolist() == [[True, False, True], [False, True, False]]
    expected = torch.zeros_like(old)
    gradient = torch.zeros_like(s)
    for i, j in mask.nonzero().tolist():
        a = actions[i, j].item()
        student, teacher = p[i, j], q[i, j]
        advantage = (teacher[a] / old[i, j]).log()
        ratio = student[a] / old[i, j]
        raw = -ratio * advantage
        bound = -ratio.clamp(.8, 1.2) * advantage
        expected[i, j] = torch.maximum(raw, bound)
        torch.testing.assert_close(out.credit[i, j], advantage)
        if raw >= bound:
            gradient[i, j] = -raw * student
            gradient[i, j, a] += raw
        entropy = -(teacher * teacher.log()).sum()
        torch.testing.assert_close(out.teacher_entropy[i, j], entropy)
        if entropy > .8:
            target = teacher.clone()
            target[teacher.argmin()] = 0
            target /= target.sum()
            fkl = torch.special.xlogy(target, target / student).sum()
            torch.testing.assert_close(out.forward_kl[i, j], fkl)
            expected[i, j] += alpha * fkl
            gradient[i, j] += alpha * (student - target)
        else:
            assert out.forward_kl[i, j] == 0
    torch.testing.assert_close(out.token_loss, expected)
    torch.testing.assert_close(out.loss, expected.sum() / 5)
    torch.testing.assert_close(out.reverse_kl, (p[mask] * (p[mask] / q[mask]).log()).sum() / 5)
    out.loss.backward()
    torch.testing.assert_close(s.grad, gradient / (5 * temp))
    assert not s.grad[~mask].count_nonzero() and t.grad is None and behavior.grad is None
    for name, value in vars(out).items():
        if isinstance(value, torch.Tensor) and name != "loss":
            assert not value.requires_grad
            if value.ndim == 2:
                assert not value[~mask].count_nonzero()


def test_strict_threshold_and_fresh_rollout_score_gradient():
    s = torch.tensor([[[1., -1.]]], dtype=torch.double, requires_grad=True)
    t = torch.zeros_like(s, requires_grad=True)
    ids = torch.tensor([[1]])
    report = eopd_loss(s, t, ids, ids.bool(), entropy_threshold=math.log(2))
    assert not report.high_entropy.any()
    p = s.detach().softmax(-1)
    score = (p[0, 0, 1] / .5).log()
    torch.testing.assert_close(report.loss, score)
    report.loss.backward()
    torch.testing.assert_close(s.grad, score * (torch.tensor([0., 1.]) - p))
    assert t.grad is None


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_extreme_logits_and_log_domain_clipping(dtype):
    s = torch.tensor([[[900., -900., 0.], [200., -200., 0.]]], dtype=dtype, requires_grad=True)
    t = torch.tensor([[[900., -900., 0.], [0., 1., 2.]]], dtype=dtype)
    ids = torch.tensor([[0, 1]])
    old = torch.tensor([[-1000., -400.]])
    out = eopd_loss(s, t, ids, ids >= 0, old_log_probs=old, top_k=1)
    assert out.loss.dtype == torch.float32 and torch.isfinite(out.loss)
    torch.testing.assert_close(out.token_loss[0, 0], torch.tensor(-1200.))
    torch.testing.assert_close(out.forward_kl[0, 1], torch.tensor(200.))
    out.loss.backward()
    assert not s.grad[0, 0].count_nonzero() and torch.isfinite(s.grad).all()


@pytest.mark.parametrize("kwargs", [
    {"alpha": -1}, {"entropy_threshold": math.nan}, {"top_k": 0}, {"top_k": True},
    {"clip_epsilon": 1.}, {"minibatch_size": 0}, {"temperature": math.inf}, {"chunk_size": -1},
])
def test_invalid_config(kwargs):
    with pytest.raises(ValueError):
        EOPDConfig(**kwargs)


def test_invalid_scores_and_mask():
    logits = torch.zeros(1, 3, 4)
    ids = torch.zeros(1, 3, dtype=torch.long)
    mask = ids == 0
    for bad in (mask.long(), ~mask, torch.tensor([[True, False, True]])):
        with pytest.raises(ValueError):
            eopd_loss(logits, logits, ids, bad)
    for bad in (ids, logits, mask.float(), torch.full_like(ids, -math.inf, dtype=torch.float32)):
        with pytest.raises(ValueError):
            eopd_loss(logits, logits, ids, mask, old_log_probs=bad)
    with pytest.raises(ValueError):
        eopd_loss(logits, logits, ids + 4, mask)
    with pytest.raises(FloatingPointError):
        eopd_loss(logits, logits + math.nan, ids, mask)


def model(device, width=16):
    return GPT1ForCausalLM(GPT1Config(19, dim=width, layers=1, hidden_dim=32, heads=2,
                                     max_positions=32, dropout=.2)).to(device)


@pytest.mark.parametrize("device", DEVICES)
def test_causal_prefix_eos_sentinel_and_teacher_isolation(device):
    torch.manual_seed(72)
    student, teacher = model(device), model(device, 24)
    optimizer = torch.optim.AdamW(student.parameters(), lr=.01)
    cfg = EOPDConfig(max_new_tokens=4, temperature=.8, eos_token_id=2, top_k=5)
    trainer = EOPDTrainer(student, teacher, optimizer, cfg)
    prompts = torch.tensor([[2, 1], [1, 3]], device=device)
    student.blocks[0].eval()
    flags = [m.training for m in student.modules()]
    calls = []
    handle = teacher.register_forward_pre_hook(lambda m, args: calls.append((m.training, torch.is_grad_enabled())))
    sample = trainer.collect(prompts)
    assert not calls and not sample.old_log_probs.requires_grad
    assert [m.training for m in student.modules()] == flags
    student.eval()
    teacher.eval()
    with torch.no_grad():
        for i in range(sample.responses.size(1)):
            prefix = torch.cat((prompts, sample.responses[:, :i]), 1)
            logp = (student(prefix)[:, -1] / .8).log_softmax(-1)
            chosen = logp.gather(1, sample.responses[:, i:i + 1]).squeeze(1)
            torch.testing.assert_close(sample.old_log_probs[:, i], chosen.masked_fill(~sample.valid[:, i], 0))
        responses = torch.tensor([[2, -100, -100], [4, 7, 2]], device=device)
        valid = responses >= 0
        s, t = [], []
        for i in range(3):
            prefix = torch.cat((prompts, responses[:, :i].clamp_min(0)), 1)
            s.append(student(prefix)[:, -1])
            t.append(teacher(prefix)[:, -1])
        reference = eopd_loss(torch.stack(s, 1), torch.stack(t, 1), responses, valid, temperature=.8, top_k=5)
        old = (torch.stack(s, 1) / .8).log_softmax(-1).gather(-1, responses.clamp_min(0)[..., None]).squeeze(-1)
    calls.clear()
    student.train()
    student.blocks[0].eval()
    teacher.train()
    report = trainer.objective(prompts, EOPDTrajectory(responses, valid, old))
    report.loss.backward()
    handle.remove()
    torch.testing.assert_close(report.loss, reference.loss, atol=1e-6, rtol=1e-5)
    assert report.tokens == 4 and calls == [(False, False)]
    assert [m.training for m in student.modules()] == flags and teacher.training
    assert all(p.grad is None for p in teacher.parameters())
    assert student.embedding.weight.grad.abs().sum() > 0
    with pytest.raises(ValueError):
        EOPDTrainer(student, student, optimizer)
    with pytest.raises(ValueError):
        EOPDTrainer(student, teacher, torch.optim.SGD([*student.parameters(), *teacher.parameters()], lr=.01))


@pytest.mark.parametrize("device", DEVICES)
def test_minibatches_use_one_behavior_policy_and_reduce_exact_kl(device):
    torch.manual_seed(48)
    student, teacher = model(device), model(device, 24)
    teacher.eval()
    before = [p.detach().clone() for p in teacher.parameters()]
    initial = student.embedding.weight.detach().clone()
    prompts = torch.tensor([[3, 5], [4, 6]], device=device).repeat(16, 1)
    cfg = EOPDConfig(max_new_tokens=1, top_k=19, minibatch_size=8, clip_epsilon=.001)
    trainer = EOPDTrainer(student, teacher, torch.optim.AdamW(student.parameters(), lr=.003), cfg)

    @torch.no_grad()
    def exact_kl():
        student.eval()
        p = student(prompts)[:, -1].softmax(-1)
        q = teacher(prompts)[:, -1].softmax(-1)
        student.train()
        return (p * (p / q).log()).sum(-1).mean()

    start = exact_kl()
    metrics = [trainer.step(prompts) for _ in range(6)]
    assert metrics[-1]["updates"] == 24 and metrics[0]["tokens"] == 32
    assert any(m["clip_fraction"] > 0 for m in metrics)
    assert all(m["grad_norm"] > 0 and m["high_entropy_fraction"] == 1 for m in metrics)
    assert exact_kl() < start
    assert not torch.equal(initial, student.embedding.weight)
    assert all(torch.equal(a, b) and b.grad is None for a, b in zip(before, teacher.parameters()))
    assert all(p.grad is None for p in student.parameters()) and student.training and not teacher.training
