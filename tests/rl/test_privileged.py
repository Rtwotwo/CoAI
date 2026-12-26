"""Independent CRISP checks for https://arxiv.org/html/2603.05433v8, Algorithm 1."""

import math

import pytest
import torch

from coai.models.language.gpt1.configuration_gpt1 import GPT1Config
from coai.models.language.gpt1.modeling_gpt1 import GPT1ForCausalLM
from coai.rl.distillation.privileged import CRISPConfig, CRISPTrainer, crisp_loss
from coai.rl.distillation.trainer import StudentTrajectory


@pytest.mark.parametrize("k,anchor", [(1, None), (2, None), (2, (1, 3)), (2, (1, 1)), (4, None),
                                      (128, None), (None, None)])
@pytest.mark.parametrize("chunk", [1, 3, 128])
def test_partition_values_and_closed_form_logits_gradient(k, anchor, chunk):
    # The student and teacher prefer different IDs. The last two actions
    # of the short response have no labels and contain deliberately bad data.
    p = torch.tensor([[[.62, .20, .04, .14], [.02, .54, .21, .23], [.25, .25, .25, .25]],
                      [[.40, .35, .10, .15], [math.nan] * 4, [math.nan] * 4]], dtype=torch.double)
    q = torch.tensor([[[.09, .22, .57, .12], [.47, .18, .14, .21], [.01, .02, .90, .07]],
                      [[.01, .24, .45, .30], [math.nan] * 4, [math.nan] * 4]], dtype=torch.double)
    tokens = torch.tensor([[3, 2, 0], [0, -100, -100]])
    mask = tokens >= 0
    temp = .73
    student, teacher = (temp * p.log()).requires_grad_(), (temp * q.log()).requires_grad_()
    result = crisp_loss(student, teacher, tokens, mask, temperature=temp, chunk_size=chunk,
                        teacher_top_k=k, late_anchor=anchor)

    # Each logit gets the log mass ratio of its own partition cell.
    expected = torch.zeros_like(tokens, dtype=torch.double)
    grad = torch.zeros_like(student)
    objective = 0.
    for i, j in mask.nonzero().tolist():
        s, t = p[i, j], q[i, j]
        order = sorted(range(4), key=lambda v: -float(t[v]))
        keep = 4 if k is None else k
        groups = [[v] for v in order[:keep]]
        if keep < 4:
            groups.append(order[keep:])
        ratios = torch.zeros(4, dtype=torch.double)
        for group in groups:
            ratios[group] = math.log(float(s[group].sum() / t[group].sum()))
        kl = s.dot(ratios)
        weight = {None: [1., 1., 1.], (1, 3): [1., 1., .5], (1, 1): [1., 0., 0.]}[anchor][j]
        divisor = 4 if k is not None else 2 * int(mask[i].sum())
        expected[i, j] = kl * weight
        grad[i, j] = weight * s * (ratios - kl) / (temp * divisor)
        objective += float(expected[i, j]) / divisor

    assert result.loss.item() == pytest.approx(objective, abs=1e-12)
    assert result.tokens == 4 and result.credit is None
    torch.testing.assert_close(result.token_loss, expected)
    torch.testing.assert_close(result.reverse_kl, (p[mask] * (p[mask] / q[mask]).log()).sum() / 4)
    assert not result.token_loss.requires_grad and not result.reverse_kl.requires_grad
    if k in (1, 2):
        assert result.loss < result.reverse_kl
    result.loss.backward()
    torch.testing.assert_close(student.grad, grad, atol=1e-12, rtol=1e-11)
    assert teacher.grad is None and not student.grad[~mask].count_nonzero()


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_tiny_teacher_tail_survives_rounding(dtype):
    # Teacher top mass rounds to 1 in FP32. Its two-token complement
    # still contributes half the student's probability.
    student = torch.tensor([[[math.log(2), 0., 0.]]], dtype=dtype, requires_grad=True)
    teacher = torch.tensor([[[100., 0., 0.]]], dtype=dtype)
    ids = torch.tensor([[1]])
    result = crisp_loss(student, teacher, ids, ids.bool(), teacher_top_k=1)
    head = torch.sigmoid(student.detach().double()[0, 0, 0] - math.log(2)).item()
    expected = head * math.log(head) + (1 - head) * (math.log((1 - head) / 2) + 100)
    assert result.loss.dtype == torch.float32
    assert result.loss.item() == pytest.approx(expected, rel=1e-6)
    result.loss.backward()
    assert torch.isfinite(student.grad).all() and student.grad[0, 0, 0] < 0


@pytest.mark.parametrize("bad", [
    {"teacher_top_k": 0}, {"teacher_top_k": True}, {"refresh_interval": 0},
    {"refresh_interval": 1.5}, {"late_anchor": (1, 0)}, {"late_anchor": (0, 1)},
    {"late_anchor": (1, 3), "teacher_top_k": None}, {"temperature": math.inf},
    {"chunk_size": -1}, {"max_new_tokens": 0}, {"max_grad_norm": math.nan},
])
def test_invalid_config(bad):
    with pytest.raises(ValueError):
        CRISPConfig(**bad)


def test_invalid_logits_actions_and_masks():
    logits = torch.randn(1, 3, 4)
    tokens = torch.tensor([[0, 1, 2]])
    mask = tokens >= 0
    for bad in (mask.int(), ~mask, torch.tensor([[True, False, True]]), mask[:, :2]):
        with pytest.raises(ValueError):
            crisp_loss(logits, logits, tokens, bad)
    for bad in (tokens.float(), tokens + 2, tokens - 1):
        with pytest.raises(ValueError):
            crisp_loss(logits, logits, bad, mask)
    for bad in (logits.long(), logits[..., :3], logits[0]):
        with pytest.raises(ValueError):
            crisp_loss(logits, bad, tokens, mask)
    with pytest.raises(FloatingPointError):
        crisp_loss(logits, logits + math.nan, tokens, mask, teacher_top_k=2)


def make_trainer(interval=2):
    torch.manual_seed(125)
    model = GPT1ForCausalLM(GPT1Config(
        13, dim=16, layers=1, hidden_dim=32, heads=2, max_positions=24, dropout=.2,
    ))
    config = CRISPConfig(refresh_interval=interval, teacher_top_k=2, eos_token_id=0,
                         temperature=.8, max_new_tokens=4)
    return CRISPTrainer(model, torch.optim.AdamW(model.parameters(), lr=.003), config)


def test_model_matches_individual_prefix_scores_and_parameter_gradients():
    trainer = make_trainer()
    model, teacher = trainer.student, trainer.teacher
    prompts = torch.tensor([[1, 2], [1, 3]])
    concise = torch.tensor([[9, 8, 1, 2], [9, 8, 1, 3]])
    tokens = torch.tensor([[0, -100, -100], [5, 4, 0]])
    sample = StudentTrajectory(tokens, tokens >= 0)

    # Recompute each prefix in isolation, without the batched scoring helper.
    model.eval()
    pieces = []
    for i, j in sample.valid.nonzero().tolist():
        history = tokens[i, :j]
        s = model(torch.cat((prompts[i], history))[None])[0, -1] / .8
        t = teacher(torch.cat((concise[i], history))[None])[0, -1] / .8
        order = t.argsort(descending=True)
        masses = []
        for prob in (s.softmax(-1), t.softmax(-1)):
            masses.append(torch.stack([prob[order[0]], prob[order[1]], prob[order[2:]].sum()]))
        pieces.append((masses[0] * (masses[0] / masses[1]).log()).sum())
    reference = torch.stack(pieces).mean()
    grads = torch.autograd.grad(reference, tuple(model.parameters()))
    model.train()
    model.blocks[0].eval()
    flags = [m.training for m in model.modules()]
    calls = []
    handle = teacher.register_forward_pre_hook(
        lambda m, args: calls.append((m.training, torch.is_grad_enabled(), args[0].clone()))
    )
    trainer.collect(prompts, generator=torch.Generator().manual_seed(4))
    assert not calls
    report = trainer.objective(prompts, sample, teacher_prompts=concise)
    handle.remove()
    assert len(calls) == 1 and calls[0][:2] == (False, False)
    assert torch.equal(calls[0][2], torch.cat((concise, tokens[:, :-1].clamp_min(0)), 1))
    assert [m.training for m in model.modules()] == flags
    assert report.tokens == 4
    torch.testing.assert_close(report.loss, reference, atol=2e-7, rtol=2e-5)
    report.loss.backward()
    for param, grad in zip(model.parameters(), grads):
        torch.testing.assert_close(param.grad, grad, atol=2e-6, rtol=2e-4)
    assert all(not p.requires_grad and p.grad is None for p in teacher.parameters())


@pytest.mark.parametrize("interval", [None, 1, 2])
def test_hard_refresh_after_completed_updates(interval):
    trainer = make_trainer(interval)
    prompts = torch.tensor([[1, 2], [1, 3]])
    concise = torch.tensor([[9, 1, 2], [9, 1, 3]])
    model, teacher = trainer.student, trainer.teacher
    assert all(s.data_ptr() != t.data_ptr() for s, t in zip(model.parameters(), teacher.parameters()))
    for step in range(1, 4):
        old = {name: value.clone() for name, value in teacher.state_dict().items()}
        before = model.embedding.weight.detach().clone()
        metrics = trainer.step(prompts, teacher_prompts=concise)
        refresh = interval is not None and step % interval == 0
        assert metrics["teacher_refreshed"] is refresh and metrics["updates"] == step
        assert metrics["grad_norm"] > 0 and metrics["mean_length"] == metrics["tokens"] / 2
        assert not torch.equal(model.embedding.weight, before)
        reference = model.state_dict() if refresh else old
        for name, value in teacher.state_dict().items():
            assert torch.equal(value, reference[name])
        assert all(p.grad is None for p in model.parameters())
        assert all(p.grad is None for p in teacher.parameters())
        assert model.training and not teacher.training


def test_invalid_context_or_response_cannot_update_snapshot():
    trainer = make_trainer(1)
    prompts = torch.tensor([[1, 2], [1, 3]])
    concise = torch.tensor([[9, 1, 2], [9, 1, 3]])
    for bad in (None, prompts, torch.tensor([[1, 2], [7, 3]]), concise[:1], concise.float(), concise + 10):
        with pytest.raises(ValueError):
            trainer.step(prompts, teacher_prompts=bad)
    for ids in (torch.tensor([[0, 1], [2, 3]]), torch.tensor([[1, 2], [13, 4]])):
        with pytest.raises(ValueError):
            trainer.objective(prompts, StudentTrajectory(ids, ids >= 0), teacher_prompts=concise)
    assert trainer.updates == 0 and not trainer.optimizer.state
    assert all(p.grad is None for p in trainer.student.parameters())
    assert all(torch.equal(s, t) for s, t in zip(trainer.student.parameters(), trainer.teacher.parameters()))


def test_mid_window_checkpoint_preserves_teacher_and_rollouts(tmp_path):
    first = make_trainer(3)
    rng = torch.Generator().manual_seed(819)
    prompts = torch.tensor([[1, 2], [1, 3]])
    concise = torch.tensor([[9, 1, 2], [9, 1, 3]])

    def step(trainer, generator):
        return trainer.step(prompts, teacher_prompts=concise, generator=generator)

    step(first, rng)
    path = tmp_path / "crisp.pt"
    torch.save(first.state_dict(generator=rng), path)
    state = torch.load(path, weights_only=True)
    replay = make_trainer(3)
    other = torch.Generator().manual_seed(0)
    with pytest.raises(ValueError, match="generator"):
        replay.load_state_dict(state)
    with pytest.raises(ValueError, match="original"):
        make_trainer(2).load_state_dict(state, generator=other)
    replay.load_state_dict(state, generator=other)
    assert replay.updates == 1
    assert any(not torch.equal(s, t) for s, t in zip(replay.student.parameters(), replay.teacher.parameters()))
    for refresh in (False, True, False):
        actual = step(replay, other)
        assert actual["teacher_refreshed"] == refresh and actual == step(first, rng)
        for name in ("student", "teacher"):
            for a, b in zip(getattr(first, name).parameters(), getattr(replay, name).parameters(), strict=True):
                assert torch.equal(a, b)
        assert torch.equal(rng.get_state(), other.get_state())
