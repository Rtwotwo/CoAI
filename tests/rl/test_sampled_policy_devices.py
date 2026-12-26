"""Cross-device loss and gradient comparisons for sampled language policies."""

import pytest
import torch

from coai.rl import eopd_loss, tapo_loss


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")
def test_distillation_and_policy_gradients_agree_between_devices():
    generator = torch.Generator().manual_seed(302)
    student = torch.randn(2, 6, 57, generator=generator)
    teacher = torch.randn(2, 6, 57, generator=generator)
    actions = torch.randint(0, 57, (2, 6), generator=generator)
    mask = torch.arange(6)[None, :] < torch.tensor([4, 6])[:, None]
    behavior = -torch.rand(2, 6, generator=generator)
    advantages = torch.tensor([0.7, -0.3])

    def evaluate(device):
        logits = student.to(device).clone().requires_grad_()
        current = (behavior + 0.03).to(device).requires_grad_()
        eopd = eopd_loss(logits, teacher.to(device), actions.to(device), mask.to(device), chunk_size=3)
        tapo = tapo_loss(current, behavior.to(device), advantages.to(device), mask.to(device))
        (eopd.loss + tapo.loss).backward()
        return tuple(x.detach().cpu() for x in (eopd.loss, tapo.loss, logits.grad, current.grad))

    torch.testing.assert_close(evaluate("cpu"), evaluate("cuda"), atol=1e-6, rtol=1e-5)
