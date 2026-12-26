"""Check rich feedback against independent full-vocabulary teacher forcing."""

import copy

import pytest
import torch

from coai import (
    AutoConfig, AutoModelForImageTextToText, Gemma3Processor, Idefics3Processor,
    LoopVLProcessor, Qwen2_5_VLProcessor, Qwen3VLProcessor,
)
from coai.generation import MultimodalPrefixCache
from coai.models.vision_language.qwen2_5_vl import Video as TimedVideo
from coai.models.vision_language.qwen3_vl import Video
from coai.rl import multimodal_sdpo_loss, sample_multimodal_answers


DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
FAMILIES = ("gemma3", "loopvl", "qwen3_vl", "qwen2_5_vl", "idefics3")


def build(family, device="cpu"):
    torch.manual_seed(43)
    cfg = AutoConfig.for_model(family)
    model = AutoModelForImageTextToText.from_config(cfg).to(device)
    factory = dict(gemma3=Gemma3Processor, loopvl=LoopVLProcessor, qwen3_vl=Qwen3VLProcessor,
                   qwen2_5_vl=Qwen2_5_VLProcessor, idefics3=Idefics3Processor)
    proc = factory[family](cfg)
    image = torch.rand(3, 16, 16, device=device)
    frames = Video(torch.stack((image, -image, image)), [[33], [34]])

    def pack(answers=None, feedback=False):
        first = [4, 5] + ([14, 15, 16] if feedback else [])
        second = [7, 8, 9] + ([20] if feedback else [])
        if family == "idefics3":
            return proc([[[2], image, first], [second]], answers=answers, device=device)
        if family == "qwen2_5_vl":
            video = TimedVideo(torch.stack((image, -image, image)), 2.)
            return proc([[[2], image, video, first], [second]], answers=answers, device=device)
        if family == "qwen3_vl":
            return proc([[[2], image, frames, first], [second]], answers=answers, device=device)
        return proc([first, second], images=[[image], []], answers=answers, device=device)

    return model, pack


def prediction_rows(model, batch, row):
    inputs = {k: v for k, v in batch.items() if k != "labels"}
    logits = model(**inputs)[row]
    locations = (batch["labels"][row] != -100).nonzero().flatten()
    support = [i for i in range(model.config.vocab_size) if i not in model.config.media_ids]
    return logits[locations - 1][:, support].float()


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("device", DEVICES)
def test_full_kl_teacher_alignment_and_gradient(family, device):
    model, pack = build(family, device)
    teacher = copy.deepcopy(model)
    answers = [[7, 12, 1], [22]]
    student, feedback = pack(answers), pack(answers, True)
    model.train()
    model.lm_head.eval()
    result = multimodal_sdpo_loss(model, student, feedback, teacher=teacher, temperature=.85)
    assert model.training and not model.lm_head.training and teacher.training
    assert result.tokens == 4 and result.credit.shape == (2, 3)
    result.loss.backward()
    assert all(p.grad is None for p in teacher.parameters())
    gradient = model.embedding.weight.grad.clone()
    assert gradient.norm() > 0
    model.zero_grad(set_to_none=True)
    teacher.eval()
    model.eval()
    terms = []
    for row in range(2):
        p = (prediction_rows(model, student, row) / .85).log_softmax(-1)
        with torch.no_grad():
            q = (prediction_rows(teacher, feedback, row) / .85).log_softmax(-1)
        terms.append((p.exp() * (p - q)).sum(-1))
    oracle = torch.cat(terms).mean()
    oracle.backward()
    torch.testing.assert_close(result.loss, oracle, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(gradient, model.embedding.weight.grad, atol=5e-6, rtol=2e-5)


@pytest.mark.parametrize("family", FAMILIES)
def test_collect_replay_and_invalidate(family):
    model, pack = build(family)
    store = MultimodalPrefixCache(model, max_bytes=1 << 20, max_feature_bytes=1 << 16)
    prompt = pack()
    options = dict(max_new_tokens=5, temperature=.7)

    def collect():
        return sample_multimodal_answers(model, prompt, generator=torch.Generator().manual_seed(28),
                                         prefix_cache=store, namespace="feedback", **options)

    answers = collect()
    assert collect() == answers and store.info().hits == 2
    assert all(1 <= len(row) <= 5 and not set(row).intersection(model.config.media_ids) for row in answers)
    assert model.training
    result = multimodal_sdpo_loss(model, pack(answers), pack(answers, True), method="sampled",
                                  temperature=.7, include_rows=torch.tensor([True, False]))
    assert result.tokens == len(answers[0]) and not result.credit[1].any()
    optimizer = torch.optim.SGD(model.parameters(), lr=.001)
    result.loss.backward()
    optimizer.step()
    collect()
    assert store.info().invalidations == 1


@pytest.mark.parametrize("family", FAMILIES)
def test_reject_mismatched_answers_and_label_shift(family):
    model, pack = build(family)
    student = pack([[4, 6], [9]])
    with pytest.raises(ValueError, match="same sampled"):
        multimodal_sdpo_loss(model, student, pack([[4, 8], [9]], True))
    broken = dict(student, labels=student["labels"].roll(-1, 1))
    with pytest.raises(ValueError):
        multimodal_sdpo_loss(model, student, broken)
    with pytest.raises(ValueError):
        sample_multimodal_answers(model, student, max_new_tokens=3)
    with pytest.raises(ValueError):
        multimodal_sdpo_loss(model, student, student, include_rows=torch.ones(2))
    if family == "loopvl":
        del student["token_type_ids"]
        with pytest.raises(ValueError, match="LoopVL"):
            multimodal_sdpo_loss(model, student, student)


def test_stop_at_first_eos_in_each_row(monkeypatch):
    model, pack = build("gemma3")
    prompt = pack()

    def finish(input_ids, **options):
        return torch.cat((input_ids, torch.tensor([[8, 1, 1], [4, 8, 7]])), 1)

    monkeypatch.setattr(model, "generate", finish)
    assert sample_multimodal_answers(model, prompt, max_new_tokens=3) == [[8, 1], [4, 8, 7]]
