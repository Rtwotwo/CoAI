"""Joint text prediction, episode indexing and reproducible hierarchy updates."""

import pytest
import torch

import coai
from coai.components.llm_jepa import LLMJEPA
from coai.models.world_models.hjepa import Episode, EpisodeClips, WorldTrainer

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def config():
    return coai.HJEPAConfig(
        observation_dim=3, dim=16, hidden_dim=32, heads=2, encoder_layers=1,
        predictor_layers=1, projections=8, strides=(2,), windows=(2,),
    )


def episode(length):
    return Episode(torch.randn(length, 3), torch.randn(length - 1, 2))


def test_episode_sampling_is_never_cross_boundary():
    clips = EpisodeClips([episode(length) for length in (2, 10, 3, 6)], config(), step=2)
    assert clips.clip_length == 6
    assert [clips.locate(i) for i in range(len(clips))] == [(1, 0), (1, 2), (1, 4), (3, 0)]
    assert clips[2].actions.shape == (5, 2)
    torch.testing.assert_close(clips[2].actions, clips.episodes[1].actions[4:9])
    batch = clips.sample(12)
    for i, (e, start) in enumerate(zip(batch.episode, batch.start)):
        torch.testing.assert_close(batch.observations[i], clips.episodes[e].observations[start:start + 6])
    with pytest.raises(ValueError):
        EpisodeClips([episode(3)], config())
    with pytest.raises(IndexError):
        clips.locate(len(clips))


@pytest.mark.parametrize("device", DEVICES)
def test_trainer_reproduces_next_update(tmp_path, device):
    def make(seed):
        model = coai.HJEPAModel(config()).to(device)
        return WorldTrainer(model, torch.optim.AdamW(model.parameters()), seed=seed)

    data = EpisodeClips([episode(11), episode(18)], config())
    first = make(15)
    initial = first.train_step(data, 4)
    assert [x.transitions for x in initial.levels] == [5, 2]
    torch.save(first.state_dict(), tmp_path / "trainer.pt")
    second = make(42)
    second.load_state_dict(torch.load(tmp_path / "trainer.pt", map_location="cpu", weights_only=True))
    actual, expected = second.train_step(data, 4), first.train_step(data, 4)
    assert actual.step == expected.step == 2
    assert actual.loss == pytest.approx(expected.loss)
    for p, q in zip(first.model.parameters(), second.model.parameters()):
        torch.testing.assert_close(p, q)


@pytest.mark.parametrize("family", ["coai_gpt1", "coai_gpt2", "coai_gpt3", "coai_gpt_oss"])
@pytest.mark.parametrize("device", DEVICES)
def test_paired_views_are_independent_and_right_padding_is_invisible(family, device):
    options = dict(dim=16, heads=2, hidden_dim=32, layers=2)
    if family == "coai_gpt_oss":
        options = dict(hidden_size=16, intermediate_size=32, num_hidden_layers=2, num_attention_heads=2,
                       num_key_value_heads=1, num_local_experts=3, head_dim=8)
    cfg = coai.AutoConfig.for_model(family, vocab_size=37, **options)
    decoder = coai.AutoModelForCausalLM.from_config(cfg)
    model = LLMJEPA(decoder, (35, 36), weight=0.3).to(device).eval()
    source = torch.tensor([[3, 4, -100], [1, 2, 3]], device=device)
    lengths = torch.tensor([2, 3], device=device)
    target = torch.tensor([[11, 12], [13, 14]], device=device)
    tokens = torch.tensor([[1, 2, 3, 4], [1, 2, 3, 5]], device=device)
    result = model(tokens, source, target, source_lengths=lengths)
    reference = decoder.encode(torch.tensor([[3, 4, 35, 36]], device=device))[0, -1]
    torch.testing.assert_close(result.prediction[0], reference, atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(result.target, decoder.encode(target)[:, -1])
    torch.testing.assert_close(result.loss, decoder.loss(tokens) + 0.3 * result.alignment)
    result.alignment.backward()
    grad = decoder.embedding.weight.grad
    assert grad[36].norm() > 0 and grad[14].norm() > 0
    assert source[0, -1] == -100


def test_identity_predictor():
    decoder = coai.GPT1ForCausalLM(coai.GPT1Config(30, dim=16, heads=2, layers=1, hidden_dim=32))
    model = LLMJEPA(decoder).eval()
    x = torch.tensor([[2, 3, 4]])
    assert model(x, x, x).alignment.abs() < 1e-6
    with pytest.raises(ValueError):
        model.embed(x, torch.tensor([0]))
