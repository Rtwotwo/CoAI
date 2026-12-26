"""Exercise native processor packing, streaming, sharding and recipe restart.

https://huggingface.co/docs/safetensors/en/api/torch
https://huggingface.co/Qwen/Qwen3.5-35B-A3B/blob/main/video_preprocessor_config.json
https://huggingface.co/llava-hf/llava-1.5-7b-hf/blob/main/preprocessor_config.json
https://huggingface.co/HuggingFaceTB/SmolVLM2-2.2B-Instruct/blob/main/preprocessor_config.json
"""

import json
import math
from pathlib import Path
import shutil
import stat
from types import SimpleNamespace

import pytest
import torch

from coai.models.vision_language.llava import LlavaProcessor
from coai.models.vision_language.llava_next_video import LlavaNextVideoProcessor
from coai.models.vision_language.qwen3_5_moe_vl import Qwen3_5MoeProcessor, Video
from coai.models.vision_language.smolvlm import SmolVLMProcessor
from coai.training import RecipeTrainer, TrainingRecipe, get_scale
from coai.training import visual_data
from coai.training.visual_data import visual_data_id, visual_updates


def _write(root, *rows):
    data = root / "train.jsonl"
    data.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    return data


def _save(path, value):
    pytest.importorskip("safetensors.torch").save_file({"pixels": value.contiguous()}, str(path))


def _recipe(model="llava-debug", **options):
    return TrainingRecipe(model, warmup_steps=0, **{"total_steps": 1, **options})


@pytest.mark.parametrize("model,processor", [
    ("llava-debug", LlavaProcessor),
    ("llava-next-video-debug", LlavaNextVideoProcessor),
    ("smolvlm-debug", SmolVLMProcessor),
    ("qwen3.5-moe-debug", Qwen3_5MoeProcessor),
])
def test_interleaved_media_equal_native_training_batch(tmp_path, model, processor):
    image = torch.linspace(-1, 1, 3 * 16 * 16).view(3, 16, 16)
    clip = torch.stack([image.flip(2), -image, image.flip(1)])
    _save(tmp_path / "image.safetensors", image)
    _save(tmp_path / "video.safetensors", clip)
    _save(tmp_path / "other.safetensors", -image)
    video = {"frames": "video.safetensors"}
    native = clip
    if model == "qwen3.5-moe-debug":
        video["timestamps"] = [[19], [20, 21]]
        native = Video(clip, video["timestamps"])
    data = _write(
        tmp_path,
        {"parts": [[1, 3], {"image": "image.safetensors"}, [4], video, [5], {"image": "other.safetensors"}],
         "answer": [0, 8, 2]},
        {"parts": [[1], {"image": "other.safetensors"}], "answer": [7]},
        {"parts": [[1]], "answer": [6, 2]},
    )
    recipe = _recipe(model, micro_batch_size=3)
    batch, = next(visual_updates(data, recipe))
    expected = processor(get_scale(model).config())(
        [[[1, 3], image, [4], native, [5], -image], [[1], -image], [[1]]],
        answers=[[0, 8, 2], [7], [6, 2]],
    )
    torch.testing.assert_close(batch, expected, rtol=0, atol=0)
    mask, labels = batch["attention_mask"], batch["labels"]
    assert not mask[2, 0] and labels[~mask].eq(-100).all()
    assert labels[labels != -100].tolist() == [0, 8, 2, 7, 6, 2]
    if model == "qwen3.5-moe-debug":
        assert batch["video_grid_thw"].tolist() == [[2, 4, 4]]
        assert batch["image_grid_thw"].tolist() == [[1, 4, 4]] * 3
    metrics = RecipeTrainer(recipe).step([batch])
    assert metrics.targets == 6 and math.isfinite(metrics.loss) and metrics.grad_norm > 0


@pytest.mark.parametrize("model", ["llava-debug", "smolvlm-debug", "qwen3.5-moe-debug"])
def test_rgb_files_in_manifest_order(tmp_path, model):
    image = pytest.importorskip("PIL.Image")
    directory = tmp_path / "frames"
    directory.mkdir()
    red = torch.tensor([255, 0, 0], dtype=torch.uint8)[:, None, None].expand(3, 16, 24)
    image.new("RGB", (24, 16), (255, 0, 0)).save(directory / "z.png")
    image.new("L", (24, 16), 63).save(directory / "a.jpg")
    gray = torch.full_like(red, 63)
    data = _write(tmp_path, {
        "parts": [[1], {"image": "frames/a.jpg"}, [3], {"frames": ["frames/z.png", "frames/a.jpg"]}],
        "answer": [4, 5],
    })
    recipe = _recipe(model)
    batch, = next(visual_updates(data, recipe))
    cfg = get_scale(model).config()
    frames = torch.stack([red, gray])
    if model == "llava-debug":
        expected = LlavaProcessor(cfg)([[[1], gray, [3], frames]], answers=[[4, 5]])
    elif model == "smolvlm-debug":
        expected = SmolVLMProcessor(cfg)([[[1], gray[None], [3], frames]], answers=[[4, 5]])
    else:
        expected = Qwen3_5MoeProcessor(cfg)(
            [[[1], gray.float() / 127.5 - 1, [3], Video(frames.float() / 127.5 - 1)]], answers=[[4, 5]],
        )
    torch.testing.assert_close(batch, expected)


def test_disjoint_rank_slices_and_update_boundary_resume(tmp_path, monkeypatch):
    recipe = _recipe("smolvlm-debug", micro_batch_size=2, accumulation_steps=2, total_steps=2)
    rows = []
    for i in range(16):
        name = f"{i}.safetensors"
        _save(tmp_path / name, torch.full((3, 8, 12), i + 1.))
        rows.append({"parts": [[1], {"image": name}], "answer": [i]})
    data = _write(tmp_path, *rows)
    read = []
    original = visual_data._tensor

    def track(path, stacked):
        read.append(int(path.stem))
        return original(path, stacked)

    monkeypatch.setattr(visual_data, "_tensor", track)
    consumed = []
    for rank in (0, 1):
        read.clear()
        steps = list(visual_updates(data, recipe, rank=rank, world_size=2))
        expected = [i for i in range(16) if i // 2 % 2 == rank]
        assert read == expected
        assert [i for step in steps for batch in step for i in batch["labels"][:, -1].tolist()] == expected
        consumed.extend(read)
        read.clear()
        suffix = list(visual_updates(data, recipe, rank=rank, world_size=2, start_step=1))
        torch.testing.assert_close(suffix, steps[1:], rtol=0, atol=0)
        assert read == expected[4:]
    assert sorted(consumed) == list(range(16))
    assert not list(visual_updates(data, recipe, world_size=2, start_step=2))
    data = _write(tmp_path, *rows[:-1])
    for rank in (0, 1):
        updates = visual_updates(data, recipe, world_size=2, rank=rank)
        next(updates)
        with pytest.raises(ValueError, match="Update 1 needs 8 examples, got 7"):
            next(updates)


def test_fingerprint_and_bit_exact_trainer_resume(tmp_path):
    root = tmp_path / "dataset"
    root.mkdir()
    image = torch.linspace(-1, 1, 3 * 16 * 16).view(3, 16, 16)
    _save(root / "a.safetensors", image)
    _save(root / "b.safetensors", -image)
    data = _write(root, {"parts": [[1], {"image": "a.safetensors"}], "answer": [8, 2]},
                  {"parts": [[1], {"frames": ["a.safetensors", "b.safetensors"]}], "answer": [6, 4, 2]})
    identity = visual_data_id(data)
    copy = shutil.copytree(root, tmp_path / "other") / data.name
    assert visual_data_id(copy) == identity
    copy.write_bytes(copy.read_bytes() + b"\n")
    assert visual_data_id(copy) != identity
    recipe = _recipe("qwen3.5-moe-debug", total_steps=2, mtp_weight=0.25)
    trainer = RecipeTrainer(recipe)
    batches = visual_updates(data, recipe)
    trainer.step(next(batches))
    checkpoint = tmp_path / "checkpoint.pt"
    trainer.save(checkpoint, data_id=identity)
    expected = trainer.step(next(batches))
    restored = RecipeTrainer(recipe)
    restored.restore(checkpoint, data_id=visual_data_id(data))
    assert restored.step(next(visual_updates(data, recipe, start_step=restored.completed))) == expected
    for p, q in zip(trainer.model.parameters(), restored.model.parameters(), strict=True):
        torch.testing.assert_close(p, q, rtol=0, atol=0)
    _save(root / "b.safetensors", image.flip(1))
    changed = visual_data_id(data)
    assert changed != identity
    with pytest.raises(ValueError, match="mismatch"):
        restored.restore(checkpoint, data_id=changed)


def test_streaming_line_errors_and_rank_validation(tmp_path):
    data = tmp_path / "stream.jsonl"
    data.write_bytes(b'\xef\xbb\xbf{"parts":[[1]],"answer":[3]}\n\n{"parts":[],"answer":[1]}\n')
    recipe = _recipe(total_steps=2)
    updates = visual_updates(data, recipe)
    assert next(updates)[0]["input_ids"].tolist() == [[1, 3]]
    with pytest.raises(ValueError, match="line 3"):
        next(updates)
    for options in ({"rank": 1}, {"world_size": 0}, {"rank": -1}, {"start_step": 3}, {"start_step": True}):
        with pytest.raises(ValueError):
            next(visual_updates(data, recipe, **options))
    with pytest.raises(ValueError, match="Unsupported"):
        next(visual_updates(data, _recipe("llama-debug")))


@pytest.mark.parametrize("part", [
    [], [True], [1.5], [-1], "text", {}, {"image": "missing.png"}, {"frames": []}, {"frames": "one.png"},
    {"image": "x.png", "frames": ["x.png"]}, {"frames": ["x.png"], "timestamps": [0.5]},
    {"image": "../escape.png"}, {"image": "sub/../../escape.jpg"}, {"image": "/root.png"},
    {"image": r"C:\outside.png"}, {"image": r"\\host\share\x.jpg"}, {"image": "https://example.org/a.png"},
    {"image": "a.png:other.jpg"}, {"image": "bad.pt"}, {"image": "bad.pkl"}, {"image": "bad.py"},
])
def test_reject_malformed_rows_and_unsafe_paths(tmp_path, part):
    (tmp_path / "bad.pt").write_bytes(b"untrusted")
    data = _write(tmp_path, {"parts": [part], "answer": [7]})
    with pytest.raises(ValueError, match="line 1"):
        visual_data_id(data)
    with pytest.raises(ValueError, match="line 1"):
        next(visual_updates(data, _recipe()))


def test_link_cannot_redirect_to_external_file(tmp_path, monkeypatch):
    root = tmp_path / "train"
    root.mkdir()
    outside = tmp_path / "outside.png"
    outside.write_bytes(b"external")
    link = root / "link.png"
    try:
        link.symlink_to(outside)
    except OSError:
        # Unprivileged Windows accounts may lack CreateSymbolicLink. Exercise
        # the same lstat rejection before any attempt to open the target.
        lstat = Path.lstat

        def linked(path):
            return SimpleNamespace(st_mode=stat.S_IFLNK) if path == link else lstat(path)

        monkeypatch.setattr(Path, "lstat", linked)
    data = _write(root, {"parts": [{"image": "link.png"}], "answer": [8]})
    with pytest.raises(ValueError, match="links"):
        visual_data_id(data)
    with pytest.raises(ValueError, match="links"):
        next(visual_updates(data, _recipe()))


def test_bounded_reads_and_no_decoder_fallback(tmp_path, monkeypatch):
    data = _write(tmp_path, {"parts": [{"image": "bad.png"}], "answer": [8]})
    (tmp_path / "bad.png").write_bytes(b"not an image")
    with monkeypatch.context() as limits:
        limits.setattr(visual_data, "_MAX_LINE", 8)
        with pytest.raises(ValueError, match="Line exceeds"):
            visual_data_id(data)
    with monkeypatch.context() as limits:
        limits.setattr(visual_data, "_MAX_FILE", 8)
        with pytest.raises(ValueError, match="Media file exceeds"):
            next(visual_updates(data, _recipe()))
    pytest.importorskip("PIL.Image")
    with pytest.raises(ValueError, match="RGB image"):
        next(visual_updates(data, _recipe()))


def test_reject_ambiguous_schema_or_reserved_tokens(tmp_path):
    data = tmp_path / "bad.jsonl"
    for raw in ['{"parts":[[1]],"answer":[2],"answer":[4]}', '{"parts":[[1]],"answer":[]}',
                '{"parts":[[1]],"answer":[4],"extra":false}']:
        data.write_text(raw, encoding="utf8")
        with pytest.raises(ValueError, match="line 1"):
            visual_data_id(data)
    for text, answer in (([127], [1]), ([1], [127]), ([1], [128])):
        data = _write(tmp_path, {"parts": [text], "answer": answer})
        with pytest.raises(ValueError, match="vocabulary"):
            next(visual_updates(data, _recipe()))


def test_media_shape_timestamp_and_expanded_width_validation(tmp_path):
    recipe = _recipe("qwen3.5-moe-debug")
    pixels = torch.ones(3, 16, 16)
    _save(tmp_path / "good.safetensors", pixels)
    _save(tmp_path / "clip.safetensors", pixels.repeat(3, 1, 1, 1))
    for bad, reason in [
        (pixels[:2], "CHW"), (pixels[None], "CHW"), (pixels.byte(), "float32"),
        (pixels * float("nan"), "finite"), (pixels[:, :, :15], "merge cells"),
    ]:
        _save(tmp_path / "bad.safetensors", bad)
        data = _write(tmp_path, {"parts": [{"image": "bad.safetensors"}], "answer": [3]})
        with pytest.raises(ValueError, match=reason):
            next(visual_updates(data, recipe))
    (tmp_path / "bad.safetensors").write_bytes(b"not a tensor file")
    with pytest.raises(ValueError, match="safetensors"):
        next(visual_updates(data, recipe))
    _save(tmp_path / "bad.safetensors", pixels[:, :8])
    data = _write(tmp_path, {"parts": [{"frames": ["good.safetensors", "bad.safetensors"]}], "answer": [3]})
    with pytest.raises(ValueError, match="matching shapes"):
        next(visual_updates(data, recipe))
    data = _write(tmp_path, {"parts": [{"frames": "clip.safetensors", "timestamps": [[4]]}], "answer": [3]})
    with pytest.raises(ValueError, match="temporal patch"):
        next(visual_updates(data, recipe))
    with pytest.raises(ValueError, match="only by Qwen"):
        next(visual_updates(data, _recipe()))
    data = _write(tmp_path, {"parts": [[1], {"image": "good.safetensors"}], "answer": [3]})
    for model, width in [("llava-debug", 18), ("smolvlm-debug", 6), ("qwen3.5-moe-debug", 8)]:
        batch, = next(visual_updates(data, _recipe(model, sequence_length=width)))
        assert batch["labels"].shape == (1, width)
        with pytest.raises(ValueError, match="sequence_length"):
            next(visual_updates(data, _recipe(model, sequence_length=width - 1)))
