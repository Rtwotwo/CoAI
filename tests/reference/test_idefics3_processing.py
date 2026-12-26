"""Offline parity with the PIL-based Transformers 4.57.3 image processor.

https://github.com/huggingface/transformers/tree/v4.57.3/src/transformers/models/idefics3
"""

import pytest
import torch

from coai import Idefics3Config, Idefics3ForConditionalGeneration, Idefics3Processor


@pytest.fixture
def hf(monkeypatch):
    library = pytest.importorskip("transformers")
    if library.__version__ != "4.57.3":
        pytest.skip("Requires the 4.57.3 image and model definitions")
    for name in ("_librosa_available", "_torchvision_available"):
        monkeypatch.setattr(library.utils.import_utils, name, False)
    return library


def test_meta_matches_released_schema(hf):
    cfg = Idefics3Config.released()
    with torch.device("meta"):
        ours = Idefics3ForConditionalGeneration(cfg)
        reference = hf.Idefics3ForConditionalGeneration(hf.Idefics3Config.from_dict(cfg.to_transformers_dict()))
    assert {k: p.shape for k, p in ours.state_dict().items()} == {
        k: p.shape for k, p in reference.state_dict().items()
    }


@pytest.mark.parametrize("edge", (16, 49, 64))
@pytest.mark.parametrize("shape", ((29, 17), (29, 29), (17, 32), (71, 38)))
def test_rgb_lanczos_grid_and_prompt(hf, edge, shape):
    pytest.importorskip("PIL", minversion="9.1")
    from transformers.models.idefics3.image_processing_idefics3 import Idefics3ImageProcessor
    from transformers.models.idefics3.processing_idefics3 import get_image_prompt_string

    upstream = Idefics3ImageProcessor(size={"longest_edge": edge}, max_image_size={"longest_edge": 16})
    cfg = Idefics3Config()
    rgb = torch.randint(0, 256, (3, *shape), dtype=torch.uint8, generator=torch.Generator().manual_seed(417))
    expected = upstream(images=[[rgb.permute(1, 2, 0).numpy()]], return_row_col_info=True, return_tensors="pt")
    processor = Idefics3Processor(cfg, longest_edge=edge)
    views = processor.views(rgb)
    torch.testing.assert_close(views.pixels, expected.pixel_values[0], rtol=0., atol=0.)
    assert torch.equal(views.mask, expected.pixel_attention_mask[0])
    assert (views.rows, views.columns) == (expected.rows[0][0], expected.cols[0][0])
    template = get_image_prompt_string(views.rows, views.columns, cfg.image_seq_len,
                                       "<fake_token_around_image>", "<image>", "<global-img>")
    assert views.template(cfg.image_seq_len) == template

    class Tokenizer:
        def encode(self, text, *, add_special_tokens):
            assert not add_special_tokens
            if text == "<image>":
                return [cfg.image_token_id]
            assert text == template
            return [33] + [cfg.image_token_id] * text.count("<image>") + [34]

    packed = Idefics3Processor(cfg, Tokenizer(), longest_edge=edge)([[[1], rgb, [7]]])
    torch.testing.assert_close(packed["pixel_values"], expected.pixel_values)
    assert packed["input_ids"][0, [0, 1, -2, -1]].tolist() == [1, 33, 34, 7]
