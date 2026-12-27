"""Check the offline parcel sorter on all four held-out images.

https://github.com/Rtwotwo/CoAI/blob/main/docs/prepared_images.md
"""

from pathlib import Path

import pytest
import torch


with pytest.MonkeyPatch.context() as patch:
    patch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "examples"))
    import connected_tasks as demo


def test_connected_tasks(capsys):
    rng = torch.get_rng_state()
    threads = torch.get_num_threads()
    model = demo.train()
    assert not model.training
    assert next(model.parameters()).device.type == "cpu"

    for channel, color, destination in ((0, "red", "inspection"), (2, "blue", "dispatch")):
        for x, side in ((0, "left"), (8, "right")):
            # Supply only pixels at a vertical offset absent from the training set.
            image = torch.zeros(3, 16, 16)
            image[channel, 4:12, x:x + 8] = 1
            response = demo.sort_parcel(model, image)
            output = capsys.readouterr().out
            assert "2 questions share 1 image" in output
            assert "reused 4 image KV tokens" in output
            assert f"color={color}, side={side}" in output
            assert response == f"Move the parcel from the {side} belt to {destination}."

    assert torch.equal(torch.get_rng_state(), rng)
    assert torch.get_num_threads() == threads
