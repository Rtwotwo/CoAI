"""Train a small V-JEPA style predictor and export its online encoder."""

from tempfile import TemporaryDirectory

import torch

from coai import AutoModel, AutoModelForPreTraining, VJEPAConfig
from coai.models.self_supervised.vjepa import sample_tube_mask


def main():
    torch.manual_seed(17)
    torch.set_num_threads(1)
    config = VJEPAConfig(
        dim=48, heads=4, hidden_dim=96, layers=2, patch_size=4, tubelet_size=2,
        predictor_dim=24, predictor_heads=3, predictor_layers=1,
    )
    model = AutoModelForPreTraining.from_config(config)
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=3e-4)
    video = torch.rand(2, 6, 3, 16, 24)
    mask = sample_tube_mask(2, model.online.grid(video), (3, 2, 2))
    output = model(video, mask)
    output.loss.backward()
    optimizer.step()
    model.update_teacher()
    print("Hidden tubelets", mask.target.shape, "feature MAE", output.loss.item())
    with TemporaryDirectory() as directory:
        model.online.save_pretrained(directory)
        exported = AutoModel.from_pretrained(directory)
        torch.testing.assert_close(exported(video), model.online(video))
        print("Exported features", exported(video).shape)


if __name__ == "__main__":
    main()
