"""One Music-JEPA step with synthetic controls. https://arxiv.org/abs/2607.22000"""

from tempfile import TemporaryDirectory

import torch

from coai.harness import JEPAHarness, JEPASettings

from coai.models.jepa.music_jepa import MusicJEPAConfig, MusicJEPAForPreTraining


def main():
    torch.manual_seed(17)
    cfg = MusicJEPAConfig(dim=32, hidden_dim=64, layers=2, action_layers=1, predictor_layers=1)
    model = MusicJEPAForPreTraining(cfg)
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                                  lr=6e-4, weight_decay=1e-4)
    t = cfg.frames
    spectrogram = -80 * torch.rand(2, 2 * t, cfg.mel_bins)
    roll = torch.randint(128, (2, 2 * t, cfg.pitches)).float()
    pedal = torch.randint(128, (2, 2 * t)).float()
    settings = JEPASettings(total_updates=1, start_momentum=cfg.momentum, end_momentum=cfg.momentum)
    harness = JEPAHarness(model, optimizer, settings)
    stats = harness.step(dict(spectrogram=spectrogram, piano_roll=roll, pedal=pedal))
    print(f"Loss {stats['loss']:.4f}, EMA updates {model.updates.item()}")

    with TemporaryDirectory() as path, torch.inference_mode():
        model.save_pretrained(path)
        restored = MusicJEPAForPreTraining.from_pretrained(path)
        audio = restored.model(spectrogram[:, :t])
        future = restored.predict_next(spectrogram[:, :t], roll[:, t:], pedal[:, t:])
        prior = restored.predict_action(roll[:, :t], pedal[:, :t])
        torch.testing.assert_close(future, restored(spectrogram, roll, pedal).predictions)
        print("Current sound, predicted sound and predicted action", audio.shape, future.shape, prior.shape)


if __name__ == "__main__":
    main()
