"""U-Net train + infer smoke test."""

from __future__ import annotations

import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch.nn import MSELoss
from torch.utils.data import DataLoader, TensorDataset

SMOKE_UNET_OUT = Path(__file__).resolve().parent / "heatplume_unet_smoke"


class TestUnetTrainInfer(unittest.TestCase):
    def test_unet_train_then_infer_smoke(self):
        """One-epoch U-Net train via Trainer, then save/load + Model.infer.

        Writes to tests/heatplume_unet_smoke/; not cleaned up.
        """
        from pt_lgcnn.data.datasets import DatasetType
        from pt_lgcnn.unet.networks import UNetNoPad2
        from pt_lgcnn.unet.trainer import Trainer

        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        torch.manual_seed(0)
        h = w = 32
        batch, cin, cout, depth = 2, 3, 2, 2
        n = 4

        x = torch.randn(n, cin, h, w)
        y = torch.randn(n, cout, h, w)
        ds = TensorDataset(x, y)
        loader = DataLoader(ds, batch_size=batch, shuffle=False, drop_last=False, num_workers=0)

        unet_kwargs = dict(
            init_features=8, depth=depth, kernel_size=3, stride=1, dilation=1, activation="ReLU", norm="batchnorm"
        )
        model = UNetNoPad2(cin, cout, **unet_kwargs).float().to(device)
        trainer = Trainer(model, loss_func=MSELoss(), finetune=False)

        dest = SMOKE_UNET_OUT
        dest.mkdir(parents=True, exist_ok=True)
        args = {
            "destination": dest,
            "device": device,
            "epochs": 1,
            "optimizer": "AdamW",
            "visualize_epochs": False,
            "scheduler": SimpleNamespace(
                type="ReduceLROnPlateau",
                init_lr=1e-3,
                mode="min",
                factor=0.5,
                patience=2,
                threshold=1e-3,
                min_lr=1e-6,
                weight_decay=1e-4,
                early_stop_patience_multiplier=2,
            ),
        }
        # Trainer.train always visualizes; skip I/O that needs real DataPoint norms.
        with patch("pt_lgcnn.unet.trainer.visualize_outputs"):
            val_loss = trainer.train(DatasetType.seasonal, loader, loader, args)

        self.assertTrue(torch.isfinite(torch.tensor(val_loss)))
        model.save(dest)
        self.assertTrue((dest / "model.pt").is_file())

        loaded = UNetNoPad2(cin, cout, **unet_kwargs).float()
        loaded.load(dest, device)
        pred = loaded.infer(x[:1], device)
        torch.save(pred.cpu(), dest / "infer_pred.pt")

        # valid convolutions: 32 -> 30 -> 15 -> 13 -> 6 -> 4 -> 8 -> 6 -> 12 -> 10
        self.assertEqual(tuple(pred.shape), (1, cout, 10, 10))
        self.assertTrue(torch.isfinite(pred).all())

    def test_stage1_unet_options(self):
        """The stage1 U-Net follows activation / repeat_inner / dilation (single vs double conv per block)."""
        from pt_lgcnn.unet.networks import UNet

        double = UNet(4, 2, init_features=4, depth=1, kernel_size=3, norm="batchnorm")  # default: original stage1
        single = UNet(4, 2, init_features=4, depth=1, kernel_size=3, norm="batchnorm", activation="LeakyReLU",
                      repeat_inner=False, dilation=2)
        self.assertEqual(len(double.encoders[0]), 6)  # Conv-Norm-ReLU twice
        self.assertEqual(len(single.encoders[0]), 3)
        self.assertIsInstance(single.encoders[0][2], torch.nn.LeakyReLU)
        self.assertEqual(single.encoders[0][0].dilation, (2, 2))
        with torch.no_grad():
            self.assertEqual(tuple(single.eval()(torch.randn(1, 4, 20, 30)).shape), (1, 2, 20, 30))

    def test_stage1_unet_keeps_size(self):
        """The stage1 velocity U-Net is padded: output size = input size, also for sizes not divisible by 2**depth."""
        from pt_lgcnn.unet.networks import UNet

        model = UNet(4, 2, init_features=4, depth=2, kernel_size=3, norm="batchnorm").eval()
        with torch.no_grad():
            self.assertEqual(tuple(model(torch.randn(1, 4, 30, 42)).shape), (1, 2, 30, 42))

    def test_cutouts_are_views_of_the_datapoints(self):
        """Boxes equal the slices of the stacked datapoints (as before) and share their memory (no copy)."""
        from pt_lgcnn.data.datasets import SimulationDatasetCuts

        torch.manual_seed(0)
        inputs = [torch.randn(3, 20, 24) for _ in range(3)]
        labels = [torch.randn(1, 20, 24) for _ in range(3)]
        info = {"Inputs": {}, "Labels": {}}
        cuts = SimulationDatasetCuts(inputs, labels, info, skip_per_dir=4, box_size=8)
        stacked_x, stacked_y = torch.stack(inputs).permute(1, 0, 2, 3), torch.stack(labels).permute(1, 0, 2, 3)
        self.assertEqual(len(cuts), 3 * 12 * 16 // 16)
        for i in range(len(cuts)):
            x, y = cuts[i]
            n, (r, c) = cuts.idx_to_pos(i)
            torch.testing.assert_close(x, stacked_x[:, n, r : r + 8, c : c + 8])
            torch.testing.assert_close(y, stacked_y[:, n, r : r + 8, c : c + 8])
            self.assertEqual(x.untyped_storage().data_ptr(), inputs[n].untyped_storage().data_ptr())

    def test_train_order_independent_of_global_rng(self):
        """A seeded training loader keeps its shuffle order when other code draws from the global RNG."""
        from pt_lgcnn.data.datasets import construct_dataloader

        ds = TensorDataset(torch.arange(32.0))

        def first_epoch_order(extra_draws: int) -> list[float]:
            torch.manual_seed(0)
            torch.rand(extra_draws)  # e.g. DataLoader passes for plots
            loader = construct_dataloader(4, ds, shuffle=True, seed=2406)
            return [v for (batch,) in loader for v in batch.tolist()]

        self.assertEqual(first_epoch_order(0), first_epoch_order(5))


if __name__ == "__main__":
    unittest.main()
