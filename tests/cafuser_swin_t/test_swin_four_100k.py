"""Verify fixed-iteration loss logging and checkpoint retention."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from plateau_training import ReplicaCheckpointer
from train_swin_four_100k import LossAndCheckpoint


class LossAndCheckpointTest(unittest.TestCase):
    def test_metrics_and_best_checkpoint_survive_resume(self):
        with TemporaryDirectory() as work_dir, patch("train_swin_four_100k.LOSS_INTERVAL", 2):
            output = Path(work_dir)
            model = torch.nn.Linear(1, 1)
            reports = LossAndCheckpoint(output)
            trainer = SimpleNamespace(
                cfg=SimpleNamespace(TEST=SimpleNamespace(EVAL_PERIOD=4)),
                model=SimpleNamespace(module=model),
                storage=Mock(), validation_loss=Mock(return_value=4.0),
                test=Mock(side_effect=[{"panoptic_seg": {"PQ": 60}}, {"panoptic_seg": {"PQ": 58}}]),
                optimizer=torch.optim.AdamW(model.parameters()),
            )
            reports.trainer = trainer
            trainer.checkpointer = ReplicaCheckpointer(model, work_dir, reports=reports)

            for iteration in range(4):
                trainer.iter = iteration
                trainer.storage.latest.return_value = {"total_loss": (iteration + 1, iteration)}
                reports.after_step()

            best_path = output / "model_best.pth"
            last_path = output / "model_last.pth"
            metrics_path = output / "metrics.json"
            self.assertTrue(best_path.samefile(last_path))
            best_path.unlink()
            metrics_path.unlink()

            restored = LossAndCheckpoint(output)
            restored.trainer = trainer
            trainer.checkpointer = ReplicaCheckpointer(model, work_dir, reports=restored)
            trainer.checkpointer.load(str(last_path))
            restored.restore_outputs(4)
            self.assertTrue(best_path.samefile(last_path))

            for iteration in range(4, 8):
                trainer.iter = iteration
                trainer.storage.latest.return_value = {"total_loss": (iteration + 1, iteration)}
                restored.after_step()

            rows = [json.loads(line) for line in metrics_path.read_text().splitlines()]
            self.assertEqual([row["iteration"] + 1 for row in rows], [2, 4, 6, 8])
            self.assertEqual([row["total_loss"] for row in rows], [1.5, 3.5, 5.5, 7.5])
            self.assertEqual([row["validation_total_loss"] for row in rows], [4.0] * 4)
            self.assertEqual([row.get("panoptic_seg/PQ") for row in rows], [None, 60.0, None, 58.0])
            self.assertEqual(trainer.validation_loss.call_count, 4)
            self.assertEqual(trainer.test.call_count, 2)
            self.assertEqual(torch.load(best_path, weights_only=True)["iteration"], 3)
            self.assertEqual(torch.load(last_path, weights_only=True)["iteration"], 7)
            self.assertEqual(sorted(path.name for path in output.iterdir()),
                             ["last_checkpoint", "metrics.json", "model_best.pth", "model_last.pth"])


if __name__ == "__main__":
    unittest.main()
