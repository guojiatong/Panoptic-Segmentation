"""CPU regression checks for the SCC CAFuser environment."""

import unittest
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import torch

from cafuser.data.dataset_mappers.muses_sdk.processing import utils as muses_projection
from cafuser.modeling.condition_text_encoder.condition_text_encoder import ConditionTextEncoder
from plateau_training import PlateauTraining, map_muses_record, validation_loss_mode


def project_radar_probe(points):
    intrinsics = np.array([[10.0, 0, 10], [0, 10.0, 10], [0, 0, 1.0]])
    return muses_projection.filter_and_project_pcd_to_image(
        points, np.eye(4), intrinsics, min_distance=1.0, max_distance=2.0,
    )


class ConditionTextProbe(ConditionTextEncoder):
    def __init__(self):
        torch.nn.Module.__init__(self)
        self.device = torch.device("cpu")
        self.text_tokenizer = lambda texts: torch.ones(len(texts))
        self.dropout = torch.nn.Dropout(p=1.0)

    def encode_text(self, texts):
        return {"condition_texts": self.dropout(texts)}


class ReplicaPreflightTest(unittest.TestCase):
    def test_radar_projection_keeps_the_right_points_with_both_bounds(self):
        points = np.array([[0, 0, 0.5, 11], [0, 0, 1, 22], [0, 0, 3, 33], [0, 0, 2, 44]])
        loader = torch.utils.data.DataLoader(
            [points], batch_size=None, num_workers=1, multiprocessing_context="spawn",
            collate_fn=partial(map_muses_record, project_radar_probe),
        )
        [(uv, kept)] = loader
        np.testing.assert_array_equal(kept, points[[1, 3]])
        self.assertEqual(uv.shape[1], len(kept))

    def test_continuation_loads_weights_and_sets_the_next_iteration(self):
        model = torch.nn.Linear(2, 1, bias=False)
        weights = torch.tensor([[2.0, 3.0]])
        trainer = SimpleNamespace(model=SimpleNamespace(module=model), max_iter=180000)
        with TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "model_0009999.pth"
            torch.save({"model": {"weight": weights}, "iteration": 9999, "trainer": {"iteration": 9999}}, checkpoint)
            PlateauTraining.continue_from_checkpoint(trainer, checkpoint)
        torch.testing.assert_close(model.weight, weights)
        self.assertEqual(trainer.start_iter, 10000)
        self.assertEqual(trainer.plateau_start_iter, 10000)

    def test_loss_mode_enables_condition_text_with_dropout_in_eval(self):
        model = torch.nn.Module()
        model.condition_text_encoder_module = ConditionTextProbe()
        encoder = model.condition_text_encoder_module
        for initial_mode in (False, True):
            model.train(initial_mode)
            with validation_loss_mode(model):
                self.assertTrue(model.training)
                self.assertFalse(torch.is_grad_enabled())
                self.assertFalse(encoder.dropout.training)
                result = encoder([{"condition_text": ["rainy"]}])
                torch.testing.assert_close(result["condition_texts"], torch.ones(1, 1))
            self.assertEqual(model.training, initial_mode)
            self.assertEqual(encoder.training, initial_mode)
            self.assertEqual(encoder.dropout.training, initial_mode)


if __name__ == "__main__":
    unittest.main()
