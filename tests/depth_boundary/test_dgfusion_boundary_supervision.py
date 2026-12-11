"""Check boundary targets, padding masks, and gradients into fusion features."""

import unittest
from types import SimpleNamespace

import torch

from boundary_supervision import BoundarySupervision, dilate, masked_boundary_mse, pool_boundary_target


class BoundarySupervisionTest(unittest.TestCase):
    def test_pool_preserves_thin_instance_boundaries_and_ignores_crowds(self):
        ids = torch.full((65, 81), 1)
        ids[16:48, 36] = 2
        ids[:, :8] = 0
        ids[48:56, 16:24] = 3
        segments = [{"id": 1}, {"id": 2}, {"id": 3, "iscrowd": 1}]

        edges, ignored = pool_boundary_target(ids, segments)
        self.assertEqual(edges.shape, (9, 11))
        self.assertTrue(edges[3, 4])
        self.assertFalse(edges[:, :1].any())
        self.assertFalse(edges[6, 1:3].any())
        self.assertTrue(ignored[6, 2])
        self.assertTrue(ignored[-1].all() and ignored[:, -1].all())
        self.assertTrue(dilate(ignored.unsqueeze(0))[0, 6, 4])

    def test_masked_mse_has_zero_gradient_in_ignored_cells(self):
        prediction = torch.tensor([2.0, 1.0, 5.0], requires_grad=True)
        target = torch.tensor([0.0, 1.0, 0.0])
        valid = torch.tensor([True, True, False])
        loss = masked_boundary_mse(prediction, target, valid)
        self.assertEqual(loss.item(), 2.0)
        loss.backward()
        torch.testing.assert_close(prediction.grad, torch.tensor([2.0, 0.0, 0.0]))
        self.assertEqual(masked_boundary_mse(prediction, target, ~torch.ones_like(valid)).item(), 0.0)

    def test_multiscale_head_backpropagates_through_all_levels(self):
        shapes = {f"res{i}": SimpleNamespace(stride=2**i, channels=4) for i in (3, 4, 5)}
        module = BoundarySupervision(shapes, weight=0.3)
        features = {
            f"res{i}": torch.randn(2, 4, 64 // 2**i, 96 // 2**i, requires_grad=True)
            for i in (3, 4, 5)
        }
        ids = torch.ones(64, 80, dtype=torch.long)
        ids[:, 40:] = 2
        target = {"gt_panoptic_boundary": pool_boundary_target(ids, [])}
        loss = module(features, [target, target])["loss_boundary"]
        self.assertTrue(torch.isfinite(loss) and loss > 0)
        loss.backward()
        for value in (*features.values(), *module.parameters()):
            self.assertTrue(torch.isfinite(value.grad).all())
            self.assertGreater(value.grad.abs().sum().item(), 0)


if __name__ == "__main__":
    unittest.main()
