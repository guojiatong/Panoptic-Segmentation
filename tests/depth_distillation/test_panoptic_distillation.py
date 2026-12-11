"""Check query pairing, crop and flip alignment, and DDP with an empty rank."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch.nn import functional as F

from panoptic_distillation import LOSS_NAMES, distillation_losses, load_teacher_targets, select_teacher_targets


class CropAndFlip:
    def apply_coords(self, xy):
        result = xy.copy()
        result[:, 0] = 3 - xy[:, 0]
        return result


def fixture(cache):
    labels = torch.tensor([[12, 44], [0, 44]])
    instance_masks = labels == torch.tensor([12, 44])[:, None, None]
    teacher_classes = torch.tensor([[1.0, 3.0, 0.0], [3.0, 1.0, 0.0]])
    teacher_masks = torch.arange(16, dtype=torch.float32).reshape(2, 2, 4) / 4 - 2
    np.savez_compressed(
        Path(cache) / "scene.npz", segment_ids=[44, 12],
        class_logits=teacher_classes.half().numpy(), mask_logits=teacher_masks.half().numpy(),
    )
    entry = load_teacher_targets(cache, "scene", (2, 4), CropAndFlip(), labels, instance_masks)
    outputs = {
        "pred_logits": torch.tensor([[[1.0, 1.0, 1.0], [0.0, 2.0, 0.0]]], requires_grad=True),
        "pred_masks": torch.tensor([[[[-1.2, 1.4], [0.6, -0.3]], [[0.7, -0.8], [1.5, 0.2]]]], requires_grad=True),
    }
    targets = [{"masks": instance_masks}]
    matches = [(torch.tensor([1, 0]), torch.tensor([0, 1]))]
    expected_kl = 4 * F.kl_div(
        F.log_softmax(outputs["pred_logits"][0, [1, 0]] / 2, dim=-1),
        F.softmax(teacher_classes[[1, 0]] / 2, dim=-1), reduction="batchmean",
    )
    soft = teacher_masks[[1, 0]][:, :, [2, 1]].sigmoid()
    valid = labels.gt(0)
    expected_bce = F.binary_cross_entropy_with_logits(outputs["pred_masks"][0, [1, 0]][:, valid], soft[:, valid])
    return outputs, targets, matches, entry, torch.stack((expected_kl, expected_bce)).detach()


def check_teacher_filter():
    panoptic = torch.tensor([[12, 12, 44, 44]] * 2)
    segments = [{"id": 12, "category_id": 0, "iscrowd": 0}, {"id": 44, "category_id": 1, "iscrowd": 0}]
    outputs = {
        "pred_logits": torch.tensor([[[4.0, 0.0, 0.0], [4.0, 0.0, 0.0]]]),
        "pred_masks": torch.tensor([[[[5.0, -5.0]], [[-5.0, 5.0]]]]),
    }

    def matcher(_, __):
        return [(torch.arange(2), torch.arange(2))]

    cached = select_teacher_targets(outputs, panoptic, segments, (2, 4), (2, 4), matcher)
    assert cached["segment_ids"].tolist() == [12]
    assert cached["mask_logits"].shape == (1, 1, 1)


def check_pairing(rank, directory):
    work = Path(directory) / f"rank-{rank}"
    work.mkdir(exist_ok=True)
    outputs, targets, matches, entry, expected = fixture(work)
    losses = distillation_losses(outputs, targets, matches, [entry])
    torch.testing.assert_close(torch.stack([losses[key] for key in LOSS_NAMES]), expected)
    sum(losses.values()).backward()
    assert all(torch.isfinite(value.grad).all() and value.grad.abs().sum() > 0 for value in outputs.values())
    assert torch.equal(outputs["pred_masks"].grad[0, :, 1, 0], torch.zeros(2))

    torch.distributed.init_process_group(
        "gloo", init_method=(Path(directory) / "rendezvous").as_uri(), rank=rank, world_size=2,
    )
    try:
        losses = distillation_losses(outputs, targets, matches, [entry if rank == 0 else None])
        values = torch.stack([losses[key].detach() for key in LOSS_NAMES])
        torch.distributed.all_reduce(values)
        torch.testing.assert_close(values / 2, expected)
    finally:
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    check_teacher_filter()
    with TemporaryDirectory(prefix="dgfusion-kd-test-") as work:
        torch.multiprocessing.spawn(check_pairing, args=(work,), nprocs=2)
    print("PASS teacher gate, crop/flip, void pixels, finite gradients, and query normalization with one empty rank")
