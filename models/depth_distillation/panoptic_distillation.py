"""Teacher targets and query distillation for the MUSES panoptic task."""

from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F


PANOPTIC_TASK = "The task is panoptic"
LOSS_NAMES = ("loss_distill_class", "loss_distill_mask")
TEMPERATURE = 2.0
MIN_TEACHER_IOU = 0.5
CACHE_STRIDE = 4


def pixel_centers(count, extent, device):
    return (torch.arange(count, device=device, dtype=torch.float32) + 0.5) * (extent / count)


def sample_grid(y, x):
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    return torch.stack((xx, yy), dim=-1).unsqueeze(0)


def select_teacher_targets(outputs, panoptic, segments, resized, padded, matcher):
    """Match the frozen teacher's final predictions to the full-scene labels."""
    classes = outputs["pred_logits"][0].float()
    masks = outputs["pred_masks"][0].float()
    height, width = masks.shape[-2:]
    device = masks.device
    y = 2 * pixel_centers(height, padded[0], device) / resized[0] - 1
    x = 2 * pixel_centers(width, padded[1], device) / resized[1] - 1
    labels = F.grid_sample(
        panoptic.to(device=device, dtype=torch.float32)[None, None],
        sample_grid(y, x), mode="nearest", align_corners=False,
    )[0, 0].long()
    ids = torch.tensor(
        [segment["id"] for segment in segments if not segment["iscrowd"]], device=device, dtype=torch.long,
    )
    categories = torch.tensor(
        [segment["category_id"] for segment in segments if not segment["iscrowd"]], device=device, dtype=torch.long,
    )
    target_masks = labels == ids[:, None, None]
    visible = target_masks.flatten(1).any(dim=1)
    target_masks, ids, categories = target_masks[visible], ids[visible], categories[visible]
    valid = target_masks.any(dim=0)

    if len(ids):
        queries, targets = matcher(
            {"pred_logits": classes[None], "pred_masks": masks[None]},
            [{"labels": categories, "masks": target_masks}],
        )[0]
        pred = masks[queries].gt(0) & valid
        truth = target_masks[targets]
        overlap = (pred & truth).flatten(1).sum(dim=1)
        union = (pred | truth).flatten(1).sum(dim=1).clamp_min(1)
        keep = (classes[queries].argmax(dim=1) == categories[targets]) & (
            overlap / union >= MIN_TEACHER_IOU
        )
        queries, targets = queries.to(device)[keep], targets.to(device)[keep]
        ids = ids[targets]
    else:
        queries = ids

    # The cache spans the original camera frame and excludes network padding.
    grid_height, grid_width = ((size + CACHE_STRIDE - 1) // CACHE_STRIDE for size in panoptic.shape)
    selected = masks.new_empty((0, grid_height, grid_width))
    if len(queries):
        y = 2 * pixel_centers(grid_height, resized[0], device) / padded[0] - 1
        x = 2 * pixel_centers(grid_width, resized[1], device) / padded[1] - 1
        selected = F.grid_sample(
            masks[queries][None], sample_grid(y, x), padding_mode="border", align_corners=False,
        )[0]
    return {
        "segment_ids": ids.cpu().numpy(),
        "class_logits": classes[queries].to(torch.float16).cpu().numpy(),
        "mask_logits": selected.to(torch.float16).cpu().numpy(),
    }


def load_teacher_targets(cache, scene_id, original_size, transforms, panoptic, masks):
    """Read only targets visible in the student's augmented panoptic scene."""
    if not len(masks):
        return None
    height, width = original_size
    corners = transforms.apply_coords(np.array([[0, 0], [width, 0], [0, height]], dtype=np.float64))
    origin, x_axis, y_axis = corners
    x_axis, y_axis = x_axis - origin, y_axis - origin
    if abs(x_axis[1]) > 1e-6 or abs(y_axis[0]) > 1e-6 or x_axis[0] == 0 or y_axis[1] == 0:
        raise ValueError(f"Unsupported distillation geometry for {scene_id}: {corners}")

    # Each panoptic instance mask identifies a single original segment after augmentation.
    first_pixels = masks.numpy().reshape(len(masks), -1).argmax(axis=1)
    target_ids = panoptic.numpy().reshape(-1)[first_pixels]
    with np.load(Path(cache) / f"{scene_id}.npz", allow_pickle=False) as saved:
        by_id = {int(segment_id): i for i, segment_id in enumerate(saved["segment_ids"])}
        matches = [(i, by_id[int(segment_id)]) for i, segment_id in enumerate(target_ids) if int(segment_id) in by_id]
        if not matches:
            return None
        target_slots, cache_slots = zip(*matches)
        indices = np.full(len(masks), -1, dtype=np.int64)
        indices[list(target_slots)] = np.arange(len(cache_slots))
        return (
            torch.from_numpy(indices),
            torch.from_numpy(saved["class_logits"][list(cache_slots)]),
            torch.from_numpy(saved["mask_logits"][list(cache_slots)]),
            (origin[1], origin[0], y_axis[1], x_axis[0]),
        )


def distillation_losses(outputs, targets, matches, teacher):
    """Compute global mean KL and soft mask BCE over matched query pairs."""
    classes, masks = outputs["pred_logits"], outputs["pred_masks"]
    device = classes.device
    class_sum, mask_sum = classes[0, 0, 0].float() * 0, masks[0, 0, 0, 0].float() * 0
    count = 0
    with torch.autocast(device_type=device.type, enabled=False):
        for i, ((queries, labels), target, entry) in enumerate(zip(matches, targets, teacher)):
            if entry is None:
                continue
            target_index, teacher_classes, teacher_masks, geometry = entry
            rows = target_index[labels.cpu()]
            keep = rows >= 0
            rows, queries = rows[keep], queries[keep.to(queries.device)]
            if not len(rows):
                continue

            student_classes = classes[i, queries].float()
            reference_classes = teacher_classes[rows].to(device=device, dtype=torch.float32)
            class_sum = class_sum + TEMPERATURE ** 2 * F.kl_div(
                F.log_softmax(student_classes / TEMPERATURE, dim=-1),
                F.softmax(reference_classes / TEMPERATURE, dim=-1), reduction="sum",
            )

            offset_y, offset_x, span_y, span_x = geometry
            padded_height, padded_width = target["masks"].shape[-2:]
            height, width = masks.shape[-2:]
            y = 2 * (pixel_centers(height, padded_height, device) - offset_y) / span_y - 1
            x = 2 * (pixel_centers(width, padded_width, device) - offset_x) / span_x - 1
            reference_masks = teacher_masks[rows].to(device=device, dtype=torch.float32)
            soft = F.grid_sample(
                reference_masks[None], sample_grid(y, x), padding_mode="border", align_corners=False,
            )[0].sigmoid()
            valid = F.interpolate(
                target["masks"].bool().any(dim=0)[None, None].float(),
                size=(height, width), mode="nearest-exact",
            )[0, 0].bool()
            valid = valid & (y.abs() < 1)[:, None] & (x.abs() < 1)[None, :]
            pixel_loss = F.binary_cross_entropy_with_logits(masks[i, queries].float(), soft, reduction="none")
            mask_sum = mask_sum + (pixel_loss * valid).sum() / valid.sum().clamp_min(1)
            count += len(rows)

    # DDP averages gradients, so divide each rank's sum by the average pair count.
    pairs = classes.new_tensor(count, dtype=torch.float32)
    world_size = 1
    if torch.distributed.is_initialized():
        torch.distributed.all_reduce(pairs)
        world_size = torch.distributed.get_world_size()
    normalizer = pairs.clamp_min(1) / world_size
    return {LOSS_NAMES[0]: class_sum / normalizer, LOSS_NAMES[1]: mask_sum / normalizer}
