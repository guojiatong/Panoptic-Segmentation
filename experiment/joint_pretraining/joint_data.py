"""Aligned RGB/LiDAR semantic samples for the two source datasets.

Training geometry matches the team's resize range, absolute crop and flip.
Evaluation uses short side 512/max side 2048 to keep source validation bounded.
Only RGB receives the team's SSD photometric augmentation. Labels and sparse
LiDAR use nearest interpolation for every geometric resize.
"""
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
from torch.utils.data import Dataset

from detectron2.data import transforms as T
from detectron2.projects.point_rend import ColorAugSSDTransform

cv2.setNumThreads(1)

KITTI_CLASS_IDS = (7, 8, 11, 12, 13, 17, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 31, 32, 33)
RGB_MEAN = (123.675, 116.280, 103.530)
RGB_STD = (58.395, 57.120, 57.375)
DELIVER_LIDAR_MEAN = (1.7969494,) * 3
DELIVER_LIDAR_STD = (7.78596192,) * 3


def encode_label(raw, domain):
    raw = np.asarray(raw)
    if raw.ndim == 3:
        raw = raw[..., 0]
    if raw.ndim != 2:
        raise ValueError(f"Expected a 2D semantic mask, got {raw.shape}")
    encoded = np.full(raw.shape, 255, dtype=np.uint8)
    if domain == "deliver":
        unexpected = np.unique(raw[~(((raw >= 1) & (raw <= 25)) | (raw == 0) | (raw == 255))])
        if len(unexpected):
            raise ValueError(f"Unexpected DELIVER semantic IDs: {unexpected}")
        valid = (raw >= 1) & (raw <= 25)
        encoded[valid] = raw[valid] - 1
    elif domain == "kitti":
        for target, source in enumerate(KITTI_CLASS_IDS):
            encoded[raw == source] = target
    else:
        raise ValueError(f"Unknown source dataset: {domain}")
    return encoded


def read_lidar(path):
    path = Path(path)
    if path.suffix.lower() == ".npy":
        array = np.load(path, allow_pickle=False)
    elif path.suffix.lower() == ".npz":
        with np.load(path, allow_pickle=False) as arrays:
            array = arrays["lidar"]
    else:
        with Image.open(path) as image:
            array = np.array(image)
    if array.ndim == 2:
        array = np.repeat(array[..., None], 3, axis=2)
    elif array.ndim == 3 and array.shape[-1] == 1:
        array = np.repeat(array, 3, axis=2)
    elif array.ndim == 3 and array.shape[-1] == 4:
        array = array[..., :3]
    if array.ndim != 3 or array.shape[-1] != 3:
        raise ValueError(f"LiDAR must be HxWx3, got {array.shape}: {path}")
    array = array.astype(np.float32, copy=False)
    if not np.isfinite(array).all():
        raise ValueError(f"LiDAR contains nonfinite values: {path}")
    return array


class JointDataset(Dataset):
    def __init__(self, records, domain, train=True, crop=(512, 1024),
                 lidar_mean=None, lidar_std=None, color_aug=True):
        domain = {"kitti360": "kitti", "kitti-360": "kitti"}.get(domain, domain)
        if domain not in {"deliver", "kitti"}:
            raise ValueError(domain)
        if isinstance(records, (str, Path)):
            records = json.loads(Path(records).read_text())
        if isinstance(records, dict):
            records = records["train" if train else "val"]
        if not records:
            raise ValueError(f"Empty {domain} dataset")
        self.records = list(records)
        self.domain = domain
        self.train = train
        self.crop = tuple(int(value) for value in crop)
        if len(self.crop) != 2 or min(self.crop) <= 0:
            raise ValueError(f"Invalid crop: {crop}")
        for record in self.records:
            for key in ("id", "dataset", "split", "rgb", "lidar", "label"):
                if key not in record:
                    raise ValueError(f"Missing manifest field {key}: {record}")
            if record["dataset"] not in {domain, "kitti360" if domain == "kitti" else domain}:
                raise ValueError(f"Source mismatch: expected {domain}, got {record['dataset']}")
            expected_split = "train" if train else "val"
            if record["split"] != expected_split:
                raise ValueError(f"Split mismatch: expected {expected_split}, got {record['split']}")
        if len({record["id"] for record in self.records}) != len(self.records):
            raise ValueError("Duplicate source sample IDs")
        if domain == "deliver":
            lidar_mean = DELIVER_LIDAR_MEAN if lidar_mean is None else lidar_mean
            lidar_std = DELIVER_LIDAR_STD if lidar_std is None else lidar_std
        elif lidar_mean is None or lidar_std is None:
            raise ValueError("KITTI LiDAR normalization must be supplied from training-only statistics")
        self.rgb_mean = np.asarray(RGB_MEAN, dtype=np.float32).reshape(1, 1, 3)
        self.rgb_std = np.asarray(RGB_STD, dtype=np.float32).reshape(1, 1, 3)
        self.lidar_mean = np.asarray(lidar_mean, dtype=np.float32).reshape(1, 1, 3)
        self.lidar_std = np.asarray(lidar_std, dtype=np.float32).reshape(1, 1, 3)
        if not np.isfinite(self.lidar_mean).all() or not np.isfinite(self.lidar_std).all() or (self.lidar_std <= 0).any():
            raise ValueError("Invalid LiDAR normalization statistics")
        self.resize = T.ResizeShortestEdge(
            list(range(512, 2049, 128)) if train else [512],
            max_size=4096 if train else 2048, sample_style="choice")
        self.crop_transform = T.RandomCrop("absolute", self.crop)
        self.flip = T.RandomFlip(prob=0.5, horizontal=True, vertical=False)
        self.color = ColorAugSSDTransform(img_format="RGB") if color_aug and train else None

    def __len__(self):
        return len(self.records)

    @staticmethod
    def apply_geometry(transform, rgb, lidar, label):
        return (transform.apply_image(rgb), transform.apply_segmentation(lidar),
                transform.apply_segmentation(label))

    def __getitem__(self, index):
        record = self.records[index]
        with Image.open(record["rgb"]) as image:
            rgb = np.array(image.convert("RGB"))
        lidar = read_lidar(record["lidar"])
        with Image.open(record["label"]) as image:
            label = encode_label(np.array(image), self.domain)
        if rgb.shape[:2] != label.shape or lidar.shape[:2] != label.shape:
            raise ValueError(f"Unaligned source sample {record['id']}: RGB{rgb.shape}, LiDAR{lidar.shape}, label{label.shape}")
        lidar = cv2.dilate(lidar, np.ones((3, 3), dtype=np.uint8), iterations=1)
        rgb, lidar, label = self.apply_geometry(self.resize.get_transform(rgb), rgb, lidar, label)
        if self.train:
            rgb, lidar, label = self.apply_geometry(self.crop_transform.get_transform(rgb), rgb, lidar, label)
            if self.color is not None:
                rgb = self.color.apply_image(rgb)
            rgb, lidar, label = self.apply_geometry(self.flip.get_transform(rgb), rgb, lidar, label)
        rgb = (rgb.astype(np.float32) - self.rgb_mean) / self.rgb_std
        lidar = (lidar.astype(np.float32) - self.lidar_mean) / self.lidar_std
        rgb = torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1)))
        lidar = torch.from_numpy(np.ascontiguousarray(lidar.transpose(2, 0, 1)))
        label = torch.from_numpy(np.ascontiguousarray(label.astype(np.int64)))
        if self.train:
            height, width = label.shape
            pad = (0, self.crop[1] - width, 0, self.crop[0] - height)
            if min(pad) < 0:
                raise RuntimeError(f"Crop larger than requested output: {label.shape}")
            # Zero in normalized space, with labels ignored in the same region.
            rgb = F.pad(rgb, pad, value=0.0)
            lidar = F.pad(lidar, pad, value=0.0)
            label = F.pad(label, pad, value=255)
        if not torch.isfinite(rgb).all() or not torch.isfinite(lidar).all():
            raise RuntimeError(f"Nonfinite normalized source sample: {record['id']}")
        return {"rgb": rgb, "lidar": lidar, "label": label,
                "id": record["id"], "dataset": self.domain}
