#!/usr/bin/env python3
"""Predict panoptic segment IDs and classes for five official MUSES test scenes."""
import argparse
import json
import os
from pathlib import Path
import sys

from main_config import ROOT, REGISTRY, prepare

MODELS = {"radar-event": "depth/radar_event", "sam3": "depth/sam3"}


def make_config(recipe, architecture):
    # The trainer's registration order supplies the same backbone and depth heads.
    from detectron2.config import get_cfg
    from detectron2.projects.deeplab import add_deeplab_config
    from oneformer import (add_common_config, add_convnext_config, add_dinat_config,
                           add_oneformer_config, add_swin_config)
    from cafuser import add_cafuser_config, add_deliver_config
    from dgfusion import add_depth_prediction_config

    cfg = get_cfg()
    for add in (add_deeplab_config, add_common_config, add_swin_config, add_dinat_config,
                add_convnext_config, add_oneformer_config, add_cafuser_config, add_deliver_config,
                add_depth_prediction_config):
        add(cfg)
    cfg.merge_from_file(str(ROOT / recipe["config"]))
    if architecture == "sam3":
        import sam3_backbone  # Registers the trained CAFuser encoder.
        cfg.MODEL.BACKBONE.LOAD_PRETRAINED = False
    cfg.MODEL.DEVICE = "cuda"
    cfg.MODEL.WEIGHTS = ""
    cfg.MODEL.TEST.SEMANTIC_ON = False
    cfg.MODEL.TEST.INSTANCE_ON = False
    cfg.MODEL.TEST.PANOPTIC_ON = True
    cfg.freeze()
    return cfg


def write_prediction(directory, scene_id, data, metadata):
    import numpy as np
    from PIL import Image
    from panopticapi.utils import id2rgb

    segment_map, _, _, segments = data
    ids = segment_map.to("cpu").numpy()
    by_train_id = {train: dataset for dataset, train in metadata.stuff_dataset_id_to_contiguous_id.items()}
    preview = np.zeros((*ids.shape, 3), dtype=np.uint8)
    annotations = []
    for segment in segments:
        sid, train_id = int(segment["id"]), int(segment["category_id"])
        pixels = (ids == sid)
        color = np.array(metadata.stuff_colors[train_id], dtype=float)
        if segment["isthing"]:
            color *= (0.82, 1.00, 1.16)[sid % 3]
        preview[pixels] = np.clip(color, 0, 255).astype(np.uint8)
        annotations.append({"id": sid, "category_id": by_train_id[train_id], "train_id": train_id,
                            "name": metadata.stuff_classes[train_id], "isthing": bool(segment["isthing"]),
                            "area": int(pixels.sum())})
    file_name = scene_id + "_panoptic.png"
    Image.fromarray(id2rgb(ids)).save(directory / file_name)
    Image.fromarray(preview).save(directory / (scene_id + "_preview.png"))
    return {"image_id": scene_id, "file_name": file_name, "height": ids.shape[0],
            "width": ids.shape[1], "segments_info": annotations}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=MODELS)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--muses-root", type=Path, required=True, help="The licensed muses/ directory.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True, help="Prepared code for this model.")
    args = parser.parse_args()
    work, muses, output = [p.expanduser().resolve() for p in (args.work_dir, args.muses_root, args.output)]
    weights = args.checkpoint.expanduser().resolve(strict=True)
    if output.exists() and any(output.iterdir()):
        parser.error("Use a new or empty output directory.")
    recipe_key = MODELS[args.model]
    recipe = json.loads(REGISTRY.read_text())[recipe_key]
    # These two published checkpoints must use the fusion implementation they were trained with.
    prepare(recipe, work, historical=True)
    os.environ["DETECTRON2_DATASETS"] = str(muses.parent)
    os.environ["MUSES_ROOT"] = str(muses)
    os.environ.setdefault("WANDB_MODE", "disabled")
    sys.path[:0] = [str(work), str(work / "DGFusion"), str(work / "CAFuser"),
                    str(work / "CAFuser/OneFormer"), str(work / "CAFuser/detectron2")]
    os.chdir(work / "CAFuser")
    import torch
    from detectron2.data import MetadataCatalog
    from detectron2.modeling import build_model
    from dgfusion import MUSESTestDatasetMapper
    from plateau_training import map_muses_record
    from PIL import Image

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required by the compiled multi-scale deformable-attention operator.")
    cfg = make_config(recipe, args.model)
    model = build_model(cfg)
    saved = torch.load(str(weights), map_location="cpu", mmap=True, weights_only=True)
    if saved["recipe"] != recipe_key:
        raise ValueError(f"Checkpoint is for {saved['recipe']}, expected {recipe_key}.")
    model.load_state_dict(saved["model"], strict=True)
    iteration = int(saved["iteration"]) + 1
    del saved
    model.eval()
    mapper_config = MUSESTestDatasetMapper.from_config(cfg, is_train=False)
    mapper_config["muses_data_root"] = str(muses)
    mapper = MUSESTestDatasetMapper(**mapper_config)
    metadata = MetadataCatalog.get(cfg.DATASETS.TEST_PANOPTIC[0])
    scenes = (ROOT / "examples/test_scenes.txt").read_text().splitlines()
    records = json.loads((muses / "meta.json").read_text())
    output.mkdir(parents=True, exist_ok=True)
    annotations = []
    with torch.inference_mode():
        for scene in scenes:
            row = records[scene]
            if row["split"] != "test":
                raise ValueError(f"{scene} is outside the official test split.")
            frame = muses / row["path_to_frame_camera"]
            with Image.open(frame) as image:
                width, height = image.size
            record = {"image_id": scene, "file_name": str(frame), "width": width, "height": height}
            item = map_muses_record(mapper, record)
            result = model([item])[0]["panoptic_seg"]
            annotations.append(write_prediction(output, scene, result, metadata))
            print(f"{scene}: {len(annotations[-1]['segments_info'])} predicted segments", flush=True)
    document = {"model": args.model, "iteration": iteration, "split": "official MUSES test",
                "annotations": annotations}
    (output / "predictions.json").write_text(json.dumps(document, indent=2) + "\n")


if __name__ == "__main__":
    main()
