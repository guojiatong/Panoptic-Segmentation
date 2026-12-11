#!/usr/bin/env python3
"""Make a local comparison of licensed MUSES frames and the two models' predictions."""
import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

EXAMPLES = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--muses-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path, help="Local PNG destination.")
    parser.add_argument("--predictions", type=Path, default=EXAMPLES / "predictions")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output file.")
    records = json.loads((args.muses_root / "meta.json").read_text())
    ids = (EXAMPLES / "test_scenes.txt").read_text().splitlines()
    width, height = 400, 225
    heading, caption = 31, 24
    sheet = Image.new("RGB", (3 * width, heading + len(ids) * (height + caption)), "white")
    draw = ImageDraw.Draw(sheet)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 16)
    except OSError:
        font = ImageFont.load_default()
    for col, name in enumerate(("MUSES camera", "CAFuser + depth + radar/event", "CAFuser + depth + SAM 3")):
        draw.text((col * width + 5, 5), name, fill="black", font=font)
    for i, scene in enumerate(ids):
        row = records[scene]
        if row["split"] != "test":
            raise ValueError(f"Unexpected split for {scene}")
        top = heading + i * (height + caption)
        draw.text((5, top), f"{scene}   {row['weather']} / {row['time_of_day']}", fill="black", font=font)
        files = [args.muses_root / row["path_to_frame_camera"]]
        files += [args.predictions / model / (scene + "_preview.png") for model in ("radar-event", "sam3")]
        for col, path in enumerate(files):
            with Image.open(path) as source:
                image = source.convert("RGB")
            image.thumbnail((width, height), Image.Resampling.LANCZOS)
            sheet.paste(image, (col * width, top + caption))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(args.output, format="PNG")
    print(args.output)


if __name__ == "__main__":
    main()
