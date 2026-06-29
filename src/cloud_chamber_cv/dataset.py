from __future__ import annotations

import json
import shutil
from pathlib import Path

import pandas as pd


def prepare_label_csv(detections_csv: str | Path, out_csv: str | Path) -> Path:
    df = pd.read_csv(detections_csv)
    if "label" not in df.columns:
        df["label"] = ""
    out_csv = Path(out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    if out_csv.exists():
        raise FileExistsError(f"Refusing to overwrite existing file: {out_csv}")
    df.to_csv(out_csv, index=False)
    return out_csv


def prepare_coco_index(coco_json: str | Path, images_dir: str | Path, out_csv: str | Path) -> Path:
    with open(coco_json, "r", encoding="utf-8") as fh:
        coco = json.load(fh)
    categories = {cat["id"]: cat["name"] for cat in coco.get("categories", [])}
    images = {img["id"]: img for img in coco.get("images", [])}
    rows = []
    for ann in coco.get("annotations", []):
        image = images.get(ann.get("image_id"), {})
        bbox = ann.get("bbox", [0, 0, 0, 0])
        rows.append(
            {
                "image_file": str(Path(images_dir) / image.get("file_name", "")),
                "x": bbox[0],
                "y": bbox[1],
                "w": bbox[2],
                "h": bbox[3],
                "label": categories.get(ann.get("category_id"), "unknown"),
            }
        )
    out_csv = Path(out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    if out_csv.exists():
        raise FileExistsError(f"Refusing to overwrite existing file: {out_csv}")
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    return out_csv


def copy_manual_crops(crops_dir: str | Path, out_dir: str | Path) -> Path:
    crops_dir = Path(crops_dir)
    out_dir = Path(out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"Refusing to copy into non-empty directory: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    for label_dir in crops_dir.iterdir():
        if not label_dir.is_dir():
            continue
        target = out_dir / label_dir.name
        target.mkdir(parents=True, exist_ok=True)
        for image_file in label_dir.glob("*"):
            if image_file.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                shutil.copy2(image_file, target / image_file.name)
    return out_dir
