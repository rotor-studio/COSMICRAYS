from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import pandas as pd
from tqdm import tqdm

from .classify import predict_with_classifier, train_classifier
from .dataset import prepare_coco_index, prepare_label_csv
from .detect import TemporalBackgroundSubtractor, detect_tracks, draw_features
from .synthetic import generate_synthetic_frames
from .tracking import EventTracker


def _frame_files(frames_dir: Path) -> list[Path]:
    return sorted(list(frames_dir.glob("*.jpg")) + list(frames_dir.glob("*.jpeg")) + list(frames_dir.glob("*.png")))


def _refuse_overwrite(path: Path) -> None:
    if path.exists():
        raise SystemExit(f"Refusing to overwrite existing path: {path}")


def _write_rows(rows: list[dict], out_csv: Path, jsonl: Path | None = None) -> None:
    _refuse_overwrite(out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)
    if jsonl is not None:
        _refuse_overwrite(jsonl)
        jsonl.parent.mkdir(parents=True, exist_ok=True)
        with open(jsonl, "w", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(row) + "\n")


def cmd_extract_frames(args: argparse.Namespace) -> None:
    video_path = Path(args.video)
    out_dir = Path(args.out)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise SystemExit(f"Refusing to write into non-empty directory: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise SystemExit(f"Could not open video: {video_path}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    frame_id = 0
    saved = 0
    with tqdm(total=total if total > 0 else None) as pbar:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if frame_id % args.every == 0:
                cv2.imwrite(str(out_dir / f"frame_{frame_id:06d}.jpg"), frame)
                saved += 1
            frame_id += 1
            pbar.update(1)
    cap.release()
    print(f"Saved {saved} frames to {out_dir}")


def cmd_detect_tracks(args: argparse.Namespace) -> None:
    frames = _frame_files(Path(args.frames))
    subtractor = TemporalBackgroundSubtractor(history=args.history, learning_rate=args.learning_rate) if args.temporal else None
    annotated_dir = Path(args.annotated) if args.annotated else None
    if annotated_dir:
        if annotated_dir.exists() and any(annotated_dir.iterdir()):
            raise SystemExit(f"Refusing to write into non-empty directory: {annotated_dir}")
        annotated_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for frame_index, frame_file in enumerate(tqdm(frames)):
        frame = cv2.imread(str(frame_file))
        if frame is None:
            continue
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        foreground = subtractor.apply(gray) if subtractor else None
        features, _ = detect_tracks(
            frame_file.name,
            frame,
            min_area=args.min_area,
            min_aspect_ratio=args.min_aspect_ratio,
            foreground=foreground,
            frame_index=frame_index,
            max_area=args.max_area,
        )
        rows.extend([f.to_dict() for f in features])
        if annotated_dir and features:
            cv2.imwrite(str(annotated_dir / frame_file.name), draw_features(frame, features))
    _write_rows(rows, Path(args.out), Path(args.jsonl) if args.jsonl else None)
    print(f"Detected {len(rows)} candidate tracks. CSV: {args.out}")


def cmd_track_events(args: argparse.Namespace) -> None:
    frames = _frame_files(Path(args.frames))
    subtractor = TemporalBackgroundSubtractor(history=args.history, learning_rate=args.learning_rate)
    tracker = EventTracker(max_gap=args.max_gap, min_iou=args.min_iou, max_center_distance=args.max_center_distance)
    annotated_dir = Path(args.annotated) if args.annotated else None
    if annotated_dir:
        if annotated_dir.exists() and any(annotated_dir.iterdir()):
            raise SystemExit(f"Refusing to write into non-empty directory: {annotated_dir}")
        annotated_dir.mkdir(parents=True, exist_ok=True)

    for frame_index, frame_file in enumerate(tqdm(frames)):
        frame = cv2.imread(str(frame_file))
        if frame is None:
            continue
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        foreground = subtractor.apply(gray)
        features, _ = detect_tracks(
            frame_file.name,
            frame,
            min_area=args.min_area,
            min_aspect_ratio=args.min_aspect_ratio,
            foreground=foreground,
            frame_index=frame_index,
            max_area=args.max_area,
        )
        tracker.update(features, frame_index)
        if annotated_dir and features:
            cv2.imwrite(str(annotated_dir / frame_file.name), draw_features(frame, features))
    rows = tracker.rows()
    _write_rows(rows, Path(args.out), Path(args.jsonl) if args.jsonl else None)
    print(f"Tracked {len(rows)} visual events. CSV: {args.out}")


def cmd_train_classifier(args: argparse.Namespace) -> None:
    report = train_classifier(args.labels, args.model_out, label_column=args.label_column)
    report_out = Path(args.report_out) if args.report_out else None
    if report_out:
        _refuse_overwrite(report_out)
        report_out.parent.mkdir(parents=True, exist_ok=True)
        report_out.write_text(report, encoding="utf-8")
    print(report)


def cmd_annotate_video(args: argparse.Namespace) -> None:
    out_video = Path(args.out)
    _refuse_overwrite(out_video)
    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        raise SystemExit(f"Could not open video: {args.video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out_video.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(out_video), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    subtractor = TemporalBackgroundSubtractor(history=args.history, learning_rate=args.learning_rate)
    tracker = EventTracker(max_gap=args.max_gap)
    rows = []
    frame_index = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        features, _ = detect_tracks(
            f"frame_{frame_index:06d}",
            frame,
            min_area=args.min_area,
            min_aspect_ratio=args.min_aspect_ratio,
            foreground=subtractor.apply(gray),
            frame_index=frame_index,
        )
        tracker.update(features, frame_index)
        writer.write(draw_features(frame, features))
        frame_index += 1
    rows = tracker.rows()
    cap.release()
    writer.release()
    if args.csv:
        _write_rows(rows, Path(args.csv), None)
    print(f"Wrote annotated video: {out_video}")


def cmd_prepare_dataset(args: argparse.Namespace) -> None:
    if args.mode == "labels-csv":
        path = prepare_label_csv(args.detections_csv, args.out)
    else:
        path = prepare_coco_index(args.coco_json, args.images_dir, args.out)
    print(f"Wrote dataset index: {path}")


def cmd_generate_synthetic(args: argparse.Namespace) -> None:
    path = generate_synthetic_frames(args.out, count=args.count, size=(args.width, args.height), seed=args.seed)
    print(f"Wrote synthetic frames to {path}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Cloud/Wilson chamber visual track analysis CLI.")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("extract-frames", help="Extract video frames.")
    p.add_argument("--video", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--every", type=int, default=3)
    p.set_defaults(func=cmd_extract_frames)

    p = sub.add_parser("detect-tracks", help="Detect visual candidate tracks in frames.")
    p.add_argument("--frames", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--annotated")
    p.add_argument("--jsonl")
    p.add_argument("--temporal", action="store_true")
    p.add_argument("--history", type=int, default=80)
    p.add_argument("--learning-rate", type=float, default=0.01)
    p.add_argument("--min-area", type=int, default=20)
    p.add_argument("--max-area", type=int, default=20000)
    p.add_argument("--min-aspect-ratio", type=float, default=1.8)
    p.set_defaults(func=cmd_detect_tracks)

    p = sub.add_parser("track-events", help="Detect and merge repeated detections across consecutive frames.")
    p.add_argument("--frames", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--annotated")
    p.add_argument("--jsonl")
    p.add_argument("--history", type=int, default=80)
    p.add_argument("--learning-rate", type=float, default=0.01)
    p.add_argument("--max-gap", type=int, default=2)
    p.add_argument("--min-iou", type=float, default=0.05)
    p.add_argument("--max-center-distance", type=float, default=35.0)
    p.add_argument("--min-area", type=int, default=20)
    p.add_argument("--max-area", type=int, default=20000)
    p.add_argument("--min-aspect-ratio", type=float, default=1.8)
    p.set_defaults(func=cmd_track_events)

    p = sub.add_parser("train-classifier", help="Train a scikit-learn classifier from labelled feature rows.")
    p.add_argument("--labels", required=True)
    p.add_argument("--model-out", required=True)
    p.add_argument("--report-out")
    p.add_argument("--label-column", default="label")
    p.set_defaults(func=cmd_train_classifier)

    p = sub.add_parser("annotate-video", help="Write an annotated video with visual-inference labels.")
    p.add_argument("--video", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--csv")
    p.add_argument("--history", type=int, default=80)
    p.add_argument("--learning-rate", type=float, default=0.01)
    p.add_argument("--max-gap", type=int, default=2)
    p.add_argument("--min-area", type=int, default=20)
    p.add_argument("--min-aspect-ratio", type=float, default=1.8)
    p.set_defaults(func=cmd_annotate_video)

    p = sub.add_parser("prepare-dataset", help="Prepare labelled CSV from manual detections or COCO export.")
    p.add_argument("--mode", choices=["labels-csv", "coco"], required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--detections-csv")
    p.add_argument("--coco-json")
    p.add_argument("--images-dir")
    p.set_defaults(func=cmd_prepare_dataset)

    p = sub.add_parser("generate-synthetic", help="Generate tiny synthetic cloud-chamber-like test frames.")
    p.add_argument("--out", required=True)
    p.add_argument("--count", type=int, default=30)
    p.add_argument("--width", type=int, default=320)
    p.add_argument("--height", type=int, default=240)
    p.add_argument("--seed", type=int, default=5)
    p.set_defaults(func=cmd_generate_synthetic)

    p = sub.add_parser("predict-classifier", help="Apply a trained scikit-learn classifier to feature CSV rows.")
    p.add_argument("--features", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--out", required=True)
    p.set_defaults(func=lambda args: predict_with_classifier(pd.read_csv(args.features), args.model).to_csv(args.out, index=False))
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
