# Cloud Chamber CV

Computer vision toolkit for detecting and classifying particle tracks in cloud/Wilson chamber video.

Scope:
- Extract frames from video.
- Detect candidate tracks using contrast enhancement, thresholding, morphology, and optional temporal background subtraction.
- Measure track geometry: length, average thickness, brightness, straightness, curvature/roughness, bounding-box aspect ratio, duration, and orientation.
- Track events across adjacent frames so one visual trail is not counted repeatedly.
- Export CSV and optional JSONL.
- Train a lightweight scikit-learn classifier from labelled feature rows while keeping rule-based labels as a baseline.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

## Basic usage

```bash
PYTHONPATH=src python -m cloud_chamber_cv.cli extract-frames --video data/raw/sample.mp4 --out data/frames --every 3
PYTHONPATH=src python -m cloud_chamber_cv.cli detect-tracks --frames data/frames --out data/events/detections.csv --annotated outputs/detections --temporal
PYTHONPATH=src python -m cloud_chamber_cv.cli track-events --frames data/frames --out data/events/events.csv --annotated outputs/events
```

Compatibility wrappers are also available:

```bash
python scripts/extract_frames.py --video data/raw/sample.mp4 --out data/frames --every 3
python scripts/detect_tracks.py --frames data/frames --out data/events/detections.csv --annotated outputs/detections --temporal
python scripts/track_events.py --frames data/frames --out data/events/events.csv --annotated outputs/events
```

After `pip install -e .`, the same subcommands are available as:

```bash
cloud-chamber-cv detect-tracks --frames data/frames --out data/events/detections.csv --temporal
```

## No sample video available

Generate a tiny synthetic frame sequence and run the pipeline:

```bash
PYTHONPATH=src python -m cloud_chamber_cv.cli generate-synthetic --out data/synthetic_frames
PYTHONPATH=src python -m cloud_chamber_cv.cli detect-tracks --frames data/synthetic_frames --out outputs/synthetic_detections.csv --annotated outputs/synthetic_detected --temporal
PYTHONPATH=src python -m cloud_chamber_cv.cli track-events --frames data/synthetic_frames --out outputs/synthetic_events.csv --annotated outputs/synthetic_tracked
```

## Training

Create a labelling CSV from detections, fill the `label` column manually, then train:

```bash
PYTHONPATH=src python -m cloud_chamber_cv.cli prepare-dataset --mode labels-csv --detections-csv outputs/synthetic_events.csv --out data/labels/events_to_label.csv
PYTHONPATH=src python -m cloud_chamber_cv.cli train-classifier --labels data/labels/labelled_events.csv --model-out models/track_classifier.joblib --report-out outputs/classifier_report.txt
```

COCO exports can be indexed with:

```bash
PYTHONPATH=src python -m cloud_chamber_cv.cli prepare-dataset --mode coco --coco-json data/export/_annotations.coco.json --images-dir data/export/images --out data/labels/coco_index.csv
```

## Notes

This is not a definitive particle identifier. It detects and measures visible condensation traces. Particle labels are visual, probabilistic `*_like` inferences until calibrated with known sources or validated annotated datasets. See [docs/technical_note.md](docs/technical_note.md).
