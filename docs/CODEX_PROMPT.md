# Prompt for Codex

You are working on a Python computer vision project called `cloud_chamber_cv`.

Goal: build an application that detects and classifies visible particle tracks in cloud/Wilson chamber videos. The system should identify candidate traces and classify them probabilistically as `alpha_like`, `beta_like`, `muon_like`, or `unknown`, based on visual geometry and motion. Do not claim definitive particle identification unless the data is calibrated with known sources.

Current project state:
- Python package under `src/cloud_chamber_cv`.
- Scripts under `scripts/`.
- Initial OpenCV detector exists.
- It extracts frames, thresholds bright traces, finds elongated contours, measures geometry, applies conservative rule-based labels, and exports CSV.

Important scientific assumptions:
- Cloud chamber videos show condensation trails caused by ionizing particles, not the particles themselves.
- Alpha-like traces are usually shorter, thicker, denser, and relatively straight.
- Beta/electron-like traces are usually thinner, more irregular, sometimes deflected or curly.
- Muon-like traces are usually long, thin, and straight, often crossing a large part of the frame.
- Classification must be probabilistic and explicitly marked as visual inference.

Development tasks:
1. Inspect the existing repository structure and run the current scripts on a sample video if available.
2. Improve the detector so it works on real video frames with uneven vapor, reflections, and noise.
3. Add background subtraction using temporal information, not only single-frame thresholding.
4. Add event tracking across consecutive frames so a single physical trace is not counted many times.
5. Add a feature extraction module with:
   - length in pixels
   - average thickness
   - brightness/intensity
   - straightness
   - curvature/roughness
   - bounding-box aspect ratio
   - duration in frames
   - orientation
6. Replace or extend the current rule-based classifier with a trainable classifier using scikit-learn, but keep the rule-based classifier as a baseline.
7. Add a dataset preparation workflow for either:
   - manually labelled crops from our videos, or
   - Roboflow/COCO/YOLO exported datasets.
8. Add clear CLI commands:
   - `extract-frames`
   - `detect-tracks`
   - `track-events`
   - `train-classifier`
   - `annotate-video`
9. Add tests for feature extraction and classification rules.
10. Write a short technical note explaining limitations and why labels are `*_like` rather than definitive particle names.

Coding constraints:
- Use Python 3.11+.
- Prefer OpenCV, NumPy, pandas, scikit-image, scikit-learn.
- Keep functions small and readable.
- Avoid hard-coded absolute paths.
- All scripts should have CLI help via argparse.
- Do not add heavy deep-learning dependencies unless requested.
- Do not silently overwrite user data.
- Export results as CSV and optionally JSONL.

Expected outputs:
- Annotated frames or video with boxes/masks and labels.
- CSV of detected events and measured features.
- Baseline classifier report.
- Documentation for running the pipeline.

Start by running the current scripts on a small sample if one exists. If no video exists, add a tiny synthetic-frame generator for tests and demonstrate the pipeline on synthetic traces.
