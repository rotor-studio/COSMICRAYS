from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .features import LABELS, rule_probabilities

FEATURE_COLUMNS = [
    "length_px",
    "average_thickness",
    "brightness",
    "straightness",
    "curvature_roughness",
    "aspect_ratio",
    "duration_frames",
    "orientation_deg",
]


def add_rule_probabilities(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for row in df.itertuples(index=False):
        probs = rule_probabilities(row.length_px, row.average_thickness, row.straightness)
        rows.append({f"rule_prob_{label}": probs[label] for label in LABELS})
    return pd.concat([df.reset_index(drop=True), pd.DataFrame(rows)], axis=1)


def train_classifier(
    labels_csv: str | Path,
    model_out: str | Path,
    label_column: str = "label",
    test_size: float = 0.25,
    random_state: int = 7,
) -> str:
    df = pd.read_csv(labels_csv)
    missing = [col for col in FEATURE_COLUMNS + [label_column] if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")
    df = df.dropna(subset=FEATURE_COLUMNS + [label_column])
    if df.empty:
        raise ValueError("No labelled rows available after dropping missing values.")

    x = df[FEATURE_COLUMNS]
    y = df[label_column]
    stratify = y if y.value_counts().min() >= 2 and y.nunique() > 1 else None
    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify,
    )
    model = Pipeline(
        [
            ("scale", StandardScaler()),
            ("clf", RandomForestClassifier(n_estimators=200, random_state=random_state, class_weight="balanced")),
        ]
    )
    model.fit(x_train, y_train)
    report = classification_report(y_test, model.predict(x_test), zero_division=0)
    model_out = Path(model_out)
    model_out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "feature_columns": FEATURE_COLUMNS, "label_column": label_column}, model_out)
    return report


def predict_with_classifier(df: pd.DataFrame, model_path: str | Path) -> pd.DataFrame:
    payload = joblib.load(model_path)
    model = payload["model"]
    columns = payload["feature_columns"]
    missing = [col for col in columns if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required feature columns: {', '.join(missing)}")
    probabilities = model.predict_proba(df[columns])
    labels = model.classes_
    out = df.copy()
    out["label_model"] = model.predict(df[columns])
    for idx, label in enumerate(labels):
        out[f"model_prob_{label}"] = probabilities[:, idx]
    out["visual_inference"] = True
    return out
