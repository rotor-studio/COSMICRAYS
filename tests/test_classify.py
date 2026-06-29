import pandas as pd

from cloud_chamber_cv.classify import add_rule_probabilities


def test_add_rule_probabilities_adds_label_columns():
    df = pd.DataFrame(
        [
            {
                "length_px": 50,
                "average_thickness": 9,
                "brightness": 220,
                "straightness": 0.8,
                "curvature_roughness": 0.2,
                "aspect_ratio": 6,
                "duration_frames": 2,
                "orientation_deg": 20,
            }
        ]
    )

    out = add_rule_probabilities(df)

    assert "rule_prob_alpha_like" in out.columns
    assert "rule_prob_unknown" in out.columns
    assert out.filter(like="rule_prob_").iloc[0].sum() == 1.0
