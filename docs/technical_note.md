# Technical note: visual particle-track inference

This project detects and classifies visible condensation trails in cloud/Wilson chamber footage. It does not directly image alpha particles, beta particles, or muons. The observed signal is a vapor trail formed around ionization paths, and that trail is affected by chamber geometry, vapor density, illumination, camera exposure, lens artifacts, airflow, frame rate, and background reflections.

For that reason, labels are intentionally named `alpha_like`, `beta_like`, `muon_like`, and `unknown`. They describe visual resemblance under common cloud-chamber assumptions:

- `alpha_like`: shorter, thicker, brighter or denser, usually fairly straight.
- `beta_like`: thinner and more irregular, sometimes curved or kinked.
- `muon_like`: long, thin, straight, often spanning a large part of the frame.
- `unknown`: insufficient evidence or ambiguous visual geometry.

These labels should be treated as probabilistic visual inference. Definitive particle identification requires calibration with known sources, controlled chamber conditions, camera calibration, physical scale, and ideally independent measurements. A trained model inherits the limits and biases of the labelled dataset used to train it, so classifier reports should be interpreted as dataset performance, not physics proof.

The baseline classifier is deliberately conservative and rule-based. The scikit-learn workflow is intended for supervised experiments with manually labelled crops or exported annotation datasets, while keeping the rule baseline available for comparison.
