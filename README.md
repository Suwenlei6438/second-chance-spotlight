# Second Chance Spotlight

Fund the pets nobody sees. An explainable long-stay-risk model ranks
overlooked shelter pets; a fairness-capped allocator spreads a shared
donor matching pool across shelters; shareable spotlight cards grow it
at zero media cost. One static file, in-browser inference, simulated
payments only.

Built for the Kaggle PetFinder.my "AI Fur Good" hackathon.
Live demo: https://suwenlei6438.github.io/second-chance-spotlight/

- `index.html` — the whole app (model coefficients inlined, no backend,
  no API keys; the only external request is the ONNX Runtime library from a
  public CDN, lazy-loaded only when a photo is attached — the photo itself
  never leaves the device).
- `notebook/` — training, calibration/fairness audit, image-embedding code.
- `docs/` — writeup, video script, data provenance, audits.

Measured on 14,993 real starter profiles (29 features incl. target-encoded
breed/state/colour history), stratified 5-fold CV, same folds:
tabular-only AUC 0.6804 (31+ days) / 0.7452 (90+ days), top-decile lift
1.58x / 2.25x; fused with a 32-PC MobileNetV2 first-photo embedding
(14,652 with photos) AUC 0.6999 / 0.7668, top-decile 80.1% / 67.0%,
ECE 0.012 / 0.009. Rescuer-grouped (new-shelter) tabular AUC
0.6759 / 0.7385, grouped ECE 0.020 / 0.013. Pawpularity photo-metadata
negative result reported honestly (RMSE 20.594 vs 20.591 baseline).
