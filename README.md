# Second Chance Spotlight

Fund the pets nobody sees. An explainable long-stay-risk model ranks
overlooked shelter pets; a fairness-capped allocator spreads a shared
donor matching pool across shelters; shareable spotlight cards grow it
at zero media cost. One static file, in-browser inference, simulated
payments only.

Built for the Kaggle PetFinder.my "AI Fur Good" hackathon.
Live demo: https://suwenlei6438.github.io/second-chance-spotlight/

- `index.html` — the whole app (model coefficients inlined, no backend,
  no API keys, zero external requests).
- `notebook/` — training, calibration/fairness audit, image-embedding code.
- `docs/` — writeup, video script, data provenance, audits.

Measured on 14,993 real starter profiles: 90+ day risk AUC 0.7177,
top-decile lift 2.00x. Pawpularity photo-metadata negative result
reported honestly (RMSE 20.594 vs 20.591 baseline). MobileNetV2 image
embeddings add +0.027/+0.026 AUC on a 6,000-photo subset.
