# Second Chance Spotlight: funding the pets nobody sees

**Live demo:** https://suwenlei6438.github.io/second-chance-spotlight/
**Demo video:** https://youtu.be/G_XSqNJazyM
**Public notebook:** https://www.kaggle.com/code/mumucode/second-chance-spotlight-public-notebook
**Code:** https://github.com/Suwenlei6438/second-chance-spotlight

**In one line:** a calibrated risk model ranks overlooked pets first; a fairness-capped pool spreads donor money; share cards recruit donors — client-side, simulated payments, no pilot yet.

## The problem

Shelter fundraising has a visibility bias: donors fund the cutest photo, while older, shy, unwell, or poorly photographed animals wait — and waiting costs shelters. In 14,993 real PetFinder adoption profiles, 49.7% of pets took 31 or more days to be adopted, and 28.0% took over 90 days or were not adopted in the observed window. The burden is uneven: dogs had a 53.7% long-stay rate versus 45.1% for cats; pets aged 6–24 months reached 62.4%, versus 38.9% for those two months or younger; and pets with serious health issues reached 73.5% (n = 34), versus 49.5% for healthy pets. Listing quality matters: no photo, 72.4% long-stay; three to five photos, 47.1%; over ten, worse again (54.4%) — completeness, not volume.

We built the opposite: find overlooked pets first, explain their risk, spread donor money under explicit fairness rules.

## The solution

Second Chance Spotlight has three parts, all running client-side from one static page (the image model lazy-loads only when a photo is attached).

First, a tiny explainable model estimates long-stay (31+ days) and slowest-outcome (90+ days) probabilities; every card shows both risks with plain-language reasons (adult/senior, few photos, thin description, health needs).

Second, donors fund a shared matching pool. A fairness-capped allocator distributes the pool highest-risk-first (serious-health pets get a disclosed 1.25× priority weight), with two hard limits: no shelter may receive more than a configurable share of the pool (45% by default), and no pet may receive more than its stated care need. Cap-blocked money stays visibly unallocated, so the rule is auditable. Checkout is simulated; production payments would use a licensed provider, never holding card data.

Third, any visitor can generate a shareable spotlight card (copy-ready text plus a locally rendered 1080×1350 image), Shelter onboarding and donor outcome updates are specified in the pilot design, not yet working account flows.

## Data and modelling

We trained ridge-regularised logistic regressions on the Adoption Prediction starter data (14,993 profiles; 29 shipped features: listing/completeness signals (photo count, description length) plus target-encoded breed/state/colour long-stay rates, smoothing m = 20; gender/fee dropped), stratified five-fold CV. The long-stay model (31+ days) reaches AUC 0.6804 with log loss 0.6421 and Brier score 0.2254 against a 49.7% base rate; its top decile actually long-stayed 78.5% of the time, a 1.58× lift. The slowest-outcome model (90+ days) reaches AUC 0.7452, log loss 0.5144, and Brier 0.1702 against a 28.0% base rate; its top decile hit 63.0%, a 2.25× lift. On rescuer-grouped folds (cold start: unseen shelter) it reaches AUC 0.6759/0.7385 versus 0.6585/0.7123 for the previous page model (Δ +0.017/+0.026, cluster-bootstrap CIs exclude zero).

Coefficients ship in-page; scores decompose into contributions. They are associational (sterilisation/vaccination confound with age/channel), so reasons cite controllable factors, never causal advice.

Negative result: on Pawpularity (9,912 photos), ridge on the twelve binary photo-metadata labels + interactions scored CV RMSE 20.594 vs 20.591 mean baseline — metadata alone does not predict popularity, so we sell no metadata photo score; our coach prompts basics: photos, clear face, no blur, fuller description. Image embeddings do help, and are now shipped in the demo: fusing the 29-feature model with a 32-PC embedding of the first listing photo (free Apache-2.0 MobileNetV2, 14 MB) reaches AUC 0.6999/0.7668 on all 14,993 profiles (14,652 with photos), Δ +0.020/+0.022 over tabular-only 0.6804/0.7452 on identical folds (paired bootstrap 95% CIs exclude zero); top-decile rates rise to 80.1%/67.0%. In the live demo, attaching a photo lazy-loads the model and embeds it on-device (ONNX Runtime Web; the photo never leaves the browser); without a photo the tabular model is the fallback. Pawpularity image RMSE is unmeasured locally (photos Kaggle-login gated); we state that gap.

Calibration/fairness audit: tabular probabilities are reasonably calibrated (ECE grouped 0.020/0.013, stratified 0.019/0.013 — slightly worse long-stay than the previous model's 0.015/0.012, the cost of the breed-history gain); the fused model calibrates better still (stratified ECE 0.012/0.009). Nested Platt gave no log-loss gain on the shipped model (grouped log loss unchanged, 0.6453/0.5194), so none is shipped. Enhanced models reach AUC 0.76/0.86 for known rescuers but 0.68/0.74 for unseen rescuers without rescuer features — rescuer identity drives most gain, so we ship a no-rescuer model. Fairness re-audit on the shipped fused model: dogs are 54.2% of listings but 81.5% of the long-stay top decile (selection 15.0% of dogs vs 4.0% of cats), though within-species calibration is good (mean prediction within 0.3pp of base rate) — concentration, not within-group mis-scoring. Serious-health pets are not under-scored (mean prediction 0.740 vs 0.735 base rate, 19 of 34 in the top decile; n = 34, so a health/human-review channel stays as insurance). Simulated mitigations: an 80% species floor cuts dog share to 63.4% at 0.4pp realised-rate cost, a 2% per-rescuer cap widens coverage 904→918 rescuers at 0.3pp, and 10–20% of slots are reserved for young-animal exploration. To be unambiguous: the per-shelter cap is live in the demo today; the other audited rules are pilot configuration, not yet live code.

## Impact and viability

The per-shelter cap stops one large shelter capturing the pool — trust for smaller shelters and donors who want spread. Shelters also get a prioritised worklist of controllable fixes.

Safeguards: human verification before funds flow, duplicate checks, velocity limits, review queue, outcome reporting; stated needs are audited against invoices so shelters cannot inflate them, and risk labels frame urgency, never a pet's worth. We make no invented conversion claims: the demo shows exactly which pets a pool reaches, and every cost assumption is editable. A simulated backtest (not real donations) ran the allocator over all 14,993 profiles — RM150,000 pool, assumed flat RM300 need per pet, 45% cap, out-of-fold tabular scores (no pet scored by a model trained on it): 81.6% of funds reached pets that actually stayed 31+ days and 69.6% the 90+ group, versus 49.7%/28.0% under random allocation and 31.8%/5.4% funding lowest-risk (popularity-proxy) pets first; 30.4% reached no-photo pets (2.3% of listings). The cap did not bind across 407 rescuers (max 2.2% of pool); it is designed to bind at three-shelter pilot scale, where one shelter could otherwise capture the pool. The pilot is pre-registered as a feasibility test, not an adoption-effect claim: three shelters recruited cold (none contacted yet), six active weeks (verification/import, shadow allocations, weekly spotlight cycles), follow-up to day 90. Within each shelter, eligible pets are paired on species, age, health and risk decile; one is spotlighted, the other keeps normal promotion on a matched waitlist. Primary outcomes are feasibility/safety (completeness, timeliness, reconciliation, minutes, guardrails); day-90 adoption is secondary (three shelters cannot prove causality). Real donations replace simulation only if every week-2 gate passes (legal vehicle, licensed provider, shelter KYC, restricted-funds accounting, donor disclosure, two clean shadow reconciliations). Stop rules cover fraud, off-log payments, fairness breaches and unsustainable workload.

## Operating cost and margin

The app is static hosting plus in-browser inference: no backend, no database, no API keys, and no per-request model cost; the only heavy download is the ~19 MB image model, lazy-loaded once when a photo is attached. Amounts are in RM (Malaysian ringgit), illustrative for a Malaysia shelter context. Under a stated scenario — 1,000 users per month, 5% donating, average donation RM50, 3% payment fee, RM0 infrastructure inside a free static-hosting tier — gross donations are RM2,500 per 1,000 users, payment fees RM75, infrastructure RM0, and net to shelters RM2,425, a 3.00% total cost share. Stress-testing infrastructure at RM5 per 1,000 users moves cost share only to 3.20% — payment fees, not compute, dominate. Production would substitute a licensed provider's published fee schedule. Human review is the real cost: assumed 30–90 reviewer and 20–60 shelter minutes per shelter-week, calibrated by pilot time logs before any scale claim. Near-zero marginal compute targets Budget Deployment; shareable cards target Community Engagement; on-device photo scoring is the Premium Feature, shipped in the demo rather than promised.

## Limitations and next steps

Demo form and pets carry no breed/state/colour IDs, so those features score at the overall prior (labelled in the interface); production listings would carry real IDs. The fused image model (0.6999/0.7668) is shipped for photo-attached scoring; demo pets have no photos, so their cards still use the tabular model, and browser inference latency on low-end phones is unmeasured. Demo profiles are illustrative, payments simulated, no pilot has run: conversion, workload and payouts are unproven. Starter data is historical; before launch: re-download the official pack, retrain, monitor drift, map form labels, run the pilot.

## Reproducibility

The public notebook reproduces the tabular metrics, Pawpularity negative result, allocator and cost checks end-to-end (numpy/pandas, asserted); fused-model numbers come from the documented embedding pipeline in the repo. The demo stays online through judging.
