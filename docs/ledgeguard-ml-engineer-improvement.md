# LedgerGuard Graduate Machine Learning Engineer Review

Repository reviewed: `Neo-Bank-Fraud-Detection-Project`  
Primary project name used in the repository: `LedgerGuard`  
Review lens: Graduate Machine Learning Engineer, ML systems reviewer, and hiring assessor

This review is saved as `docs/ledgeguard-ml-engineer-improvement.md`.

## 1. Executive Summary

LedgerGuard is already stronger than a typical graduate portfolio project. It is not just a notebook: it has a Django application, an Ops dashboard, a customer dashboard, training scripts, inference code, a model registry, model cards, threshold reports, Docker/Render deployment files, and a broad test suite. A recruiter or technical reviewer would see meaningful evidence of software engineering discipline around an ML product.

The main concern is reproducibility and trust in the ML evidence. The tracked `model_registry.json` points to local model artefacts under `artefacts/` and local datasets such as `data/paysim.csv`, but those files are ignored and will not exist in a fresh clone or production Docker image. `scripts/validate_registry_paths.py` also currently fails because one historical fraud registry entry references missing files. In addition, some headline metrics are based on tiny or synthetic datasets, and the README does not make that distinction obvious enough for a technical reviewer.

Overall assessment: this is a credible graduate ML engineering project with strong foundations. Before presenting it professionally, focus on artifact reproducibility, registry hygiene, clearer ML problem framing, documented evaluation context, calibration/error analysis, and CI coverage that actually exercises the ML package.

## 2. Current Strengths

- Clear product concept: neo-bank transaction categorisation plus fraud-risk triage, with separate Ops and customer-facing surfaces.
- Application structure is meaningful: `dashboard/`, `customer_site/`, `neobank_site/`, `ml/`, `tests/`, `docs/`, `rules/`, `reports/`, and `requirements/` are separated in a way a reviewer can navigate.
- ML is integrated into an application workflow through `ml/inference/scorer.py`, `dashboard/services.py`, and the Ops upload/scoring UI.
- The repo contains both categorisation and fraud modelling paths:
  - `ml/training/train_categorisation.py`
  - `ml/training/train_categorisation_embeddings.py`
  - `ml/training/train_fraud_baseline.py`
  - `ml/training/train_fraud_supervised.py`
- The supervised fraud trainer uses PR-AUC, threshold tables, split metadata, schema hashes, model cards, and customer state features.
- `ml/training/splits.py` shows awareness of leakage through time splits, group splits, and overlap removal.
- `ml/fraud_features.py` enforces a strict ordered feature schema for train/inference parity.
- `docs/model_cards/fraud_latest.md`, `docs/risk_memo.md`, and `docs/training.md` are good starts for ML governance documentation.
- Tests are broad and include ML-specific behavior: schema validation, feature parity, threshold monotonicity, model training smoke tests, registry utilities, inference contracts, dashboard workflows, exports, and customer privacy behavior.
- CI exists and uses Postgres, linting, collectstatic, and a coverage gate.
- Deployment assets exist: `Dockerfile`, `docker-compose.yml`, `render.yaml`, healthcheck route, and env-driven Django settings.
- The customer dashboard deliberately hides fraud scores and model internals, which is a good responsible-product decision.
- Analyst feedback is persisted through stable row IDs and exported for retraining, which is a strong ML product signal.

## 3. Biggest Gaps

1. Model artefacts are not reproducible from a clean clone.
   - `model_registry.json` is tracked.
   - `artefacts/` is ignored and not tracked.
   - `data/paysim.csv` is ignored and not tracked.
   - The active registry entries reference files that a fresh clone will not have.
   - `.dockerignore` excludes `artefacts/`, `reports/`, and `data/`, so the production image will not contain the artefacts expected by the registry.

2. Registry validation currently fails.
   - `python3 scripts/validate_registry_paths.py` reports missing paths for `fraud_xgb_20260106175507`.
   - Even though active `fraud.latest` points to `fraud_xgb_20260102125712`, a committed validator should pass.

3. ML evidence is present but scattered.
   - A reviewer has to inspect README, registry, docs, reports, model cards, training scripts, and tests to understand the full ML story.
   - The README does not yet provide a compact model performance table that distinguishes PaySim, synthetic, and tiny sample results.

4. Some metrics could mislead if not contextualised.
   - Categorisation latest reports `macro_f1: 1.0` on only 12 sample rows.
   - Synthetic fraud runs report near-perfect AP, which is expected from amount-derived synthetic labels but should not be presented as real fraud performance.
   - PaySim fraud latest reports average precision around `0.0306`, which is realistic for a hard imbalanced task but needs interpretation.

5. Dependencies and configuration are inconsistent.
   - `requirements.txt`, `requirements/base.txt`, `requirements/ml.txt`, and `requirements/dev.txt` pin different versions for some packages.
   - `Dockerfile` installs `requirements.txt`, which already includes heavy ML dependencies, making the `INSTALL_ML` arg less meaningful.
   - `docker-compose.yml` sets `SECRET_KEY`, while `settings.py` reads `DJANGO_SECRET_KEY`.
   - `.env.example` also uses `SECRET_KEY`, not `DJANGO_SECRET_KEY`.

6. Coverage configuration undercuts the ML story.
   - `pyproject.toml` declares `source = ["ml", "dashboard"]` but also omits `ml/*`.
   - Default CI ignores `ml` marked tests and only runs heavier ML tests manually through workflow dispatch.

7. Responsible ML evidence is incomplete.
   - There is no committed error analysis report.
   - No calibration report or probability reliability check is committed.
   - No fairness or subgroup analysis is documented, even if only by non-sensitive operational slices such as amount bucket, hour, merchant type, or customer-history availability.
   - No drift/monitoring design is documented beyond a short risk memo note.

8. Maintainability hotspots exist.
   - `dashboard/views.py` is over 1000 lines and mixes upload handling, scoring orchestration, persistence, filtering, feedback, and model-summary rendering.
   - `ml/training/train_fraud_supervised.py` is large and combines data adaptation, label logic, splitting, training, evaluation, model card writing, registry writing, and CLI behavior.
   - `ml/inference/scorer.py` duplicates some predictor adapter behavior already present in `ml/inference/predictors.py`.

9. Repo hygiene issues reduce polish.
   - `.gitignore` contains pasted markdown wrapper text.
   - `Makefile` contains a stray `Path: README.md (replace` line.
   - Local `.venv/`, `.cache/`, large datasets, and artefacts exist in the working tree, even though most are ignored.

## 4. ML Engineering Readiness Assessment

| Area | Current readiness | Assessment |
| --- | --- | --- |
| Problem framing | Medium | The project concept is clear, but README should explicitly define inputs, outputs, users, decisions supported, and non-goals. |
| Data ingestion | Strong | `dashboard/services.py` and docs enforce required columns, coercions, row limits, and PaySim adaptation. |
| Data validation | Medium-strong | Required columns and customer IDs are tested. Timestamp timezone policy is documented but not fully enforced. |
| Feature engineering | Strong foundation | `ml/fraud_features.py` has strict ordered fraud features and state-store parity. Dashboard also engineers extra features, but not all are used by latest fraud model. |
| Train-test splitting | Medium-strong | Time/group split utilities and leakage guard exist. Need clearer default strategy and documented leakage assumptions for each dataset. |
| Baseline modelling | Medium | Isolation Forest and TF-IDF/logistic baselines exist. Need a concise baseline-vs-current comparison table. |
| Model comparison | Medium | Registry contains several model attempts, but there is no simple experiment report summarising why the latest models were chosen. |
| Validation and evaluation | Medium | PR-AUC, macro F1, threshold reports, and model cards exist. Need confusion/error analysis, calibration, and more reviewer-friendly metrics summaries. |
| Inference integration | Strong | `Scorer` loads models via registry, handles categorisation and fraud, computes features, applies thresholds, and returns diagnostics. |
| Artifact handling | Weak | Active model artefacts are not tracked, fetched, or regenerated automatically in a clean clone or Docker build. |
| Testing | Strong foundation | Broad tests exist, including ML contracts. Need coverage config fixed and a few extra ML-specific tests. |
| CI/CD | Medium | CI exists, but ML validation is mostly opt-in and registry path validation is not enforced. |
| Docker/deployment | Medium | Docker/Compose/Render files exist, but model artefacts and env variable names are not production-clean. |
| Config-driven pipelines | Weak-medium | Most pipeline options are CLI args/env vars. No single config file records canonical training/evaluation/inference settings. |
| Logging/monitoring | Weak-medium | Some logging exists in views, but scoring diagnostics use `print`; no structured prediction/audit log design exists. |
| Responsible ML | Weak-medium | Risk memo and customer-score hiding are good. Bias, calibration, uncertainty, data quality, and limitations need stronger documentation. |
| Reviewer onboarding | Medium | README is good for app setup, but not yet optimized for a 60-second ML reviewer. |

## 5. Highest-Impact Improvements

### P0: Must Fix Before Presenting Professionally

1. Make a clean clone reproducible for scoring and evaluation.
   - Choose one strategy:
     - Commit tiny demo artefacts that are safe and small, and point a demo registry to them.
     - Or add `make train_demo_models` / `python -m scripts.bootstrap_demo_models` that trains demo models from tracked `data/sample_transactions.csv`.
     - Or publish artefacts through Git LFS/releases and document a fetch step.
   - The current state is risky because `model_registry.json` references ignored local files.

2. Fix registry hygiene.
   - Remove or repair the broken `fraud_xgb_20260106175507` entry.
   - Add `python3 scripts/validate_registry_paths.py` to CI after the artifact strategy is fixed.
   - Decide whether registry validation should validate all historical entries or only deployable/latest entries.

3. Rewrite the README's ML section for a reviewer.
   - Add a 60-second summary with:
     - ML problem statement.
     - Input schema.
     - Prediction outputs.
     - Current model table.
     - How to train.
     - How to evaluate.
     - How to run inference.
     - What is synthetic vs PaySim vs toy sample.

4. Fix dependency and settings consistency.
   - Align package versions across `requirements.txt` and split requirement files.
   - Decide whether `requirements.txt` should aggregate `requirements/all.txt` or represent minimal app runtime.
   - Standardize env names: use either `DJANGO_SECRET_KEY` everywhere or support both intentionally.

5. Fix coverage and CI signals.
   - Remove `ml/*` from coverage omit rules.
   - Add a fast ML smoke job on pull requests that does not download large models.
   - Keep heavy embedding tests opt-in, but run registry validation, schema tests, feature tests, and sklearn/xgboost smoke tests by default.

### P1: Strong Improvements That Would Make The Project Stand Out

1. Add `docs/experiments.md`.
   - Summarize model versions, datasets, split type, metrics, known limitations, and selection rationale.

2. Add `docs/model_card_fraud.md` and `docs/data_card_transactions.md` as stable reviewer-facing docs.
   - Keep generated model cards in artefacts if desired, but make one human-readable card easy to find.

3. Add calibration and threshold analysis.
   - Report Brier score, calibration curve, and precision/recall at selected operating thresholds.
   - Make the selected threshold explicit and justified.

4. Add error analysis.
   - Create a small report showing false positives/false negatives by amount bucket, hour, customer-history availability, and merchant/category proxy.

5. Add structured scoring logs.
   - Log model version, registry section, feature schema hash, threshold, row count, percent flagged, and scoring latency.
   - Do not log full customer transaction descriptions by default.

6. Refactor maintainability hotspots.
   - Split `dashboard/views.py` into smaller service/helper modules.
   - Split `train_fraud_supervised.py` into data loading, labels, model factory, evaluation, registry, and CLI modules.
   - Consolidate predictor adapter logic between `scorer.py` and `predictors.py`.

7. Add a config-driven training profile.
   - Example: `configs/fraud_xgb_paysim.yaml` and `configs/categorisation_tfidf.yaml`.
   - Record dataset path, label mode, split mode, seed, model params, threshold policy, output paths.

8. Improve artifact/version strategy.
   - Add `model_registry.schema.json`.
   - Add an explicit `deployable: true/false` or `environment: demo/offline/prod` field.
   - Add `created_at`, `git_sha`, `python_version`, and dependency lock hash where possible.

### P2: Optional Polish

1. Add diagrams:
   - System architecture.
   - ML pipeline.
   - Prediction flow.
   - Feedback loop.

2. Clean UI polish:
   - Remove or wire inert customer dashboard buttons.
   - Replace hard-coded spend widgets with real `summary` values.
   - Remove unused `dashboard/static/dashboard/scoring_progress.js` or include it correctly.

3. Add README badges only if accurate.
   - The current coverage badge says 80 percent minimum, not actual coverage.
   - Consider adding "ML pipeline", "Docker", and "CI" only where the claims are verified.

4. Add pre-commit configuration.
   - The dependencies include pre-commit, but no `.pre-commit-config.yaml` was found.

5. Add sample screenshots to README with local paths or stable GitHub assets.

## 6. File-Level Recommendations

### `README.md`

Add a top-level "ML Engineering Summary" before the general app walkthrough:

- Problem: transaction categorisation and fraud-risk triage for analyst review.
- Inputs: LedgerGuard CSV schema.
- Outputs: category, category confidence, fraud risk, fraud flag, provenance.
- Models: TF-IDF/logistic categorisation, optional MiniLM/LightGBM, Isolation Forest baseline, supervised XGBoost fraud.
- Metrics table:
  - Categorisation TF-IDF/logistic: macro F1, dataset size, split.
  - Fraud PaySim XGBoost: PR-AUC, split, positive rate.
  - Fraud synthetic XGBoost: PR-AUC, clearly marked synthetic.
- Reproducibility commands:
  - setup
  - train demo models
  - evaluate
  - score CSV
  - run tests
- Limitations and safe-use note.

### `model_registry.json`

Fix before review:

- Remove or repair `fraud_xgb_20260106175507`, which points to missing artefacts.
- Add deployability metadata.
- Avoid pointing active registry entries at untracked paths unless the setup flow regenerates them.
- Consider splitting:
  - `model_registry.demo.json` for clone-safe demo models.
  - `model_registry.local.json` ignored for local experiments.
  - `model_registry.json` for deployable reviewed models only.

### `scripts/validate_registry_paths.py`

Keep this script, but clarify policy:

- If all registry entries must be valid, CI should run it.
- If only `latest` entries must be valid, update the script to support `--latest-only`.
- Validate `fraud_synthetic` and future sections consistently.
- Add tests for missing artefacts and latest-only behavior.

### `.gitignore`

Remove the pasted markdown wrapper text:

- `Path: .gitignore`
- opening and closing code-fence lines
- the trailing explanatory prose

Keep the useful ignore rules. This is a small professionalism fix.

### `Makefile`

Remove the stray `Path: README.md (replace` line.

Update targets:

- `train_cat` should use `python -m ml.training.train_categorisation`.
- `train_fraud` should probably train the supervised demo model, not only the Isolation Forest baseline.
- Add `train_demo_models`.
- Add `validate_registry`.
- Add `ml_smoke`.
- Add `format` and `lint` if you want local commands to match CI.

### `requirements.txt` and `requirements/`

Make dependency roles unambiguous:

- `requirements/base.txt`: Django app plus lightweight ML inference dependencies.
- `requirements/ml.txt`: heavy optional training/embedding dependencies.
- `requirements/dev.txt`: test and lint tools.
- `requirements/all.txt`: aggregate file.
- `requirements.txt`: either point to `requirements/all.txt` or become the production runtime file.

Resolve version drift:

- Django differs between root and base requirements.
- LightGBM differs between root and ML requirements.
- Flake8 differs between root and dev requirements.

### `pyproject.toml`

Fix coverage:

- Do not omit `ml/*` from coverage for an ML portfolio project.
- Align pytest settings with `pytest.ini`; having both is acceptable only if they do not conflict.
- Consider adding Ruff or keeping Flake8, but avoid tool config drift.

### `.github/workflows/ci.yml`

Add:

- registry path validation after the artifact policy is fixed.
- a fast ML smoke job on PRs using fake/small data and no downloads.
- dependency consistency check, for example `pip check`.
- optionally `python -m compileall ml dashboard customer_site neobank_site` for cheap import sanity.

Keep:

- Postgres service.
- lint.
- coverage gate.
- separate heavy ML workflow for embedding/download tests.

### `Dockerfile`

Fix artifact assumptions:

- If the production app needs models, either copy them into the image, download them at startup, mount them explicitly, or train demo models during build for demo deployments.
- Avoid installing heavy ML dependencies twice.
- Revisit `INSTALL_ML`: currently root `requirements.txt` already installs many heavy ML packages.

### `docker-compose.yml`

Fix env names:

- Use `DJANGO_SECRET_KEY`, not only `SECRET_KEY`, or update `settings.py` to intentionally support both.
- Document where model artefacts come from before `web` starts.
- The `./artefacts:/app/artefacts:ro` mount assumes a local artefacts directory exists.

### `.env.example`

Align with `settings.py`:

- Add `DJANGO_SECRET_KEY`.
- Add `DJANGO_DEBUG`.
- Add `DJANGO_ALLOWED_HOSTS`.
- Keep backwards-compatible aliases only if the code reads them.

### `neobank_site/settings.py`

Good:

- Environment-driven settings.
- Postgres URL parsing.
- host routing and separate customer/ops cookie naming.

Improve:

- Standardize env variable names.
- Add production security settings controlled by env: secure SSL redirect, secure cookies, CSRF trusted origins, HSTS.
- Avoid exposing `artefacts/` through static files unless the files are intended to be public.

### `ml/fraud_features.py`

Good:

- Strict `FEATURE_ORDER`.
- Train/inference parity helpers.
- Customer state support.

Improve:

- Add explicit schema validation for required columns and dtypes.
- Document whether customer aggregates are allowed to use full training data or only historical data before each transaction.
- Consider time-aware customer aggregate features to reduce leakage.

### `ml/training/splits.py`

Good:

- Time, group, and safe random split support.
- Overlap leakage guard.

Improve:

- Add tests for positive-rate preservation and empty-train-set edge cases after leakage guard.
- Add documentation explaining when to prefer time split vs group split for fraud.

### `ml/training/train_fraud_supervised.py`

Good:

- PaySim loader.
- synthetic label safety metadata.
- XGBoost model.
- PR-AUC and threshold table.
- schema hash and model card output.
- customer feature state output.

Improve:

- Split into smaller modules:
  - `ml/training/fraud/data.py`
  - `ml/training/fraud/labels.py`
  - `ml/training/fraud/evaluate.py`
  - `ml/training/fraud/registry.py`
  - `ml/training/fraud/cli.py`
- Add calibration metrics.
- Add confusion matrix at chosen thresholds.
- Record model params in the registry.
- Record dependency versions and git SHA if available.

### `ml/training/train_categorisation.py`

Good:

- Deterministic TF-IDF/logistic baseline.
- robust tiny-dataset splitting.
- schema hash and registry output.

Improve:

- Add a larger tracked toy dataset or generated synthetic merchant dataset for a more credible macro F1.
- Add confusion matrix and per-class F1 to reports.
- Avoid presenting `macro_f1: 1.0` on 12 rows as a strong model result without context.

### `ml/training/train_categorisation_embeddings.py`

Good:

- Lazy embedding behavior.
- fallback to TF-IDF.
- LightGBM small-data guardrails.
- unified predictor artefact.

Improve:

- Keep heavy embedding runs out of default CI, but document exactly how to reproduce them.
- Record encoder name and embedding settings in stable model cards.
- Add an explicit offline-only warning if the model downloads weights at first inference.

### `ml/inference/scorer.py`

Good:

- Registry-based loading.
- artefact caching.
- encoder caching.
- engineered fraud feature inference.
- diagnostics returned to dashboard.

Improve:

- Replace `print` with structured logging.
- Emit model version, schema hash, threshold, row count, percent flagged, latency.
- Validate threshold range inside `score`.
- Validate required columns before accessing categorisation text columns.
- Consolidate predictor adapters with `ml/inference/predictors.py`.
- Fail clearly when active artefacts are missing, with a suggested command to train/fetch demo models.

### `ml/inference/predictors.py`

Good:

- clean predictor protocol and adapters.

Improve:

- Make this the single source for predictor adaptation.
- Remove duplicate adapter logic from `scorer.py`.
- Add tests for confidence bounds and missing `predict_proba`.

### `dashboard/services.py`

Good:

- CSV schema validation.
- PaySim adaptation.
- row limit.
- scoring wrapper.

Improve:

- Move dashboard-only engineered features or clearly document which features are actually consumed by the model.
- Replace console diagnostics with `logger.info`.
- Enforce timestamp timezone policy if docs say timezone is required.

### `dashboard/views.py`

Good:

- Complete end-to-end app workflow.
- feedback loop.
- stable row IDs.
- rule/edit precedence.

Improve:

- Split by responsibility:
  - upload/scoring orchestration
  - feedback/editing
  - filters
  - model performance view
  - row identity helpers
- This will make the application look more production-maintainable.

### `customer_site/views.py` and `customer_site/services.py`

Good:

- Customer surface hides fraud scores.
- Customer flags are persisted.
- safe field filtering exists.

Improve:

- Wire or remove placeholder UI buttons.
- Replace hard-coded spend progress bars with computed summary values.
- Add a short privacy note in docs explaining why fraud scores are hidden.

### `docs/training.md`

Expand substantially:

- Exact training commands for categorisation, fraud baseline, fraud supervised synthetic, and fraud supervised PaySim.
- Expected outputs.
- How to interpret metrics.
- How to regenerate `model_registry.json`.
- How to run threshold analysis.
- How to recover from missing artefacts.

### `docs/model_cards/fraud_latest.md`

Good start. Improve with:

- dataset rows and positive rate.
- exact split.
- selected threshold.
- precision/recall at selected threshold.
- calibration status.
- failure modes.
- safe-use limitations.
- monitoring plan.

### `docs/risk_memo.md`

Improve:

- Replace placeholder "populated from latest fraud metrics JSON" wording with concrete values or a documented command to regenerate the memo.
- Add incident response and rollback notes.
- Add monitoring metrics and alert thresholds.

## 7. ML Pipeline Recommendations

### Data Ingestion

- Keep the LedgerGuard CSV contract in `docs/data_contract.md`.
- Enforce timestamp timezone if the contract requires it.
- Add a command-line schema validation tool, for example `python -m ml.data.validate_csv --input ...`.
- Make PaySim adaptation explicit as an offline experiment adapter, not a live ingestion schema.

### Preprocessing

- Move shared preprocessing into an `ml/data/` or `ml/preprocessing/` module.
- Ensure dashboard ingestion and offline scoring use the same validation/coercion rules where appropriate.
- Persist preprocessing metadata in model cards and registry entries.

### Feature Engineering

- Keep `FEATURE_ORDER`.
- Add feature documentation:
  - `amount`
  - `amount_z`
  - `amount_mean_cust`
  - `amount_std_cust`
  - `hour`
- Clarify whether dashboard-engineered features such as `velocity_24h`, `amount_bucket`, `is_weekend`, and `is_international` are experimental or intended model features.
- Add historical-only customer aggregates to avoid future leakage if transaction order matters.

### Train-Test Splitting

- Use time split for chronological fraud evaluation when timestamps are valid.
- Use group split when customer leakage dominates.
- Document which split is used for each reported metric.
- Persist split metadata in reports and model cards, which the code already partially does.

### Baseline Modelling

- Preserve Isolation Forest and TF-IDF/logistic baselines.
- Add a baseline comparison table:
  - model
  - dataset
  - split
  - primary metric
  - limitation
  - reason selected or rejected

### Model Comparison

- Add `docs/experiments.md` with a small table:
  - `cat_lr_...`
  - `cat_tfidf_logreg_...`
  - `cat_minilm_lgbm_...`
  - `fraud_if_...`
  - `fraud_xgb_...`
  - `fraud_xgb_synth_...`
- Mark synthetic results separately from real-label PaySim results.

### Hyperparameter Tuning

- Do not add complex tuning for the sake of it.
- Add a small, documented search over 2 to 3 XGBoost settings only if it improves the evaluation story.
- Save tuning results to `reports/experiments/`.

### Evaluation

- Fraud:
  - Average Precision / PR-AUC as primary metric.
  - Precision, recall, F1 at selected thresholds.
  - confusion matrix at operating threshold.
  - positive rate in train/test.
  - calibration metrics.
- Categorisation:
  - macro F1.
  - per-class F1.
  - confusion matrix.
  - support per class.

### Inference

- Maintain a stable contract:
  - `category`
  - `category_pred`
  - `category_confidence`
  - `fraud_risk`
  - `fraud_flag`
  - `flagged`
- Validate threshold range.
- Validate model artefact availability at startup or first score with an actionable message.
- Log prediction batch metadata without logging sensitive raw transaction text.

### Artefact Storage

- Use one of:
  - committed tiny demo artefacts.
  - Git LFS/release artefacts.
  - deterministic local regeneration command.
  - external model store with documented fetch.
- Avoid a tracked registry that points to ignored, unavailable files.

### Model Loading

- Add `MODEL_REGISTRY_PATH` env var.
- Add a startup check command:
  - `python3 scripts/validate_registry_paths.py --latest-only`
- In Docker, document whether artefacts are mounted, copied, generated, or downloaded.

### Explainability

- For XGBoost, add feature importance or SHAP-style summary if dependency cost is acceptable.
- At minimum, report feature importances from the trained model in `reports/`.
- Display "top model signals" on the performance dashboard, not per customer.

### Calibration

- Add Brier score and calibration curve for fraud.
- If uncalibrated, say explicitly that `fraud_risk` is a ranking score, not a calibrated probability.
- Consider `CalibratedClassifierCV` only after preserving train/validation/test separation.

### Error Analysis

- Add a small generated report:
  - false positives by amount bucket.
  - false negatives by amount bucket.
  - errors by hour/weekend.
  - errors for known vs unseen customers.
  - top merchants among errors.

## 8. Training and Evaluation Recommendations

- Add canonical commands in `docs/training.md` and `Makefile`.
- Add a tracked config for each canonical run.
- Record random seed in every registry entry.
- Record model params in every registry entry.
- Record dependency versions or a lock hash.
- Record dataset hash and row counts.
- Separate train/validation/test where threshold selection is involved.
- Do not select thresholds on the final test set without documenting that limitation.
- Add leakage checks:
  - no overlapping customer IDs for group split.
  - no future transactions in train for time split.
  - no target-derived synthetic labels presented as real fraud performance.
- Keep synthetic labels only for engineering validation and demos.
- Treat PaySim as offline benchmark data, not live production data.
- Add `reports/experiments/summary.md` as the reviewer-facing evaluation report.
- Save compact metrics files. Current metrics JSON files include very long arrays, which can create noisy diffs; keep detailed arrays if useful, but add a compact summary JSON/MD.
- Add a threshold recommendation file:
  - selected threshold.
  - precision/recall/F1 at threshold.
  - expected analyst workload.
  - rationale.
  - caveat that values depend on dataset and labels.

## 9. Testing Recommendations

The existing test suite is a strong asset. Preserve it. The priority is to align coverage and add a few missing ML-specific tests.

### Existing Tests Worth Preserving

- `tests/test_schema_validation.py`: required columns, amount coercion, customer ID validation, file size guard.
- `tests/test_feature_engineering.py`: dashboard feature generation.
- `tests/test_feature_parity.py`: strict train/inference fraud feature schema and scorer integration.
- `tests/test_split_utils.py`: leakage guard for overlapping customers.
- `tests/test_train_fraud_supervised_unit.py`: trainer writes registry and reports.
- `tests/test_fraud_supervised_synthetic.py`: metrics and thresholds from supervised training.
- `tests/test_inference_contract.py`: scorer output contract and bounded risk.
- `tests/test_threshold_monotonicity.py`: threshold behavior.
- `tests/test_registry_utils.py`: registry save/load.
- `tests/test_dashboard_views.py`, `tests/test_dashboard_error_states.py`, `tests/test_customer_transactions.py`, `tests/test_export_flagged_csv.py`: app workflow behavior.

### Add or Strengthen These Tests

#### Preprocessing correctness

File: `tests/test_preprocessing_contract.py`

Verify:

- timestamp parsing handles timezone-aware ISO timestamps.
- timezone-missing timestamps fail or are explicitly coerced according to contract.
- merchant/description nulls become empty strings.
- extra columns are ignored or preserved only where expected.
- PaySim adapter produces the LedgerGuard schema.

#### Feature generation

File: `tests/test_fraud_features.py`

Verify:

- `compute_train_features` produces exactly `FEATURE_ORDER`.
- `compute_infer_features` uses provided customer state when available.
- missing state falls back to batch stats.
- single-transaction customer standard deviation is zero.
- no NaN or infinite values are emitted.

#### Train-test split integrity

File: `tests/test_split_integrity.py`

Verify:

- time split train timestamps are all before test timestamps.
- group split has no shared customer IDs.
- random split preserves both classes when possible.
- leakage guard does not produce an empty train set silently.

#### Data leakage prevention

File: `tests/test_leakage_guards.py`

Verify:

- customer aggregates used for training do not include test rows when evaluating a future/historical split, or document the current limitation with a failing/xfail test.
- synthetic amount labels cannot be registered as `synthetic: false`.
- label columns are excluded from features.

#### Model training smoke test

File: `tests/test_training_smoke_fast.py`

Verify:

- categorisation trainer runs on a small tracked sample.
- supervised fraud trainer runs with sklearn fallback or fake XGBoost.
- metrics JSON, threshold CSV, model card, and registry entry are created.
- no external downloads are required.

#### Model inference contracts

File: `tests/test_prediction_contract.py`

Verify:

- output columns are stable.
- input row count equals output row count.
- category confidence is numeric and in `[0, 1]`.
- fraud risk is numeric and in `[0, 1]`.
- `flagged` and `fraud_flag` are booleans.

#### Prediction output shape and type

File: `tests/test_predictor_outputs.py`

Verify:

- `_as_text_categoriser` returns labels and confidence arrays of length `n`.
- confidence falls back to ones only when probability is unavailable.
- embedding wrapper returns 2D arrays.

#### Input validation

File: `tests/test_inference_validation.py`

Verify:

- missing `merchant`/`description` gives a clear error or documented fill behavior.
- missing `amount` for fraud gives a clear error.
- threshold below 0 or above 1 raises `ValueError`.
- non-numeric amount is coerced only in ingestion, not silently deep in the scorer unless documented.

#### Threshold behaviour

File: `tests/test_threshold_policy.py`

Verify:

- flagged count is monotonic as threshold increases.
- threshold `0.0` flags every row with valid risk.
- threshold `1.0` only flags rows with risk exactly 1.0.
- selected threshold from a threshold table produces expected precision/recall on a fixture.

#### Metrics calculation correctness

File: `tests/test_metrics_calculation.py`

Verify:

- `_build_threshold_table` computes precision, recall, and F1 correctly on a small known example.
- Average Precision is recorded and finite.
- zero-positive edge cases fail clearly or return documented values.

#### Model artefact loading

File: `tests/test_model_artifact_loading.py`

Verify:

- active latest registry artefacts exist for the demo registry.
- missing artefact raises a clear message with remediation.
- `scripts/validate_registry_paths.py` passes on the committed demo registry.

#### Failure cases for invalid inputs

File: `tests/test_invalid_inputs.py`

Verify:

- malformed CSV raises a user-safe error.
- empty CSV raises a clear error.
- invalid threshold form input does not call scoring.
- invalid row ID cannot mutate feedback/customer flags.

#### Database-backed workflows

File: `tests/test_prediction_persistence.py`

Verify:

- scoring persists all rows to `CustomerTransaction`.
- repeated scoring updates by `row_id`.
- category edits update `CustomerTransaction`.
- exports use latest `scored_at` only.

#### API or view integration

File: `tests/test_prediction_views.py`

Verify:

- Ops upload calls ingestion and scorer once.
- model registry errors are shown as safe UI errors.
- performance page renders missing metrics gracefully.
- customer dashboard never exposes `fraud_risk`, `flagged`, or internal model version in table rows.

### CI Test Changes

- Run fast ML tests by default:
  - schema validation.
  - split utilities.
  - feature generation.
  - scorer contract.
  - trainer smoke with fake or lightweight models.
- Keep slow embedding/download tests under `workflow_dispatch` or nightly CI.
- Fix coverage so `ml/` is included.

## 10. Responsible ML Recommendations

### Bias and Fairness

Do not invent protected attributes if the dataset does not contain them. Instead, document that protected-attribute fairness cannot be measured from the current data and add operational subgroup checks:

- amount bucket.
- hour of day.
- weekend vs weekday.
- customer-history available vs cold-start customer.
- merchant/category proxy.
- transaction type for PaySim experiments.

Add `docs/responsible_ml.md` with:

- intended use.
- prohibited use.
- known limitations.
- label limitations.
- subgroup checks available.
- fairness checks not possible with current data.
- customer communication stance.

### Error Analysis

Add `reports/error_analysis.md` generated from the latest evaluation run:

- top false positives.
- top false negatives.
- errors by amount bucket.
- errors by hour.
- errors by customer-history availability.
- notes on likely causes.

### Calibration

Add calibration reporting:

- Brier score.
- calibration curve.
- note whether `fraud_risk` is calibrated probability or ranking score.

If uncalibrated, rename UI language where needed:

- "Fraud risk score" is safer than "fraud probability".

### Explainability

Add model-level explainability:

- XGBoost feature importances in `reports/`.
- short explanation of what each feature means.
- no per-customer sensitive explanations unless carefully designed.

### Uncertainty

For categorisation:

- use category confidence.
- mark low-confidence categories for analyst review.

For fraud:

- document threshold uncertainty and dataset shift risk.
- show score bands rather than absolute certainty.

### Data Quality

Add a data quality report:

- missing values.
- invalid timestamps.
- amount distribution.
- duplicates by row identity.
- class balance.
- cold-start customer count.

### Safe Use Messaging

Keep the customer dashboard hiding fraud scores. Add this rationale to docs:

- fraud scores are analyst support signals.
- scores can be wrong or uncalibrated.
- customers should see clear status and report mechanisms, not raw model internals.

## 11. Documentation Recommendations

### README

Add:

- one-paragraph ML problem statement.
- architecture diagram.
- ML pipeline diagram.
- model performance table.
- demo flow:
  - upload CSV.
  - score.
  - inspect threshold.
  - edit category.
  - export feedback.
  - view customer dashboard.
- exact train/evaluate/score commands.
- "Fresh clone checklist".
- "Known limitations".

### Setup Instructions

Clarify:

- Python version.
- whether Postgres is required locally.
- whether model artefacts are generated or fetched.
- whether heavy ML dependencies are optional.
- demo user creation.

### Architecture Notes

Add `docs/architecture.md`:

- Django apps.
- ML training path.
- inference path.
- model registry.
- data persistence.
- feedback loop.
- deployment flow.

### ML Pipeline Documentation

Expand `docs/training.md` or add `docs/ml_pipeline.md`:

- data ingestion.
- preprocessing.
- feature engineering.
- splitting.
- training.
- evaluation.
- thresholding.
- model registry update.
- inference loading.
- monitoring.

### Screenshots

README already references screenshots. Improve by adding:

- Ops upload/scoring screen.
- transactions table with risk and category.
- model performance dashboard.
- customer dashboard.
- feedback export flow.

### API Usage

If the project does not expose a DRF API, avoid implying that it does. If API usage is planned, add it as future work, not a current feature.

### Model Card

Improve stable model cards with:

- model type.
- dataset.
- label source.
- split.
- metrics.
- selected threshold.
- calibration.
- limitations.
- intended use.
- monitoring.
- rollback.

### Data Card

Add `docs/data_card.md`:

- LedgerGuard schema.
- sample dataset.
- PaySim offline dataset.
- synthetic labels.
- privacy assumptions.
- missing values.
- known representativeness limitations.

### Experiment Reports

Add `docs/experiments.md`:

- model comparison table.
- latest selected model rationale.
- rejected models and why.
- next experiments.

### Deployment Notes

Add:

- Docker artifact strategy.
- Render environment variables.
- migration command.
- healthcheck.
- model registry validation.
- rollback process.

### Known Limitations

Be explicit:

- sample categorisation dataset is tiny.
- synthetic fraud labels are engineering-only.
- PaySim differs from live LedgerGuard schema.
- fraud scores are not calibrated unless calibration is added.
- no real adjudicated production labels.
- fairness cannot be fully assessed without protected-attribute data.

## 12. Recruiter-Facing Improvements

A reviewer should understand the project within 60 seconds. Add this near the top of the README:

### 60-Second Summary

- LedgerGuard is an end-to-end ML system for neo-bank transaction categorisation and fraud-risk triage.
- It includes data validation, feature engineering, model training, evaluation, model registry, batch inference, analyst feedback, and a Django Ops dashboard.
- ML models:
  - TF-IDF/logistic regression transaction categoriser.
  - supervised XGBoost fraud model.
  - Isolation Forest fraud baseline.
  - optional MiniLM/LightGBM categoriser.
- Current evaluation:
  - Fraud uses PR-AUC due to class imbalance.
  - Categorisation uses macro F1.
  - Synthetic metrics are clearly marked as synthetic.
- Production-aware features:
  - registry-based loading.
  - schema hashes.
  - threshold reports.
  - Docker/CI.
  - feedback export.
  - customer-safe view.

### Add Visuals

- architecture diagram.
- ML pipeline diagram.
- prediction flow diagram.
- one screenshot of the Ops scoring result.
- one screenshot of the model performance page.

### Add a Model Performance Table

Example columns:

| Task | Model | Dataset | Split | Metric | Result | Notes |
| --- | --- | --- | --- | --- | --- | --- |
| Fraud | XGBoost | PaySim | time | PR-AUC | 0.0306 | real labels, imbalanced benchmark |
| Fraud | XGBoost | synthetic | group | PR-AUC | 0.9992 | engineering demo only |
| Categorisation | TF-IDF + LR | sample | stratified | macro F1 | 1.0000 | tiny 12-row sample |

### Add a Reproducible Demo Command

Example:

```bash
make setup
make train_demo_models
make validate_registry
make test
python manage.py runserver
```

### Add Project Boundaries

State clearly:

- This is an ML engineering portfolio project.
- It is not a real banking fraud system.
- It is designed for analyst decision support, not automated enforcement.

## 13. Suggested GitHub Issues

Title: Fix model registry and artefact reproducibility  
Body: `model_registry.json` references local artefacts and PaySim files that are not available in a fresh clone. Decide on a demo artefact strategy, repair or remove broken registry entries, and ensure a clean clone can train or fetch models before scoring.  
Labels: `ml`, `reproducibility`, `p0`  
Priority: P0

Title: Add registry validation to CI  
Body: After the artefact strategy is fixed, run `python3 scripts/validate_registry_paths.py` in CI. Consider adding `--latest-only` if historical experiment entries are allowed to be incomplete.  
Labels: `ci`, `mlops`, `p0`  
Priority: P0

Title: Rewrite README ML engineering summary  
Body: Add problem framing, input/output schema, model table, training/evaluation commands, inference flow, limitations, and clear synthetic-vs-real metric context.  
Labels: `docs`, `recruiter-facing`, `p0`  
Priority: P0

Title: Align dependency files and Docker install strategy  
Body: Resolve version drift across `requirements.txt`, `requirements/base.txt`, `requirements/ml.txt`, and `requirements/dev.txt`. Decide whether root `requirements.txt` is minimal runtime or all dependencies. Update Dockerfile accordingly.  
Labels: `dependencies`, `docker`, `p0`  
Priority: P0

Title: Standardize Django environment variable names  
Body: `settings.py` reads `DJANGO_SECRET_KEY`, while Compose and `.env.example` set `SECRET_KEY`. Standardize names or intentionally support aliases. Add production security env vars for cookies, SSL, CSRF trusted origins, and HSTS.  
Labels: `config`, `security`, `p0`  
Priority: P0

Title: Include `ml/` in coverage and default fast ML CI  
Body: Fix `pyproject.toml` coverage omit rules so `ml/` is measured. Add fast ML smoke tests to PR CI without external model downloads. Keep slow embedding tests opt-in.  
Labels: `testing`, `ci`, `ml`, `p0`  
Priority: P0

Title: Add experiment summary report  
Body: Create `docs/experiments.md` with model versions, datasets, splits, metrics, selected model rationale, and limitations. Clearly separate synthetic, PaySim, and toy sample results.  
Labels: `docs`, `evaluation`, `p1`  
Priority: P1

Title: Add fraud calibration and threshold report  
Body: Add Brier score, calibration curve, threshold table summary, and selected operating threshold rationale. Document whether fraud risk is a calibrated probability or ranking score.  
Labels: `ml`, `evaluation`, `responsible-ml`, `p1`  
Priority: P1

Title: Add fraud error analysis report  
Body: Generate an error analysis report for the latest evaluation run, including false positives/false negatives by amount bucket, hour, customer-history availability, and merchant/category proxy.  
Labels: `ml`, `evaluation`, `responsible-ml`, `p1`  
Priority: P1

Title: Add data card and stable model card docs  
Body: Create reviewer-facing `docs/data_card.md` and stable model cards that describe data provenance, label source, metrics, limitations, intended use, and monitoring.  
Labels: `docs`, `responsible-ml`, `p1`  
Priority: P1

Title: Add structured prediction logging  
Body: Replace scorer/dashboard `print` diagnostics with structured logging. Log model version, schema hash, threshold, row count, percent flagged, and latency without logging sensitive full transaction text.  
Labels: `observability`, `mlops`, `p1`  
Priority: P1

Title: Refactor dashboard view responsibilities  
Body: Split the large `dashboard/views.py` into smaller modules for upload/scoring orchestration, filters, feedback edits, row identity, and performance summaries. Preserve behavior and tests.  
Labels: `maintainability`, `django`, `p1`  
Priority: P1

Title: Consolidate inference predictor adapters  
Body: Move duplicated adapter logic from `ml/inference/scorer.py` into `ml/inference/predictors.py` and update tests to use one predictor contract.  
Labels: `ml`, `maintainability`, `p1`  
Priority: P1

Title: Add config-driven training profiles  
Body: Add `configs/` files for canonical categorisation and fraud runs. Include dataset, split, seed, model params, threshold policy, and output paths.  
Labels: `mlops`, `reproducibility`, `p1`  
Priority: P1

Title: Clean repository hygiene issues  
Body: Remove pasted markdown text from `.gitignore`, remove stray `Path: README.md (replace` from `Makefile`, and ensure ignored local caches/virtualenvs are not accidentally committed.  
Labels: `cleanup`, `p2`  
Priority: P2

Title: Improve customer dashboard dynamic UI  
Body: Replace hard-coded spend progress bars with real summary data and remove or wire placeholder buttons such as statement download/report transaction.  
Labels: `frontend`, `polish`, `p2`  
Priority: P2

## 14. Final Roadmap

### Day 1: Make The Repository Trustworthy From A Fresh Clone

1. Fix `.gitignore` and `Makefile` stray text.
2. Decide artifact strategy:
   - demo artefacts committed or generated;
   - release/LFS fetched;
   - or registry split into demo/local.
3. Repair `model_registry.json`.
4. Update `scripts/validate_registry_paths.py` if latest-only validation is desired.
5. Add `make validate_registry`.
6. Align `.env.example`, `docker-compose.yml`, and `settings.py` env variable names.
7. Update README setup commands so a reviewer can clone and score without hidden local files.

Expected outcome: a reviewer can clone the project, follow README instructions, and not hit missing model artefact errors.

### Day 2: Strengthen The ML Engineering Story

1. Add README ML summary and model performance table.
2. Expand `docs/training.md` with exact train/evaluate/score commands.
3. Add `docs/experiments.md`.
4. Add or update stable model card/data card docs.
5. Add compact threshold summary and selected threshold rationale.
6. Add calibration/error-analysis scripts or at least generated report templates with current known limitations.

Expected outcome: a graduate ML reviewer can understand the problem, data, models, metrics, limitations, and reproducibility path in under 5 minutes.

### Day 3: Improve CI, Tests, And Production Awareness

1. Fix coverage config so `ml/` is included.
2. Add fast ML smoke tests to default CI.
3. Add registry validation to CI.
4. Add prediction logging with model version, schema hash, threshold, row count, percent flagged, and latency.
5. Add missing tests for threshold validation, metrics correctness, artefact loading, and invalid inference inputs.
6. Optionally start refactoring `dashboard/views.py` and `train_fraud_supervised.py` into smaller modules.

Expected outcome: the repository demonstrates not only that ML code exists, but that it is testable, reproducible, observable, and maintained like production-facing software.
