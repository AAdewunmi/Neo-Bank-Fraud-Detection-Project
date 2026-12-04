# LedgerGuard AI and ML Engineering Review — 2026-12-04

**Target roles:** Graduate/junior AI Engineer and ML Engineer  
**Review basis:** Repository evidence; no employer job description supplied.  
**Related plan:** [`ledgeguard-ml-engineer-improvement.md`](ledgeguard-ml-engineer-improvement.md)

## 1. Executive Summary

LedgerGuard is a Django transaction review application with both supervised and baseline ML paths for transaction categorisation and fraud-risk triage. It demonstrates useful junior-level breadth: CSV validation, feature generation, model training, a registry-backed inference path, analyst review and feedback, tests, and a customer-facing view that hides internal risk scores.

The strongest evidence is the integration of ML into an application workflow, rather than model code alone. The main weakness for both target roles is trust in runtime outputs: inference currently fills missing model inputs with defaults, the meaning of some scores depends on the scoring batch, and categorisation can report confidence `1.0` when the model exposes no probability interface. The previously written ML improvement plan already documents artifact reproducibility, registry hygiene, evaluation context, calibration/error analysis, coverage, dependency consistency, and refactoring. Those recommendations remain applicable and are incorporated by reference here rather than duplicated.

**Assessment:** credible foundations for a graduate portfolio, with stronger current evidence for ML integration and application engineering than for production-grade AI behavior or reproducible ML operations. Resolve inference contracts and score semantics before presenting scores as comparable or trustworthy. This is an engineering portfolio project, not evidence of a deployed banking fraud control.

## 2. Project Context and Review Scope

The README describes LedgerGuard as a neo-bank transaction categorisation and fraud-risk triage system. CSV uploads are validated and scored in an Ops dashboard; analysts can filter, edit categories, and export feedback. A customer dashboard shows limited transaction information and accepts customer flags. The codebase includes Django apps, ML training and inference modules, a model registry, Docker/Render configuration, documentation, and tests.

**Evidence reviewed:** `README.md`, `docs/training.md`, `docs/data_contract.md`, `docs/risk_memo.md`, `docs/model_cards/fraud_latest.md`, the existing ML improvement plan, `ml/`, `dashboard/`, `customer_site/`, `neobank_site/settings.py`, CI/configuration files, and the registry. No `AGENTS.md` instructions were found. Large/local datasets and ignored model artefacts were not inspected or assumed to be available.

**Checks run:**

- `PYTHONDONTWRITEBYTECODE=1 pytest -q -p no:cacheprovider` — collection stopped with two `ModuleNotFoundError: No module named 'sentence_transformers'` errors from embedding test imports.
- `PYTHONDONTWRITEBYTECODE=1 pytest -q -p no:cacheprovider --ignore-glob='tests/test_*embeddings*.py' -m 'not ml and not slow'` — multiple Django database setup errors because the local Postgres connection to `127.0.0.1:5432` was unavailable/denied in this environment; therefore this was not a clean suite run.
- `PYTHONDONTWRITEBYTECODE=1 pytest -q -p no:cacheprovider tests/test_split_utils.py tests/test_schema_validation.py` — **5 passed**.
- `python3 scripts/validate_registry_paths.py` — failed: missing paths for artefact, model card, and feature state of `fraud_xgb_20260106175507`.
- `flake8 .` — not run; `flake8` is not installed in the current environment (`command not found`).

These local check results describe this execution environment; they do not establish the outcome of the GitHub Actions workflow.

## 3. Current Strengths

- `dashboard/services.py` separates CSV ingestion and scoring orchestration from views, enforces required columns and a row limit, and adapts PaySim-shaped input.
- `ml/fraud_features.py` defines an explicit ordered feature schema, with separate train and inference functions; `tests/test_feature_parity.py` and `tests/test_split_utils.py` protect parts of that contract.
- `ml/training/splits.py` supports time and group splits and records split metadata. The supervised fraud trainer records PR-AUC, threshold tables, and label provenance.
- `ml/inference/scorer.py` provides a shared category/fraud scoring contract and caches loaded artefacts and encoders. Embedding scoring has a row cap and clearer encoder failure messages.
- `dashboard/views.py` preserves predicted category separately from analyst/rule edits, and `customer_site/` intentionally hides fraud scores from the customer surface.
- Docs already disclose synthetic labels, PaySim limitations, lack of calibration, and analyst-support-only intent (`docs/model_cards/fraud_latest.md`, `docs/risk_memo.md`). Preserve these limitations and the customer privacy boundary.

## 4. Readiness Assessment

| Area | Status | Evidence |
| --- | --- | --- |
| Product framing and user workflow | Demonstrated | README describes Ops review and customer surfaces; workflow is reflected in `dashboard/views.py` and `customer_site/`. |
| Application architecture | Partially demonstrated | Django apps and ML modules are separated, but `dashboard/views.py` is about 1,045 lines and mixes upload, persistence, filtering, feedback, and performance rendering. |
| Data validation and preprocessing | Partially demonstrated | `dashboard/services.py` validates required columns and text/customer fields; timestamp handling and runtime scorer assumptions are not consistently enforced end to end. |
| Training and evaluation | Partially demonstrated | Training scripts support multiple datasets/splits and metrics. Reproducibility and interpretation limitations are detailed in the existing improvement plan. |
| Inference integration | Demonstrated | Registry-backed model loading, category confidence, fraud scoring, thresholds, and dashboard integration exist in `ml/inference/scorer.py`. |
| Inference contract and score semantics | Missing | Missing engineered inputs are defaulted; threshold validity is not enforced in `Scorer.score`; some fallback confidence and risk transformations can mislead (see Section 5). |
| ML testing | Partially demonstrated | Many focused test files exist; local broad runs were blocked by missing embeddings dependency and unavailable Postgres. CI runs the database-backed suite with Postgres. |
| AI Engineer lifecycle (evaluation, monitoring, privacy) | Partially demonstrated | Model limitations and customer privacy boundary are documented; no demonstrated production monitoring or calibrated confidence contract. |
| Security/configuration/release readiness | Partially demonstrated | Environment-based Django settings, staff-gated Ops routes, and deployment files exist. The existing improvement plan records variable-name drift and deployment artifact assumptions. |
| External AI service / LLM integration | Not applicable | The inspected product uses locally loaded ML models; no hosted generative AI service is part of the described workflow. |

## 5. Highest-Impact Improvements

### P0 — Make the inference input and threshold contract explicit

- **Evidence:** `ml/inference/scorer.py:210-265` fills absent `timestamp`, `amount`, and `customer_id` with defaults for engineered fraud models; `score()` compares against `float(threshold)` at line 301 without checking finite/range constraints. The dashboard ingestion path validates some fields, but callers such as the CSV scorer can reach the shared scorer independently.
- **Why it matters:** Silent defaults can produce plausible-looking outputs for incomplete inputs, and invalid thresholds can silently create nonsensical flagging behavior. AI/ML systems should fail clearly when required evidence is missing.
- **Change:** Define required columns, accepted types, null handling, and threshold range in one inference contract. Validate at the shared scorer boundary; retain only defaults explicitly allowed by the contract and surface clear errors for the rest.
- **Verify:** Add proposed tests in `tests/test_inference_validation.py` for missing required fields, invalid/non-finite thresholds, empty batches, and consistent validation through dashboard and CLI entry points.
- **Effort:** Medium.

### P1 — Make risk and category confidence values honest and comparable

- **Evidence:** `ml/inference/scorer.py:47-53` and `99-106` assign confidence `1.0` if a categoriser does not expose `predict_proba`. For non-engineered fraud models, lines 282-290 can min-max scale raw scores using the current batch when registry scaler bounds are absent. The fraud model card explicitly says calibration has not been applied.
- **Why it matters:** A hard fallback value of 1.0 reads as certainty, and a batch-relative risk score can change when unrelated rows are added or removed. Neither should be presented as a probability or stable risk level without a documented guarantee.
- **Change:** Represent unavailable confidence as unavailable (or use a documented model-specific alternative). Require fixed, versioned risk mapping parameters for a model, mark uncalibrated outputs as scores, and document comparability limits in the Ops UI and exported fields.
- **Verify:** Proposed tests in `tests/test_prediction_contract.py` should check confidence availability and that the same row's score is invariant when scored alone and alongside unrelated rows. Add a regression fixture for the risk mapping.
- **Effort:** Medium.

### P1 — Specify and test feature-state fallback behavior

- **Evidence:** `ml/inference/scorer.py:253-260` catches any exception loading a fraud feature state file, prints a diagnostic, and continues with `state_df=None`. `ml/fraud_features.py:36-59` then computes fallback customer aggregates from the current batch.
- **Why it matters:** A missing or malformed state file changes feature meaning without an explicit user-visible signal. Batch-derived aggregates may not match training or intended historical customer state, affecting review consistency.
- **Change:** Choose an explicit policy per model version: fail with a safe actionable error, or use a documented cold-start fallback and return a diagnostic identifying the fallback and affected row count. Avoid catching every exception without distinguishing file absence from malformed state.
- **Verify:** Add proposed tests in `tests/test_feature_state_fallback.py` for missing, malformed, partial, and valid state; assert the returned diagnostics and resulting features follow the declared policy.
- **Effort:** Medium.

### P1 — Keep the full verification path runnable from a clean environment

- **Evidence:** `pytest.ini` excludes `ml`/`slow` by default, while embedding test modules import `sentence_transformers` during collection. CI installs base+dev for its standard job, and the embedding tests are ignored there. In this environment the plain pytest collection failed on that missing dependency; DB-backed tests could not connect to local Postgres. The CI workflow provisions Postgres (`.github/workflows/ci.yml:25-37`); README documents Postgres as a local development prerequisite, but its test section gives only a general `pytest -q` command.
- **Why it matters:** A reviewer needs a predictable command that distinguishes fast unit checks from integration tests requiring optional ML packages or a database.
- **Change:** Align pytest collection/markers with optional dependency boundaries, and document the supported fast local command plus the database-backed and optional ML commands. This is a narrow runnability clarification; the existing plan's coverage and CI improvements remain the broader work item.
- **Verify:** Run the documented fast suite in a clean base+dev environment, then the full DB-backed suite with the CI Postgres service, and the ML suite with the declared ML extras.
- **Effort:** Small.

### P1 — Close the production settings safety gap

- **Evidence:** `neobank_site/settings.py:29-36` defaults to `DJANGO_DEBUG=1` and a development secret if env vars are absent. Later lines 220-231 also accept `DEBUG` and `ALLOWED_HOSTS`. Compose and `.env.example` use those alternate names. The existing improvement plan already identifies this naming drift.
- **Why it matters:** The current defaults are convenient locally but can conceal an unsafe deployment configuration if a deployment omits the intended variables.
- **Change:** Keep local defaults in the development/test settings only; in production mode require an explicit secret and debug/host configuration, fail startup when required values are missing, and apply Django's production security settings deliberately. Coordinate variable names with the existing plan rather than creating another parallel config scheme.
- **Verify:** Add settings tests for missing production secret, `DEBUG=False`, host parsing, secure cookies/HTTPS behavior, and compatibility with the documented deployment environment.
- **Effort:** Medium.

**Existing improvement-plan items retained by reference:** clean-clone model artifact strategy and broken registry entry (P0); reviewer-facing metrics and dataset context; calibration/error analysis; structured scoring logs; coverage/CI; requirements and Docker cleanup; and large-module refactors. See `docs/ledgeguard-ml-engineer-improvement.md` Sections 5, 7–11, and 14. They are not restated as new findings here.

## 6. AI/ML Lifecycle Review

- **Data and labels:** The project supports toy sample data, synthetic amount-derived labels, and offline PaySim labels. The repo already marks synthetic runs separately and explains the limits in its model card. Keep synthetic results confined to engineering validation and present PaySim as an offline benchmark, not live-bank evidence.
- **Features:** Ordered fraud features and train/inference helpers are a good foundation. `compute_train_features()` computes per-customer statistics over its supplied frame (`ml/fraud_features.py:23-33`); document the evaluation boundary and prevent held-out/future information from entering the feature state used for a claimed future prediction.
- **Training and evaluation:** Time/group split support, PR-AUC, and threshold tables are appropriate for an imbalanced task. Existing documentation already calls out the missing error analysis and calibration evidence; prioritize those before making operational performance claims.
- **Inference and deployment:** Models are registry loaded, but the shared scorer should own strict validation and stable semantics. The artifact availability problem and the registry validator failure are already captured in the background improvement plan and reproduced in this review.
- **Explainability and uncertainty:** No per-transaction explanation contract is demonstrated. Do not add speculative explanations; if feature importances or review reasons are exposed, tie them to the exact model version and label them as descriptive evidence rather than causal explanations. Treat fraud scores as uncalibrated ranking/triage scores until calibration is measured.
- **Privacy and responsible use:** The customer surface hides raw fraud scores, and the model card limits intended use to analyst support. Preserve these controls; avoid logging full transaction descriptions or using scores for automatic account/customer enforcement.

## 7. Testing and Verification

**Existing tests worth preserving:** `tests/test_schema_validation.py`, `tests/test_feature_parity.py`, `tests/test_split_utils.py`, `tests/test_inference_contract.py`, `tests/test_threshold_monotonicity.py`, `tests/test_registry_utils.py`, `tests/test_dashboard_error_states.py`, and `tests/test_customer_transactions.py` cover useful data, model contract, and workflow behavior.

**Recommended additions (proposed paths):**

- `tests/test_inference_validation.py` — shared scorer rejects missing required fields, bad dtypes, and thresholds outside finite `[0, 1]`.
- `tests/test_prediction_contract.py` — output row count/types, confidence semantics, stable score mapping, and no dependence on unrelated batch rows.
- `tests/test_feature_state_fallback.py` — state-store failure modes and observable fallback behavior.
- `tests/test_settings_production.py` — production config fails safely and security settings match the deployment contract.
- Add one documented fast-suite command that excludes truly optional tests at collection time, plus a separate CI-backed Postgres integration command.

These are recommendations, not checks claimed as completed. The checks actually run and their outcomes are listed in Section 2.

## 8. Portfolio and Recruiter Presentation

The repository already has a README workflow, several screenshots, model cards, training notes, and a separate detailed ML improvement plan. Avoid adding a second set of overlapping overview documents. Once the inference contract and evidence are corrected, update the existing README/model card to state score semantics and make the local verification commands match the supported dependency/database setup. Keep claims tied to measured datasets and label sources; the prior improvement plan already lists the broader reviewer summary and reproducibility work.

## 9. Recommended Roadmap (7 Days)

1. **Day 1:** Agree the inference schema and threshold contract; add shared validation with focused tests. (P0)
2. **Day 2:** Define confidence and fraud-score semantics; make scoring stable across batches and label uncalibrated values correctly. (P1)
3. **Day 3:** Define feature-state availability and cold-start behavior; add regression tests and visible diagnostics. (P1)
4. **Day 4:** Tighten production settings so required secrets/debug/hosts cannot silently use development defaults; test the deployment config contract. (P1)
5. **Day 5:** Align pytest collection and document base, database-backed, and optional ML test commands; verify with the CI service configuration. (P1)
6. **Days 6–7:** Continue the existing improvement plan's dependent work: artifact/registry reproducibility, truthful performance context, evaluation evidence, and then recruiter-facing README updates. Avoid parallel duplicate docs and issue work.

## 10. Draft GitHub Issues

This consolidated list includes every distinct suggestion in Section 13 of `docs/ledgeguard-ml-engineer-improvement.md` plus additional findings from this review. Overlapping scopes have been merged, and the shared inference contract has been split into focused issues. These are drafts only; none have been created in GitHub.

### Issue 1 — Make model artifacts reproducible from a clean clone

- **Title:** Fix model registry and artifact reproducibility
- **Body:** `model_registry.json` references local model artifacts and PaySim files that are unavailable in a fresh clone. Choose a demo artifact strategy, repair or remove broken registry entries, and ensure a clean clone can train or fetch models before scoring.
- **Labels:** `ml`, `reproducibility`, `p0`
- **Priority:** P0

### Issue 2 — Validate required inputs in the shared scorer

- **Title:** Validate required inputs in the shared scorer
- **Body:** Define required columns and accepted values for each selected model and enforce them in the shared scorer used by dashboard and CLI paths. Remove silent defaults for model-required fields. Add tests for missing columns, invalid values, and malformed input.
- **Labels:** `ml`, `inference`, `validation`
- **Priority:** P0

### Issue 3 — Validate fraud thresholds

- **Title:** Reject invalid fraud thresholds
- **Body:** Validate that fraud thresholds are finite numbers in `[0, 1]` at the shared scorer boundary. Return a clear error for NaN, infinity, and out-of-range values. Add boundary and invalid-value tests for the dashboard and CLI scoring paths.
- **Labels:** `ml`, `inference`, `validation`
- **Priority:** P0

### Issue 4 — Make supported inference fallbacks explicit

- **Title:** Make supported inference fallbacks explicit
- **Body:** Define which inference fields may use defaults. For each supported fallback, return diagnostics that identify the fallback and affected rows; otherwise fail with a clear error. Test each supported fallback and confirm model-required inputs are not silently replaced.
- **Labels:** `ml`, `inference`, `reliability`
- **Priority:** P1

### Issue 5 — Add registry validation to CI

- **Title:** Add registry validation to CI
- **Body:** After the artifact strategy is fixed, run `python3 scripts/validate_registry_paths.py` in CI. Decide whether all historical entries or only deployable/latest entries must resolve; add a `--latest-only` mode if appropriate.
- **Labels:** `ci`, `mlops`, `p0`
- **Priority:** P0

### Issue 6 — Improve the existing README ML summary

- **Title:** Improve README ML engineering summary
- **Body:** Update the existing README with the problem framing, input/output schema, model and dataset results, training/evaluation/scoring commands, inference flow, and known limitations. Clearly separate synthetic, PaySim, and toy sample results, and describe fraud outputs as uncalibrated scores unless calibration supports probability language. Keep this in the README rather than adding a duplicate overview document.
- **Labels:** `docs`, `recruiter-facing`, `p0`
- **Priority:** P0

### Issue 7 — Align dependencies and Docker installation

- **Title:** Align dependency files and Docker install strategy
- **Body:** Resolve version drift across `requirements.txt`, `requirements/base.txt`, `requirements/ml.txt`, and `requirements/dev.txt`. Decide whether root requirements represent runtime or all dependencies, then update the Dockerfile so optional ML dependencies are installed only when intended.
- **Labels:** `dependencies`, `docker`, `p0`
- **Priority:** P0

### Issue 8 — Standardize Django settings and production security

- **Title:** Standardize Django environment variables and production security
- **Body:** Align settings variable names across `neobank_site/settings.py`, `.env.example`, Compose, and deployment configuration. Keep development defaults in development/test configuration; require production secret, debug, and host settings, and configure secure cookies, HTTPS/SSL, CSRF trusted origins, and HSTS deliberately. Add settings tests for missing and valid production configuration.
- **Labels:** `config`, `security`, `deployment`, `p0`
- **Priority:** P0

### Issue 9 — Measure ML coverage and run fast ML checks in PR CI

- **Title:** Include ML coverage and fast ML checks in PR CI
- **Body:** Fix `pyproject.toml` coverage configuration so `ml/` is measured. Add fast ML contract/smoke checks to pull request CI without external downloads, keep heavy embedding tests opt-in, and align pytest collection/markers so missing optional packages do not break ordinary test collection. Document separate fast, database-backed, and optional ML test commands.
- **Labels:** `testing`, `ci`, `ml`, `p0`
- **Priority:** P0

### Issue 10 — Add an experiment summary

- **Title:** Add experiment summary report
- **Body:** Create proposed `docs/experiments.md` with model versions, datasets, splits, metrics, selection rationale, and limitations. Clearly distinguish synthetic, PaySim, and toy sample results.
- **Labels:** `docs`, `evaluation`, `p1`
- **Priority:** P1

### Issue 11 — Report fraud calibration and threshold rationale

- **Title:** Add fraud calibration and threshold report
- **Body:** Report Brier score, a calibration curve, threshold table summary, and the selected operating threshold with rationale. State whether the fraud output is calibrated probability or an uncalibrated ranking/triage score.
- **Labels:** `ml`, `evaluation`, `responsible-ml`, `p1`
- **Priority:** P1

### Issue 12 — Add fraud error analysis

- **Title:** Add fraud error analysis report
- **Body:** Generate an evaluation report for false positives and false negatives, including breakdowns by amount bucket, hour, customer-history availability, and merchant/category proxy. State dataset and label limitations alongside the results.
- **Labels:** `ml`, `evaluation`, `responsible-ml`, `p1`
- **Priority:** P1

### Issue 13 — Add stable data and model cards

- **Title:** Add stable data and model card documentation
- **Body:** Create proposed reviewer-facing `docs/data_card.md` and stable model card documentation that describes data provenance, label source, metrics, limitations, intended use, and monitoring. Link to generated per-run cards where useful rather than treating ignored artifacts as the only documentation.
- **Labels:** `docs`, `responsible-ml`, `p1`
- **Priority:** P1

### Issue 14 — Add structured prediction logging

- **Title:** Add structured prediction logging
- **Body:** Replace scorer/dashboard `print` diagnostics with structured logs. Include model version, schema hash, threshold, row count, percent flagged, fallback status, and scoring latency. Do not log full customer transaction descriptions by default.
- **Labels:** `observability`, `mlops`, `p1`
- **Priority:** P1

### Issue 15 — Refactor dashboard view responsibilities

- **Title:** Refactor dashboard view responsibilities
- **Body:** Split the large `dashboard/views.py` into focused modules for upload/scoring orchestration, filters, feedback edits, row identity, and performance summaries. Preserve current behavior and tests.
- **Labels:** `maintainability`, `django`, `p1`
- **Priority:** P1

### Issue 16 — Consolidate inference predictor adapters

- **Title:** Consolidate inference predictor adapters
- **Body:** Move duplicated predictor adapter behavior from `ml/inference/scorer.py` into `ml/inference/predictors.py` and update tests to use one predictor contract.
- **Labels:** `ml`, `maintainability`, `p1`
- **Priority:** P1

### Issue 17 — Add config-driven training profiles

- **Title:** Add config-driven training profiles
- **Body:** Add proposed configuration files for canonical categorisation and fraud training runs. Record dataset, label mode, split, seed, model parameters, threshold policy, and output paths.
- **Labels:** `mlops`, `reproducibility`, `p1`
- **Priority:** P1

### Issue 18 — Make fraud risk and category confidence semantics stable

- **Title:** Make model confidence and fraud risk semantics stable
- **Body:** Do not report confidence `1.0` when a categoriser has no probability output. Define a fixed, model-version risk mapping that does not depend on other rows in the scoring batch. Mark uncalibrated outputs as scores and add tests for confidence availability and row-level score invariance.
- **Labels:** `ml`, `inference`, `evaluation`, `p1`
- **Priority:** P1

### Issue 19 — Specify fraud feature-state fallback behavior

- **Title:** Specify fraud feature-state fallback behavior
- **Body:** Decide whether missing or malformed customer feature state should fail scoring or use a documented cold-start fallback. Return a clear diagnostic when fallback is used and test missing, malformed, partial, and valid state stores.
- **Labels:** `ml`, `features`, `reliability`, `p1`
- **Priority:** P1

### Issue 20 — Clean repository hygiene issues

- **Title:** Clean repository hygiene issues
- **Body:** Remove pasted Markdown wrapper text from `.gitignore`, remove the stray `Path: README.md (replace` line from the Makefile, and check that ignored local caches and virtual environments are not accidentally committed.
- **Labels:** `cleanup`, `p2`
- **Priority:** P2

### Issue 21 — Improve customer dashboard dynamic UI

- **Title:** Improve customer dashboard dynamic UI
- **Body:** Replace hard-coded spend progress bars with real summary data and remove or wire placeholder controls such as statement download and report transaction.
- **Labels:** `frontend`, `polish`, `p2`
- **Priority:** P2
