# Adult Income ML System Design

## Intent

Create a portfolio-ready, end-to-end classification system that predicts whether an individual's annual income exceeds $50K using the public UCI Adult dataset. It demonstrates reproducible training, MLflow tracking, a deployable API, and a simple interactive interface.

## Goals

- Download and validate the source data at training time; do not commit personal or raw data.
- Compare a logistic-regression baseline with a random forest, log each run to MLflow, and persist the best model.
- Expose the persisted model through a validated FastAPI prediction endpoint.
- Provide a Streamlit interface and Docker packaging.
- Include focused tests and CI.

## Non-goals

- This is a learning/portfolio model, not a decision system for lending, hiring, or eligibility.
- It does not use sensitive attributes in the demo UI.

## Approaches

1. Notebook-only analysis: fastest to demonstrate, but not deployable or reproducible enough.
2. API-only model service: deployable but less accessible to reviewers.
3. **Selected:** packaged Python application with an API and Streamlit client. It preserves a simple path from data to deployment while showing practical MLOps concepts.

## Architecture

`train.py` downloads the UCI source, builds a scikit-learn preprocessing/model pipeline, logs comparison runs and artifacts to local MLflow, and stores the winning pipeline under `artifacts/model.joblib`. `app/main.py` loads that artifact once and validates `/predict` JSON requests. `ui/dashboard.py` calls the same in-process predictor for an easy local demo. Docker runs the API; the UI is a separately runnable local service.

## Constraints

- Python 3.9+.
- Real source data: UCI Adult dataset, retrieved from its official UCI URL.
- The feature schema and model artifact must be the sole source of prediction-time interpretation.
- Tests must not download data or require a trained artifact.
