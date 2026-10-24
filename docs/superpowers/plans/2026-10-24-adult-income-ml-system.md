# Adult Income ML System Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a reproducible UCI Adult income classifier with MLflow tracking and a deployable prediction API.

**Architecture:** The data module owns the UCI schema and cleaning. The training module owns model comparison, MLflow logging, and artifact persistence. The FastAPI adapter owns request validation and model serving; Streamlit is a thin client.

**Tech Stack:** Python, pandas, scikit-learn, MLflow, FastAPI, Streamlit, Docker, pytest.

**Spec:** `docs/superpowers/specs/2026-10-24-adult-income-ml-system-design.md`

## Global Constraints

- Download data only during explicit training.
- Never commit raw data, model artifacts, or MLflow run data.
- The API must return a class prediction and probability.

## Review Focus

- Missing categorical input must produce a clear client error.
- Unseen valid categories must not crash prediction.
- The persisted artifact must include preprocessing as well as the estimator.
- Training must not silently map unexpected income labels.
- API startup without an artifact must produce a useful error.

### Task 1: Data contract and training pipeline

**Files:** `src/ml_system/data.py`, `src/ml_system/train.py`, `tests/test_data.py`

- [ ] Write a failing test for target normalization and schema validation.
- [ ] Implement UCI parsing, model construction, and MLflow-logged comparison.
- [ ] Run unit tests and a training smoke test.

### Task 2: Prediction API and interface

**Files:** `src/ml_system/app/main.py`, `src/ml_system/ui/dashboard.py`, `tests/test_api.py`

- [ ] Write failing API tests for health and prediction behavior.
- [ ] Implement artifact-backed service and validation.
- [ ] Run API tests.

### Task 3: Packaging and delivery

**Files:** `README.md`, `Dockerfile`, `docker-compose.yml`, `.github/workflows/ci.yml`

- [ ] Add reproducible dependency, container, and CI configuration.
- [ ] Run full tests and compile checks.
