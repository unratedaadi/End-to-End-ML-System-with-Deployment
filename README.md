# End-to-End ML System with Deployment

A portfolio-ready machine-learning system that predicts whether annual income exceeds $50K using the [UCI Adult dataset](https://archive.ics.uci.edu/dataset/2/adult). It compares models, records the results in MLflow, persists the best pipeline, and serves predictions through FastAPI.

> Educational demonstration only. Income prediction can encode historical bias and must not be used for hiring, lending, eligibility, or other high-impact decisions.

## What it demonstrates

- Real-data ingestion and validation from UCI
- Feature preprocessing and two-model comparison
- MLflow metrics, parameters, and saved model artifacts
- A serialized production inference pipeline
- FastAPI request validation and `/health` / `/predict` endpoints
- Streamlit user interface, Docker packaging, and GitHub Actions CI

## Quick start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e '.[dev]'
python -m ml_system.train
uvicorn ml_system.app.main:app --reload
```

In another terminal:

```bash
streamlit run src/ml_system/ui/dashboard.py
mlflow ui --backend-store-uri ./mlruns
```

The API documentation is available at `http://localhost:8000/docs`, the dashboard at `http://localhost:8501`, and MLflow at `http://localhost:5000`.

## Example request

```bash
curl -X POST http://localhost:8000/predict \
  -H 'content-type: application/json' \
  -d '{"age":39,"workclass":"State-gov","education":"Bachelors","education_num":13,"marital_status":"Never-married","occupation":"Adm-clerical","relationship":"Not-in-family","capital_gain":2174,"capital_loss":0,"hours_per_week":40,"native_country":"United-States"}'
```

## Docker

Train once before building the image, then run:

```bash
docker compose up --build
```

## Resume description

Built and deployed an end-to-end ML classification system using the UCI Adult dataset. Implemented reproducible data processing, scikit-learn model comparison, MLflow experiment tracking, FastAPI inference endpoints, a Streamlit interface, Docker packaging, and automated CI tests.
