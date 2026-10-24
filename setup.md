# Setup

## Requirements

- Python 3.9 or newer
- Git
- Docker Desktop (optional, for containers)

## Install and run locally

From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e '.[dev]'
```

Train the models with the public UCI Adult dataset. This downloads the data, writes MLflow runs to `mlruns/`, and saves the selected model to `artifacts/model.joblib`.

```bash
python -m ml_system.train
```

Start the prediction API:

```bash
uvicorn ml_system.app.main:app --reload
```

Open `http://localhost:8000/docs` to try the interactive API documentation.

In a second terminal, start the dashboard:

```bash
source .venv/bin/activate
streamlit run src/ml_system/ui/dashboard.py
```

Open `http://localhost:8501` and use the form to request a prediction from the API.

## MLflow

View experiment runs, parameters, metrics, and saved model artifacts:

```bash
source .venv/bin/activate
mlflow ui --backend-store-uri ./mlruns
```

Open `http://localhost:5000` in a browser.

## Tests and Docker

```bash
source .venv/bin/activate
pytest -q
docker compose up --build
```

Run training before the Docker command so that `artifacts/model.joblib` exists for the API image.
