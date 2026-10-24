# About the project

This project is an end-to-end machine-learning application for predicting whether a census record has an annual income above $50K. It uses the public UCI Adult Income dataset and is designed as a practical MLOps portfolio project rather than a notebook-only model.

The training workflow downloads and cleans the source data, splits it into training and test sets, and compares logistic regression with a random-forest classifier. Both runs are recorded in MLflow with metrics, model names, training-row counts, and model artifacts. The model with the best F1 score is saved as one pipeline that contains both preprocessing and the classifier.

The serving layer is built with FastAPI. It validates user input, loads the saved model artifact, and returns a class decision plus the predicted probability. A Streamlit dashboard provides a simple way to try the endpoint without writing requests by hand. Docker configuration and GitHub Actions CI make the project easier to run and verify in a clean environment.

The project excludes sex and race from its model features. It remains an educational demonstration only: income prediction can reflect historical bias, so it must not be used to make hiring, lending, eligibility, or other high-impact decisions.
