# Training output

## Data source

The completed training run used the real [UCI Adult Income dataset](https://archive.ics.uci.edu/dataset/2/adult), downloaded from UCI at training time. Raw data is not committed to this repository.

## Experiment results

The workflow used an 80/20 stratified train/test split with `random_state=42` and compared two classifiers. Metrics were stored in the local MLflow tracking directory.

| Model | Accuracy | F1 score | ROC-AUC |
| --- | ---: | ---: | ---: |
| Logistic regression | 0.8554 | 0.6718 | 0.9082 |
| Random forest | 0.8693 | 0.7036 | 0.9198 |

The random forest achieved the highest F1 score and was selected as the deployed model. The saved pipeline includes the imputation, scaling, one-hot encoding, and classifier steps, so prediction inputs receive the same transformations as training data.

## API smoke test

The trained artifact was loaded through the FastAPI `/predict` endpoint. For the example request in the README, the API returned HTTP 200 and a probability of `0.0604` for income above $50K.

## Test result

The automated suite completed successfully:

```text
4 passed
```
