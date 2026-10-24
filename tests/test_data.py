import pandas as pd
import pytest

from ml_system.data import ADULT_COLUMNS, clean_adult_data


def test_clean_adult_data_normalizes_target_and_whitespace():
    frame = pd.DataFrame(
        [[39, " State-gov", 77516, " Bachelors", 13, " Never-married", " Adm-clerical", " Not-in-family", " White", " Male", 2174, 0, 40, " United-States", " <=50K."]],
        columns=ADULT_COLUMNS,
    )

    cleaned = clean_adult_data(frame)

    assert cleaned.loc[0, "workclass"] == "State-gov"
    assert cleaned.loc[0, "income"] == 0


def test_clean_adult_data_rejects_unknown_target():
    frame = pd.DataFrame([[39] * len(ADULT_COLUMNS)], columns=ADULT_COLUMNS)
    frame["income"] = "maybe"

    with pytest.raises(ValueError, match="Unexpected income labels"):
        clean_adult_data(frame)
