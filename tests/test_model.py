import pytest
import pandas as pd
import numpy as np

from modeling.regression import Model
from modeling.ETL import ETL


def test_training():
    model = Model()
    etl = ETL("rentdata/train.csv", False)
    x, y = etl.transform()
    rmse = model.training(x, y)
    assert rmse >= 0


def test_predict():
    model = Model()
    etl = ETL("rentdata/train.csv", False)
    x, y = etl.transform()
    rmse = model.training(x, y)

    etl = ETL("rentdata/test.csv", True)
    x, _ = etl.transform()
    x_pred = model.get_prediction(x)
    sample_shape = pd.read_csv("rentdata/sample_submission.csv").shape[0]

    assert x_pred.shape[0] == sample_shape
