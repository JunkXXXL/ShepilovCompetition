import pytest
import pandas as pd
import numpy as np

from modeling.ETL import ETL

@pytest.mark.parametrize(["path", "is_test"], [["rentdata/train.csv", False],
                                                 ["rentdata/test.csv", True]])
def test_load(path, is_test):
    df = pd.read_csv(path)
    etl = ETL(path, is_test)
    x, y = etl.trainsform()

    # проверка что все значения в столбцах числовые
    numeric_cols_by_dtype = len(x.select_dtypes(include=np.number).columns)
    x_columns = len(x.columns)
    assert numeric_cols_by_dtype == x_columns

    if not is_test:
        # проверка y
        assert (df.iloc[:, 0] - y).sum() == 0.0
