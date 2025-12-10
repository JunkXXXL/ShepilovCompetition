import pandas as pd

from modeling.regression import Model
from modeling.ETL import ETL

def main():
    model = Model()
    etl = ETL("rentdata/train.csv", False)
    x, y = etl.transform()
    rmse = model.training(x, y)

    etl_test = ETL("rentdata/test.csv", True)
    new_x, _ = etl_test.transform()
    pred = model.get_prediction(new_x)

    sample_sub = pd.read_csv("rentdata/sample_submission.csv")
    answer = pd.DataFrame({"ID": sample_sub['Unnamed: 0'],
                    "price": pred})
    
    answer.to_csv("rentdata/submission.csv", index=False)


if __name__ == "__main__":
    main()
