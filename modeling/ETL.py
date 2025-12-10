import pandas as pd
from sklearn.preprocessing import MinMaxScaler


class ETL:
    def __init__(self, path_to_file, is_test: bool):
        self.df = pd.read_csv(path_to_file)
        self.is_test = is_test
        self.columns = self.df.columns

    def transform(self):
        x, y = None, None

        # В датасете в колонке rooms какая-то дрянь лежит, я тупо на 0 заменил. 
        # По хорошему нужно посмотреть в дату и придумать что с ней делать
        self.df.loc[self.df["rooms"]=="+", "rooms"] = 0


        if not self.is_test:
            y = self.df["price"]
            x = self.df.drop(columns=["price"])
        else:
            x = self.df
        
        scaler = MinMaxScaler()

        x = pd.get_dummies(x, columns=["provider", "way"], dtype=int)
        x = x.drop(columns=["metro", "minutes"])

        x_columns = x.columns
        x = pd.DataFrame(scaler.fit_transform(x), columns=x_columns)

        return x, y
    