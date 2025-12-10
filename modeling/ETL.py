import pandas as pd
from sklearn.preprocessing import MinMaxScaler

class ETL:
    def __init__(self, path_to_file, is_test: bool):
        self.df = pd.read_csv(path_to_file)
        self.is_test = is_test
        self.columns = self.df.columns

    def trainsform(self):
        x, y = None, None

        # В датасете в колонке rooms какая-то дрянь лежит, я её тупо выкинул. 
        # По хорошему нужно посмотреть в дату и придумать что с ней делать
        df = self.df[self.df["rooms"]!="+"]

        if not self.is_test:
            x = df.iloc[:, 1:]
            y = df.iloc[:, 0]
        else:
            x = df
        
        scaler = MinMaxScaler()

        x = pd.get_dummies(x, columns=["provider", "way"], dtype=int)
        x = x.drop(columns=["metro", "minutes"])

        x_columns = x.columns
        x = pd.DataFrame(scaler.fit_transform(x), columns=x_columns)

        return x, y
    