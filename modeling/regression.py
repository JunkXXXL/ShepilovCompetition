import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import root_mean_squared_error


class Model:
    def __init__(self, test_size=0.3, max_iter=1000):
        self.test_size = test_size
        self.random_state=69
        self.model = LogisticRegression(random_state=self.random_state, max_iter=max_iter)

    def training(self, X, y) -> float:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=self.test_size, random_state=self.random_state)

        self.model.fit(X_train, y_train)
        
        y_pred = self.model.predict(X_test)
        
        rmse = root_mean_squared_error(y_test, y_pred)
        
        return rmse
    
    def get_prediction(self, X):
        result = self.model.predict(X)
        return result
    