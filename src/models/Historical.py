import numpy as np
import pandas as pd


class Historical_Benchmark:
    def __init__(self, n_samples=1000):
        self.n_samples = n_samples
        self.y_train = None
        self.train_index = None

    def fit(self, X_train, y_train):
        self.y_train = y_train.values
        self.train_index = y_train.index
        return self

    def predict(self, X_test):
        n_samples = self.n_samples
        test_index = X_test.index
        
        all_scenarios = []
        train_hours = self.train_index.hour

        for ts in test_index:
            h = ts.hour
            candidates = np.where(train_hours == h)[0]
            draw = np.random.choice(candidates, size=n_samples, replace=True)
            all_scenarios.append(self.y_train[draw])  

        return np.concatenate(all_scenarios, axis=1)