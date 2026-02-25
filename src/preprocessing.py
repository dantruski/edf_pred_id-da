import numpy as np
import pandas as pd

DEFAULT_X_COLS = [
    'da', 'load_error', 'solar_error', 'wind_error',
    'spread_Q1_lag1h', 'spread_Q2_lag1h', 'spread_Q3_lag1h', 'spread_Q4_lag1h',
    'sin(t)', 'cos(t)'
]


def add_time_features(df):
    df = df.copy()
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    df = df.set_index('timestamp')
    df = df[~df.index.duplicated(keep='first')].sort_index()

    full_range = pd.date_range(start=df.index.min(), end=df.index.max(), freq='15min')
    df = df.reindex(full_range).ffill()

    hours = df.index.hour + df.index.minute / 60
    df['sin(t)'] = np.sin(2 * np.pi * hours / 24)
    df['cos(t)'] = np.cos(2 * np.pi * hours / 24)
    return df


def build_targets(df):
    y_4d = df.pivot_table(
        index=df.index.floor('h'),
        columns=df.index.minute,
        values='spread'
    ).dropna()
    y_4d.columns = ['Q1', 'Q2', 'Q3', 'Q4']
    return y_4d


def build_features(df, y_4d, x_cols=None):
    if x_cols is None:
        x_cols = DEFAULT_X_COLS
    X = df.loc[y_4d.index, x_cols]
    return X


def train_test_split_time(X, y, n_test=72):
    X_train, X_test = X.iloc[:-n_test], X.iloc[-n_test:]
    y_train, y_test = y.iloc[:-n_test], y.iloc[-n_test:]
    return X_train, X_test, y_train, y_test


def preprocess_df(df_final, x_cols=None, n_test=72):
    df = add_time_features(df_final)
    y_4d = build_targets(df)
    X = build_features(df, y_4d, x_cols=x_cols)
    X_train, X_test, y_train, y_test = train_test_split_time(X, y_4d, n_test=n_test)
    return X_train, X_test, y_train, y_test
