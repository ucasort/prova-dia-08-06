import pandas as pd
from . import config


def load_raw(path=None):
    path = path or config.DATA_PATH
    return pd.read_csv(path, sep=config.SEP)


def clean(df):
    # tira o ID e arruma os espacos extras das colunas de texto
    df = df.drop(columns=[c for c in config.DROP_COLS if c in df.columns])
    for col in config.CAT_COLS:
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip()
    return df


def split_xy(df):
    y = df[config.TARGET]
    X = df.drop(columns=[config.TARGET])
    return X, y


def load_dataset(path=None):
    df = clean(load_raw(path))
    return split_xy(df)
