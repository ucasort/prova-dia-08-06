from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import config


def build_preprocessor():
    # one-hot nas categoricas, padronizacao nas numericas.
    # handle_unknown='ignore' pra nao quebrar se aparecer categoria nova na inferencia
    cat = OneHotEncoder(handle_unknown="ignore")
    num = StandardScaler()
    return ColumnTransformer([
        ("cat", cat, config.CAT_COLS),
        ("num", num, config.NUM_COLS),
    ])


def build_pipeline(model):
    return Pipeline([
        ("pre", build_preprocessor()),
        ("model", model),
    ])
