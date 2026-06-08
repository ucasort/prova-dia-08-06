from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
DATA_PATH = BASE / "data" / "default_of_credit_card_clients.csv"
MODEL_PATH = BASE / "models" / "best_model.joblib"
METRICS_PATH = BASE / "models" / "metrics.json"

SEP = ";"
TARGET = "default payment next month"

# ID e so um contador sequencial, nao ajuda a prever nada
DROP_COLS = ["ID"]

CAT_COLS = ["SEX", "EDUCATION", "MARRIAGE"]
NUM_COLS = [
    "LIMIT_BAL", "AGE",
    "PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6",
    "BILL_AMT1", "BILL_AMT2", "BILL_AMT3", "BILL_AMT4", "BILL_AMT5", "BILL_AMT6",
    "PAY_AMT1", "PAY_AMT2", "PAY_AMT3", "PAY_AMT4", "PAY_AMT5", "PAY_AMT6",
]

SEED = 42
TEST_SIZE = 0.2
FOLDS = 5

# faixa de risco a partir da prob de inadimplencia
RISK_BANDS = [
    (0.0, 0.2, "BAIXO"),
    (0.2, 0.5, "MEDIO"),
    (0.5, 1.01, "ALTO"),
]
