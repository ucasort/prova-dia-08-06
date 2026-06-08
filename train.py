import json
import joblib
from sklearn.metrics import classification_report, confusion_matrix, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split

from src import config, data
from src.model_selection import select_best


def main():
    X, y = data.load_dataset()
    print(f"{X.shape[0]} clientes, {X.shape[1]} features")
    print(f"inadimplencia: {y.mean():.2%}\n")

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=config.TEST_SIZE, stratify=y, random_state=config.SEED)

    print("comparando modelos (5-fold CV, roc_auc):")
    best, pipe, cv = select_best(X_tr, y_tr)
    print(f"\nmelhor: {best}\n")

    pipe.fit(X_tr, y_tr)

    proba = pipe.predict_proba(X_te)[:, 1]
    pred = (proba >= 0.5).astype(int)
    auc = roc_auc_score(y_te, proba)
    f1 = f1_score(y_te, pred)

    print("avaliacao no teste:")
    print(f"  ROC AUC: {auc:.4f}")
    print(f"  F1: {f1:.4f}")
    print(confusion_matrix(y_te, pred))
    print(classification_report(y_te, pred, target_names=["Adimplente", "Inadimplente"]))

    joblib.dump(pipe, config.MODEL_PATH)
    with open(config.METRICS_PATH, "w") as f:
        json.dump({
            "best_model": best,
            "cv_roc_auc": cv,
            "test_roc_auc": round(auc, 4),
            "test_f1": round(f1, 4),
            "confusion_matrix": confusion_matrix(y_te, pred).tolist(),
        }, f, indent=2)
    print(f"\nmodelo salvo em {config.MODEL_PATH}")


if __name__ == "__main__":
    main()
