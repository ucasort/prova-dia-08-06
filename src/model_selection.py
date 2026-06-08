from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score

from . import config
from .pipeline import build_pipeline


def candidates():
    # class_weight balanced por causa do desbalanceamento (~22% inadimplentes)
    return {
        "LogisticRegression": LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=config.SEED),
        "RandomForest": RandomForestClassifier(
            n_estimators=300, class_weight="balanced",
            n_jobs=-1, random_state=config.SEED),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            max_iter=300, learning_rate=0.05,
            class_weight="balanced", random_state=config.SEED),
    }


def select_best(X, y, scoring="roc_auc"):
    cv = StratifiedKFold(n_splits=config.FOLDS, shuffle=True, random_state=config.SEED)
    results = {}
    for name, model in candidates().items():
        pipe = build_pipeline(model)
        scores = cross_val_score(pipe, X, y, cv=cv, scoring=scoring, n_jobs=-1)
        results[name] = {"mean": float(scores.mean()), "std": float(scores.std())}
        print(f"  {name:22s} {scoring}: {scores.mean():.4f} (+/- {scores.std():.4f})")

    best = max(results, key=lambda k: results[k]["mean"])
    return best, build_pipeline(candidates()[best]), results
