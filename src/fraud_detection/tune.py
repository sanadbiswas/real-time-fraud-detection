"""Tune XGBoost with Optuna: fit on the older period, score on the next one."""

import json
import logging

import optuna

from fraud_detection.config import (
    BEST_PARAMS_PATH,
    N_TRIALS,
    RANDOM_STATE,
    SELECTED_FEATURES_PATH,
)
from fraud_detection.data import load_features, split_by_time, split_xy
from fraud_detection.features import Encoder
from fraud_detection.model import find_n_trees

logger = logging.getLogger(__name__)


def suggest_params(trial: optuna.Trial) -> dict[str, float]:
    """Define the search space."""
    return {
        "learning_rate": trial.suggest_float("learning_rate", 0.03, 0.2, log=True),
        "max_depth": trial.suggest_int("max_depth", 4, 12),
        "min_child_weight": trial.suggest_float("min_child_weight", 1, 50, log=True),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.2, 0.9),
        "reg_lambda": trial.suggest_float("reg_lambda", 0.1, 50, log=True),
    }


def main(n_trials: int = N_TRIALS) -> None:
    """Search and save the settings with the best PR-AUC."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    selected = json.loads(SELECTED_FEATURES_PATH.read_text())
    periods = split_by_time(load_features())
    X_fit, y_fit = split_xy(periods["fit"])
    X_tune, y_tune = split_xy(periods["tune"])
    encoder = Encoder.fit(X_fit).select(selected)
    fit = encoder.transform(X_fit), y_fit
    tune = encoder.transform(X_tune), y_tune

    def objective(trial: optuna.Trial) -> float:
        n_trees, pr_auc = find_n_trees(suggest_params(trial), fit, tune)
        trial.set_user_attr("n_estimators", n_trees)
        return pr_auc

    sampler = optuna.samplers.TPESampler(seed=RANDOM_STATE)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=n_trials)

    best = study.best_params
    BEST_PARAMS_PATH.write_text(json.dumps(best, indent=1) + "\n")
    logger.info("Best PR-AUC on the tuning period: %.4f", study.best_value)


if __name__ == "__main__":
    main()
