import argparse
import json
import random

import lightgbm as lgb
import numpy as np
import pandas as pd
import wandb
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    log_loss,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.cleaning import PROCESSED, ROOT, build_tables
from src.features import CATEGORICAL, FEATURES, NUMERIC, TARGET, build_dataset, to_matrix
from src.tracking import PROJECT, training_mode

SEED = 42
MODELS = ROOT / "models"
MODEL_NAME = "paris2024-medal-model"
MAX_ROUNDS = 2000
PATIENCE = 50

SEARCH_SPACE = {
    "learning_rate": [0.01, 0.02, 0.05],
    "num_leaves": [7, 15, 31, 63],
    "min_child_samples": [20, 40, 80, 150],
    "feature_fraction": [0.6, 0.8, 1.0],
    "bagging_fraction": [0.7, 0.85, 1.0],
    "lambda_l2": [0.0, 1.0, 5.0, 20.0],
}


def split_folds(data, splits):
    folder = StratifiedGroupKFold(n_splits=splits, shuffle=True, random_state=SEED)
    return list(folder.split(data, data[TARGET], data["group"]))


def booster_params(config):
    fixed = {"objective": "binary", "metric": "binary_logloss", "bagging_freq": 1, "seed": SEED, "verbosity": -1}
    return {**fixed, **{name: config[name] for name in SEARCH_SPACE}}


def fit_booster(train, valid, categories, config):
    history = {}
    train_set = lgb.Dataset(to_matrix(train, categories), train[TARGET])
    valid_set = lgb.Dataset(to_matrix(valid, categories), valid[TARGET], reference=train_set)
    booster = lgb.train(
        booster_params(config),
        train_set,
        num_boost_round=MAX_ROUNDS,
        valid_sets=[train_set, valid_set],
        valid_names=["train", "valid"],
        callbacks=[lgb.early_stopping(PATIENCE, verbose=False), lgb.record_evaluation(history)],
    )
    return booster, history


def cross_validate(data, categories, config):
    predictions = np.zeros(len(data))
    rounds, curves = [], None
    for index, (train_rows, valid_rows) in enumerate(split_folds(data, 5)):
        valid = data.iloc[valid_rows]
        booster, history = fit_booster(data.iloc[train_rows], valid, categories, config)
        predictions[valid_rows] = booster.predict(to_matrix(valid, categories), num_iteration=booster.best_iteration)
        rounds.append(booster.best_iteration)
        if index == 0:
            curves = history
    return predictions, int(np.mean(rounds)), curves


def scores(target, probability, threshold):
    predicted = (probability >= threshold).astype(int)
    return {
        "roc_auc": float(roc_auc_score(target, probability)),
        "average_precision": float(average_precision_score(target, probability)),
        "log_loss": float(log_loss(target, probability)),
        "brier": float(brier_score_loss(target, probability)),
        "f1": float(f1_score(target, predicted, zero_division=0)),
        "precision": float(precision_score(target, predicted, zero_division=0)),
        "recall": float(recall_score(target, predicted, zero_division=0)),
    }


def best_threshold(target, probability):
    precision, recall, thresholds = precision_recall_curve(target, probability)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-9)
    return float(thresholds[np.argmax(f1[:-1])])


def baselines(data, categories):
    encoder = ColumnTransformer(
        [
            ("categories", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
            ("numbers", make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler()), NUMERIC),
        ]
    )
    models = {
        "logistic_regression": LogisticRegression(max_iter=3000),
        "random_forest": RandomForestClassifier(n_estimators=400, min_samples_leaf=10, random_state=SEED, n_jobs=-1),
    }
    results = {"base_rate": np.zeros(len(data)), **{name: np.zeros(len(data)) for name in models}}
    matrix = to_matrix(data, categories)
    for train_rows, valid_rows in split_folds(data, 5):
        target = data[TARGET].iloc[train_rows]
        results["base_rate"][valid_rows] = target.mean()
        for name, model in models.items():
            pipeline = make_pipeline(encoder, model)
            pipeline.fit(matrix.iloc[train_rows], target)
            results[name][valid_rows] = pipeline.predict_proba(matrix.iloc[valid_rows])[:, 1]
    return results


def repeated_split_scores(data, categories, config, rounds, seeds=(SEED, 1, 2)):
    results = []
    for seed in seeds:
        folder = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
        for train_rows, test_rows in folder.split(data, data[TARGET], data["group"]):
            train_part, test_part = data.iloc[train_rows], data.iloc[test_rows]
            train_set = lgb.Dataset(to_matrix(train_part, categories), train_part[TARGET])
            booster = lgb.train(booster_params(config), train_set, num_boost_round=rounds)
            probability = booster.predict(to_matrix(test_part, categories))
            results.append(
                (
                    roc_auc_score(test_part[TARGET], probability),
                    average_precision_score(test_part[TARGET], probability),
                )
            )
    mean, deviation = np.mean(results, axis=0), np.std(results, axis=0)
    return {
        "splits": len(results),
        "roc_auc_mean": float(mean[0]),
        "roc_auc_std": float(deviation[0]),
        "average_precision_mean": float(mean[1]),
        "average_precision_std": float(deviation[1]),
    }


def log_curves(run, history):
    for step, (train_loss, valid_loss) in enumerate(
        zip(history["train"]["binary_logloss"], history["valid"]["binary_logloss"])
    ):
        run.log({"curve/train_logloss": train_loss, "curve/valid_logloss": valid_loss}, step=step)


def run_search(data, categories, trials, mode):
    finished = []

    def trial(config=None):
        with wandb.init(project=PROJECT, job_type="search", group="search", config=config, mode=mode) as run:
            chosen = dict(run.config)
            predictions, rounds, curves = cross_validate(data, categories, chosen)
            metrics = scores(data[TARGET], predictions, best_threshold(data[TARGET], predictions))
            log_curves(run, curves)
            run.summary.update({f"cv_{name}": value for name, value in metrics.items()})
            run.summary["rounds"] = rounds
        finished.append({"config": {name: chosen[name] for name in SEARCH_SPACE}, "rounds": rounds, **metrics})

    if mode == "online":
        sweep = {
            "method": "bayes",
            "metric": {"name": "cv_log_loss", "goal": "minimize"},
            "parameters": {name: {"values": values} for name, values in SEARCH_SPACE.items()},
        }
        wandb.agent(wandb.sweep(sweep, project=PROJECT), function=trial, count=trials)
    else:
        generator = random.Random(SEED)
        for _ in range(trials):
            trial({name: generator.choice(values) for name, values in SEARCH_SPACE.items()})
    if not finished:
        raise RuntimeError("No search trial finished")
    return min(finished, key=lambda result: result["log_loss"])


def publish_artifacts(run, dataset_path, metrics, mode):
    dataset = wandb.Artifact("medal-dataset", type="dataset")
    dataset.add_file(str(dataset_path))
    run.log_artifact(dataset)
    model = wandb.Artifact(MODEL_NAME, type="model", metadata=metrics)
    model.add_file(str(MODELS / "medal_model.txt"))
    model.add_file(str(MODELS / "metadata.json"))
    logged = run.log_artifact(model)
    if mode != "online":
        return
    try:
        run.link_artifact(logged, f"wandb-registry-model/{MODEL_NAME}")
    except Exception as error:
        print(f"Model Registry linking failed: {error}")


def train(trials):
    mode = training_mode()
    print(f"W&B mode: {mode}")
    tables = build_tables()
    data = build_dataset(tables["athletes"], tables["medallists"])
    categories = {column: sorted(data[column].unique()) for column in CATEGORICAL}

    PROCESSED.mkdir(parents=True, exist_ok=True)
    dataset_path = PROCESSED / "medal_dataset.csv"
    data.to_csv(dataset_path, index=False)

    train_rows, test_rows = split_folds(data, 5)[0]
    development = data.iloc[train_rows].reset_index(drop=True)
    test = data.iloc[test_rows].reset_index(drop=True)

    comparison = {}
    for name, predictions in baselines(development, categories).items():
        metrics = scores(development[TARGET], predictions, best_threshold(development[TARGET], predictions))
        comparison[name] = metrics
        with wandb.init(project=PROJECT, job_type="baseline", name=name, mode=mode) as run:
            run.summary.update({f"cv_{key}": value for key, value in metrics.items()})

    best = run_search(development, categories, trials, mode)
    predictions, rounds, _ = cross_validate(development, categories, best["config"])
    threshold = best_threshold(development[TARGET], predictions)
    comparison["lightgbm"] = scores(development[TARGET], predictions, threshold)

    history = {}
    train_set = lgb.Dataset(to_matrix(development, categories), development[TARGET])
    test_set = lgb.Dataset(to_matrix(test, categories), test[TARGET], reference=train_set)
    booster = lgb.train(
        booster_params(best["config"]),
        train_set,
        num_boost_round=rounds,
        valid_sets=[train_set, test_set],
        valid_names=["train", "valid"],
        callbacks=[lgb.record_evaluation(history)],
    )
    probability = booster.predict(to_matrix(test, categories))
    test_metrics = scores(test[TARGET], probability, threshold)

    bins = np.unique(np.quantile(predictions, np.linspace(0, 1, 11)))
    bins[0], bins[-1] = 0.0, 1.0
    shares = np.histogram(predictions, bins=bins)[0] / len(predictions)

    stability = repeated_split_scores(data, categories, best["config"], rounds)

    MODELS.mkdir(exist_ok=True)
    booster.save_model(str(MODELS / "medal_model.txt"))
    metadata = {
        "features": FEATURES,
        "categories": categories,
        "threshold": threshold,
        "base_rate": float(development[TARGET].mean()),
        "params": best["config"],
        "rounds": rounds,
        "reference": {
            "mean_probability": float(predictions.mean()),
            "bins": bins.tolist(),
            "shares": shares.tolist(),
        },
        "cross_validation": comparison,
        "test": test_metrics,
        "repeated_splits": stability,
        "rows": {"train": len(development), "test": len(test)},
        "max_events": int(data["events_entered"].max()),
    }
    (MODELS / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    report = pd.DataFrame(comparison).T.round(4)
    report.to_csv(ROOT / "reports" / "model_comparison.csv", index_label="model")

    with wandb.init(project=PROJECT, job_type="final", name="final-model", config=best["config"], mode=mode) as run:
        log_curves(run, history)
        run.summary.update({f"test_{key}": value for key, value in test_metrics.items()})
        run.summary["threshold"] = threshold
        run.summary.update({f"repeated_{key}": value for key, value in stability.items()})
        table = wandb.Table(dataframe=report.reset_index(names="model"))
        run.log({"model_comparison": table}, step=rounds)
        publish_artifacts(run, dataset_path, test_metrics, mode)

    print(report)
    print("Test:", {key: round(value, 4) for key, value in test_metrics.items()})
    print("Repeated splits:", {key: round(value, 4) for key, value in stability.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=25)
    train(parser.parse_args().trials)
