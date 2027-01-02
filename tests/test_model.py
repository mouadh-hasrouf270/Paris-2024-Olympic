import json
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.cleaning import build_tables
from src.features import TARGET, build_dataset
from src.monitor import Monitor
from src.predict import load_model
from src.prediction_tab import clean_height
from src.train import split_folds

EXAMPLE = {
    "sport": "Judo",
    "gender": "Female",
    "age": 25,
    "height": None,
    "events_entered": 1,
    "squad_size": 5,
    "delegation_size": 200,
}


@pytest.fixture(scope="module")
def data():
    tables = build_tables()
    return build_dataset(tables["athletes"], tables["medallists"])


@pytest.fixture(scope="module")
def model():
    return load_model()


def test_dataset_has_one_row_per_athlete_and_sport(data):
    assert not data.duplicated(["code", "sport"]).any()
    assert 0.1 < data[TARGET].mean() < 0.25


def test_teammates_never_cross_the_split(data):
    for train_rows, test_rows in split_folds(data, 5):
        assert not set(data["group"].iloc[train_rows]) & set(data["group"].iloc[test_rows])


def test_explanation_adds_up_to_the_prediction(model):
    result = model.predict(EXAMPLE)
    total = result["base_value"] + sum(item["contribution"] for item in result["contributions"])
    assert math.isclose(1 / (1 + math.exp(-total)), result["probability"], rel_tol=1e-6)
    assert 0 < result["probability"] < 1


def test_monitor_records_predictions_and_feedback(tmp_path, model):
    path = tmp_path / "log.jsonl"
    monitor = Monitor(model.metadata["reference"], model.version, log_path=path, mode="disabled")
    for _ in range(30):
        identifier = monitor.log_prediction(EXAMPLE, 0.2, 5.0)
    monitor.log_feedback(identifier, True)
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert [record["type"] for record in records[-2:]] == ["prediction", "feedback"]
    assert "psi" in monitor.drift()


def test_unknown_height_is_not_treated_as_a_number():
    assert clean_height(0) is None
    assert clean_height(None) is None
    assert clean_height(180) == 180
    with pytest.raises(Exception):
        clean_height(20)
