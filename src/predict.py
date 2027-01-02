import hashlib
import json

import lightgbm as lgb
import pandas as pd

from src.cleaning import ROOT
from src.features import FEATURES, LABELS, to_matrix

MODEL_PATH = ROOT / "models" / "medal_model.txt"
METADATA_PATH = ROOT / "models" / "metadata.json"


class MedalModel:
    def __init__(self, model_path=MODEL_PATH, metadata_path=METADATA_PATH):
        self.booster = lgb.Booster(model_file=str(model_path))
        self.metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        self.version = hashlib.sha256(model_path.read_bytes()).hexdigest()[:8]

    def predict(self, inputs):
        row = pd.DataFrame([{name: inputs.get(name) for name in FEATURES}])
        matrix = to_matrix(row, self.metadata["categories"])
        probability = float(self.booster.predict(matrix)[0])
        values = self.booster.predict(matrix, pred_contrib=True)[0]
        contributions = [
            {"feature": LABELS[name], "value": inputs.get(name), "contribution": float(value)}
            for name, value in zip(FEATURES, values[:-1])
        ]
        contributions.sort(key=lambda item: abs(item["contribution"]), reverse=True)
        return {
            "probability": probability,
            "medal": probability >= self.metadata["threshold"],
            "base_value": float(values[-1]),
            "contributions": contributions,
        }


def load_model():
    if MODEL_PATH.exists() and METADATA_PATH.exists():
        return MedalModel()
    return None
