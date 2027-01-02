import json
import logging
import uuid
from collections import deque
from datetime import datetime, timezone
from threading import Lock

import numpy as np

from src.cleaning import ROOT
from src.tracking import PROJECT, inference_mode

LOG_PATH = ROOT / "logs" / "predictions.jsonl"
WINDOW = 100
PSI_MINIMUM = 30


def population_stability_index(probabilities, reference):
    expected = np.clip(np.array(reference["shares"]), 1e-4, None)
    actual = np.histogram(probabilities, bins=reference["bins"])[0] / len(probabilities)
    actual = np.clip(actual, 1e-4, None)
    return float(np.sum((actual - expected) * np.log(actual / expected)))


class Monitor:
    def __init__(self, reference, model_version, log_path=LOG_PATH, mode=None):
        self.reference = reference
        self.model_version = model_version
        self.log_path = log_path
        self.mode = mode or inference_mode()
        self.recent = deque(maxlen=WINDOW)
        self.run = None
        self.lock = Lock()

    def write(self, record):
        record = {"time": datetime.now(timezone.utc).isoformat(), "model_version": self.model_version, **record}
        with self.lock:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.log_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record) + "\n")

    def send(self, values):
        if self.mode == "disabled":
            return
        try:
            import wandb

            with self.lock:
                if self.run is None:
                    self.run = wandb.init(
                        project=PROJECT, job_type="inference", mode=self.mode,
                        config={"model_version": self.model_version},
                    )
                self.run.log(values)
        except Exception as error:
            logging.warning("W&B logging failed: %s", error)

    def drift(self):
        summary = {"predictions": len(self.recent)}
        if not self.recent:
            return summary
        probabilities = list(self.recent)
        summary["mean_probability"] = float(np.mean(probabilities))
        summary["mean_shift"] = summary["mean_probability"] - self.reference["mean_probability"]
        if len(probabilities) >= PSI_MINIMUM:
            summary["psi"] = population_stability_index(probabilities, self.reference)
        return summary

    def log_prediction(self, inputs, probability, latency_ms):
        identifier = uuid.uuid4().hex[:12]
        self.recent.append(probability)
        self.write(
            {"type": "prediction", "id": identifier, "inputs": inputs, "probability": probability,
             "latency_ms": latency_ms}
        )
        drift = self.drift()
        self.send(
            {
                "inference/probability": probability,
                "inference/latency_ms": latency_ms,
                **{f"input/{name}": value for name, value in inputs.items() if value is not None},
                **{f"drift/{name}": value for name, value in drift.items()},
            }
        )
        return identifier

    def log_feedback(self, identifier, helpful):
        self.write({"type": "feedback", "id": identifier, "helpful": helpful})
        self.send({"feedback/helpful": int(helpful)})
