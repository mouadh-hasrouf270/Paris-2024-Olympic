import os
from pathlib import Path

PROJECT = "paris2024-olympics"


def has_api_key():
    if os.environ.get("WANDB_API_KEY"):
        return True
    for name in [".netrc", "_netrc"]:
        path = Path.home() / name
        if path.exists() and "api.wandb.ai" in path.read_text(errors="ignore"):
            return True
    return False


def training_mode():
    return os.environ.get("WANDB_MODE") or ("online" if has_api_key() else "offline")


def inference_mode():
    return os.environ.get("WANDB_MODE") or ("online" if has_api_key() else "disabled")
