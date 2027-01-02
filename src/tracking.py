import os

import wandb
from wandb.sdk.lib import wbauth

PROJECT = "paris2024-olympics"


def has_api_key():
    if os.environ.get("WANDB_API_KEY"):
        return True
    return bool(wbauth.read_netrc_auth(host=wandb.setup().settings.base_url))


def training_mode():
    return os.environ.get("WANDB_MODE") or ("online" if has_api_key() else "offline")


def inference_mode():
    return os.environ.get("WANDB_MODE") or ("online" if has_api_key() else "disabled")
