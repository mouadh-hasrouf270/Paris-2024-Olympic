import argparse
import shutil
import tempfile
from pathlib import Path

from huggingface_hub import HfApi

from src.cleaning import ROOT, TABLE_NAMES, build_tables, save_tables

FILES = ["app.py", "requirements.txt"]
FOLDERS = ["src", "models", "data/reference"]

SPACE_HEADER = """---
title: Paris 2024 Olympics
sdk: gradio
sdk_version: 6.34.0
python_version: "3.10.13"
app_file: app.py
---

"""


def stage(target):
    save_tables(build_tables())
    for name in FILES:
        shutil.copy2(ROOT / name, target / name)
    for folder in FOLDERS:
        shutil.copytree(
            ROOT / folder, target / folder, dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__")
        )
    processed = target / "data" / "processed"
    processed.mkdir(parents=True, exist_ok=True)
    for name in TABLE_NAMES:
        shutil.copy2(ROOT / "data" / "processed" / f"{name}.csv", processed / f"{name}.csv")
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    (target / "README.md").write_text(SPACE_HEADER + readme, encoding="utf-8")


def deploy(repo_id, hardware):
    api = HfApi()
    api.create_repo(repo_id, repo_type="space", space_sdk="gradio", space_hardware=hardware, exist_ok=True)
    with tempfile.TemporaryDirectory() as folder:
        stage(Path(folder))
        api.upload_folder(repo_id=repo_id, repo_type="space", folder_path=folder, commit_message="Deploy application")
    print(f"https://huggingface.co/spaces/{repo_id}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("repo_id", help="username/space-name")
    parser.add_argument("--hardware", default="zero-a10g", choices=["zero-a10g", "cpu-basic", "cpu-upgrade"])
    arguments = parser.parse_args()
    deploy(arguments.repo_id, arguments.hardware)
