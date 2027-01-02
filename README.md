# Paris 2024 Olympics: Analytics and Machine Learning

Team project built on the [Paris 2024 Olympic Summer Games](https://www.kaggle.com/datasets/piterfm/paris-2024-olympic-summer-games) dataset.

## Structure

```
app.py             Gradio application
src/cleaning.py    data cleaning
src/filters.py     global filters
src/charts.py      charts and maps
src/profile.py     athlete profile card
src/features.py    model features
src/train.py       training, sweep and artifacts
src/predict.py     inference and explanations
src/monitor.py     inference logging and drift
models/            trained model and its metadata
deploy.py          upload to Hugging Face Spaces
data/raw/          dataset files (not versioned)
data/processed/    cleaned tables (generated, not versioned)
data/reference/    continent, ISO codes and venue coordinates
notebooks/         analysis notebooks
reports/           generated tables and figures
tests/             automated tests
```

## Setup

1. Download the dataset from Kaggle and extract it into `data/raw/`.
2. Install the dependencies: `pip install -r requirements-dev.txt`
3. Start the dashboard with `python app.py` and open http://127.0.0.1:7860.
4. Run the tests with `pytest`.

## Dashboard

Global filters (country, sport, medal type) apply to four tabs: overview, global and continental analysis, athletes, competition and schedule.

## Data notes

- Height and weight equal to 0 in the source are treated as unknown.
- Medal counts come from `medals.csv`.
- The dataset has no athlete photos. The profile card shows initials unless `assets/athletes/<code>.jpg` exists.
- Venue coordinates come from OpenStreetMap contributors. Rows marked `approximate` in `data/reference/venue_locations.csv` were placed by hand.
- The medal type filter does not apply to the schedule, and the schedule has no country column, so a country filter keeps the sports that country entered.

## Medal prediction model

A LightGBM classifier estimates whether an athlete wins a medal in a sport.

- Inputs: sport, gender, age, height, events entered, athletes from the same country, sport and gender, delegation size.
- Only information known before the Games is used. Country strength is not computed from Paris 2024 medals.
- Athletes of one country in one sport stay on the same side of every split, so teammates never leak into the test set.
- Explanations are SHAP values computed by LightGBM.

Cross-validation on the training data:

| Model | ROC-AUC | Average precision | Log loss |
|---|---|---|---|
| base_rate | 0.476 | 0.167 | 0.466 |
| logistic_regression | 0.650 | 0.265 | 0.451 |
| random_forest | 0.616 | 0.215 | 0.468 |
| lightgbm | 0.658 | 0.252 | 0.447 |

Over 15 splits of the full data, LightGBM reaches ROC-AUC 0.674 ± 0.043.
The single held-out split gives 0.744, which is on the favourable side. The model is only slightly better than logistic regression.

## Training and tracking

```
wandb login
python -m src.train
```

Without a login, training runs are stored offline in `wandb/` and the application logs only to `logs/predictions.jsonl`.
After `wandb login`, training runs a Bayesian sweep, uploads the dataset and model as artifacts and links the model to the registry,
and the application sends each prediction, its latency, drift figures and user feedback to the same project.

W&B report (view only, no account needed): [experiments, sweep, loss curves and monitoring](https://forge.coreweave.com/wandb/ma-hasourf-esi-sba/paris2024-olympics/reports/Paris-2024-medal-prediction:-experiments-and-monitoring--VmlldzoxODQ5NzIyMQ==?accessToken=ig0wrfb7jxi1lzngmapa1n2tyiuqvv73xhufb2fdl9wcevfv6wddinsm0kxo2odu)

## Deployment on Hugging Face Spaces

```
hf auth login
python deploy.py username/paris2024-olympics
```

The script cleans the data and uploads the application, the model and the cleaned tables. The raw dataset is not uploaded.
Free accounts need ZeroGPU hardware (the default), a verified email and an account older than 30 days.
PRO accounts can add `--hardware cpu-basic`.

For live W&B logging, add a secret named `WANDB_API_KEY` in the Space settings.

Live application: https://huggingface.co/spaces/mouadh23/paris2024-olympics

## Progress

- [x] Data exploration
- [x] Data cleaning
- [x] Model training and W&B tracking code
- [x] Online W&B runs
- [x] Shareable W&B report
- [x] Analytics dashboard
- [x] Prediction tab
- [x] Deployment
- [ ] Video demo
