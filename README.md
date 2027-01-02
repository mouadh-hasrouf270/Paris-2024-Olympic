# Paris 2024 Olympics: Analytics and Machine Learning

Team project built on the [Paris 2024 Olympic Summer Games](https://www.kaggle.com/datasets/piterfm/paris-2024-olympic-summer-games) dataset.

## Structure

```
app.py             Gradio application
src/cleaning.py    data cleaning
src/filters.py     global filters
src/charts.py      charts and maps
src/profile.py     athlete profile card
data/raw/          dataset files (not versioned)
data/processed/    cleaned tables (generated, not versioned)
data/reference/    continent, ISO codes and venue coordinates
notebooks/         analysis notebooks
reports/           generated tables and figures
tests/             automated tests
```

## Setup

1. Download the dataset from Kaggle and extract it into `data/raw/`.
2. Install the dependencies: `pip install -r requirements.txt`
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

## Progress

- [x] Data exploration
- [x] Data cleaning
- [ ] Model training and W&B tracking
- [x] Analytics dashboard
- [ ] Prediction tab
- [ ] Deployment
