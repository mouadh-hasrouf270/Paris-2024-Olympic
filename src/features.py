import pandas as pd

from src.filters import explode_sports

CATEGORICAL = ["sport", "gender"]
NUMERIC = ["age", "height", "events_entered", "squad_size", "delegation_size"]
FEATURES = CATEGORICAL + NUMERIC
TARGET = "won_medal"

LABELS = {
    "sport": "Sport",
    "gender": "Gender",
    "age": "Age",
    "height": "Height (cm)",
    "events_entered": "Events entered",
    "squad_size": "Same country, sport and gender",
    "delegation_size": "Country delegation size",
}


def build_dataset(athletes, medallists):
    data = explode_sports(athletes)
    data["events_entered"] = data["events"].fillna("").str.split("|").map(lambda events: len([e for e in events if e]))
    data["squad_size"] = data.groupby(["country_code", "sport", "gender"])["code"].transform("nunique")
    data["delegation_size"] = data.groupby("country_code")["code"].transform("nunique")
    winners = set(zip(medallists["code_athlete"], medallists["discipline"]))
    data[TARGET] = [int(pair in winners) for pair in zip(data["code"], data["sport"])]
    data["group"] = data["country_code"] + "|" + data["sport"]
    return data[["code", "country_code", "group", *FEATURES, TARGET]].reset_index(drop=True)


def to_matrix(data, categories):
    matrix = data[FEATURES].copy()
    for column in CATEGORICAL:
        matrix[column] = pd.Categorical(matrix[column], categories=categories[column])
    for column in NUMERIC:
        matrix[column] = pd.to_numeric(matrix[column], errors="coerce").astype(float)
    return matrix


def country_defaults(data, country_code, sport, gender):
    country = data[data["country_code"] == country_code]
    delegation = int(country["delegation_size"].iloc[0]) if len(country) else 1
    squad = country[(country["sport"] == sport) & (country["gender"] == gender)]
    return max(1, len(squad)), delegation
