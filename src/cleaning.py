import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
REFERENCE = ROOT / "data" / "reference"

GAMES_START = pd.Timestamp("2024-07-26")
CEREMONIES = ["Opening Ceremony", "Closing Ceremony"]
LIST_ITEM = r"""'([^']*)'|"([^"]*)\""""

VENUE_ALIASES = {
    "BMX Stadium": "Saint-Quentin-en-Yvelines BMX Stadium",
    "Champ-de-Mars Arena": "Champ de Mars Arena",
    "Chateauroux Shooting Ctr": "Chateauroux Shooting Centre",
    "La Chapelle Arena": "Porte de La Chapelle Arena",
    "La Concorde 1": "La Concorde",
    "La Concorde 2": "La Concorde",
    "La Concorde 3": "La Concorde",
    "La Concorde 4": "La Concorde",
    "Le Bourget Climbing Venue": "Le Bourget Sport Climbing Venue",
    "Le Golf National": "Golf National",
    "National Velodrome": "Saint-Quentin-en-Yvelines Velodrome",
    "Nautical St - Flat water": "Vaires-sur-Marne Nautical Stadium",
    "Nautical St - White water": "Vaires-sur-Marne Nautical Stadium",
    "Roland-Garros Stadium": "Stade Roland-Garros",
    "South Paris Arena 1": "South Paris Arena",
    "South Paris Arena 4": "South Paris Arena",
    "South Paris Arena 6": "South Paris Arena",
}

SPORT_ALIASES = {"Trampoline": "Trampoline Gymnastics"}
TABLE_NAMES = ["athletes", "medals", "medallists", "participation", "schedule", "venues", "events"]
TEXT_COLUMNS = {"athletes": ["disciplines", "events"], "medals": ["iso3"], "venues": ["sports"]}


def read_raw(name):
    return pd.read_csv(RAW / f"{name}.csv")


def parse_list(text):
    if pd.isna(text):
        return []
    return [single or double for single, double in re.findall(LIST_ITEM, text)]


def countries_table():
    names = read_raw("nocs")[["code", "country"]].rename(columns={"code": "country_code"})
    reference = pd.read_csv(REFERENCE / "countries.csv", keep_default_na=False)
    return reference.merge(names, on="country_code", how="left")


def clean_athletes(countries):
    athletes = read_raw("athletes").drop_duplicates("code")
    athletes = athletes.drop(columns="country").merge(countries, on="country_code", how="left")
    for column in ["height", "weight"]:
        athletes[column] = athletes[column].where(athletes[column] > 0)
    birth = pd.to_datetime(athletes["birth_date"], errors="coerce")
    athletes["age"] = ((GAMES_START - birth).dt.days / 365.25).round(1)
    for column in ["disciplines", "events"]:
        athletes[column] = athletes[column].map(parse_list).str.join("|")
    athletes["coach"] = athletes["coach"].str.replace(r"<br\s*/?>", "; ", regex=True).str.strip()
    columns = [
        "code", "name", "name_tv", "gender", "function", "country_code", "country", "continent",
        "height", "weight", "age", "coach", "disciplines", "events",
    ]
    return athletes[columns]


def clean_medals(countries):
    medals = read_raw("medals").drop(columns="country").merge(countries, on="country_code", how="left")
    medals["medal_type"] = medals["medal_type"].str.replace(" Medal", "")
    columns = [
        "medal_type", "medal_date", "name", "discipline", "event",
        "country_code", "country", "continent", "iso3",
    ]
    return medals[columns].rename(columns={"discipline": "sport"})


def clean_medallists():
    medallists = read_raw("medallists")
    medallists = medallists[medallists["is_medallist"]].copy()
    medallists["medal_type"] = medallists["medal_type"].str.replace(" Medal", "")
    return medallists[["code_athlete", "medal_type", "discipline", "event"]].drop_duplicates()


def clean_participation():
    columns = ["participant_country_code", "discipline_name", "event_name"]
    frames = [pd.read_csv(path, usecols=columns) for path in sorted((RAW / "results").glob("*.csv"))]
    participation = pd.concat(frames).drop_duplicates()
    return participation.rename(
        columns={"participant_country_code": "country_code", "discipline_name": "sport", "event_name": "event"}
    )[["country_code", "sport", "event"]]


def clean_schedule():
    schedule = read_raw("schedules").drop_duplicates()
    schedule = schedule[~schedule["discipline"].isin(CEREMONIES)]
    schedule = schedule.dropna(subset=["start_date", "end_date", "venue"]).copy()
    for source, target in [("start_date", "start"), ("end_date", "end")]:
        times = pd.to_datetime(schedule[source], utc=True, format="ISO8601")
        schedule[target] = times.dt.tz_convert("Europe/Paris").dt.tz_localize(None)
    schedule = schedule[schedule["end"] > schedule["start"]].copy()
    schedule["venue"] = schedule["venue"].replace(VENUE_ALIASES)
    columns = ["start", "end", "day", "discipline", "event", "phase", "venue", "event_medal"]
    return schedule[columns].rename(columns={"discipline": "sport"})


def clean_venues():
    venues = read_raw("venues")
    venues["sports"] = venues["sports"].map(
        lambda text: "|".join(SPORT_ALIASES.get(sport.strip(), sport.strip()) for sport in parse_list(text))
    )
    locations = pd.read_csv(REFERENCE / "venue_locations.csv")
    return venues[["venue", "sports"]].merge(locations, on="venue", how="left")


def build_tables():
    countries = countries_table()
    return {
        "athletes": clean_athletes(countries),
        "medals": clean_medals(countries),
        "medallists": clean_medallists(),
        "participation": clean_participation(),
        "schedule": clean_schedule(),
        "venues": clean_venues(),
        "events": read_raw("events")[["sport", "event"]].drop_duplicates(),
    }


def save_tables(tables):
    PROCESSED.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(PROCESSED / f"{name}.csv", index=False)


def load_processed():
    tables = {}
    for name in TABLE_NAMES:
        dates = ["start", "end"] if name == "schedule" else False
        table = pd.read_csv(PROCESSED / f"{name}.csv", parse_dates=dates)
        for column in TEXT_COLUMNS.get(name, []):
            table[column] = table[column].fillna("")
        tables[name] = table
    return tables


def load_tables():
    if not (RAW / "athletes.csv").exists():
        return load_processed()
    tables = build_tables()
    save_tables(tables)
    return tables


if __name__ == "__main__":
    built = build_tables()
    save_tables(built)
    for name, table in built.items():
        print(f"{name}: {len(table)} rows")
