import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import app
from src.cleaning import load_processed
from src.filters import MEDAL_TYPES, Selection, filter_athletes, filter_medals

SELECTIONS = [
    Selection(),
    Selection(countries=("ALG",)),
    Selection(sports=("Judo",)),
    Selection(medal_types=("Gold",)),
    Selection(countries=("USA", "FRA"), sports=("Swimming",), medal_types=("Gold", "Silver")),
    Selection(medal_types=()),
    Selection(countries=("AIN",)),
    Selection(countries=("ALG",), sports=("Surfing",)),
]


def test_unfiltered_totals():
    assert len(app.ATHLETES) == 11113
    assert len(app.MEDALS) == 1044
    cards = app.overview(Selection())[0]
    for expected in ["11,113", ">206<", ">45<", "1,044", ">329<"]:
        assert expected in cards


def test_country_filter_matches_official_table():
    medals = filter_medals(app.MEDALS, Selection(countries=("USA",)))
    assert medals["medal_type"].value_counts().to_dict() == {"Gold": 40, "Silver": 44, "Bronze": 42}


def test_medal_filter_keeps_only_winners():
    athletes = filter_athletes(app.ATHLETES, app.MEDALLISTS, Selection(medal_types=("Gold",)))
    winners = app.MEDALLISTS[app.MEDALLISTS["medal_type"] == "Gold"]["code_athlete"]
    assert 0 < len(athletes) < len(app.ATHLETES)
    assert athletes["code"].isin(winners).all()


def test_reference_data_is_complete():
    assert app.ATHLETES["continent"].notna().all()
    assert app.VENUES[["latitude", "longitude"]].notna().all().all()
    assert set(app.SCHEDULE["venue"]) <= set(app.VENUES["venue"])
    venue_sports = {sport for listed in app.VENUES["sports"] for sport in listed.split("|")}
    assert venue_sports <= set(app.SPORT_CHOICES)
    assert set(app.SCHEDULE["sport"]) == set(app.SPORT_CHOICES)


@pytest.mark.parametrize("selection", SELECTIONS)
def test_every_view_builds(selection):
    inputs = (list(selection.countries), list(selection.sports), list(selection.medal_types))
    assert len(app.dashboard(*inputs, app.DEFAULT_DAY)) == 15
    _, card = app.search_athletes("", *inputs)
    assert card


def test_search_and_profile():
    update, card = app.search_athletes("marchand leon", [], [], MEDAL_TYPES)
    assert update["choices"]
    assert "MARCHAND" in card.upper()


def test_profile_handles_missing_values():
    code = int(app.ATHLETES[app.ATHLETES["weight"].isna()]["code"].iloc[0])
    assert "Not available" in app.show_profile(code)
    assert "No athlete selected" in app.show_profile(None)


def test_saved_tables_give_the_same_views_as_raw_data():
    saved = load_processed()
    assert set(saved) == set(app.TABLES)
    for name, table in saved.items():
        assert len(table) == len(app.TABLES[name])
        assert list(table.columns) == list(app.TABLES[name].columns)
    assert saved["athletes"]["disciplines"].notna().all()
    assert str(saved["schedule"]["start"].dtype).startswith("datetime64")
