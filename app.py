import gradio as gr

from src import charts, prediction_tab
from src.cleaning import load_tables
from src.filters import (
    MEDAL_TYPES,
    Selection,
    count_events,
    count_sports,
    explode_sports,
    filter_athletes,
    filter_medals,
    selected_sports,
)
from src.profile import profile_card

try:
    import spaces
except ImportError:
    spaces = None

if spaces:

    @spaces.GPU
    def zerogpu_startup_check():
        return True

MATCH_LIMIT = 100

TABLES = load_tables()

ATHLETES = TABLES["athletes"]
MEDALS = TABLES["medals"]
MEDALLISTS = TABLES["medallists"]
SCHEDULE = TABLES["schedule"]
VENUES = TABLES["venues"]

COUNTRY_CHOICES = [
    (f"{country} ({code})", code)
    for country, code in ATHLETES[["country", "country_code"]].drop_duplicates().sort_values("country").values.tolist()
]
SPORT_CHOICES = sorted(TABLES["events"]["sport"].unique())
DAYS = sorted(SCHEDULE["day"].unique())
DEFAULT_DAY = "2024-08-03"


def kpi_cards(items):
    cards = "".join(
        "<div style='flex:1;min-width:110px;padding:16px;text-align:center;border-radius:12px;"
        "border:1px solid var(--border-color-primary)'>"
        f"<div style='font-size:30px;font-weight:700'>{number:,}</div><div>{label}</div></div>"
        for label, number in items
    )
    return f"<div style='display:flex;gap:12px;flex-wrap:wrap'>{cards}</div>"


def overview(selection):
    athletes = filter_athletes(ATHLETES, MEDALLISTS, selection)
    medals = filter_medals(MEDALS, selection)
    cards = kpi_cards(
        [
            ("Athletes", len(athletes)),
            ("Countries", athletes["country_code"].nunique()),
            ("Sports", count_sports(athletes, selection)),
            ("Medals", len(medals)),
            ("Events", count_events(TABLES["events"], TABLES["participation"], MEDALS, selection)),
        ]
    )
    return cards, charts.medal_donut(medals), charts.top_countries(medals)


def world(selection):
    medals = filter_medals(MEDALS, selection)
    return (
        charts.medal_map(medals),
        charts.medal_hierarchy(medals),
        charts.grouped_medals(medals, "continent", "Medals by continent"),
        charts.grouped_medals(medals, "country", "Country comparison (top 15)", limit=15),
        charts.standings_frame(medals),
    )


def athlete_statistics(selection):
    athletes = filter_athletes(ATHLETES, MEDALLISTS, selection)
    exploded = explode_sports(athletes)
    if selection.sports:
        exploded = exploded[exploded["sport"].isin(selection.sports)]
    return (
        charts.age_violin(athletes),
        charts.gender_donut(athletes),
        charts.age_by_sport(exploded),
        charts.gender_by_continent(athletes),
    )


def find_athletes(query, selection):
    athletes = filter_athletes(ATHLETES, MEDALLISTS, selection)
    for word in (query or "").split():
        athletes = athletes[athletes["name"].str.contains(word, case=False, regex=False)]
    return athletes.sort_values("name").head(MATCH_LIMIT)


def show_profile(code):
    match = ATHLETES[ATHLETES["code"] == code]
    return profile_card(None if match.empty else match.iloc[0])


def search_athletes(query, countries, sports, medal_types):
    matches = find_athletes(query, Selection.from_inputs(countries, sports, medal_types))
    choices = [(f"{name} ({noc})", code) for name, noc, code in matches[["name", "country_code", "code"]].values.tolist()]
    first = choices[0][1] if choices else None
    return gr.update(choices=choices, value=first), show_profile(first)


def schedule_views(selection, day):
    schedule = SCHEDULE
    venues = VENUES
    sports = selected_sports(ATHLETES, selection)
    if sports is not None:
        schedule = schedule[schedule["sport"].isin(sports)]
        venues = venues[venues["sports"].str.split("|").map(lambda listed: bool(sports.intersection(listed)))]
    return charts.schedule_overview(schedule), charts.day_timeline(schedule, day), charts.venue_map(venues, schedule)


def dashboard(countries, sports, medal_types, day):
    selection = Selection.from_inputs(countries, sports, medal_types)
    return (*overview(selection), *world(selection), *athlete_statistics(selection), *schedule_views(selection, day))


def day_view(countries, sports, medal_types, day):
    return schedule_views(Selection.from_inputs(countries, sports, medal_types), day)[1]


def reset_filters():
    return [], [], MEDAL_TYPES


with gr.Blocks(title="Paris 2024 Olympics") as demo:
    gr.Markdown("# Paris 2024 Olympics Dashboard")
    with gr.Sidebar():
        gr.Markdown("## Filters")
        countries = gr.Dropdown(COUNTRY_CHOICES, value=[], multiselect=True, label="Country (NOC)")
        sports = gr.Dropdown(SPORT_CHOICES, value=[], multiselect=True, label="Sport")
        medal_types = gr.CheckboxGroup(MEDAL_TYPES, value=MEDAL_TYPES, label="Medal type")
        reset = gr.Button("Reset filters")

    with gr.Tabs():
        with gr.Tab("Overview"):
            cards = gr.HTML()
            with gr.Row():
                donut = gr.Plot(show_label=False)
                top_ten = gr.Plot(show_label=False)
        with gr.Tab("World"):
            world_map = gr.Plot(show_label=False)
            hierarchy = gr.Plot(show_label=False)
            by_continent = gr.Plot(show_label=False)
            by_country = gr.Plot(show_label=False)
            standings = gr.Dataframe(label="Medal standings", interactive=False)
        with gr.Tab("Athletes"):
            with gr.Row():
                query = gr.Textbox(label="Search by name", placeholder="Type part of a name")
                athlete = gr.Dropdown([], label=f"Athlete (first {MATCH_LIMIT} matches)", interactive=True)
            card = gr.HTML()
            with gr.Row():
                ages = gr.Plot(show_label=False)
                genders = gr.Plot(show_label=False)
            sport_ages = gr.Plot(show_label=False)
            continent_genders = gr.Plot(show_label=False)
        with gr.Tab("Schedule"):
            gr.Markdown(
                "The sport filter applies here. A country filter keeps the sports that country entered. "
                "The medal type filter does not apply to the schedule."
            )
            calendar = gr.Plot(show_label=False)
            day = gr.Dropdown(DAYS, value=DEFAULT_DAY, label="Day")
            sessions = gr.Plot(show_label=False)
            venues_plot = gr.Plot(show_label=False)
        with gr.Tab("Prediction"):
            prediction_tab.build(ATHLETES, MEDALLISTS)

    filters = [countries, sports, medal_types]
    outputs = [
        cards, donut, top_ten,
        world_map, hierarchy, by_continent, by_country, standings,
        ages, genders, sport_ages, continent_genders,
        calendar, sessions, venues_plot,
    ]

    gr.on(
        [demo.load, countries.change, sports.change, medal_types.change],
        dashboard, [*filters, day], outputs,
    )
    gr.on(
        [demo.load, query.change, countries.change, sports.change, medal_types.change],
        search_athletes, [query, *filters], [athlete, card],
    )
    athlete.input(show_profile, athlete, card)
    day.change(day_view, [*filters, day], sessions)
    reset.click(reset_filters, None, filters)


if __name__ == "__main__":
    demo.launch()
