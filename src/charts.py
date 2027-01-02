import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from src.filters import MEDAL_TYPES

MEDAL_COLORS = {"Gold": "#d4af37", "Silver": "#a8a9ad", "Bronze": "#cd7f32"}
GENDER_COLORS = {"Female": "#e4572e", "Male": "#2e86ab"}


def empty(message="No data for this selection"):
    figure = go.Figure()
    figure.add_annotation(text=message, showarrow=False, font={"size": 16}, x=0.5, y=0.5, xref="paper", yref="paper")
    figure.update_xaxes(visible=False)
    figure.update_yaxes(visible=False)
    return figure


def medal_table(medals, index):
    table = medals.groupby([index, "medal_type"]).size().unstack(fill_value=0)
    table = table.reindex(columns=MEDAL_TYPES, fill_value=0)
    table["Total"] = table.sum(axis=1)
    return table.sort_values(["Total", "Gold", "Silver"], ascending=False)


def medal_donut(medals):
    if medals.empty:
        return empty()
    counts = medals["medal_type"].value_counts().reindex(MEDAL_TYPES).dropna().reset_index()
    figure = px.pie(
        counts, names="medal_type", values="count", hole=0.55,
        color="medal_type", color_discrete_map=MEDAL_COLORS, title="Medal distribution",
    )
    figure.update_traces(textinfo="value+percent", sort=False)
    return figure


def top_countries(medals, limit=10):
    if medals.empty:
        return empty()
    table = medal_table(medals, "country").head(limit)
    present = [medal for medal in MEDAL_TYPES if table[medal].sum()]
    figure = px.bar(
        table.reset_index(), y="country", x=present, orientation="h",
        color_discrete_map=MEDAL_COLORS, title=f"Top {len(table)} medal standings",
    )
    figure.update_layout(barmode="stack", legend_title_text="", xaxis_title="Medals", yaxis_title="")
    figure.update_yaxes(autorange="reversed")
    return figure


def medal_map(medals):
    mapped = medals[medals["iso3"].fillna("") != ""]
    if mapped.empty:
        return empty()
    table = medal_table(mapped, "iso3")
    names = mapped.drop_duplicates("iso3").set_index("iso3")["country"]
    table = table.join(names).reset_index()
    figure = px.choropleth(
        table, locations="iso3", color="Total", hover_name="country",
        hover_data={"iso3": False, "Gold": True, "Silver": True, "Bronze": True, "Total": True},
        color_continuous_scale="YlOrRd", title="Medals by country",
    )
    figure.update_geos(showcountries=True, projection_type="natural earth", resolution=50)
    figure.update_layout(height=520, margin={"l": 0, "r": 0, "t": 50, "b": 0})
    return figure


def medal_hierarchy(medals):
    if medals.empty:
        return empty()
    table = medals.groupby(["continent", "country", "sport"]).size().reset_index(name="medals")
    figure = px.sunburst(
        table, path=["continent", "country", "sport"], values="medals",
        title="Continent, country and sport (click a segment to zoom)",
    )
    figure.update_traces(maxdepth=3)
    figure.update_layout(height=650)
    return figure


def grouped_medals(medals, index, title, limit=None):
    if medals.empty:
        return empty()
    table = medal_table(medals, index)
    if limit:
        table = table.head(limit)
    present = [medal for medal in MEDAL_TYPES if table[medal].sum()]
    figure = px.bar(
        table.reset_index(), x=index, y=present, barmode="group",
        color_discrete_map=MEDAL_COLORS, title=title,
    )
    figure.update_layout(legend_title_text="", xaxis_title="", yaxis_title="Medals")
    return figure


def age_violin(athletes):
    data = athletes.dropna(subset=["age"])
    if data.empty:
        return empty()
    figure = px.violin(
        data, x="gender", y="age", color="gender", box=True, points="outliers",
        color_discrete_map=GENDER_COLORS, title="Athlete age distribution",
    )
    figure.update_layout(showlegend=False, xaxis_title="", yaxis_title="Age")
    return figure


def age_by_sport(exploded, limit=15):
    data = exploded.dropna(subset=["age"])
    if data.empty:
        return empty()
    largest = data["sport"].value_counts().head(limit).index
    data = data[data["sport"].isin(largest)]
    figure = px.box(data, x="sport", y="age", title=f"Age by sport (up to {limit} largest)")
    figure.update_layout(xaxis_title="", yaxis_title="Age", height=450)
    return figure


def gender_donut(athletes):
    if athletes.empty:
        return empty()
    counts = athletes["gender"].value_counts().reset_index()
    figure = px.pie(
        counts, names="gender", values="count", hole=0.5,
        color="gender", color_discrete_map=GENDER_COLORS, title="Gender distribution",
    )
    figure.update_traces(textinfo="value+percent")
    return figure


def gender_by_continent(athletes):
    if athletes.empty:
        return empty()
    counts = athletes.groupby(["continent", "gender"]).size().reset_index(name="athletes")
    figure = px.bar(
        counts, x="continent", y="athletes", color="gender", barmode="group",
        color_discrete_map=GENDER_COLORS, title="Gender by continent",
    )
    figure.update_layout(legend_title_text="", xaxis_title="", yaxis_title="Athletes")
    return figure


def schedule_overview(schedule):
    if schedule.empty:
        return empty()
    spans = schedule.groupby(["sport", "day"]).agg(
        start=("start", "min"), end=("end", "max"), sessions=("start", "size"), medal_sessions=("event_medal", "sum")
    ).reset_index()
    spans["medal_day"] = (spans["medal_sessions"] > 0).map({True: "Medals awarded", False: "No medals"})
    figure = px.timeline(
        spans, x_start="start", x_end="end", y="sport", color="medal_day",
        color_discrete_map={"Medals awarded": "#d4af37", "No medals": "#2e86ab"},
        hover_data={"sessions": True}, title="Competition calendar",
    )
    figure.update_yaxes(categoryorder="category descending", title="")
    figure.update_layout(height=max(350, 22 * spans["sport"].nunique() + 120), legend_title_text="")
    return figure


def day_timeline(schedule, day):
    data = schedule[schedule["day"] == day]
    if data.empty:
        return empty()
    data = data.fillna({"event": "", "phase": ""})
    figure = px.timeline(
        data, x_start="start", x_end="end", y="sport", color="venue",
        hover_data=["event", "phase", "venue"], title=f"Sessions on {day} (Paris time)",
    )
    figure.update_yaxes(categoryorder="category descending", title="")
    figure.update_layout(height=max(350, 28 * data["sport"].nunique() + 150), legend_title_text="Venue")
    return figure


def venue_map(venues, schedule):
    if venues.empty:
        return empty("No venues for this selection")
    sessions = schedule.groupby("venue").size()
    data = venues.assign(
        sessions=venues["venue"].map(sessions).fillna(0).astype(int),
        sports=venues["sports"].str.replace("|", ", ", regex=False),
    )
    data["marker"] = data["sessions"].clip(lower=5)
    figure = px.scatter_map(
        data, lat="latitude", lon="longitude", hover_name="venue", size="marker", size_max=22,
        hover_data={"sports": True, "sessions": True, "source": True, "marker": False,
                    "latitude": False, "longitude": False},
        zoom=9.3, center={"lat": 48.86, "lon": 2.3}, map_style="open-street-map",
        title="Venues (zoom out to see venues outside Paris)",
    )
    figure.update_layout(height=600, margin={"l": 0, "r": 0, "t": 50, "b": 0})
    return figure


def standings_frame(medals):
    if medals.empty:
        return pd.DataFrame(columns=["country", *MEDAL_TYPES, "Total"])
    return medal_table(medals, "country").reset_index()
