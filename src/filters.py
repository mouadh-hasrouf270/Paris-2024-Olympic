from dataclasses import dataclass

MEDAL_TYPES = ["Gold", "Silver", "Bronze"]


@dataclass(frozen=True)
class Selection:
    countries: tuple = ()
    sports: tuple = ()
    medal_types: tuple = tuple(MEDAL_TYPES)

    @classmethod
    def from_inputs(cls, countries, sports, medal_types):
        return cls(tuple(countries or ()), tuple(sports or ()), tuple(medal_types or ()))

    @property
    def restricts_medals(self):
        return set(self.medal_types) != set(MEDAL_TYPES)


def explode_sports(athletes):
    exploded = athletes.assign(sport=athletes["disciplines"].str.split("|")).explode("sport")
    return exploded[exploded["sport"] != ""]


def filter_medals(medals, selection):
    result = medals[medals["medal_type"].isin(selection.medal_types)]
    if selection.countries:
        result = result[result["country_code"].isin(selection.countries)]
    if selection.sports:
        result = result[result["sport"].isin(selection.sports)]
    return result


def filter_athletes(athletes, medallists, selection):
    result = athletes
    if selection.countries:
        result = result[result["country_code"].isin(selection.countries)]
    if selection.sports:
        wanted = set(selection.sports)
        result = result[result["disciplines"].str.split("|").map(lambda sports: bool(wanted.intersection(sports)))]
    if selection.restricts_medals:
        winners = medallists[medallists["medal_type"].isin(selection.medal_types)]
        if selection.sports:
            winners = winners[winners["discipline"].isin(selection.sports)]
        result = result[result["code"].isin(winners["code_athlete"])]
    return result


def count_sports(athletes, selection):
    sports = explode_sports(athletes)["sport"]
    if selection.sports:
        sports = sports[sports.isin(selection.sports)]
    return sports.nunique()


def count_events(events, participation, medals, selection):
    if selection.restricts_medals:
        return len(filter_medals(medals, selection)[["sport", "event"]].drop_duplicates())
    result = events
    if selection.countries:
        result = participation[participation["country_code"].isin(selection.countries)]
    if selection.sports:
        result = result[result["sport"].isin(selection.sports)]
    return len(result[["sport", "event"]].drop_duplicates())


def selected_sports(athletes, selection):
    if selection.countries:
        entered = athletes[athletes["country_code"].isin(selection.countries)]
        sports = set(explode_sports(entered)["sport"])
        return sports & set(selection.sports) if selection.sports else sports
    return set(selection.sports) if selection.sports else None
