import base64
import html

import pandas as pd

from src.cleaning import ROOT

PHOTOS = ROOT / "assets" / "athletes"


def initials_avatar(name):
    initials = "".join(part[0] for part in name.split()[:2]).upper()
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" width="140" height="140">'
        '<circle cx="70" cy="70" r="70" fill="#2e86ab"/>'
        '<text x="70" y="86" font-size="46" font-family="sans-serif" text-anchor="middle" fill="#ffffff">'
        f"{html.escape(initials)}</text></svg>"
    )
    return "data:image/svg+xml;base64," + base64.b64encode(svg.encode()).decode()


def photo_source(code, name):
    path = PHOTOS / f"{code}.jpg"
    if path.exists():
        return "data:image/jpeg;base64," + base64.b64encode(path.read_bytes()).decode()
    return initials_avatar(name)


def value(item, suffix=""):
    if pd.isna(item) or item == "":
        return "Not available"
    return html.escape(f"{item}{suffix}")


def whole(item, suffix):
    return value(item if pd.isna(item) else int(item), suffix)


def profile_card(athlete):
    if athlete is None:
        return "<p>No athlete selected.</p>"
    name = athlete["name_tv"] if pd.notna(athlete["name_tv"]) else athlete["name"]
    rows = [
        ("NOC", f"{value(athlete['country_code'])} - {value(athlete['country'])}"),
        ("Gender", value(athlete["gender"])),
        ("Age", whole(athlete["age"], " years")),
        ("Height", whole(athlete["height"], " cm")),
        ("Weight", whole(athlete["weight"], " kg")),
        ("Coach", value(athlete["coach"])),
        ("Disciplines", value(str(athlete["disciplines"]).replace("|", ", "))),
        ("Events", value(str(athlete["events"]).replace("|", ", "))),
    ]
    body = "".join(f"<tr><th style='text-align:left'>{label}</th><td>{text}</td></tr>" for label, text in rows)
    return (
        "<div style='display:flex;gap:24px;flex-wrap:wrap;align-items:flex-start;padding:16px;"
        "border:1px solid var(--border-color-primary);border-radius:12px'>"
        f"<img src='{photo_source(athlete['code'], name)}' alt='' width='140' height='140' "
        "style='border-radius:50%;object-fit:cover'>"
        f"<div style='flex:1;min-width:260px'><h2>{html.escape(name)}</h2><table>{body}</table></div></div>"
    )
