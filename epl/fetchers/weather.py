"""Open-Meteo weather at kickoff (free, no API key, non-commercial use).

Past dates use the archive API; the last ~week and upcoming fixtures use the forecast API.
Per match we take the kickoff hour and the next hour (matches last ~2h): mean temperature,
humidity and wind, summed precipitation. One request per stadium covers its whole date range.

Caveat for modelling (Phase 3): history is observed weather, upcoming matches are forecasts.
"""
import logging
from datetime import date, timedelta

import pandas as pd

from epl.cache import cached_get, is_json
from epl.db import log_ingest, upsert
from epl.teams import STADIUMS

log = logging.getLogger(__name__)

ARCHIVE = "https://archive-api.open-meteo.com/v1/archive"
FORECAST = "https://api.open-meteo.com/v1/forecast"
HOURLY = "temperature_2m,relative_humidity_2m,precipitation,wind_speed_10m"
ARCHIVE_LAG_DAYS = 7


def seed_stadiums(con) -> None:
    df = pd.DataFrame([(t, *v) for t, v in STADIUMS.items()], columns=["team", "stadium", "lat", "lon"])
    upsert(con, "stadiums", df, ["team"])


def _hourly_to_df(payload: dict) -> pd.DataFrame:
    h = payload.get("hourly") or {}
    if "time" not in h:
        raise ValueError(f"Unexpected Open-Meteo payload: {str(payload)[:200]}")
    return pd.DataFrame({
        "time": pd.to_datetime(h["time"]),
        "temp_c": h["temperature_2m"],
        "humidity_pct": h["relative_humidity_2m"],
        "precip_mm": h["precipitation"],
        "wind_kmh": h["wind_speed_10m"],
    })


def fetch_hourly(lat: float, lon: float, start: date, end: date, today: date | None = None) -> pd.DataFrame:
    today = today or date.today()
    cutoff = today - timedelta(days=ARCHIVE_LAG_DAYS)
    frames = []
    base = {"latitude": round(lat, 4), "longitude": round(lon, 4), "hourly": HOURLY, "timezone": "UTC"}
    if start <= cutoff:
        r = cached_get(ARCHIVE, params={**base, "start_date": start.isoformat(),
                                        "end_date": min(end, cutoff).isoformat()},
                       ttl_hours=24 * 30, kind="openmeteo", min_interval=1.0, validate=is_json)
        frames.append(_hourly_to_df(r.json()).assign(source="archive"))
    if end > cutoff:
        s = max(start, cutoff + timedelta(days=1))
        past_days = min(92, max(0, (today - s).days))
        forecast_days = min(16, max(1, (end - today).days + 1))
        r = cached_get(FORECAST, params={**base, "past_days": past_days, "forecast_days": forecast_days},
                       ttl_hours=3, kind="openmeteo", min_interval=1.0, validate=is_json)
        frames.append(_hourly_to_df(r.json()).assign(source="forecast"))
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames).drop_duplicates("time", keep="first").set_index("time").sort_index()


def weather_at(hourly: pd.DataFrame, kickoff_utc: pd.Timestamp) -> dict | None:
    t0 = kickoff_utc.round("h")
    w = hourly.loc[t0: t0 + pd.Timedelta(hours=1)]
    w = w.dropna(subset=["temp_c"])
    if w.empty:
        return None
    return {
        "temp_c": float(w["temp_c"].mean()),
        "humidity_pct": float(w["humidity_pct"].mean()),
        "precip_mm": float(w["precip_mm"].sum()),
        "wind_kmh": float(w["wind_kmh"].mean()),
        "source": str(w["source"].iloc[0]),
    }


def ingest(con, seasons: list[str], today: date | None = None) -> None:
    today = today or date.today()
    seed_stadiums(con)
    placeholders = ",".join("?" for _ in seasons)
    todo = con.execute(f"""
        SELECT m.match_id, m.home, m.kickoff_utc, m.status
        FROM matches m
        WHERE m.kickoff_utc IS NOT NULL AND m.season IN ({placeholders})
          AND m.kickoff_utc < now() + INTERVAL 15 DAY
          AND (m.status = 'SCHEDULED'
               OR m.match_id NOT IN (SELECT match_id FROM weather)
               OR m.match_id IN (SELECT match_id FROM weather WHERE source = 'forecast'))
    """, seasons).df()
    if todo.empty:
        log_ingest(con, "weather", None, 0, "nothing to do")
        return
    stadiums = {r.team: (r.lat, r.lon) for r in con.execute("SELECT * FROM stadiums").df().itertuples()}
    rows = []
    for home, grp in todo.groupby("home"):
        if home not in stadiums:
            log.warning("No stadium coordinates for %r - add to epl/teams.py STADIUMS", home)
            continue
        lat, lon = stadiums[home]
        k = pd.to_datetime(grp["kickoff_utc"])
        try:
            hourly = fetch_hourly(lat, lon, k.min().date(), k.max().date(), today)
        except Exception as e:
            log.warning("Weather failed for %s: %s", home, e)
            continue
        for rec in grp.itertuples():
            w = weather_at(hourly, pd.Timestamp(rec.kickoff_utc))
            if w:
                rows.append({"match_id": rec.match_id, "kickoff_utc": rec.kickoff_utc, **w})
    df = pd.DataFrame(rows)
    n = upsert(con, "weather", df, ["match_id"]) if not df.empty else 0
    log_ingest(con, "weather", None, n, f"of {len(todo)} candidate matches")
