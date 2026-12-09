"""Shows exactly what each data source returns from YOUR network (status, type, first bytes).
Run: python -m scripts.diagnose_http   and paste the output back if anything looks wrong."""
import sys
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import USER_AGENT  # noqa: E402

TESTS = [
    ("football-data CSV", "https://www.football-data.co.uk/mmz4281/2526/E0.csv", {}, {}),
    ("Understat league JSON", "https://understat.com/getLeagueData/EPL/2025",
     {"X-Requested-With": "XMLHttpRequest", "Referer": "https://understat.com/league/EPL/2025"}, {}),
    ("Understat league HTML page", "https://understat.com/league/EPL/2025", {}, {}),
    ("Open-Meteo archive (small)", "https://archive-api.open-meteo.com/v1/archive",
     {}, {"latitude": 51.55, "longitude": -0.11, "start_date": "2025-09-01", "end_date": "2025-09-02",
          "hourly": "temperature_2m", "timezone": "UTC"}),
    ("Open-Meteo forecast (small)", "https://api.open-meteo.com/v1/forecast",
     {}, {"latitude": 51.55, "longitude": -0.11, "hourly": "temperature_2m", "forecast_days": 1}),
    ("ClubElo http", "http://api.clubelo.com/Arsenal", {}, {}),
    ("ClubElo https", "https://api.clubelo.com/Arsenal", {}, {}),
]

for name, url, headers, params in TESTS:
    print(f"\n=== {name}\n{url}")
    try:
        r = requests.get(url, headers={"User-Agent": USER_AGENT, **headers}, params=params, timeout=15)
        body = r.text
        print(f"status={r.status_code} type={r.headers.get('content-type')} chars={len(body)}")
        print("first 200 chars:", repr(body[:200]))
        if "understat.com/league" in url and r.ok and "<html" in body[:500].lower():
            print("page mentions getLeagueData:", "getLeagueData" in body,
                  "| datesData:", "datesData" in body, "| JSON.parse:", "JSON.parse" in body)
    except Exception as e:
        print("FAILED:", type(e).__name__, str(e)[:200])
