"""Central configuration. Everything tweakable lives here."""
import os
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"          # cached HTTP responses (safe to delete, but re-downloading is slow)
DB_PATH = DATA_DIR / "epl.duckdb"   # the single local database

LEAGUE_DIV = "E0"                   # football-data.co.uk code for the Premier League
N_PAST_SEASONS = 2                  # completed seasons to load, in addition to the current one

USER_AGENT = "epl-value-dashboard/0.1 (personal, non-commercial research project)"

# API-Football free tier: ~100 requests/day. We stop well before that.
API_FOOTBALL_KEY = os.getenv("API_FOOTBALL_KEY", "")
API_FOOTBALL_DAILY_LIMIT = 100
API_FOOTBALL_SAFETY_MARGIN = 15
API_FOOTBALL_LEAGUE_ID = 39         # Premier League


def season_start_year(today: date | None = None) -> int:
    """Premier League seasons start in August: Dec 2026 -> 2026 (season 2026-27)."""
    today = today or date.today()
    return today.year if today.month >= 7 else today.year - 1


def season_name(start_year: int) -> str:
    return f"{start_year}-{str(start_year + 1)[-2:]}"


def current_season(today: date | None = None) -> str:
    return season_name(season_start_year(today))


def season_list(n_past: int = N_PAST_SEASONS, today: date | None = None) -> list[str]:
    start = season_start_year(today)
    return [season_name(y) for y in range(start - n_past, start + 1)]


def start_year_of(season: str) -> int:
    return int(season[:4])


def fd_code(season: str) -> str:
    """'2025-26' -> '2526' (football-data.co.uk folder name)."""
    y = start_year_of(season)
    return f"{str(y)[-2:]}{str(y + 1)[-2:]}"

# ---- dashboard (Phase 6)
DASHBOARD_DB = DATA_DIR / "dashboard.duckdb"       # slim read-only copy built by scripts/export_dashboard_db.py
MANUAL_ODDS_CSV = DATA_DIR / "manual_odds.csv"     # odds typed into the dashboard (best-effort persistence)
