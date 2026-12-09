"""Run the whole data refresh. Safe to re-run: cached responses cost nothing.

  python -m scripts.ingest_all                     # everything (first run is slow: Understat shots)
  python -m scripts.ingest_all --skip-shots        # fast first pass, add shots later
  python -m scripts.ingest_all --max-shots 200     # fetch shots in small batches
  python -m scripts.ingest_all --seasons 3         # fewer past seasons
"""
import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import N_PAST_SEASONS, season_list  # noqa: E402
from epl.db import get_con, init_db  # noqa: E402
from epl.fetchers import api_football, clubelo, football_data, understat, weather  # noqa: E402

log = logging.getLogger("ingest")


def step(name, fn, *a, **kw):
    try:
        fn(*a, **kw)
    except Exception as e:  # one failing source must not block the others
        log.error("Step '%s' failed: %s", name, e)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seasons", type=int, default=N_PAST_SEASONS, help="completed seasons to load")
    ap.add_argument("--skip-shots", action="store_true")
    ap.add_argument("--max-shots", type=int, default=None)
    ap.add_argument("--with-understat", action="store_true",
                    help="opt in to Understat (currently blocked for scripts; off by default)")
    ap.add_argument("--skip-understat", action="store_true", help="(deprecated, now the default)")
    ap.add_argument("--skip-weather", action="store_true")
    ap.add_argument("--skip-elo", action="store_true")
    ap.add_argument("--skip-context", action="store_true", help="skip API-Football injuries/lineups")
    ap.add_argument("--lineups", action="store_true", help="also fetch lineups (use close to kickoff)")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")

    seasons = season_list(args.seasons)
    log.info("Seasons: %s", ", ".join(seasons))
    con = get_con()
    init_db(con)

    step("football-data", football_data.ingest, con, seasons)
    if args.with_understat and not args.skip_understat:
        step("understat-matches", understat.ingest_matches, con, seasons)
        if not args.skip_shots:
            step("understat-shots", understat.ingest_shots, con, args.max_shots)
    if not args.skip_weather:
        step("weather", weather.ingest, con, seasons)
    if not args.skip_elo:
        step("clubelo", clubelo.ingest, con)
    if not args.skip_context:
        step("api-football", api_football.ingest_context, con, 4, args.lineups)
    log.info("Done. Run: python -m scripts.check_data")


if __name__ == "__main__":
    main()
