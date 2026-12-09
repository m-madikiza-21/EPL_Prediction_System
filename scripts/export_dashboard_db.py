"""Copy just the tables the dashboard reads into a small standalone file (data/dashboard.duckdb).
That file is what gets committed and deployed; the full database and raw cache stay local.
  python -m scripts.export_dashboard_db"""
import sys
from pathlib import Path

import duckdb

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402

TABLES = ["matches", "features", "predictions", "oos_predictions", "market_odds_hist",
          "ctx_injuries", "ctx_lineups", "api_fixtures", "ingest_log"]


def export(src: Path = config.DB_PATH, dst: Path = config.DASHBOARD_DB) -> Path:
    src, dst = Path(src), Path(dst)
    if not src.exists():
        raise SystemExit(f"{src} not found - run the ingest and training scripts first.")
    for f in (dst, Path(str(dst) + ".wal")):
        f.unlink(missing_ok=True)
    con = duckdb.connect(str(dst))
    safe = src.as_posix().replace("'", "''")          # folder names such as "Bob's files" must not break the SQL
    con.execute(f"ATTACH '{safe}' AS src (READ_ONLY)")
    have = {r[0] for r in con.execute("SELECT table_name FROM duckdb_tables() WHERE database_name='src'").fetchall()}
    for t in TABLES:
        if t in have:
            con.execute(f"CREATE TABLE {t} AS SELECT * FROM src.{t}")
    con.execute("DETACH src")
    con.execute("CHECKPOINT")
    con.close()
    print(f"Wrote {dst} ({dst.stat().st_size / 1e6:.1f} MB)")
    return dst


if __name__ == "__main__":
    export()
