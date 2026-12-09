"""Create (or upgrade) the local DuckDB database: python -m scripts.init_db"""
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from epl.db import get_con, init_db  # noqa: E402
from config import DB_PATH  # noqa: E402

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    con = get_con()
    init_db(con)
    tables = [r[0] for r in con.execute("SHOW TABLES").fetchall()]
    print(f"Database ready at {DB_PATH} with {len(tables)} tables: {', '.join(tables)}")
