"""Build the leakage-free feature table:  python -m scripts.build_features"""
import logging
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from epl import features as F  # noqa: E402
from epl.db import get_con, init_db  # noqa: E402


def main(db_path=None):
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    con = get_con(db_path)
    init_db(con)
    matches, weather = F.load_inputs(con)
    if matches.empty:
        sys.exit("No matches in the database - run scripts.ingest_all first.")
    feats = F.build_features(matches, weather)
    F.save_features(con, feats)

    fc, tc = F.feature_columns(feats), F.target_columns(feats)
    fin = feats[feats.status == "FINISHED"]
    ready = fin[fin["f_home_n_prior"].ge(5) & fin["f_away_n_prior"].ge(5)]
    print(f"\nfeatures table: {len(feats)} rows ({len(fin)} finished, {len(feats) - len(fin)} upcoming)")
    print(f"{len(fc)} feature columns, {len(tc)} target columns")
    print(f"finished matches where both teams have >=5 prior matches (usable for training): {len(ready)}")
    print("\nTarget base rates (share of finished matches going Over):")
    rates = {c: round(float(fin[c].mean()), 3) for c in tc if "_o" in c}
    print(pd.Series(rates).unstack() if False else pd.Series(rates).to_string())
    miss = feats[fc].isna().mean().sort_values(ascending=False)
    print("\nMost-missing feature columns (share NaN, all rows):")
    print(miss.head(8).round(3).to_string())
    print("\nWeather coverage:", f"{feats['f_temp_c'].notna().mean():.0%}", "of matches")
    return feats


if __name__ == "__main__":
    main()
