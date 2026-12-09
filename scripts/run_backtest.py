"""Phase 5: backtest on FT Over/Under 2.5.   python -m scripts.run_backtest [--model blend]"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from epl import backtest as B  # noqa: E402
from epl.db import get_con, init_db  # noqa: E402
from epl.evaluate import calibration_table  # noqa: E402
from epl.value import BetConfig  # noqa: E402

pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 30)


def save(con, name, df):
    con.register("_t", df)
    con.execute(f"CREATE OR REPLACE TABLE {name} AS SELECT * FROM _t")
    con.unregister("_t")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="blend", help="model whose bets are simulated and saved")
    ap.add_argument("--min-ev", type=float, default=0.03)
    ap.add_argument("--kelly", type=float, default=0.25)
    ap.add_argument("--cap", type=float, default=0.03)
    ap.add_argument("--price", default="b365", choices=list(B.PRICE_COLS))
    args = ap.parse_args()

    con = get_con()
    init_db(con)
    avail = [r[0] for r in con.execute(
        "SELECT DISTINCT model FROM oos_predictions WHERE target = ?", [B.TARGET]).fetchall()]
    if not avail:
        sys.exit("No out-of-sample predictions found - run scripts.train_evaluate first.")
    frames = {m: B.load_frame(con, m) for m in avail}

    print("\n=== 1. Is the model better than the market? (FT Over 2.5, out-of-sample)")
    print("    diff_vs_market < 0 means the model beats the de-vigged closing price; the CI is 95%.")
    cmp = B.compare_with_market(frames)
    print(cmp.round(4).to_string(index=False))

    df = frames[args.model]
    print(f"\n=== 2. Betting simulation for model '{args.model}' ({len(df)} matches with predictions)")
    print("    b365 = Bet365 price before kickoff (bettable); avgc = market-average closing price (hard mode).")
    sw = B.sweep(df, kelly_fraction=args.kelly, max_stake_frac=args.cap)
    cols = ["price", "min_ev", "n_bets", "hit_rate", "avg_odds", "avg_ev_claimed", "flat_roi",
            "roi_ci_low", "roi_ci_high", "mean_clv", "kelly_return", "kelly_max_dd"]
    sw["verdict"] = sw.apply(B.verdict, axis=1)
    print(sw[cols + ["verdict"]].round(4).to_string(index=False))

    cfg = BetConfig(min_ev=args.min_ev, kelly_fraction=args.kelly, max_stake_frac=args.cap)
    bets, summ = B.simulate(B.build_bets(df, args.price, cfg))
    print(f"\n=== 3. Chosen setting: price={args.price}, min EV={args.min_ev:.0%}, "
          f"{args.kelly:g}x Kelly capped at {args.cap:.0%}")
    if bets.empty:
        print("No bets triggered at this setting.")
    else:
        print({k: round(float(v), 4) for k, v in summ.items()})
        print("Verdict:", B.verdict(pd.Series(summ)))
        save(con, "backtest_bets", bets)
    save(con, "backtest_summary", sw)

    print(f"\n=== 4. Calibration of '{args.model}' on FT Over 2.5 (mean_pred should match observed)")
    print(calibration_table(df["y"], df["p"], 8).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
