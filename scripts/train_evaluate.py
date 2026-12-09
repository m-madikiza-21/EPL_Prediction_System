"""Phase 4: walk-forward evaluation of the goal model (A), ML classifiers (B) and a blend,
then fit on everything and predict upcoming fixtures.

  python -m scripts.train_evaluate                 # 4 spec targets, all models (several minutes)
  python -m scripts.train_evaluate --fast          # LR + LightGBM + goal model only
  python -m scripts.train_evaluate --all-targets   # all 9 lines
"""
import argparse
import logging
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from epl import features as F  # noqa: E402
from epl.db import get_con, init_db, upsert  # noqa: E402
from epl.evaluate import iter_blocks, summarise  # noqa: E402
from epl.goal_model import HalfGoalModel  # noqa: E402
from epl.ml_models import ALL_MODELS, core_feature_columns, fit_predict  # noqa: E402

log = logging.getLogger("train")
SPEC_TARGETS = ["y_1h_o05", "y_1h_o15", "y_2h_o15", "y_ft_o25"]
ALL_TARGETS = [f"y_{p}_o{l}" for p in ("1h", "2h", "ft") for l in ("05", "15", "25")]
MIN_PRIOR = 5   # both teams need >= 5 earlier matches for a row to be used by the ML models


def parse_target(t: str):
    m = re.fullmatch(r"y_(1h|2h|ft)_o(\d)(\d)", t)
    return m.group(1).upper(), float(f"{m.group(2)}.{m.group(3)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--all-targets", action="store_true")
    ap.add_argument("--fast", action="store_true", help="only lr + lgbm + goal model")
    ap.add_argument("--predict-only", action="store_true",
                    help="skip the walk-forward backtest; just refit on all data and predict upcoming fixtures")
    ap.add_argument("--wide", action="store_true", help="use all f_ features instead of the core subset")
    ap.add_argument("--block-days", type=int, default=28)
    ap.add_argument("--min-train", type=int, default=250)
    ap.add_argument("--half-life", type=float, default=240.0)
    ap.add_argument("--ridge", type=float, default=3.0)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")

    con = get_con()
    init_db(con)
    matches, weather = F.load_inputs(con)
    feats = F.build_features(matches, weather)
    feats = feats.sort_values(["match_date", "kickoff_utc", "match_id"]).reset_index(drop=True)
    cols = core_feature_columns(feats, wide=args.wide)
    targets = ALL_TARGETS if args.all_targets else SPEC_TARGETS
    ml_models = ["lr", "lgbm", "vote"] if args.fast else ALL_MODELS
    log.info("%d features, targets=%s, ml models=%s", len(cols), targets, ml_models)

    fin = feats[feats.status == "FINISHED"].reset_index(drop=True)
    mfin = matches[matches.status == "FINISHED"].copy()
    mfin["match_date"] = pd.to_datetime(mfin["match_date"])
    usable = fin["f_home_n_prior"].ge(MIN_PRIOR) & fin["f_away_n_prior"].ge(MIN_PRIOR)
    stack_name = "vote" if args.fast else "stack"

    if not args.predict_only:
        rows = []
        for t0, tr_i, te_i in iter_blocks(fin["match_date"], args.min_train, args.block_days):
            tr, te = fin.loc[tr_i], fin.loc[te_i]
            gm = HalfGoalModel(args.half_life, args.ridge).fit(mfin[mfin.match_date < t0],
                                                             ref_date=t0 - pd.Timedelta(days=1))
            pa = gm.predict_frame(te)
            tru = tr[usable.loc[tr_i]]
            Xtr, Xte = tru[cols].to_numpy(float), te[cols].to_numpy(float)
            for tgt in targets:
                y_te = te[tgt].to_numpy(float)
                pb = fit_predict(Xtr, tru[tgt].to_numpy(float), Xte, ml_models)
                preds = {"baseline": np.full(len(te), tr[tgt].mean()), "goal_model": pa[tgt].to_numpy(),
                         **pb, "blend": 0.5 * pa[tgt].to_numpy() + 0.5 * pb[stack_name]}
                for name, p in preds.items():
                    rows += [(m, name, tgt, float(pi), float(yi)) for m, pi, yi in zip(te["match_id"], p, y_te)]
            log.info("block from %s: %d test matches (gamma=%.3f)", t0.date(), len(te), gm.gamma)

        oos = pd.DataFrame(rows, columns=["match_id", "model", "target", "p", "y"])
        con.execute("DELETE FROM oos_predictions")
        upsert(con, "oos_predictions", oos, ["match_id", "model", "target"])
        res = summarise(oos)
        pd.set_option("display.width", 200)
        for tgt, g in res.groupby("target"):
            print(f"\n=== {tgt}  (n={int(g['n'].iloc[0])}; lower logloss/brier is better; skill > 0 beats the base rate)")
            print(g.drop(columns=["target", "n"]).round(4).to_string(index=False))

    # ---- final fit on everything -> upcoming fixtures
    up = feats[feats.status == "SCHEDULED"]
    if up.empty:
        return
    gm = HalfGoalModel(args.half_life, args.ridge).fit(mfin, ref_date=mfin["match_date"].max())
    pa = gm.predict_frame(up)
    all_tr = fin[usable]
    out = []
    for tgt in targets:
        pb = fit_predict(all_tr[cols].to_numpy(float), all_tr[tgt].to_numpy(float), up[cols].to_numpy(float), ml_models)
        market, line = parse_target(tgt)
        for name, p in {"goal_model": pa[tgt].to_numpy(), stack_name: pb[stack_name],
                        "blend": 0.5 * pa[tgt].to_numpy() + 0.5 * pb[stack_name]}.items():
            out += [dict(match_id=m, model=name, market=market, line=line, p_over=float(pi))
                    for m, pi in zip(up["match_id"], p)]
    for tgt in set(ALL_TARGETS) - set(targets):               # goal model covers every line for free
        market, line = parse_target(tgt)
        out += [dict(match_id=m, model="goal_model", market=market, line=line, p_over=float(pi))
                for m, pi in zip(up["match_id"], pa[tgt])]
    upsert(con, "predictions", pd.DataFrame(out), ["match_id", "model", "market", "line"])
    show = up[["home", "away"]].copy()
    for tgt in ("y_1h_o05", "y_2h_o15", "y_ft_o25"):
        show[tgt.replace("y_", "A_")] = pa[tgt].round(3).to_numpy()
    print(f"\nUpcoming fixtures - goal-model probabilities (gamma={gm.gamma:.3f}):")
    print(show.to_string(index=False))


if __name__ == "__main__":
    main()
