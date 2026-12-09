"""Sanity report: row counts, coverage and data-quality checks. python -m scripts.check_data"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from epl.db import get_con  # noqa: E402


def show(con, title, sql):
    print(f"\n== {title}")
    print(con.execute(sql).df().to_string(index=False))


def main():
    con = get_con(read_only=True)
    show(con, "Matches per season", """
        SELECT season, COUNT(*) AS matches,
               SUM((status='FINISHED')::INT) AS finished,
               SUM((ht_hg IS NOT NULL)::INT) AS with_ht,
               ROUND(AVG(ft_hg+ft_ag),2) AS goals_pg,
               ROUND(AVG(ht_hg+ht_ag),2) AS goals_1h_pg,
               ROUND(AVG(h2_hg+h2_ag),2) AS goals_2h_pg
        FROM matches GROUP BY season ORDER BY season""")
    show(con, "FT O/U 2.5 odds coverage by column (finished matches)", """
        SELECT m.season, COUNT(*) AS finished,
               COUNT(o.b365_o25) AS b365, COUNT(o.pin_o25) AS pinnacle, COUNT(o.pinc_o25) AS pinnacle_close,
               COUNT(o.avg_o25) AS mkt_avg, COUNT(o.avgc_o25) AS mkt_avg_close
        FROM matches m LEFT JOIN market_odds_hist o USING (match_id)
        WHERE m.status='FINISHED' GROUP BY m.season ORDER BY m.season""")
    show(con, "Understat coverage", """
        SELECT u.season, COUNT(*) AS matches, SUM(u.is_result::INT) AS results,
               SUM((u.match_id IN (SELECT match_id FROM matches))::INT) AS linked,
               (SELECT COUNT(DISTINCT us_match_id) FROM understat_shots s
                 WHERE s.us_match_id IN (SELECT us_match_id FROM understat_matches x WHERE x.season=u.season)) AS with_shots
        FROM understat_matches u GROUP BY u.season ORDER BY u.season""")
    show(con, "Weather / Elo / context", """
        SELECT (SELECT COUNT(*) FROM weather) AS weather_rows,
               (SELECT COUNT(*) FROM elo) AS elo_rows,
               (SELECT COUNT(*) FROM ctx_injuries) AS injuries,
               (SELECT COUNT(*) FROM ctx_lineups) AS lineups""")
    # How good is the minute<=45 rule for 1H? Compare shot-derived 1H goals with real HT goals.
    show(con, "Understat 1H-goal check vs football-data HT goals (approximate; own goals/stoppage time cause gaps)", """
        WITH s AS (
          SELECT us_match_id, SUM(CASE WHEN team_side='h' AND minute<=45 AND result='Goal' THEN 1 ELSE 0 END) AS h1,
                              SUM(CASE WHEN team_side='a' AND minute<=45 AND result='Goal' THEN 1 ELSE 0 END) AS a1
          FROM understat_shots GROUP BY us_match_id)
        SELECT COUNT(*) AS matches,
               ROUND(AVG(((s.h1 = m.ht_hg) AND (s.a1 = m.ht_ag))::INT), 3) AS share_exact_match
        FROM understat_matches u JOIN s USING (us_match_id) JOIN matches m ON m.match_id = u.match_id
        WHERE m.ht_hg IS NOT NULL""")
    show(con, "Last ingest runs", "SELECT * FROM ingest_log ORDER BY run_at DESC LIMIT 12")


if __name__ == "__main__":
    main()
