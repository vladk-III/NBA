import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "model"))
import nba_model_core as core  # noqa: E402

HISTORICAL = Path(__file__).parent.parent / "data" / "historical_nba_cumulative_stats.csv"


@pytest.fixture(scope="module")
def hist():
    h = pd.read_csv(HISTORICAL, dtype={"game_id": str})
    return h[h["season"] == "2025-26"].reset_index(drop=True)


def test_side_stats_derivations(hist):
    s = core.side_stats(hist, "home")
    row = hist.iloc[200]
    oreb = row["home_REB/G"] - row["home_D_REB/G"]
    assert s.loc[200, "opp_pts"] == pytest.approx(row["home_PTS/G"] - row["home_plus"])
    assert s.loc[200, "poss"] == pytest.approx(row["home_FGA/G"] - oreb + row["home_TO/G"] + 0.44 * row["home_FTA/G"])


def test_shrinkage_and_first_game(hist):
    prior = core.league_prior(hist)
    assert 95 < prior["poss"] < 110 and 105 < prior["pts"] < 125
    f = core.build_features(hist, prior)
    first = f[f["home_games"] == 0].iloc[0]
    # A team with no games gets exactly the league average, not the CSV's zeros.
    assert first["home_pace"] == pytest.approx(prior["poss"])
    assert first["home_ortg"] == pytest.approx(prior["rtg"])
    shrunk = core.shrink([120.0], [10], 110.0, k=10)
    assert shrunk.iloc[0] == pytest.approx(115.0)


def test_rest_days_from_schedule(hist):
    f = core.build_features(hist)
    assert f["home_rest"].between(1, core.REST_CAP).all()
    assert f["home_b2b"].isin([0, 1]).all()
    assert 0.1 < f["home_b2b"].mean() < 0.3  # NBA teams play roughly 14-18 back-to-backs a season


def test_devig_and_prices():
    assert core.devig_pair([-110], [-110]).iloc[0] == pytest.approx(0.5)
    p = core.devig_pair([-150], [130]).iloc[0]
    assert 0.55 < p < 0.6
    assert core.american_to_decimal([150]).iloc[0] == pytest.approx(2.5)
    assert core.bet_profit(True, -110) == pytest.approx(100 / 110)
    assert core.bet_profit(False, 150) == -1.0
    assert core.bet_profit(None, -110) == 0.0


def _snap(gid, book, total, over, under, spread, label="morning", ts="2026-10-21T15:23:00Z"):
    return {"snapshot_utc": ts, "snapshot_label": label, "game_id": gid, "bookmaker": book,
            "total": total, "over_price": over, "under_price": under, "spread_home": spread,
            "spread_home_price": -110, "spread_away_price": -110}


def test_market_lines_consensus_and_best_price():
    odds = pd.DataFrame([_snap("g1", "dk", 224.5, -110, -110, -4.5), _snap("g1", "fd", 224.5, -105, -115, -4.5),
                         _snap("g1", "mgm", 225.5, -110, -110, -5.5),
                         _snap("g1", "dk", 230.5, -110, -110, -6.5, ts="2026-10-21T10:00:00Z")])  # older, ignored
    m = core.market_lines(odds).set_index("game_id").loc["g1"]
    assert m["line_total"] == 224.5 and m["line_spread_home"] == -4.5 and m["n_books"] == 3
    assert m["best_over_price"] == -105 and m["best_under_price"] == -110
    assert core.market_lines(odds, "closing").empty


def test_results_and_clv():
    assert core.total_result(225, 224.5) == "over" and core.total_result(224, 224) == "push"
    assert core.spread_result(5, -4.5) == "home_cover" and core.spread_result(4, -4.5) == "away_cover"
    assert core.clv_points("total", "over", 224.5, 226.5) == 2.0
    assert core.clv_points("total", "under", 224.5, 226.5) == -2.0
    assert core.clv_points("spread", "home_cover", 4.5, 6.0) == 1.5   # implied home margin moved toward home


def test_bps_learns_the_better_agent():
    rng = np.random.default_rng(0)
    truth = rng.normal(225, 15, 400)
    good = truth + rng.normal(0, 3, 400)
    bad = 225 + rng.normal(0, 15, 400)
    meh = truth + rng.normal(0, 12, 400)
    df = pd.DataFrame({"game_id": range(400), "game_date": pd.date_range("2026-10-21", periods=400).astype(str),
                       "y": truth, "a": good, "b": bad, "c": meh, "sa": 3.0, "sb": 15.0, "sc": 12.0})
    fit = core.fit_bps(df, ["a", "b", "c"], ["sa", "sb", "sc"], "y", 300, 0.99, 0.99, seed=1)
    theta = fit["theta_mean"]
    assert theta[1] > theta[2] and theta[1] > theta[3]
    h = fit["history"]
    assert len(h["theta"]) == len(h["ess"]) == len(h["game_date"]) == 400
    assert h["theta"][-1] == pytest.approx(fit["theta_mean"])
    flt = core.BPSFilter.from_state(fit["state"])
    pred = flt.predict([230, 225, 228], [3, 15, 12], 4000)
    assert abs(pred["mean"] - 230) < 4


def test_backtest_profit_and_clv():
    draws = np.sort(np.random.default_rng(1).normal(230, 5, 2000))
    prep = pd.DataFrame([{
        "game_id": "g1", "_total_sorted": draws, "_margin_sorted": None,
        "line_total": 220.5, "line_implied_home_margin": np.nan, "actual_total": 231, "actual_margin": 3,
        "total_result": "over", "spread_result": None, "best_over_price": 100, "best_under_price": -120,
        "close_total": 222.5, "close_implied_home_margin": np.nan,
        "best_home_price": np.nan, "best_away_price": np.nan}])
    bt = core.backtest(prep, 0.6)
    t = bt["total"]
    assert t["n_bets"] == 1 and t["win_rate"] == 100.0
    assert t["units"] == pytest.approx(1.0)      # +100 pays even money
    assert t["avg_clv"] == pytest.approx(2.0)    # line moved 220.5 -> 222.5 toward the over
    assert t["breakeven"] == pytest.approx(50.0)
    assert bt["spread"]["n_bets"] == 0


def test_ev_choice_math():
    # Model says 60% over / 40% under on a 220.5 line; over at -110 pays 0.909 per unit.
    draws = np.sort(np.concatenate([np.full(600, 225.0), np.full(400, 215.0)]))
    c = core.ev_choice(draws, 220.5, -110, -110)
    assert c["side"] == "HIGH" and c["p_win"] == pytest.approx(0.6)
    assert c["ev"] == pytest.approx(0.6 * 100 / 110 - 0.4)          # +14.5 cents per unit
    assert c["breakeven"] == pytest.approx(110 / 210)
    b = 100 / 110
    assert c["kelly"] == pytest.approx(min((b * 0.6 - 0.4) / b * 0.25, core.KELLY_CAP))
    # A whole-number line with draws landing on it: pushes return the stake, so they don't count as losses.
    pushy = np.sort(np.concatenate([np.full(500, 221.0), np.full(300, 225.0), np.full(200, 215.0)]))
    c2 = core.ev_choice(pushy, 221.0, -110, -110)
    assert c2["side"] == "HIGH" and c2["ev"] == pytest.approx(0.3 * 100 / 110 - 0.2)
    # A coin flip at -110 is negative EV on both sides.
    flat = np.sort(np.concatenate([np.full(500, 225.0), np.full(500, 215.0)]))
    assert core.ev_choice(flat, 220.5, -110, -110)["ev"] < 0
    assert core.ev_choice(None, 220.5, -110, -110) is None


def test_backtest_ev_rule():
    draws = np.sort(np.concatenate([np.full(600, 225.0), np.full(400, 215.0)]))   # 60% over
    base = {"_margin_sorted": None, "line_implied_home_margin": np.nan, "actual_margin": 3,
            "spread_result": None, "best_home_price": np.nan, "best_away_price": np.nan,
            "close_implied_home_margin": np.nan, "best_under_price": -110, "close_total": 221.5}
    prep = pd.DataFrame([
        {**base, "game_id": "g1", "_total_sorted": draws, "line_total": 220.5, "actual_total": 230,
         "total_result": "over", "best_over_price": -110},
        {**base, "game_id": "g2", "_total_sorted": draws, "line_total": 220.5, "actual_total": 210,
         "total_result": "under", "best_over_price": -110},
        # Same model view but a terrible price: EV = 0.6 * 0.4 - 0.4 < 0, so no bet.
        {**base, "game_id": "g3", "_total_sorted": draws, "line_total": 220.5, "actual_total": 230,
         "total_result": "over", "best_over_price": -250},
    ])
    bt = core.backtest(prep, rule="ev", min_ev=0.03)
    t = bt["total"]
    assert t["n_games"] == 3 and t["n_bets"] == 2 and t["win_rate"] == 50.0
    assert t["units"] == pytest.approx(100 / 110 - 1)
    assert t["avg_ev"] == pytest.approx((0.6 * 100 / 110 - 0.4) * 100)
    assert t["avg_clv"] == pytest.approx(1.0)
    # A higher bar than the edge on offer means no bets at all.
    assert core.backtest(prep, rule="ev", min_ev=0.20)["total"]["n_bets"] == 0
    # The interval rule ignores price and is unaffected by min_ev.
    assert core.backtest(prep, 0.5, rule="interval")["total"]["n_games"] == 3


def test_colab_files_are_in_sync_with_the_modules():
    """nba_dashboard_colab.py and NBA_Dashboard.ipynb are generated from the module files; rebuild
    them after editing: python model/build_colab.py"""
    import json
    import build_colab
    code, nb = build_colab.build(write=False)
    assert build_colab.OUT_PY.read_text() == code, "Stale: run python model/build_colab.py"
    assert build_colab.OUT_NB.read_text() == nb, "Stale: run python model/build_colab.py"
    cells = json.loads(nb)["cells"]
    assert [c["cell_type"] for c in cells].count("code") == 1   # one code block, like the NFL dashboard


def _kalshi(gid, line, bid, ask, last, volume, label="morning", ts="2026-10-21T15:23:00Z"):
    return {"snapshot_utc": ts, "snapshot_label": label, "game_id": gid, "line": line, "yes_bid": bid,
            "yes_ask": ask, "last_price": last, "volume": volume}


def test_kalshi_implied_total():
    rows = [_kalshi("g1", 224.5, 49, 51, 50, 500),     # 50/50 at 224.5 -> implies exactly 224.5
            _kalshi("g1", 220.5, 1, 99, 80, 0),        # spread too wide: priced from the last trade instead
            _kalshi("g1", 240.5, 1, 2, 1, 900),        # priced at under 2 cents: dropped
            _kalshi("g1", 230.5, 20, 22, 21, 10, ts="2026-10-21T10:00:00Z"),   # older snapshot: ignored
            _kalshi("g2", 218.5, 59, 61, 60, 0),       # one line at 60% over -> median above the line
            _kalshi("g3", 222.5, 49, 51, 50, 50, label="closing")]
    k = core.kalshi_lines(pd.DataFrame(rows)).set_index("game_id")
    assert set(k.index) == {"g1", "g2"} and k.loc["g1", "kalshi_n_lines"] == 2
    from statistics import NormalDist
    z80, z60 = NormalDist().inv_cdf(0.8), NormalDist().inv_cdf(0.6)
    w_mid, w_last = 0.25 * 501, 0.8 * 0.2 * 1
    expected = (w_mid * 224.5 + w_last * (220.5 + core.KALSHI_SIGMA * z80)) / (w_mid + w_last)
    assert k.loc["g1", "kalshi_total"] == pytest.approx(expected)
    assert 224.5 < k.loc["g1", "kalshi_total"] < 224.6      # the liquid 50/50 line dominates
    assert k.loc["g2", "kalshi_total"] == pytest.approx(218.5 + core.KALSHI_SIGMA * z60)
    assert core.kalshi_lines(pd.DataFrame(rows), "closing").set_index("game_id").loc["g3", "kalshi_total"] == 222.5
    assert core.kalshi_lines(pd.DataFrame()).empty and core.kalshi_lines(None).empty


def test_kalshi_implied_home_margin():
    base = {"snapshot_utc": "2026-10-21T19:20:00Z", "snapshot_label": "closing", "game_id": "g1",
            "home_team_abbreviation": "NYK", "away_team_abbreviation": "BOS", "yes_bid": np.nan, "yes_ask": np.nan}
    rows = [{**base, "team": "NYK", "line": 3.5, "last_price": 50, "volume": 0},    # NYK by 3.5 is a coin flip
            {**base, "team": "BOS", "line": 1.5, "last_price": 50, "volume": 0},    # ...and so is BOS by 1.5
            {**base, "team": "LAL", "line": 1.5, "last_price": 50, "volume": 999},  # not in the game: ignored
            {**base, "game_id": "g2", "team": "BOS", "line": 6.5, "last_price": 40, "volume": 0}]
    k = core.kalshi_lines(pd.DataFrame(rows), "closing", "spread").set_index("game_id")
    assert list(k.columns) == ["kalshi_home_margin", "kalshi_spread_volume", "kalshi_spread_n_lines"]
    assert k.loc["g1", "kalshi_home_margin"] == pytest.approx((3.5 - 1.5) / 2)   # equal weights: average of +3.5 and -1.5
    assert k.loc["g1", "kalshi_spread_n_lines"] == 2
    from statistics import NormalDist
    # BOS by over 6.5 at 40% -> BOS median margin 6.5 + 12.5 z(0.4), so the home margin is its negative.
    assert k.loc["g2", "kalshi_home_margin"] == pytest.approx(-(6.5 + core.KALSHI_SPREAD_SIGMA * NormalDist().inv_cdf(0.4)))
    assert core.kalshi_lines(pd.DataFrame(rows), "morning", "spread").empty


def test_moneyline_result_and_win_prob_calibration():
    assert core.ml_result(3) == "home_win" and core.ml_result(-1) == "away_win" and core.ml_result(np.nan) is None
    assert core.prob_to_american(0.6) == "-150" and core.prob_to_american(0.4) == "+150"
    g = pd.DataFrame({"model_prob_home_win": [0.62, 0.64, 0.35, 0.9], "ml_result": ["home_win", "away_win", "away_win", "home_win"],
                      "model_prob_over": [0.58, 0.41, 0.56, 0.5], "total_result": ["over", "over", "push", "under"],
                      "best_over_price": [100, -110, -110, -110], "best_under_price": [-110] * 4})
    ml = core.accuracy_by_win_prob(g, "moneyline")
    row = ml["table"].set_index("Pred Win %")
    # 0.35 at home is a 65% call on the away side.
    assert ml["n"] == 4 and row.loc["60–65%", "Games"] == 2 and row.loc["65–70%", "Actual Win %"] == 100.0
    assert row.loc["60–65%", "Actual Win %"] == 50.0
    tot = core.accuracy_by_win_prob(g, "total")
    assert tot["n"] == 3                                        # the push is left out
    assert tot["table"].set_index("Pred Win %").loc["55–60%", "Flat ROI %"] == 0.0   # one win at +100, one loss


def _ml_odds():
    row = {"snapshot_label": "morning", "snapshot_utc": "2026-12-30T15:00:00Z", "game_id": "g"}
    return pd.DataFrame([{**row, "bookmaker": "a", "ml_home": -150, "ml_away": 130}, {**row, "bookmaker": "b", "ml_home": -140, "ml_away": 120},
                         {**row, "bookmaker": "c", "ml_home": 100, "ml_away": 100, "snapshot_utc": "2026-12-30T10:00:00Z"}])


def test_ml_lines_and_prices():
    m = core.ml_lines(_ml_odds()).iloc[0]
    assert m["best_home_ml"] == -140 and m["best_away_ml"] == 130      # the older snapshot is ignored
    a, b = 0.6 / (0.6 + 100 / 230), (140 / 240) / (140 / 240 + 100 / 220)
    assert m["book_prob_home"] == pytest.approx((a + b) / 2)
    assert core.bet_at_or_better(0.6) == -150 and core.bet_at_or_better(0.4) == 150 and core.bet_at_or_better(0.5) == 100
    for p in (0.31, 0.5, 0.58, 0.77):                                  # exactly at the limit still pays 3%; one worse doesn't
        price = core.bet_at_or_better(p, 0.03)
        ev = lambda x: p * core.american_to_decimal([x]).iloc[0] - 1  # noqa: E731
        worse = price - 1 if price != 100 else -101
        assert ev(price) >= 0.03 - 1e-9 > ev(worse)
    c = core.ml_choice(0.55, -140, 130)
    assert c["side"] == "away" and c["ev"] == pytest.approx(0.45 * 2.3 - 1)
    assert core.ml_choice(np.nan, -140, 130) is None


def test_ml_trust_follows_the_record_and_never_looks_ahead():
    rng = np.random.default_rng(3)
    truth, other = rng.uniform(0.2, 0.8, 1500), rng.uniform(0.2, 0.8, 1500)
    won = rng.random(1500) < truth
    assert core.fit_ml_trust(truth, other, won) > 0.85 and core.fit_ml_trust(other, truth, won) < 0.15
    assert core.fit_ml_trust([], [], []) == core.ML_TRUST_PRIOR[0]
    assert core.adjust_win_prob(0.7, 0.5, 0.0) == pytest.approx(0.5) and core.adjust_win_prob(0.7, 0.5, 1.0) == pytest.approx(0.7)
    df = pd.DataFrame({"game_date": np.repeat([f"2026-11-{d:02d}" for d in range(1, 31)], 50), "model_prob_home_win": truth, "book_prob_home": other,
                       "ml_result": np.where(won, "home_win", "away_win")})
    t = core.walk_forward_trust(df)
    assert t.iloc[0] == core.ML_TRUST_PRIOR[0]
    changed = df.copy()
    changed.loc[changed["game_date"] >= "2026-11-15", "ml_result"] = "home_win"
    same = df["game_date"] <= "2026-11-15"                             # that day's own results must not count either
    pd.testing.assert_series_equal(core.walk_forward_trust(changed)[same], t[same])


def test_winner_tracker():
    g = pd.DataFrame({"game_id": list("abcd"), "game_date": ["2026-12-01"] * 4, "home_team": list("HHHH"), "away_team": list("AAAA"),
                      "model_prob_home_win": [0.6, 0.4, 0.7, 0.5], "book_prob_home": [0.4, 0.6, 0.8, 0.6],
                      "ml_result": ["home_win", "home_win", "away_win", "home_win"]})
    t = core.winner_tracker(g)
    assert t["game_id"].tolist() == list("abc")                        # the model has no favorite in d
    assert t["model_right"].tolist() == [True, False, False] and t["book_right"].tolist() == [False, True, False]
    assert t["lead"].tolist() == [1, 0, 0]
