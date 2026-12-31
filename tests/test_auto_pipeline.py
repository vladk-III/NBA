"""games_to_predict decides what gets logged, so it must never re-forecast or forecast a started game."""
from datetime import datetime, timezone

import pandas as pd
import pytest

pytest.importorskip("pymc")
pytest.importorskip("dash")


def test_games_to_predict():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parent.parent / "model"))
    import auto_pipeline as ap
    games = pd.DataFrame({"game_id": list("abcde"), "game_date": ["2026-12-30"] * 4 + ["2026-12-31"],
                          "tipoff_utc": ["2026-12-30T18:00Z", "2026-12-31T00:00Z", "2026-12-31T00:00Z", "2026-12-31T01:00Z",
                                         "2027-01-01T00:00Z"]})
    lines = pd.DataFrame({"game_id": list("abce"), "line_total": [220.5] * 4, "line_spread_home": [-3.5] * 4})
    now = datetime(2026, 12, 30, 20, tzinfo=timezone.utc)
    empty = pd.DataFrame({"game_id": [], "combined_total_mean": []})
    assert ap.games_to_predict(games, lines, empty, now) == ["b", "c"]     # a tipped, d has no line, e is tomorrow
    logged = pd.DataFrame({"game_id": ["b", "c"], "combined_total_mean": [221.0, None]})
    assert ap.games_to_predict(games, lines, logged, now) == ["c"]         # c was logged before its line came


def test_export_is_plain_json():
    import json
    import numpy as np
    import plotly.graph_objects as go
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parent.parent / "model"))
    import auto_pipeline as ap
    fig = go.Figure(go.Scattergl(y=[1.0, np.nan, 2.123456789]))   # a list; plotly packs arrays as base64, which plotly.js reads
    out = ap.figure(ap.plain({"figure": fig}))["figure"]
    assert out["data"][0]["type"] == "scatter" and out["data"][0]["y"] == [1.0, None, 2.1235]
    assert out["layout"]["template"] == ap.TEMPLATE
    json.dumps(out, allow_nan=False)


def test_freshness_times_are_eastern():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parent.parent / "model"))
    import auto_pipeline as ap
    assert ap.et("2026-12-31T17:03:00Z") == "Thu Dec 31, 12:03 PM ET"
    assert ap.et("2026-07-01T02:30:00+00:00") == "Tue Jun 30, 10:30 PM ET"
