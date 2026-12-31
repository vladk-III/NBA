#!/usr/bin/env python3
"""Train, fit BPS, predict and publish without anyone pressing a button (GitHub Actions).

  python model/auto_pipeline.py --site app-data

1 Train A, B, C on every final game  2 Fit BPS on the graded predictions  3 Forecast today's games that
have a line, haven't tipped off and aren't logged yet  4 Export the dashboard for the web app / APK.

A game is forecast once: the first forecast made with a line is the one that gets graded.
The export calls the dashboard's own render functions, so the app shows the same UI as Colab.
"""
import argparse
import json
import logging
import math
import os
import pickle
import re
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("NBA_STATE_DIR", str(ROOT / "NBA_Betting_Engine"))
os.environ.setdefault("NBA_PREDICTIONS_PATH", str(ROOT / "data" / "predictions_history.csv"))
sys.path.insert(0, str(ROOT / "model"))
os.chdir(ROOT)

import numpy as np
import pandas as pd

import nba_dashboard as dash_app

core = dash_app.core
LOG = logging.getLogger("auto_pipeline")
KEEP_BUILDS = 2   # the previous build stays up while phones still hold a cached pointer to it


def read_history() -> pd.DataFrame:
    path = dash_app.PREDICTIONS_HISTORY_PATH
    return pd.read_csv(path, dtype={"game_id": str}) if path.exists() else pd.DataFrame(columns=dash_app.HISTORY_COLS)


def games_to_predict(games: pd.DataFrame, lines: pd.DataFrame, history: pd.DataFrame, now: datetime) -> list[str]:
    today = now.astimezone(dash_app.EASTERN).strftime("%Y-%m-%d")
    slate = games[(games["game_date"] == today) & (pd.to_datetime(games["tipoff_utc"], utc=True) > pd.Timestamp(now))]
    lined = lines.dropna(subset=["line_total", "line_spread_home"])["game_id"].astype(str)
    done = history.loc[history["combined_total_mean"].notna(), "game_id"]
    return sorted(set(slate["game_id"].astype(str)) & set(lined) - set(done))


def slate_store(history: pd.DataFrame) -> dict | None:
    """Today's logged forecasts, or the most recent day's, in the shape the Forecast tab reads."""
    if history.empty:
        return None
    day = history["game_date"].max()
    rows = history[history["game_date"] == day].reset_index(drop=True)
    return {"ok": True, "date": day, "data": rows.to_json(orient="records")}


# --------------------------------------------------------------------------------------- export
def plain(o):
    """Dash components, figures and numpy values as plain JSON; floats to 5 significant digits."""
    if hasattr(o, "to_plotly_json"):
        return plain(o.to_plotly_json())
    if isinstance(o, dict):
        d = {str(k): plain(v) for k, v in o.items()}
        if d.get("type") == "scattergl":     # not in the small plotly.js bundle the app ships
            d["type"] = "scatter"
        return d
    if isinstance(o, (list, tuple, np.ndarray, pd.Series)):
        return [plain(v) for v in o]
    if isinstance(o, (bool, np.bool_)):
        return bool(o)
    if isinstance(o, (int, np.integer)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        return float(f"{o:.5g}") if math.isfinite(o) else None
    if o is None or o is pd.NA or o is pd.NaT:
        return None
    return str(o)


AXIS = {"ticks": "", "automargin": True, "title": {"standoff": 15}}
# The parts of plotly's default template that show through the dashboard's theme; the whole template is 7 KB per chart.
TEMPLATE = {"layout": {"title": {"x": 0.05}, "xaxis": AXIS, "yaxis": AXIS}}


def figure(tree):
    """Swap the default template in every figure for TEMPLATE."""
    if isinstance(tree, dict):
        if isinstance(tree.get("data"), list) and isinstance(tree.get("layout"), dict):
            tree["layout"]["template"] = TEMPLATE
        else:
            for v in tree.values():
                figure(v)
    elif isinstance(tree, list):
        for v in tree:
            figure(v)
    return tree


def et(when) -> str:
    """'Thu Dec 31, 12:03 PM ET'"""
    return pd.Timestamp(when).tz_convert(dash_app.EASTERN).strftime("%a %b %-d, %-I:%M %p ET")


def data_collected_at() -> str | None:
    """When the collector last saved something new; before it kept that, the latest odds snapshot."""
    stamp = Path("data/last_collected.json")
    if stamp.exists():
        return json.loads(stamp.read_text())["collected_at"]
    _, odds = dash_app.load_data(fresh=False)
    return None if odds.empty else odds["snapshot_utc"].max()


FRESHNESS_CSS = """
.freshness { display: flex; flex-wrap: wrap; gap: 4px 18px; margin: -10px 0 18px; font-size: 13px; color: var(--soft); }
.freshness b { color: var(--text); font-weight: 600; }
"""


def layout_with_freshness(trained_at) -> dict:
    """The dashboard's page with a line under the header, on every tab, saying how current it is."""
    html, collected = dash_app.html, data_collected_at()
    page = plain(dash_app.app.layout)
    line = html.Div([html.Span(["Data last collected ", html.B(et(collected) if collected else "—")]),
                     html.Span(["Models last run ", html.B(et(trained_at))])], className="freshness")
    page["props"]["children"].insert(1, plain(line))
    return page


def slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", text).strip("_")


def export_site(out: Path, status: dict, now: datetime) -> str:
    """Write out/<build>/*.json and point out/meta.json at it."""
    d = dash_app
    build = now.strftime("%Y%m%d-%H%M%S")
    root = out / build
    root.mkdir(parents=True)

    def write(name, obj):
        (root / f"{name}.json").write_text(json.dumps(figure(plain(obj)), ensure_ascii=False, separators=(",", ":")))

    with open(d.BUNDLE_PATH, "rb") as f:
        trained_at = pickle.load(f)["trained_at"]
    store = slate_store(read_history())
    write("layout", {"layout": layout_with_freshness(trained_at), "css": d.APP_CSS + FRESHNESS_CSS})
    for basis in ("median", "mean"):
        strip, bets, edges, tables = d.render_results(store, basis)
        write(f"forecast_{basis}", {"slate-strip": strip, "best-bets": bets, "edge-board": edges, "dash-results": tables})
    for key in d.CM_MODEL_OPTIONS:
        write(f"skill_{key}", {"performance-results": d.render_performance(0, key)})

    sweeps: dict = {}   # the sweep doesn't depend on the slider, only on the rule
    real_sweep = d.moneyball_sweep
    d.moneyball_sweep = lambda prep, rule="interval": sweeps[rule] if rule in sweeps else sweeps.setdefault(rule, real_sweep(prep, rule))
    try:
        for ev in np.arange(0, 10.01, 0.5):
            write(f"money_ev_{ev:g}", {"tab3-results": d.render_moneyball("ev", 55, float(ev), store)})
        for ci in np.arange(50, 80.01, 2.5):
            write(f"money_interval_{ci:g}", {"tab3-results": d.render_moneyball("interval", float(ci), 3, store)})
    finally:
        d.moneyball_sweep = real_sweep

    health, params, bps = d.render_diagnostics("tab4", 0)
    write("diag", {"diag-health": health, "diag-table": params, "diag-bps": bps})
    index = {}
    for key in "abc":
        idata = d.load_idata(key)
        index[key] = []
        for label, _, _, arr in (d._param_elements(idata, key) if idata is not None else []):
            name = f"trace_{key}_{slug(label)}"
            index[key].append({"label": label, "file": name})
            write(name, d.trace_figure(arr, f"{d.MODEL_TITLES[key]} · {label}"))
    write("params", index)

    old = sorted((p for p in out.iterdir() if p.is_dir() and re.fullmatch(r"\d{8}-\d{6}", p.name)), reverse=True)
    for p in old[KEEP_BUILDS:]:
        shutil.rmtree(p)
    meta = {"build": build, "built_at": now.isoformat(timespec="seconds"), "slate": (store or {}).get("date"), "status": status}
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False))
    return build


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--site", default="app-data", help="Folder to export the app's data to")
    ap.add_argument("--no-predict", action="store_true", help="Train and export only; log no new forecasts")
    args = ap.parse_args()
    b = core.BPS_DEFAULTS
    now = datetime.now(timezone.utc)
    stamp = now.astimezone(dash_app.EASTERN).strftime("%b %-d, %-I:%M %p ET")
    status: dict = {}

    def say(step):
        def f(msg):
            LOG.info("[%s] %s", step, msg)
            status[step] = f"{msg} · {stamp}"
        return f

    dash_app.run_training_pipeline(say("train-status"))
    try:
        dash_app.run_bps_pipeline(say("bps-status"), b["particles"], b["delta"], b["beta"])
    except RuntimeError as e:      # fewer than 3 graded predictions
        say("bps-status")(str(e))

    history = read_history()
    games = pd.read_csv("data/games.csv", dtype={"game_id": str})
    _, odds = dash_app.load_data()
    todo = games_to_predict(games, dash_app._morning_first(core.market_lines, odds), history, now)
    if todo and not args.no_predict:
        dash_app.run_predictions_pipeline(say("predict-status"), now.astimezone(dash_app.EASTERN).strftime("%Y-%m-%d"),
                                          b["samples"], b["particles"], b["delta"], b["beta"], game_ids=todo)
    else:
        last = history["game_date"].max() if len(history) else "—"
        say("predict-status")(f"Nothing new to forecast; showing {last}. New games are forecast once their lines are in.")
    build = export_site(Path(args.site), status, now)
    LOG.info("Exported build %s", build)
    return 0


if __name__ == "__main__":
    sys.exit(main())
