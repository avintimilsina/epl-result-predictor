"""Expected goals (xG) and Fantasy Premier League (FPL) data, from public copies on GitHub:

* Understat xG, 2014-15 to 2024-25: every Premier League shot with its xG, from the worldfootballR_data
  release `understat_shots/EPL_shot_data.rds` (needs the `pyreadr` package to read).
* Opta xG and match statistics, 2024-25 onward: FPL-Core-Insights (github.com/olbauday/FPL-Core-Insights).
  Understat stopped being collected in September 2025, so 2025-26 and the current season use Opta xG,
  rescaled to the Understat scale on 2024-25, the season both sources cover.
* FPL player data: every player, every fixture, with price and minutes. 2016-17 to 2025-26 from
  github.com/vaastav/Fantasy-Premier-League; the current season (and the injury flags from 2024-25 on)
  from FPL-Core-Insights.

Each builder downloads once and caches a small CSV under data/external/. Past seasons never change, so
only the current season is refreshed (when `refresh_current=True`).
"""
import io
import os
import time
import urllib.request

import numpy as np
import pandas as pd

EXT_DIR = "data/external"
UNDERSTAT_RDS = "https://github.com/JaseZiv/worldfootballR_data/releases/download/understat_shots/EPL_shot_data.rds"
VAASTAV = "https://raw.githubusercontent.com/vaastav/Fantasy-Premier-League/master/data"
CORE = "https://raw.githubusercontent.com/olbauday/FPL-Core-Insights/main/data"

# Every team name used by Understat or FPL, mapped to the football-data.co.uk spelling used in the notebook.
TO_FD = {
    "Manchester City": "Man City", "Manchester United": "Man United", "Newcastle United": "Newcastle",
    "Nottingham Forest": "Nott'm Forest", "Queens Park Rangers": "QPR", "West Bromwich Albion": "West Brom",
    "Wolverhampton Wanderers": "Wolves", "Man Utd": "Man United", "Spurs": "Tottenham",
    "Sheffield Utd": "Sheffield United", "Coventry City": "Coventry", "Hull City": "Hull",
    "Ipswich Town": "Ipswich", "Leeds United": "Leeds", "Leicester City": "Leicester", "Luton Town": "Luton",
    "Norwich City": "Norwich", "Stoke City": "Stoke", "Swansea City": "Swansea", "Cardiff City": "Cardiff",
    "Huddersfield Town": "Huddersfield", "Tottenham Hotspur": "Tottenham", "West Ham United": "West Ham",
    "Brighton & Hove Albion": "Brighton", "Brighton and Hove Albion": "Brighton", "AFC Bournemouth": "Bournemouth",
}
CORE_SEASONS = {"2024-25": "2024-2025", "2025-26": "2025-2026", "2026-27": "2026-2027"}


def fd(name):
    name = str(name).strip()
    return TO_FD.get(name, name)


def _get(url, timeout=60, retries=3):
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except Exception:
            if attempt == retries:
                raise
            time.sleep(2 * attempt)


def _csv(url, **kw):
    return pd.read_csv(io.BytesIO(_get(url)), **kw)


def _cached(name, build, refresh=False):
    path = os.path.join(EXT_DIR, name)
    if os.path.exists(path) and not refresh:
        return pd.read_csv(path, low_memory=False)
    try:
        df = build()
    except Exception as e:
        if os.path.exists(path):
            print(f"Could not refresh {name} ({type(e).__name__}); using the cached copy.")
            return pd.read_csv(path, low_memory=False)
        raise
    os.makedirs(EXT_DIR, exist_ok=True)
    df.to_csv(path, index=False)
    return df


# --------------------------------------------------------------------------------------------- Understat xG
def understat_match_xg(refresh=False):
    """One row per match: season, date, home, away, goals and Understat xG (sum of shot xG per team)."""
    def build():
        try:
            import pyreadr
        except ImportError as e:
            raise ImportError("Reading the Understat shot file needs pyreadr: pip install pyreadr") from e
        tmp = os.path.join(EXT_DIR, "_understat_shots.rds")
        with open(tmp, "wb") as f:
            f.write(_get(UNDERSTAT_RDS, timeout=300))
        shots = pyreadr.read_r(tmp)[None]
        os.remove(tmp)
        shots = shots[shots.league == "EPL"].copy()
        # the home/away column is called h_a up to 2021-22 and home_away from 2022-23
        shots["side"] = shots["h_a"].fillna(shots["home_away"]) if "home_away" in shots else shots["h_a"]
        games = (shots.groupby("match_id")
                      .agg(season=("season", "first"), date=("date", "first"), home=("home_team", "first"),
                           away=("away_team", "first"), home_goals=("home_goals", "first"),
                           away_goals=("away_goals", "first"), n_shots=("id", "size")))
        if shots.side.isna().any():
            raise ValueError("Some Understat shots have no home/away side")
        xg = shots.pivot_table(index="match_id", columns="side", values="xG", aggfunc="sum").reindex(columns=["h", "a"])
        games["home_xg"], games["away_xg"] = xg["h"].fillna(0.0), xg["a"].fillna(0.0)   # no shots at all = xG 0
        games["season"] = [f"{int(s)}-{str(int(s) + 1)[-2:]}" for s in games.season]
        games["date"] = pd.to_datetime(games.date).dt.normalize()
        games["home"], games["away"] = games.home.map(fd), games.away.map(fd)
        games["source"] = "Understat"
        return games.reset_index()
    return _cached("understat_match_xg.csv", build, refresh)


# --------------------------------------------------------------------------------------------- Opta (FPL-Core-Insights)
MATCH_COLS = {"home_expected_goals_xg": "home_xg", "away_expected_goals_xg": "away_xg",
              "home_total_shots": "HS", "away_total_shots": "AS", "home_shots_on_target": "HST",
              "away_shots_on_target": "AST", "home_corners": "HC", "away_corners": "AC",
              "home_fouls_committed": "HF", "away_fouls_committed": "AF", "home_yellow_cards": "HY",
              "away_yellow_cards": "AY", "home_red_cards": "HR", "away_red_cards": "AR"}


def _core_teams(season):
    folder = CORE_SEASONS[season]
    path = f"{CORE}/{folder}/teams/teams.csv" if season == "2024-25" else f"{CORE}/{folder}/teams.csv"
    t = _csv(path)
    return dict(zip(t.code, t.name.map(fd)))


def _core_matches_one(season):
    folder = CORE_SEASONS[season]
    names = _core_teams(season)
    frames = []
    for gw in range(1, 39):
        url = (f"{CORE}/{folder}/matches/GW{gw}/matches.csv" if season == "2024-25"
               else f"{CORE}/{folder}/By%20Gameweek/GW{gw}/matches.csv")
        try:
            m = _csv(url)
        except Exception:
            continue                                          # gameweek folder not published yet
        frames.append(m)
    m = pd.concat(frames, ignore_index=True)
    if "tournament" in m:                                     # later seasons also list cup and European games
        m = m[m.tournament.eq("prem")]
    m = m.dropna(subset=["home_team", "away_team"])
    out = pd.DataFrame({
        "season": season, "gameweek": m.gameweek.astype(int),
        "kickoff": pd.to_datetime(m.kickoff_time, utc=True, format="mixed"),
        "home": m.home_team.map(lambda c: names.get(int(c))), "away": m.away_team.map(lambda c: names.get(int(c))),
        "finished": m.finished.astype(str).str.lower().eq("true"),
        "FTHG": pd.to_numeric(m.home_score, errors="coerce"), "FTAG": pd.to_numeric(m.away_score, errors="coerce"),
        "match_ref": m.match_id})
    for src, dst in MATCH_COLS.items():
        out[dst] = pd.to_numeric(m[src], errors="coerce") if src in m else np.nan
    if out[["home", "away"]].isna().any().any():
        raise ValueError(f"{season}: unknown FPL team code in FPL-Core-Insights matches")
    out = out.sort_values(["kickoff", "home"]).drop_duplicates(["home", "away"], keep="last")
    return out.reset_index(drop=True)


def opta_matches(current_season, refresh_current=False):
    """Opta xG and match statistics from FPL-Core-Insights, 2024-25 onward, finished and upcoming fixtures."""
    frames = []
    for season in CORE_SEASONS:
        if season > current_season:
            continue
        refresh = refresh_current and season == current_season
        frames.append(_cached(f"opta_matches_{season}.csv", lambda s=season: _core_matches_one(s), refresh))
    out = pd.concat(frames, ignore_index=True)
    out["kickoff"] = pd.to_datetime(out.kickoff, utc=True, format="mixed")
    out["date"] = out.kickoff.dt.tz_convert("Europe/London").dt.tz_localize(None).dt.normalize()
    return out


# --------------------------------------------------------------------------------------------- FPL players
def _vaastav_teams(season):
    if season <= "2018-19":
        t = _csv(f"{VAASTAV}/master_team_list.csv")
        t = t[t.season == season]
        return dict(zip(t.team, t.team_name.map(fd)))
    t = _csv(f"{VAASTAV}/{season}/teams.csv")
    return dict(zip(t.id, t.name.map(fd)))


def _vaastav_season(season):
    """Every player in every fixture: price (in £m) and minutes. The team comes from the fixture itself,
    so players who moved club in January are counted for the right team."""
    g = _csv(f"{VAASTAV}/{season}/gws/merged_gw.csv", encoding="latin1", on_bad_lines="skip", low_memory=False)
    g["was_home"] = g.was_home.astype(str).str.lower().eq("true")
    g["fixture"] = pd.to_numeric(g.fixture, errors="coerce")
    g = g.dropna(subset=["fixture"])
    # A fixture's home team is the opponent of its away-side rows, and vice versa.
    home_id = g[~g.was_home].groupby("fixture").opponent_team.agg(lambda s: s.mode().iloc[0])
    away_id = g[g.was_home].groupby("fixture").opponent_team.agg(lambda s: s.mode().iloc[0])
    team_id = np.where(g.was_home, g.fixture.map(home_id), g.fixture.map(away_id))
    names = _vaastav_teams(season)
    out = pd.DataFrame({
        "season": season, "fixture": g.fixture.astype(int), "element": g.element.astype(int),
        "kickoff": pd.to_datetime(g.kickoff_time, utc=True, format="mixed"),
        "team": pd.Series(team_id, index=g.index).map(names), "was_home": g.was_home,
        "minutes": pd.to_numeric(g.minutes, errors="coerce").fillna(0).astype(int),
        "price": pd.to_numeric(g.value, errors="coerce") / 10.0})
    if out.team.isna().any():
        raise ValueError(f"{season}: could not resolve some FPL team ids")
    return out


def _core_current_season(season):
    """Same layout as _vaastav_season for a season covered only by FPL-Core-Insights: squads from players.csv,
    price from the snapshot taken after the previous gameweek, minutes from the match player stats."""
    folder = CORE_SEASONS[season]
    names = _core_teams(season)
    players = _csv(f"{CORE}/{folder}/players.csv")
    stats = _csv(f"{CORE}/{folder}/playerstats.csv")
    matches = opta_matches(season)
    matches = matches[(matches.season == season) & matches.finished]
    rows = []
    for gw, mg in matches.groupby("gameweek"):
        try:
            pms = _csv(f"{CORE}/{folder}/By%20Gameweek/GW{gw}/playermatchstats.csv")
        except Exception:
            continue
        snap = stats[stats.gw == max(gw - 1, 1)].set_index("id")
        mins = pms.groupby(["match_id", "player_id"]).minutes_played.sum()
        for r in mg.itertuples():
            for side, team in [(True, r.home), (False, r.away)]:
                squad = players[players.team_code.map(names) == team]
                for pid in squad.player_id:
                    rows.append({"season": season, "fixture": r.match_ref, "element": int(pid),
                                 "kickoff": r.kickoff, "team": team, "was_home": side,
                                 "minutes": int(mins.get((r.match_ref, pid), 0)),
                                 "price": float(snap.now_cost.get(pid, np.nan))})
    out = pd.DataFrame(rows)
    if len(out) and out.price.median() > 30:          # some snapshots store price in tenths
        out["price"] = out.price / 10.0
    return out


def fpl_player_matches(current_season, first_season="2016-17", refresh_current=False):
    """Player-fixture rows (price, minutes) for every season from 2016-17, cached one file per season."""
    frames = []
    y0, y1 = int(first_season[:4]), int(current_season[:4])
    for y in range(y0, y1 + 1):
        season = f"{y}-{str(y + 1)[-2:]}"
        if season == current_season and season in CORE_SEASONS:
            builder = lambda s=season: _core_current_season(s)
        else:
            builder = lambda s=season: _vaastav_season(s)
        refresh = refresh_current and season == current_season
        frames.append(_cached(f"fpl_players_{season}.csv", builder, refresh))
    out = pd.concat(frames, ignore_index=True)
    out["kickoff"] = pd.to_datetime(out.kickoff, utc=True, format="mixed")
    out["date"] = out.kickoff.dt.tz_convert("Europe/London").dt.tz_localize(None).dt.normalize()
    return out


def fpl_status(current_season, refresh_current=False):
    """FPL injury and suspension flags, one snapshot per gameweek (taken after that gameweek), 2024-25 onward."""
    frames = []
    for season, folder in CORE_SEASONS.items():
        if season > current_season:
            continue
        def build(season=season, folder=folder):
            path = (f"{CORE}/{folder}/playerstats/playerstats.csv" if season == "2024-25"
                    else f"{CORE}/{folder}/playerstats.csv")
            ppath = (f"{CORE}/{folder}/players/players.csv" if season == "2024-25" else f"{CORE}/{folder}/players.csv")
            s = _csv(path)
            p = _csv(ppath)
            names = _core_teams(season)
            team = p.set_index("player_id").team_code.map(names)
            out = pd.DataFrame({"season": season, "gw": s.gw, "element": s["id"], "team": s["id"].map(team),
                                "status": s.status, "chance_next": s.chance_of_playing_next_round,
                                "price": s.now_cost})
            if out.price.median() > 30:
                out["price"] = out.price / 10.0
            return out
        refresh = refresh_current and season == current_season
        frames.append(_cached(f"fpl_status_{season}.csv", build, refresh))
    return pd.concat(frames, ignore_index=True)
