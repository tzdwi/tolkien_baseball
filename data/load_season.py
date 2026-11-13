"""Load one MLB season from pybaseball into the database."""

import datetime
import pathlib
import sys

import numpy as np
import pandas as pd
from sqlalchemy import func, select
from sqlalchemy.orm import Session

import pybaseball as pb

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from data.data_model import (  # noqa: E402
    Base, Player, Stadium, CoachStint, Game, PlateAppearance,
    PAFielder, GameAppearance, GameAppearancePosition,
)

# Statcast pitch data begins here; nothing earlier can be loaded.
STATCAST_FIRST_SEASON = 2015
REGULAR_GAME_TYPE = "R"

# Retrosheet team codes -> Statcast abbreviations (home_team is the join key).
RETRO_TO_STATCAST = {
    "ANA": "LAA", "ARI": "AZ", "ATL": "ATL", "BAL": "BAL", "BOS": "BOS",
    "CHA": "CWS", "CHN": "CHC", "CIN": "CIN", "CLE": "CLE", "COL": "COL",
    "DET": "DET", "FLO": "MIA", "HOU": "HOU", "KCA": "KC", "LAN": "LAD",
    "MIA": "MIA", "MIL": "MIL", "MIN": "MIN", "NYA": "NYY", "NYN": "NYM",
    "OAK": "OAK", "ATH": "ATH", "PHI": "PHI", "PIT": "PIT", "SDN": "SD", "SEA": "SEA",
    "SFN": "SF", "SLN": "STL", "TBA": "TB", "TEX": "TEX", "TOR": "TOR",
    "WAS": "WSH",
}

# Statcast `events` value -> the schema's PA outcome enum.
OUTCOME = {
    "strikeout": "K", "walk": "BB", "intent_walk": "IBB", "hit_by_pitch": "HBP",
    "single": "1B", "double": "2B", "triple": "3B", "home_run": "HR",
    "field_out": "out", "force_out": "out", "grounded_into_double_play": "out",
    "double_play": "out", "triple_play": "out", "other_out": "out",
    "fielders_choice": "FC", "fielders_choice_out": "FC", "field_error": "ROE",
    "sac_bunt": "SH", "sac_fly": "SF",
    "sac_bunt_double_play": "SH", "sac_fly_double_play": "SF",
    "strikeout_double_play": "K",
}
# Outs charged to the defense on the pitch that ends the plate appearance.
OUTS_ON_PLAY = {
    "strikeout": 1, "field_out": 1, "force_out": 1, "sac_fly": 1, "sac_bunt": 1,
    "fielders_choice": 1, "fielders_choice_out": 1,
    "double_play": 2, "grounded_into_double_play": 2, "strikeout_double_play": 2,
    "sac_bunt_double_play": 2, "sac_fly_double_play": 2, "triple_play": 3,
}
# Runner-only events: the batter's PA is not over, so these never start a PA row.
NON_PA_EVENTS = {
    "wild_pitch", "passed_ball", "caught_stealing", "pickoff",
    "pickoff_caught_stealing", "runner_placed", "stolen_base_2b", "stolen_base_3b",
    "caught_stealing_2b", "caught_stealing_3b", "caught_stealing_home",
    "batter_interference", "defensive_indiff",
}


def _retro_team(code: str, season: int) -> str:
    """Map a Retrosheet team code to the Statcast abbreviation used that year."""
    mapped = RETRO_TO_STATCAST.get(code, code)
    if season >= 2025 and mapped == "OAK":
        return "ATH"
    if season < 2025 and mapped == "ATH":
        return "OAK"
    return mapped


def _is_bottom(value) -> bool:
    """Statcast labels the bottom of an inning 'Bot'."""
    return str(value).lower().startswith("bot")


def _fielders(row) -> dict:
    """Map defensive positions 1-9 to MLBAM ids. Position 1 is the pitcher column."""
    ids = {}
    if pd.notna(row.get("pitcher")):
        ids[1] = int(row["pitcher"])
    for pos in range(2, 10):
        player = row.get(f"fielder_{pos}")
        if pd.notna(player):
            ids[pos] = int(player)
    return ids


def _check_season(season: int) -> None:
    """Reject anything before the Statcast era."""
    if season < STATCAST_FIRST_SEASON:
        raise ValueError(f"Season must be {STATCAST_FIRST_SEASON}+; got {season}")


def _pull_statcast(season: int, cache: bool) -> pd.DataFrame:
    """Fetch regular-season Statcast pitches, keeping only PA-ending rows."""
    if cache:
        pb.cache.enable()
    df = pb.statcast(start_dt=f"{season}-03-01", end_dt=f"{season}-11-15", parallel=True)
    df = df[df["game_type"] == REGULAR_GAME_TYPE].copy()
    df = df[df["events"].notna() & ~df["events"].isin(NON_PA_EVENTS)].copy()
    return df


def _pull_game_logs(season: int):
    """Fetch Retrosheet game logs for managers/parks; None if not yet published."""
    try:
        gl = pb.season_game_logs(season)
    except Exception:
        return None
    raw = gl["date"].astype(str).str.replace(r"\.0$", "", regex=True)
    gl["date"] = pd.to_datetime(raw, format="%Y%m%d", errors="coerce").fillna(pd.to_datetime(raw, errors="coerce"))
    gl["home_sc"] = gl["home_team"].map(lambda code: _retro_team(code, season))
    return gl


def _register_people() -> pd.DataFrame:
    """Read the Chadwick register, including birthday columns pybaseball drops."""
    import io
    import zipfile
    import requests
    url = "https://github.com/chadwickbureau/register/archive/refs/heads/master.zip"
    z = zipfile.ZipFile(io.BytesIO(requests.get(url, timeout=120).content))
    cols = ["key_mlbam", "name_first", "name_last", "birth_year", "birth_month", "birth_day"]
    frames = [pd.read_csv(z.open(name), usecols=cols)
              for name in z.namelist() if "/data/people-" in name and name.endswith(".csv")]
    reg = pd.concat(frames, ignore_index=True)
    reg = reg[pd.to_numeric(reg["key_mlbam"], errors="coerce").notna()].copy()
    reg["key_mlbam"] = reg["key_mlbam"].astype(int)
    return reg


def _join_bios(season: int) -> dict:
    """Name and birthday by MLBAM id, from the Chadwick register pybaseball uses."""
    bios = {}
    for r in _register_people().itertuples(index=False):
        bios[int(r.key_mlbam)] = {
            "name": f"{r.name_first or ''} {r.name_last or ''}".strip(),
            "bats": None, "throws": None,
            "birthdate": _birthdate({"birthYear": r.birth_year, "birthMonth": r.birth_month,
                                     "birthDay": r.birth_day}),
        }
    return bios


def _fill_hands(bios: dict, df: pd.DataFrame) -> None:
    """Fill batting and throwing hands. The register has no hands, and Lahman no longer downloads.

    Use the hand each player actually used in this season. Anyone still missing a hand
    or a birthday is looked up on the MLB player feed.
    """
    import requests
    for pid, stands in df.groupby("batter")["stand"]:
        used = {h for h in stands.dropna().unique() if h in ("L", "R")}
        if used and int(pid) in bios and not bios[int(pid)]["bats"]:
            bios[int(pid)]["bats"] = "S" if used == {"L", "R"} else next(iter(used))
    for pid, hands in df.groupby("pitcher")["p_throws"]:
        used = {h for h in hands.dropna().unique() if h in ("L", "R")}
        if used and int(pid) in bios and not bios[int(pid)]["throws"]:
            bios[int(pid)]["throws"] = "S" if used == {"L", "R"} else next(iter(used))
    ids = set(pd.to_numeric(df["batter"], errors="coerce").dropna().astype(int))
    ids |= set(pd.to_numeric(df["pitcher"], errors="coerce").dropna().astype(int))
    for pos in range(2, 10):
        ids |= set(pd.to_numeric(df[f"fielder_{pos}"], errors="coerce").dropna().astype(int))
    missing = [i for i in ids if i not in bios or bios[i]["birthdate"] is None
               or bios[i]["bats"] not in ("L", "R", "S", "B")
               or bios[i]["throws"] not in ("L", "R", "S")]
    for start in range(0, len(missing), 50):
        chunk = ",".join(str(i) for i in missing[start:start + 50])
        people = requests.get(f"https://statsapi.mlb.com/api/v1/people?personIds={chunk}",
                              timeout=60).json().get("people", [])
        for person in people:
            pid = int(person["id"])
            bio = bios.setdefault(pid, {"name": person.get("fullName", f"player_{pid}"),
                                        "bats": None, "throws": None, "birthdate": None})
            if person.get("fullName"):
                bio["name"] = person["fullName"]
            if bio["birthdate"] is None and person.get("birthDate"):
                bio["birthdate"] = pd.to_datetime(person["birthDate"]).to_pydatetime()
            bio["bats"] = bio["bats"] or (person.get("batSide") or {}).get("code")
            bio["throws"] = bio["throws"] or (person.get("pitchHand") or {}).get("code")
    still = [i for i in ids if i not in bios or bios[i]["birthdate"] is None
             or bios[i]["bats"] not in ("L", "R", "S", "B")
             or bios[i]["throws"] not in ("L", "R", "S")]
    if still:
        raise ValueError(f"{len(still)} players have no birthday or hands, e.g. {still[:8]}")


def _birthdate(row) -> datetime.datetime | None:
    """Build a birthday from Lahman's separate year, month, and day.

    A missing month uses July 1. A known month with no day uses the 1st.
    """
    year = row.get("birthYear")
    if year is None or pd.isna(year):
        return None
    if pd.isna(row.get("birthMonth")):
        month, day = 7, 1
    else:
        month = int(row["birthMonth"])
        day = int(row["birthDay"]) if pd.notna(row.get("birthDay")) else 1
    return datetime.datetime(int(year), month, day)


def _age_at_season_start(player: Player, opening: datetime.datetime) -> float:
    """Fractional years from the player's birthday to opening day."""
    born = player.birthdate
    if born is None or (born.year == 1900 and born.month == 1 and born.day == 1):
        raise ValueError(f"No birthdate for player {player.playerid}")
    born = born.replace(tzinfo=None)
    return (opening - born).days / 365.2425


def _get_or_create_player(session: Session, pid: int, bios: dict,
                          latest_season: int, season: int) -> Player:
    """Return an existing player or insert one; refresh the name only for the newest season."""
    obj = session.get(Player, pid)
    if obj is None:
        bio = bios.get(pid)
        if bio and bio["birthdate"] is not None:
            b, t = bio["bats"], bio["throws"]
            obj = Player(playerid=pid, player_name=bio["name"],
                         bat_hand="S" if b == "B" else (b or "R"),
                         throw_hand=t or "R", birthdate=bio["birthdate"])
        else:
            obj = Player(playerid=pid, player_name=f"player_{pid}", bat_hand="R",
                         throw_hand="R", birthdate=datetime.datetime(1900, 1, 1))
        session.add(obj)
    elif pid in bios:
        if season == latest_season:
            obj.player_name = bios[pid]["name"]
        # Replace the placeholder birthday once a real one is available.
        if obj.birthdate.year == 1900 and bios[pid]["birthdate"] is not None:
            obj.birthdate = bios[pid]["birthdate"]
    return obj


def _stadium_bounds(session: Session, sid: int, season: int, idx: int) -> None:
    """Extend a stadium's first/last game to cover this game if it lies outside."""
    st = session.get(Stadium, sid)
    if st is None:
        return
    if st.first_game_season is None or (season, idx) < (st.first_game_season, st.first_game_index or 0):
        st.first_game_season, st.first_game_index = season, idx
    if st.last_game_season is None or (season, idx) > (st.last_game_season, st.last_game_index or 0):
        st.last_game_season, st.last_game_index = season, idx


def _manager_stint(session: Session, name: str, team: str, season: int, idx: int) -> CoachStint:
    """Get or create a manager stint, extending an adjacent one across the season boundary.

    Loading 2024 then 2023: the 2023 run touches the prior end of the 2024 stint, so we
    pull first_game back. The reverse pushes last_game forward. A stint is only extended
    when this season sits immediately before or after it; a gap, a different team, or a
    mid-season change keeps stints separate.
    """
    rows = session.scalars(select(CoachStint).where(
        CoachStint.coach_name == name, CoachStint.team_name == team,
        CoachStint.was_manager.is_(True))).all()
    if not rows:
        s = CoachStint(coach_name=name, team_name=team, was_manager=True,
                      first_game_season=season, first_game_index=idx,
                      last_game_season=season, last_game_index=idx)
        session.add(s); session.flush()
        return s
    s = rows[0]
    last_season = s.last_game_season or s.first_game_season
    if season == s.first_game_season - 1:        # extend front backward
        s.first_game_season, s.first_game_index = season, idx
    elif season == last_season + 1:             # extend end forward
        s.last_game_season, s.last_game_index = season, idx
    elif season == s.first_game_season:         # widen within same season
        if idx < s.first_game_index:
            s.first_game_index = idx
        if s.last_game_index is None or idx > s.last_game_index:
            s.last_game_index = idx
    return s


def _innings(gdf: pd.DataFrame) -> tuple[float, float]:
    """Innings batted by (home, away), counted as outs recorded while that side bats, divided by 3."""
    home = away = 0
    for event, half in zip(gdf["events"], gdf["inning_topbot"]):
        if pd.isna(event) or event in NON_PA_EVENTS:
            continue
        outs = OUTS_ON_PLAY.get(event, 0)
        if _is_bottom(half):
            home += outs
        else:
            away += outs
    return (home or 27) / 3.0, (away or 27) / 3.0


def _game_indices(df: pd.DataFrame) -> tuple[dict, dict]:
    """Each team's 0-based game number, ordered by date then game id."""
    games = (df.groupby("game_pk", as_index=False)
             .agg(game_date=("game_date", "min"), home=("home_team", "first"), away=("away_team", "first")))
    games["game_date"] = pd.to_datetime(games["game_date"])
    rows = []
    for game in games.itertuples(index=False):
        rows.append((int(game.game_pk), game.game_date, game.home, "home"))
        rows.append((int(game.game_pk), game.game_date, game.away, "away"))
    order = pd.DataFrame(rows, columns=["game_pk", "game_date", "team", "side"])
    home_idx, away_idx = {}, {}
    for _, team_games in order.groupby("team"):
        team_games = team_games.sort_values(["game_date", "game_pk"])
        for i, game in enumerate(team_games.itertuples(index=False)):
            (home_idx if game.side == "home" else away_idx)[game.game_pk] = i
    return home_idx, away_idx


def _build_game(session: Session, row: pd.Series, gl, stadiums: dict, season: int,
                home_idx: int, away_idx: int, home_score: int, away_score: int,
                home_inn: float, away_inn: float, nth_today: int) -> Game | None:
    """Insert a Game with stadium and managers, matched to a Retrosheet game log row."""
    gid = int(row["game_pk"])
    if session.get(Game, gid) is not None:
        return None
    home, away = row["home_team"], row["away_team"]
    gdate = pd.to_datetime(row["game_date"]).date()
    match = None
    if gl is not None:
        m = gl[(gl["date"].dt.date == gdate) & (gl["home_sc"] == home)]
        if "game_num" in getattr(m, "columns", []):
            m = m.sort_values("game_num")
        if len(m):
            match = m.iloc[min(nth_today, len(m) - 1)]
    park_key = match["park_id"] if match is not None else home
    if park_key not in stadiums:
        st = Stadium(name=str(park_key))
        session.add(st); session.flush()
        stadiums[park_key] = st.sid
    sid = stadiums[park_key]
    _stadium_bounds(session, sid, season, home_idx)
    hm = _manager_stint(session, str(match["home_manager_name"]) if match is not None
                        else f"home_{home}", home, season, home_idx)
    am = _manager_stint(session, str(match["visiting_manager_name"]) if match is not None
                        else f"away_{away}", away, season, away_idx)
    game = Game(gid=gid, home_game_index=home_idx, away_game_index=away_idx, season_year=season,
                home_team=home, home_score=home_score, home_innings_batted=home_inn,
                away_team=away, away_score=away_score, away_innings_batted=away_inn,
                sid=sid, home_csid=hm.csid, away_csid=am.csid)
    session.add(game); session.flush()
    return game


def _build_pas(session: Session, game: Game, gdf: pd.DataFrame, bios: dict,
               latest_season: int, season: int, ids: dict) -> None:
    """Insert plate appearances with fielders and base-out state for one game."""
    gdf = gdf.sort_values(["at_bat_number", "pitch_number"])
    pas = gdf.groupby("at_bat_number", as_index=False).last().sort_values("at_bat_number")
    half = (pas["inning"].astype(int).astype(str) + pas["inning_topbot"]).values
    for i, (_, r) in enumerate(pas.iterrows()):
        outcome = OUTCOME.get(r["events"])
        if outcome is None or str(r.get("stand")) not in ("L", "R") or str(r.get("p_throws")) not in ("L", "R"):
            continue
        fielders = _fielders(r)
        if len(fielders) != 9 or len(set(fielders.values())) != 9:
            continue  # pitcher plus eight fielders, all different people
        if i + 1 < len(pas) and half[i + 1] == half[i]:  # after = next PA's before
            nxt = pas.iloc[i + 1]
            o1, o2, o3 = nxt["on_1b"], nxt["on_2b"], nxt["on_3b"]
            outs_after = int(nxt["outs_when_up"])
        else:                                       # half-inning over
            o1 = o2 = o3 = np.nan
            outs_after = 3
        runs = int(r.get("post_bat_score", 0) or 0) - int(r.get("bat_score", 0) or 0)
        runs = min(4, max(0, runs))
        _get_or_create_player(session, int(r["batter"]), bios, latest_season, season)
        ids["paid"] += 1
        pa = PlateAppearance(
            paid=ids["paid"], gid=game.gid, batter=int(r["batter"]), bat_hand=str(r["stand"]),
            pitch_hand=str(r["p_throws"]), inning=int(r["inning"]),
            top_or_bottom="bottom" if _is_bottom(r["inning_topbot"]) else "top",
            pa_number=int(r["at_bat_number"]),
            runner_on_first=bool(pd.notna(r["on_1b"])),
            runner_on_second=bool(pd.notna(r["on_2b"])),
            runner_on_third=bool(pd.notna(r["on_3b"])),
            outs=int(r["outs_when_up"]), outcome=outcome, runs_on_play=runs,
            runner_on_first_after=bool(pd.notna(o1)),
            runner_on_second_after=bool(pd.notna(o2)),
            runner_on_third_after=bool(pd.notna(o3)), outs_after=outs_after,
        )
        for pos, pid in fielders.items():
            _get_or_create_player(session, pid, bios, latest_season, season)
            pa.fielders.append(PAFielder(position=pos, playerid=pid))
        session.add(pa)


def _build_appearances(session: Session, game: Game, gdf: pd.DataFrame, bios: dict,
                       latest_season: int, season: int, opening: datetime.datetime, ids: dict) -> None:
    """Insert per player-game appearances with innings by position (outs/3)."""
    field_agg = {}  # (pid, side) -> {pos: outs}
    pitched = {}    # (pid, side) -> plate appearances
    for _, r in gdf.iterrows():
        if pd.isna(r.get("events")) or r["events"] in NON_PA_EVENTS:
            continue
        # The defense is on the field: home fields the top, away fields the bottom.
        side = "away" if _is_bottom(r["inning_topbot"]) else "home"
        fielders = _fielders(r)
        if 1 in fielders:
            pitched[(fielders[1], side)] = pitched.get((fielders[1], side), 0) + 1
        outs = OUTS_ON_PLAY.get(r["events"], 0)
        if not outs:
            continue
        for pos, fid in fielders.items():
            field_agg.setdefault((fid, side), {}).setdefault(pos, 0)
            field_agg[(fid, side)][pos] += outs
    bat = gdf[gdf["events"].notna() & ~gdf["events"].isin(NON_PA_EVENTS)]
    bat_counts = bat.groupby("batter").size()
    made = {}
    for (pid, side), positions in field_agg.items():
        player = _get_or_create_player(session, pid, bios, latest_season, season)
        ids["gaid"] += 1
        ga = GameAppearance(gaid=ids["gaid"], gid=game.gid, playerid=pid, home_or_away=side,
                            player_age_at_season_start=_age_at_season_start(player, opening),
                            num_pas_batted=0, num_pas_pitched=pitched.get((pid, side), 0))
        session.add(ga)
        for pos, outs in positions.items():
            session.add(GameAppearancePosition(gaid=ga.gaid, position=pos, innings=outs / 3.0))
        made[pid] = ga
    for pid, n in bat_counts.items():
        pid = int(pid)
        side = "home" if _is_bottom(gdf[gdf["batter"] == pid]["inning_topbot"].iloc[0]) else "away"
        if pid in made:
            made[pid].num_pas_batted = int(n)
        else:
            player = _get_or_create_player(session, pid, bios, latest_season, season)
            ids["gaid"] += 1
            ga = GameAppearance(gaid=ids["gaid"], gid=game.gid, playerid=pid, home_or_away=side,
                                player_age_at_season_start=_age_at_season_start(player, opening),
                                num_pas_batted=int(n), num_pas_pitched=0)
            session.add(ga)
            made[pid] = ga


def load_season(session: Session, season: int, cache: bool = True) -> None:
    """Pull one season from pybaseball and write it into the database.

    Statcast anchors games (gid = game_pk); Retrosheet game logs supply the per-game
    manager and park, matched by date and home team. Idempotent: a game already present
    is skipped. Each game is committed on its own, so a rerun continues where it stopped.
    """
    _check_season(season)
    df = _pull_statcast(season, cache)
    gl = _pull_game_logs(season)
    bios = _join_bios(season)
    _fill_hands(bios, df)
    opening = pd.to_datetime(df["game_date"]).min().to_pydatetime().replace(tzinfo=None)
    latest_season = session.scalar(select(func.max(Game.season_year))) or season
    stadiums = {s.name: s.sid for s in session.scalars(select(Stadium)).all()}
    home_idx, away_idx = _game_indices(df)
    ids = {
        "paid": session.scalar(select(func.max(PlateAppearance.paid))) or 0,
        "gaid": session.scalar(select(func.max(GameAppearance.gaid))) or 0,
    }
    day_order = (df.groupby("game_pk", as_index=False)
                 .agg(game_date=("game_date", "min"), home=("home_team", "first")))
    day_order["game_date"] = pd.to_datetime(day_order["game_date"]).dt.date
    nth = {}
    for _, part in day_order.groupby(["home", "game_date"]):
        for i, pk in enumerate(part.sort_values("game_pk")["game_pk"]):
            nth[int(pk)] = i
    print(f"loading {df['game_pk'].nunique()} games", flush=True)
    for n, (gid, gdf) in enumerate(df.groupby("game_pk"), start=1):
        gid = int(gid)
        h_i, a_i = home_idx.get(gid, 0), away_idx.get(gid, 0)
        if h_i >= 162 or a_i >= 162:
            continue  # a 163rd game cannot be stored
        home_score = int(pd.to_numeric(gdf["post_home_score"], errors="coerce").max())
        away_score = int(pd.to_numeric(gdf["post_away_score"], errors="coerce").max())
        home_inn, away_inn = _innings(gdf)
        game = _build_game(session, gdf.iloc[0], gl, stadiums, season, h_i, a_i,
                           home_score, away_score, home_inn, away_inn, nth.get(gid, 0))
        if game is None:
            continue
        _build_pas(session, game, gdf, bios, latest_season, season, ids)
        _build_appearances(session, game, gdf, bios, latest_season, season, opening, ids)
        session.commit()
        if n % 100 == 0:
            print(f"{n} games committed", flush=True)
