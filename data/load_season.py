"""Load one MLB season from pybaseball into the database."""

import datetime
import pathlib
import sys

import numpy as np
import pandas as pd
from sqlalchemy import select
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
    "ANA": "LAA", "ARI": "ARI", "ATL": "ATL", "BAL": "BAL", "BOS": "BOS",
    "CHA": "CHW", "CHN": "CHC", "CIN": "CIN", "CLE": "CLE", "COL": "COL",
    "DET": "DET", "FLO": "MIA", "HOU": "HOU", "KCA": "KC", "LAN": "LAD",
    "MIA": "MIA", "MIL": "MIL", "MIN": "MIN", "NYA": "NYY", "NYN": "NYM",
    "OAK": "ATH", "PHI": "PHI", "PIT": "PIT", "SDN": "SD", "SEA": "SEA",
    "SFN": "SF", "SLN": "STL", "TBA": "TB", "TEX": "TEX", "TOR": "TOR",
    "WAS": "WSH",
}

# Statcast `events` value -> the schema's PA outcome enum.
OUTCOME = {
    "strikeout": "K", "walk": "BB", "intent_walk": "IBB", "hit_by_pitch": "HBP",
    "single": "1B", "double": "2B", "triple": "3B", "home_run": "HR",
    "field_out": "out", "force_out": "out", "grounded_into_double_play": "out",
    "double_play": "out", "triple_play": "out", "other_out": "out",
    "fielders_choice": "FC", "field_error": "ROE",
    "sac_bunt": "SH", "sac_fly": "SF",
    "sac_bunt_double_play": "SH", "sac_fly_double_play": "SF",
}
# Runner-only events: the batter's PA is not over, so these never start a PA row.
NON_PA_EVENTS = {
    "wild_pitch", "passed_ball", "caught_stealing", "pickoff",
    "pickoff_caught_stealing", "runner_placed", "stolen_base_2b", "stolen_base_3b",
    "caught_stealing_2b", "caught_stealing_3b", "caught_stealing_home",
    "batter_interference", "defensive_indiff",
}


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
    gl["date"] = pd.to_datetime(gl["date"], format="%Y/%m/%d")
    gl["home_sc"] = gl["home_team"].map(RETRO_TO_STATCAST)
    return gl


def _join_bios(season: int) -> dict:
    """Join Chadwick register + Lahman people for name, hands, birthdate by MLBAM id."""
    bios = {}
    try:
        reg = pb.chadwick_register()
        people = pb.lahman.people()
        reg = reg[reg["key_mlbam"].notna() & (reg["key_mlbam"] > 0)].copy()
        reg["key_mlbam"] = reg["key_mlbam"].astype(int)
        merged = reg.merge(people, left_on="key_bbref", right_on="playerID", how="left")
        for _, r in merged.iterrows():
            bios[int(r["key_mlbam"])] = {
                "name": f"{r.get('name_first','')} {r.get('name_last','')}".strip(),
                "bats": r.get("bats", "R"), "throws": r.get("throws", "R"),
                "birthdate": _birthdate(r),
            }
    except Exception:
        pass
    return bios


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


def _innings_batted(line) -> float:
    """Estimate innings batted from a Retrosheet line score (each char is a third)."""
    if not isinstance(line, str) or not line:
        return 9.0
    return len(line) / 3.0


def _build_game(session: Session, row: pd.Series, gl, stadiums: dict,
                season: int, idx: int) -> Game | None:
    """Insert a Game with stadium and managers, matched to a Retrosheet game log row."""
    gid = int(row["game_pk"])
    if session.get(Game, gid) is not None:
        return None
    home, away = row["home_team"], row["away_team"]
    gdate = pd.to_datetime(row["game_date"]).date()
    match = None
    if gl is not None:
        m = gl[(gl["date"].dt.date == gdate) & (gl["home_sc"] == home)]
        if len(m) == 1:
            match = m.iloc[0]
    park_key = match["park_id"] if match is not None else home
    if park_key not in stadiums:
        st = Stadium(name=str(park_key))
        session.add(st); session.flush()
        stadiums[park_key] = st.sid
    sid = stadiums[park_key]
    _stadium_bounds(session, sid, season, idx)
    hm = _manager_stint(session, str(match["home_manager_name"]) if match is not None
                        else f"home_{home}", home, season, idx)
    am = _manager_stint(session, str(match["visiting_manager_name"]) if match is not None
                        else f"away_{away}", away, season, idx)
    home_inn = _innings_batted(match["home_line_score"] if match is not None else None)
    away_inn = _innings_batted(match["visiting_line_score"] if match is not None else None)
    game = Game(gid=gid, home_game_index=idx, away_game_index=idx, season_year=season,
                home_team=home, home_score=int(row["home_score"]),
                home_innings_batted=home_inn, away_team=away,
                away_score=int(row["away_score"]), away_innings_batted=away_inn,
                sid=sid, home_csid=hm.csid, away_csid=am.csid)
    session.add(game); session.flush()
    return game


def _build_pas(session: Session, game: Game, gdf: pd.DataFrame, bios: dict,
               latest_season: int, season: int) -> None:
    """Insert plate appearances with fielders and base-out state for one game."""
    gdf = gdf.sort_values(["at_bat_number", "pitch_number"])
    pas = gdf.groupby("at_bat_number", as_index=False).last().sort_values("at_bat_number")
    half = (pas["inning"].astype(int).astype(str) + pas["inning_topbot"]).values
    for i, (_, r) in enumerate(pas.iterrows()):
        outcome = OUTCOME.get(r["events"])
        if outcome is None:
            continue
        fielders = {p: int(r[f"fielder_{p}"]) for p in range(1, 10)
                    if pd.notna(r.get(f"fielder_{p}"))}
        if len(fielders) != 9 or len(set(fielders.values())) != 9:
            continue  # need nine distinct fielders
        if i + 1 < len(pas) and half[i + 1] == half[i]:  # after = next PA's before
            nxt = pas.iloc[i + 1]
            o1, o2, o3 = nxt["on_1b"], nxt["on_2b"], nxt["on_3b"]
            outs_after = int(nxt["outs_when_up"])
        else:                                       # half-inning over
            o1 = o2 = o3 = np.nan
            outs_after = 3
        runs = int(r.get("post_bat_score", 0) or 0) - int(r.get("bat_score", 0) or 0)
        _get_or_create_player(session, int(r["batter"]), bios, latest_season, season)
        pa = PlateAppearance(
            paid=0, gid=game.gid, batter=int(r["batter"]), bat_hand=str(r["stand"]),
            pitch_hand=str(r["p_throws"]), inning=int(r["inning"]),
            top_or_bottom="top" if r["inning_topbot"] == "Top" else "bottom",
            pa_number=int(r["at_bat_number"]),
            runner_on_first=bool(pd.notna(r["on_1b"])),
            runner_on_second=bool(pd.notna(r["on_2b"])),
            runner_on_third=bool(pd.notna(r["on_3b"])),
            outs=int(r["outs_when_up"]), outcome=outcome, runs_on_play=runs,
            runner_on_first_after=bool(pd.notna(o1)),
            runner_on_second_after=bool(pd.notna(o2)),
            runner_on_third_after=bool(pd.notna(o3)), outs_after=outs_after,
        )
        session.add(pa); session.flush()
        for pos, pid in fielders.items():
            _get_or_create_player(session, pid, bios, latest_season, season)
            session.add(PAFielder(paid=pa.paid, position=pos, playerid=pid))


def _build_appearances(session: Session, game: Game, gdf: pd.DataFrame, bios: dict,
                       latest_season: int, season: int, opening: datetime.datetime) -> None:
    """Insert per player-game appearances with innings by position (outs/3)."""
    field_agg = {}  # (pid, side) -> {pos: outs}
    for _, r in gdf.iterrows():
        if pd.isna(r.get("events")) or r["events"] in NON_PA_EVENTS:
            continue
        side = "home" if r["inning_topbot"] == "Bottom" else "away"
        for pos in range(1, 10):
            fid = r.get(f"fielder_{pos}")
            if pd.notna(fid):
                field_agg.setdefault((int(fid), side), {}).setdefault(pos, 0)
                field_agg[(int(fid), side)][pos] += 1  # one out per PA-ending pitch
    bat = gdf[gdf["events"].notna() & ~gdf["events"].isin(NON_PA_EVENTS)]
    bat_counts = bat.groupby("batter").size()
    made = {}
    for (pid, side), positions in field_agg.items():
        player = _get_or_create_player(session, pid, bios, latest_season, season)
        ga = GameAppearance(gaid=0, gid=game.gid, playerid=pid, home_or_away=side,
                            player_age_at_season_start=_age_at_season_start(player, opening),
                            num_pas_batted=0, num_pas_pitched=positions.get(1, 0))
        session.add(ga); session.flush()
        for pos, outs in positions.items():
            session.add(GameAppearancePosition(gaid=ga.gaid, position=pos, innings=outs / 3.0))
        made[pid] = ga
    for pid, n in bat_counts.items():
        pid = int(pid)
        side = "home" if gdf[gdf["batter"] == pid]["inning_topbot"].iloc[0] == "Bottom" else "away"
        if pid in made:
            made[pid].num_pas_batted = int(n)
        else:
            player = _get_or_create_player(session, pid, bios, latest_season, season)
            ga = GameAppearance(gaid=0, gid=game.gid, playerid=pid, home_or_away=side,
                                player_age_at_season_start=_age_at_season_start(player, opening),
                                num_pas_batted=int(n), num_pas_pitched=0)
            session.add(ga); session.flush()
            made[pid] = ga


def load_season(session: Session, season: int, cache: bool = True) -> None:
    """Pull one season from pybaseball and write it into the database.

    Statcast anchors games (gid = game_pk); Retrosheet game logs supply the per-game
    manager and park, matched by date + home team. Idempotent: a game already present
    is skipped. Commits once at the end.
    """
    _check_season(season)
    df = _pull_statcast(season, cache)
    gl = _pull_game_logs(season)
    bios = _join_bios(season)
    opening = pd.to_datetime(df["game_date"]).min().to_pydatetime()
    latest_season = session.scalars(select(Game.season_year)).max() or season
    stadiums = {s.name: s.sid for s in session.scalars(select(Stadium)).all()}
    for gid, gdf in df.groupby("game_pk"):
        row = gdf.iloc[0]
        # Home team's game number within the season; cap at the schema's 0-161 range.
        idx = int(row.get("home_game_number", 0)) or 0
        if idx >= 162:
            continue  # game 163 (e.g. a tiebreaker) can't be stored
        game = _build_game(session, row, gl, stadiums, season, idx)
        if game is None:
            continue
        _build_pas(session, game, gdf, bios, latest_season, season)
        _build_appearances(session, game, gdf, bios, latest_season, season, opening)
    session.commit()
