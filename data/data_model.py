from typing import Optional

from sqlalchemy import ForeignKey, Enum, event, inspect
from sqlalchemy.orm import DeclarativeBase, Mapped, validates, mapped_column, relationship
from sqlalchemy.schema import UniqueConstraint
from sqlalchemy.types import DateTime
from sqlalchemy.ext.associationproxy import association_proxy
from sqlalchemy.ext.hybrid import hybrid_property

import datetime
import numpy as np


def check_game_index(value, required):
	if value is None:
		if required:
			raise ValueError("Only use game indices between 0 and 161, no postseason")
		return None
	if not 0 <= value < 162:
		raise ValueError("Only use game indices between 0 and 161, no postseason")
	return value


def _manager_for_team(stint, team_name, side):
	if not stint.was_manager:
		raise ValueError(f"{side} manager must be a manager stint")
	if team_name is None:
		raise ValueError(f"Set the {side} team before the {side} manager")
	if stint.team_name != team_name:
		raise ValueError(f"{side} manager team must match the {side} team")
	return stint


def enum_col(name, *values):
	# Stored as a string with a CHECK-like validation; works the same on SQLite and MySQL
	return mapped_column(Enum(*values, name=name, native_enum=False, validate_strings=True))


class Base(DeclarativeBase):
	type_annotation_map = {
			datetime : DateTime,
			datetime.datetime : DateTime,
			np.datetime64 : DateTime
	}

class Player(Base):
	__tablename__ = "players"
	playerid : Mapped[int] = mapped_column(primary_key=True) # MLBAM ID
	player_name : Mapped[str] # can change, but the id is the thing we can tie back to an online DB
	bat_hand : Mapped[str] = enum_col("bat_hand", "L", "R", "S")
	throw_hand : Mapped[str] = enum_col("throw_hand", "L", "R", "S") #hey, switch pitchers do exist
	birthdate : Mapped[datetime.datetime]

class Stadium(Base):
	__tablename__ = "stadia"
	sid : Mapped[int] = mapped_column(primary_key=True)
	name : Mapped[str]
	first_game_season : Mapped[Optional[int]]
	first_game_index : Mapped[Optional[int]]
	@validates('first_game_index')
	def validate_gameindex(self, key, value):
		return check_game_index(value, required=False)
	last_game_season : Mapped[Optional[int]]
	last_game_index : Mapped[Optional[int]]
	@validates('last_game_index')
	def validate_gameindex2(self, key, value):
		return check_game_index(value, required=False)


class CoachStint(Base):
	__tablename__ = "coachstints"
	csid : Mapped[int] = mapped_column(primary_key=True)
	coach_name : Mapped[str]
	team_name : Mapped[str]
	was_manager : Mapped[bool]
	first_game_season : Mapped[int]
	first_game_index : Mapped[int]
	@validates('first_game_index')
	def validate_gameindex(self, key, value):
		return check_game_index(value, required=True)
	last_game_season : Mapped[Optional[int]]
	last_game_index : Mapped[Optional[int]]
	@validates('last_game_index')
	def validate_gameindex2(self, key, value):
		return check_game_index(value, required=False)

class GameCoach(Base):
	__tablename__ = "game_coaches"
	gid : Mapped[int] = mapped_column(ForeignKey("games.gid", ondelete="CASCADE"), primary_key=True)
	csid : Mapped[int] = mapped_column(ForeignKey("coachstints.csid"), primary_key=True)
	game : Mapped["Game"] = relationship(back_populates="coach_links")
	stint : Mapped["CoachStint"] = relationship()

	@validates("stint")
	def validate_stint(self, key, stint):
		if stint.was_manager:
			raise ValueError("Manager stints belong on home_manager or away_manager")
		game = self.game
		if game is not None and stint.team_name not in (game.home_team, game.away_team):
			raise ValueError("Coach stint team must be the home or away team")
		return stint

	@validates("game")
	def validate_game(self, key, game):
		stint = self.stint
		if stint is not None and stint.team_name not in (game.home_team, game.away_team):
			raise ValueError("Coach stint team must be the home or away team")
		return game

class Game(Base):
	__tablename__ = "games"
	gid : Mapped[int] = mapped_column(primary_key=True)
	home_game_index : Mapped[int]
	@validates('home_game_index')
	def validate_gameindex(self, key, value):
		return check_game_index(value, required=True)
	away_game_index : Mapped[int]
	@validates('away_game_index')
	def validate_gameindex2(self, key, value):
		return check_game_index(value, required=True)
	season_year : Mapped[int]
	home_team : Mapped[str]
	home_score : Mapped[int]
	home_innings_batted : Mapped[float]
	away_team : Mapped[str]
	away_score : Mapped[int]
	away_innings_batted : Mapped[float]
	sid : Mapped[int] = mapped_column(ForeignKey("stadia.sid"))
	stadium : Mapped["Stadium"] = relationship()
	home_csid : Mapped[int] = mapped_column(ForeignKey("coachstints.csid"))
	away_csid : Mapped[int] = mapped_column(ForeignKey("coachstints.csid"))
	home_manager : Mapped["CoachStint"] = relationship(foreign_keys=[home_csid])
	away_manager : Mapped["CoachStint"] = relationship(foreign_keys=[away_csid])
	@validates("home_manager")
	def validate_home_manager(self, key, stint):
		return _manager_for_team(stint, self.home_team, "home")
	@validates("away_manager")
	def validate_away_manager(self, key, stint):
		return _manager_for_team(stint, self.away_team, "away")
	coach_links : Mapped[list["GameCoach"]] = relationship(
		back_populates="game", cascade="all, delete-orphan"
	)
	# Non-manager coaches only. Roles are not stored; the stint says which team.
	coaches = association_proxy("coach_links", "stint", creator=lambda stint: GameCoach(stint=stint))
	pas : Mapped[list["PlateAppearance"]] = relationship(back_populates="game", cascade="all, delete-orphan")
	appearances : Mapped[list["GameAppearance"]] = relationship(back_populates="game", cascade="all, delete-orphan")

class PAFielder(Base):
	__tablename__ = "pa_fielders"
	paid : Mapped[int] = mapped_column(ForeignKey("pas.paid", ondelete="CASCADE"), primary_key=True)
	position : Mapped[int] = mapped_column(primary_key=True) # 1-9, and 1 is the pitcher
	playerid : Mapped[int] = mapped_column(ForeignKey("players.playerid"))
	plate_appearance : Mapped["PlateAppearance"] = relationship(back_populates="fielders")
	player : Mapped["Player"] = relationship()
	__table_args__ = (UniqueConstraint("paid", "playerid", name="_pa_fielder_player_uc"),)

	@validates("position")
	def validate_position(self, key, value):
		if not 1 <= value <= 9:
			raise ValueError("Fielders should use standard position numbers 1-9")
		return value

class PlateAppearance(Base):
	__tablename__ = "pas"
	paid : Mapped[int] = mapped_column(primary_key=True)
	gid : Mapped[int] = mapped_column(ForeignKey("games.gid", ondelete="CASCADE"))
	game : Mapped["Game"] = relationship(back_populates="pas")
	batter : Mapped[int] = mapped_column(ForeignKey("players.playerid"))
	batter_player : Mapped["Player"] = relationship(foreign_keys=[batter])
	bat_hand : Mapped[str] = enum_col("pa_bat_hand", "L", "R")
	fielders : Mapped[list["PAFielder"]] = relationship(
		back_populates="plate_appearance", cascade="all, delete-orphan"
	)
	pitch_hand : Mapped[str] = enum_col("pitch_hand", "L", "R")
	inning : Mapped[int]
	@validates('inning')
	def validate_innings(self, key, value):
		if value < 1:
			raise ValueError(f'Cant have a 0 or negative inning')
		return value
	top_or_bottom : Mapped[str] = enum_col("top_or_bottom", "top", "bottom")
	pa_number : Mapped[int]
	@validates('pa_number')
	def validate_panumber(self, key, value):
		if value < 1:
			raise ValueError(f'pa_number should track the plate appearance order within the game, starting at 1')
		return value
	runner_on_first : Mapped[bool]
	runner_on_second : Mapped[bool]
	runner_on_third : Mapped[bool]
	outs : Mapped[int]
	@validates('outs')
	def validate_outs(self, key, value):
		if not 0 <= value < 3:
			raise ValueError(f'Invalid outs {value}')
		return value
	outcome : Mapped[str] = enum_col(
		"outcome",
		"K", "BB", "IBB", "HBP",
		"1B", "2B", "3B", "HR",
		"out", "FC", "ROE", "SH", "SF",
	)
	runs_on_play : Mapped[int]
	@validates('runs_on_play')
	def validate_runsonplay(self, key, value):
		if not 0 <= value < 5:
			raise ValueError(f'Cant score more than 4 runs on a play')
		return value
	runner_on_first_after : Mapped[bool]
	runner_on_second_after : Mapped[bool]
	runner_on_third_after : Mapped[bool]
	outs_after : Mapped[int]
	@validates('outs_after')
	def validate_outsafter(self, key, value):
		if not 0 <= value < 4:
			raise ValueError(f'Invalid outs {value}')
		return value

def _require_nine_fielders(mapper, connection, target):
	state = inspect(target)
	if state.session is not None and target not in state.session.new:
		if not state.attrs.fielders.history.has_changes():
			return
	positions = {fielder.position for fielder in target.fielders}
	if positions != set(range(1, 10)):
		raise ValueError("Must be 9 fielders in a play, in positions 1-9")

event.listen(PlateAppearance, "before_insert", _require_nine_fielders)
event.listen(PlateAppearance, "before_update", _require_nine_fielders)

class GameAppearance(Base):
	__tablename__ = "game_appearances"
	gaid :  Mapped[int] = mapped_column(primary_key=True)
	gid : Mapped[int] = mapped_column(ForeignKey("games.gid", ondelete="CASCADE"))
	game : Mapped["Game"] = relationship(back_populates="appearances")
	playerid : Mapped[int] = mapped_column(ForeignKey("players.playerid"))
	player : Mapped["Player"] = relationship()
	home_or_away : Mapped[str] = enum_col("home_or_away", "home", "away")
	player_age_at_season_start : Mapped[float]
	num_pas_batted : Mapped[int]
	num_pas_pitched : Mapped[int]
	innings_by_position : Mapped[list["GameAppearancePosition"]] = relationship(
		back_populates="game_appearance", cascade="all, delete-orphan"
	)
	__table_args__ = (UniqueConstraint('gid', 'playerid', name='_game_player_uc'),)

class GameAppearancePosition(Base):
	__tablename__ = "game_appearance_positions"
	gaid : Mapped[int] = mapped_column(ForeignKey("game_appearances.gaid", ondelete="CASCADE"), primary_key=True)
	position : Mapped[int] = mapped_column(primary_key=True) # 1-9
	innings : Mapped[float] # true fractions, e.g. one out is 1/3
	game_appearance : Mapped["GameAppearance"] = relationship(back_populates="innings_by_position")

	@validates("position")
	def validate_position(self, key, value):
		if not 1 <= value <= 9:
			raise ValueError("Positions should use standard position numbers 1-9")
		return value
