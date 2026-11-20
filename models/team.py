"""
Team-level models for game outcomes
"""

import jax.numpy as jnp

import numpyro
import numpyro.distributions as dist

def team_level_model(n_games, n_teams, n_stadia, home_teams, away_teams, stadiums, home_innings_batted, away_innings_batted, runs_home=None, runs_away=None):
	r"""
	Number of runs scored by a given team in a given game has a Negative Binomial
	distribution with mean lambda, and shared compactness parameter phi

	:param (jnp.ndarray) home_teams, indices of home teams in each game
	:param (jnp.ndarray) away_teams, indices of away teams in each game
	:param (jnp.ndarray) stadiums, indices of stadium for each game
	:param (jnp.ndarray) home_innings_batted, number of innings batted by the home team
	:param (jnp.ndarray) away_innings_batted, number of innings batted by the away team
	:param (jnp.ndarray) runs_home, optional, observed number of runs scored by the home team
	:param (jnp.ndarray) runs_away, optional, observed number of runs scored by the away team
	:return: Number of hits predicted by the model for each time.
	"""
	# Compactness parameter shared across games
	inv_phi = numpyro.sample("phi_inv", dist.HalfNormal(0.2))
	phi  = numpyro.deterministic("phi", 1/inv_phi)
	# Average runs per game
	logmu = numpyro.sample("log_mu", dist.Normal(jnp.log(4.5),0.1))
	mu = numpyro.deterministic("mu", jnp.exp(logmu))
	# home field advantage
	eta = numpyro.sample("eta", dist.Normal(0, 0.05))
	# home team offense std
	std_omega_t_home = numpyro.sample("sigma_omega_t_home", dist.HalfNormal(0.05))
	# away field offense std
	std_omega_t_away = numpyro.sample("sigma_omega_t_away", dist.HalfNormal(0.05))
	# home team defense std
	std_delta_t_home = numpyro.sample("sigma_delta_t_home", dist.HalfNormal(0.05))
	# away field defense std
	std_delta_t_away = numpyro.sample("sigma_delta_t_away", dist.HalfNormal(0.05))

	#per stadium
	with numpyro.plate("num_stadia", n_stadia):
		eta_s_z = numpyro.sample("eta_s_z", dist.Normal(0, 1))
		rho_s = numpyro.sample("rho_s", dist.Normal(0, 0.25))
	eta_s = numpyro.deterministic("eta_s", eta + 0.01 * eta_s_z)

	#per team
	with numpyro.plate("num_teams", n_teams):
		omega_t_home_centered = numpyro.sample("omega_t_home_c", dist.Normal(0.0, std_omega_t_home))
		omega_t_away_centered = numpyro.sample("omega_t_away_c", dist.Normal(0.0, std_omega_t_away))
		delta_t_home_centered = numpyro.sample("delta_t_home_c", dist.Normal(0.0, std_delta_t_home))
		delta_t_away_centered = numpyro.sample("delta_t_away_c", dist.Normal(0.0, std_delta_t_away))
	omega_t_home = numpyro.deterministic("omega_t_home", omega_t_home_centered - jnp.mean(omega_t_home_centered))
	omega_t_away = numpyro.deterministic("omega_t_away", omega_t_away_centered - jnp.mean(omega_t_away_centered))
	delta_t_home = numpyro.deterministic("delta_t_home", delta_t_home_centered - jnp.mean(delta_t_home_centered))
	delta_t_away = numpyro.deterministic("delta_t_away", delta_t_away_centered - jnp.mean(delta_t_away_centered))

	# per game
	with numpyro.plate("num_games", n_games):
		log_lambda_home = numpyro.deterministic("lg_lambda_home", logmu + eta_s[stadiums] + rho_s[stadiums] + omega_t_home[home_teams] + delta_t_away[away_teams] + jnp.log(home_innings_batted / 9.0))
		log_lambda_away = numpyro.deterministic("lg_lambda_away", logmu + rho_s[stadiums] + omega_t_away[away_teams] + delta_t_home[home_teams] + jnp.log(away_innings_batted / 9.0))
		obs_home = numpyro.sample("obs_home", dist.NegativeBinomial2(jnp.exp(log_lambda_home), phi), obs=runs_home)
		obs_away = numpyro.sample("obs_away", dist.NegativeBinomial2(jnp.exp(log_lambda_away), phi), obs=runs_away)
		return obs_home, obs_away
