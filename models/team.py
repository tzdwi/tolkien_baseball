"""
Team-level models for game outcomes
"""

import jax.numpy as jnp
import jax.random as random
from jax.scipy.special import logsumexp

import numpyro
import numpyro.distributions as dist
from numpyro.infer import HMC, MCMC, NUTS, SA, Predictive, log_likelihood

def team_level_model(home_teams, away_teams, stadiums, home_innings_batted, away_innings_batted, runs_home=None, runs_away=None):
    r"""
    Number of runs scored by a given team in a given game has a Negative Binomial
    distribution with mean lambda, and shared compactness parameter phi

    :param (jnp.ndarray) home_teams, indices of home teams in each game
    :param (jnp.ndarray) away_teams, indices of away teams in each game
    :param (jnp.ndarray) stadiums
    :param (jnp.ndarray) home_innings_batted
    :param (jnp.ndarray) away_innings_batted
    :param (jnp.ndarray) runs_home
    :param (jnp.ndarray) runs_away
    :return: Number of hits predicted by the model for each time.
    """
    num_games = games.shape[0]
    # Compactness parameter shared across games
    inv_phi = numpyro.sample("phi_inv", dist.HalfNormal(0.2))
    phi  = numpyro.deterministic("phi", 1/inv_phi)
    # Average runs per game
    logmu = numpyro.sample("log_mu", dist.Normal(jnp.log(4.5),0.1))
    mu = numpyro.deterministic("mu", jnp.exp(logmu))
    # home field advantage
    eta = numpyro.sample("eta", dist.Normal(0, 0.05))
    # home team offense
    mu_omega_t_home = numpyro.sample("mu_omega_t_home", dist.Normal(0, 0.1))
    std_omega_t_home = numpyro.sample("sigma_omega_t_home", dist.HalfNormal(0, 0.1))
    # away field offense
    mu_omega_t_away = numpyro.sample("mu_omega_t_away", dist.Normal(0, 0.1))
    std_omega_t_away = numpyro.sample("sigma_omega_t_away", dist.HalfNormal(0, 0.1))
    # home team defense
    mu_delta_t_home = numpyro.sample("mu_delta_t_home", dist.Normal(0, 0.1))
    std_delta_t_home = numpyro.sample("sigma_delta_t_home", dist.HalfNormal(0, 0.1))
    # away field defense
    mu_delta_t_away = numpyro.sample("mu_delta_t_away", dist.Normal(0, 0.1))
    std_delta_t_away = numpyro.sample("sigma_delta_t_away", dist.HalfNormal(0, 0.1))

    #per stadium
    n_stadia = len(jnp.unique(stadiums))
    with numpyro.plate("num_stadia", n_stadia):
        eta_s = numpyro.sample("eta_s", dist.Normal(eta, 0.01))
        rho_s = numpyro.sample("rho_s", dist.Normal(0, 0.25))

    #per home team
    n_home_team = len(jnp.unique(home_teams))
    with numpyro.plate("num_home", n_home_team):
        omega_t_home = numpyro.sample("omega_t_home", dist.Normal(mu_omega_t_home, std_omega_t_home))
        delta_t_home = numpyro.sample("delta_t_home", dist.Normal(mu_delta_t_home, std_delta_t_home))

    #per away team
    n_away_team = len(jnp.unique(away_teams))
    with numpyro.plate("num_away", n_away_team):
        omega_t_away = numpyro.sample("omega_t_away", dist.Normal(mu_omega_t_away, std_omega_t_away))
        delta_t_away = numpyro.sample("delta_t_away", dist.Normal(mu_delta_t_away, std_delta_t_away))

    # per game
    n_games = len(home_teams)
    with numpyro.plate("num_games", n_games):
        log_lambda_home = numpyro.deterministic("lg_lambda_home", logmu + eta_s + rho_s + omega_t_home + delta_t_away + home_innings_batted / 9.0)
        log_lambda_away = numpyro.deterministic("lg_lambda_away", logmu + rho_s + omega_t_away + delta_t_home + away_innings_batted / 9.0)
        obs_home = numpyro.sample("obs_home", dist.NegativeBinomial2(jnp.exp(log_lambda_home), compactness=phi), obs=runs_home)
        obs_away = numpyro.sample("obs_away", dist.NegativeBinomial2(jnp.exp(log_lambda_away), compactness=phi), obs=runs_away)
        return obs_home, obs_away