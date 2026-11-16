"""
Team-level models for game outcomes
"""

import jax.numpy as jnp
import numpy as np

import numpyro
import numpyro.distributions as dist


def pa_model(n_pas, n_outcome_types, n_batters, n_pitchers, n_stadia, is_home, batters, batter_hands, fielders, pitcher_hands, stadiums, outcomes=None):
	r"""
	Model PA outcomes is categorical as a function of player-level latents
	TODO: update
	:param (jnp.ndarray) n_pas, number of plate appearances
	:param (jnp.ndarray) n_outcome_types, number of possible unique outcomes
	:param (jnp.ndarray) n_batters, number of unique batters
	:param (jnp.ndarray) n_pitchers, number of unique pitchers
	:param (jnp.ndarray) n_stadia, number of unique stadiums
	:param (jnp.ndarray) is_home, boolean whether a PA is the home team
	:param (jnp.ndarray) batters, indices of the batters in each PA
	:param (jnp.ndarray) batter_hands, the handedness of the batter in each PA (may change, e.g. switch hitters)
	:param (jnp.ndarray) fielders, n_pas x 9 array, with indices of fielders playing each position, 
		zero indexed but using standard order (0 -> 1, pitcher; 1->2, catcher, etc.)     
	:param (jnp.ndarray) pitcher_hands, handedness of the pitcher in each PA
	:param (jnp.ndarray) stadiums, the index of the stadium in each PA
	:return: outcome predicted by the model for each PA.
	"""
	# batter skills
	batter_scale_home = numpyro.sample("batter_scale_home", dist.HalfNormal(0.2).expand([n_outcome_types]))
	batter_corr_home = numpyro.sample("batter_corr_home", dist.LKJCholesky(n_outcome_types, concentration=2.0))
	batter_scale_away = numpyro.sample("batter_scale_away", dist.HalfNormal(0.2).expand([n_outcome_types]))
	batter_corr_away = numpyro.sample("batter_corr_away", dist.LKJCholesky(n_outcome_types, concentration=2.0))
	with numpyro.plate("batters", n_batters):
		batter_z_home = numpyro.sample("batter_z_home", dist.Normal(0, 1).expand([n_outcome_types]).to_event(1))
		batter_skill_home_c = (batter_z_home @ batter_corr_home.T) * batter_scale_home
		batter_z_away = numpyro.sample("batter_z_away", dist.Normal(0, 1).expand([n_outcome_types]).to_event(1))
		batter_skill_away_c = (batter_z_away @ batter_corr_away.T) * batter_scale_away
	# subtract off average per batter weighed by PAs
	batter_w = jnp.bincount(batters, length=n_batters).astype(jnp.float32)
	weights = batter_w / batter_w.sum()
	batter_skill_home = numpyro.deterministic("batter_offense_home", batter_skill_home_c - jnp.sum(weights[:, None]*batter_skill_home_c, axis=0))
	batter_skill_away = numpyro.deterministic("batter_offense_away", batter_skill_away_c - jnp.sum(weights[:, None]*batter_skill_away_c, axis=0))

	# pitcher skills
	pitcher_scale_home = numpyro.sample("pitcher_scale_home", dist.HalfNormal(0.2).expand([n_outcome_types]))
	pitcher_corr_home = numpyro.sample("pitcher_corr_home", dist.LKJCholesky(n_outcome_types, concentration=2.0))
	pitcher_scale_away = numpyro.sample("pitcher_scale_away", dist.HalfNormal(0.2).expand([n_outcome_types]))
	pitcher_corr_away = numpyro.sample("pitcher_corr_away", dist.LKJCholesky(n_outcome_types, concentration=2.0))
	with numpyro.plate("pitchers", n_pitchers):
		pitcher_z_home = numpyro.sample("pitcher_z_home", dist.Normal(0, 1).expand([n_outcome_types]).to_event(1))
		pitcher_skill_home_c = (pitcher_z_home @ pitcher_corr_home.T) * pitcher_scale_home
		pitcher_z_away = numpyro.sample("pitcher_z_away", dist.Normal(0, 1).expand([n_outcome_types]).to_event(1))
		pitcher_skill_away_c = (pitcher_z_away @ pitcher_corr_away.T) * pitcher_scale_away
	# subtract off average per pitcher weighed by PAs
	pitcher_w = jnp.bincount(fielders[:, 0], length=n_pitchers).astype(jnp.float32)
	weights = pitcher_w / pitcher_w.sum()
	pitcher_skill_home = numpyro.deterministic("pitcher_defense_home", pitcher_skill_home_c - jnp.sum(weights[:, None]*pitcher_skill_home_c, axis=0))
	pitcher_skill_away = numpyro.deterministic("pitcher_defense_away", pitcher_skill_away_c - jnp.sum(weights[:, None]*pitcher_skill_away_c, axis=0))
	
	# per outcome-type logits
	with numpyro.plate("outcomes", n_outcome_types):
		outcomeint = numpyro.sample("outcome_intercept", dist.Normal(0, 1.0))

	#handedness matchup
	platoon_scale = numpyro.sample("platoon_scale", dist.HalfNormal(0.2).expand([n_outcome_types]))
	platoon_corr = numpyro.sample("platoon_corr", dist.LKJCholesky(n_outcome_types, concentration=2.0))
	with numpyro.plate("platoon_types", 4):
		platoon_z_home = numpyro.sample("platoon_z_home", dist.Normal(0, 1).expand([n_outcome_types]).to_event(1))
		platoon_factor_c = (platoon_z_home @ platoon_corr.T) * platoon_scale
	platoon = jnp.stack([
    	(batter_hands == "R") & (pitcher_hands == "R"),
    	(batter_hands == "R") & (pitcher_hands == "L"),
    	(batter_hands == "L") & (pitcher_hands == "R"),
    	(batter_hands == "L") & (pitcher_hands == "L"),
	], axis=1).astype(jnp.float32)
	platoon_w = platoon.sum(0)
	platoon_w = platoon_w / platoon_w.sum()
	platoon_factor = numpyro.deterministic(
    	"platoon_factor", platoon_factor_c - jnp.sum(platoon_w[:, None] * platoon_factor_c, axis=0)
	)

	# park factors and home field advantage
	rho_scale = numpyro.sample("rho_scale", dist.HalfNormal(0.05).expand([n_outcome_types]))
	rho_corr = numpyro.sample("rho_corr", dist.LKJCholesky(n_outcome_types, concentration=2.0))
	eta_scale = numpyro.sample("eta_scale", dist.HalfNormal(0.05).expand([n_outcome_types]))
	eta_corr = numpyro.sample("eta_corr", dist.LKJCholesky(n_outcome_types, concentration=2.0))
	with numpyro.plate("stadiums", n_stadia):
		rho_z = numpyro.sample("rho_z", dist.Normal(0, 1).expand([n_outcome_types]).to_event(1))
		eta_z = numpyro.sample("eta_z", dist.Normal(0, 1).expand([n_outcome_types]).to_event(1))
	park_factor_c = (rho_z @ rho_corr.T) * rho_scale
	home_field_advantage = (eta_z @ eta_corr.T) * eta_scale
	park_factor = numpyro.deterministic("rho", park_factor_c - jnp.mean(park_factor_c, axis=0))

	home_as_int = is_home.astype(int)[:, None]
	with numpyro.plate("pas", n_pas):
		logits = (
			outcomeint +
			batter_skill_home[batters]*home_as_int + 
			batter_skill_away[batters]*(1-home_as_int) +
			pitcher_skill_home[fielders[:,0]]*(1-home_as_int) + #if it's a home at bat, then an away pitcher is pitching
			pitcher_skill_away[fielders[:,0]]*home_as_int +
			park_factor[stadiums] +
			home_field_advantage[stadiums]*home_as_int +
			platoon @ platoon_factor
		)
		logits = logits - logits[:, -1:] # drop last essentially
		obs = numpyro.sample("obs", dist.Categorical(logits=logits), obs=outcomes)
		return obs
