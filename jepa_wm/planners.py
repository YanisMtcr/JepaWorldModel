"""Planners: search for a sequence of action blocks that minimises a cost.

A plan is a tensor (H, a_dim): H action blocks. A planner receives
    cost_fn   : maps K plans (K, H, a_dim) to K costs (K,)
    low, high : (a_dim,) bounds of the numbers of an action block
and returns one plan (H, a_dim).
"""
from functools import partial

import torch


def random_plan(cost_fn, low, high, horizon=5):
    """Baseline that ignores the cost: one plan drawn from N(0, 1)."""
    return torch.randn(horizon, len(low), device=low.device).clamp(low, high)


def random_shooting(cost_fn, low, high, horizon=5, n_samples=9000):
    """Draw n_samples plans from N(0, 1) and return the one with the lowest cost."""
    plans = torch.randn(n_samples, horizon, len(low), device=low.device).clamp(low, high)
    return plans[cost_fn(plans).argmin()]


def cem(cost_fn, low, high, horizon=5, n_samples=300, n_iters=30, n_elites=30):
    """Cross-entropy method.

    Keeps a Gaussian over plans (mean and std per number). At each iteration: draw n_samples plans,
    keep the n_elites with the lowest cost, refit the mean and the std on them. Returns the final mean.
    """
    mu = torch.zeros(horizon, len(low), device=low.device)
    sigma = torch.ones_like(mu)
    for _ in range(n_iters):
        plans = (mu + sigma * torch.randn(n_samples, *mu.shape, device=mu.device)).clamp(low, high)
        elites = plans[cost_fn(plans).topk(n_elites, largest=False).indices]
        mu, sigma = elites.mean(dim=0), elites.std(dim=0)
    return mu


PLANNERS = {"random": random_plan, "random_shooting": random_shooting, "cem": cem}


def make_planner(name, dataset, **settings):
    """Planner `name` with the action bounds of `dataset` and its settings fixed. Returns a function of cost_fn."""
    low, high = dataset.action_bounds()
    return partial(PLANNERS[name], low=low, high=high, **settings)
