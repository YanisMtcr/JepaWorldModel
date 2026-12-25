"""Evaluation tools for hierarchical world models on FourRoom: closed-loop planning, probes, effective rank."""
import numpy as np
import torch
from torch import nn

from .fourroom import GOAL_RADIUS, Worlds, render


@torch.no_grad()
def run_episodes(encoder, plan_fn, test, start, goal, horizon, budget=210, n_exec=2, seed=0, chunk=50):
    """Solve planning tasks in closed loop, all tasks at once.

    encoder : image -> level-1 latent
    plan_fn : (z0, zg, h) -> plans (E, >= 1, a_dim): level-1 action blocks for the latents z0, zg (E, D) of the current
              and goal images, with h the horizon to use at this call
    start, goal : (E,) frame indices of `test`, from make_tasks
    horizon : horizon given to plan_fn at the first call; it decreases linearly to 1 over the episode
    n_exec  : action blocks executed before planning again
    chunk   : tasks given to plan_fn at a time; lower it if the GPU runs out of memory

    Returns (success, distance): bool (E,) whether the agent came within GOAL_RADIUS of the goal position at any
    step, and float (E,) its smallest distance to the goal position, in px.
    """
    dev, fs = test.device, test.frameskip
    worlds = Worlds(len(start), seed, agent=test.agent[start].cpu().numpy(),
                    distractor=test.distractor[start].cpu().numpy(), closed=test.closed[start].cpu().numpy())
    closed = test.closed[start]
    goal_xy = test.agent[goal].cpu().numpy()
    zg = encoder(test.frames(goal)).float()
    a_mean, a_std = (s.cpu().numpy() for s in test.action_stats)
    best = np.linalg.norm(worlds.agent - goal_xy, axis=1)
    calls = budget // (n_exec * fs)
    for k in range(calls):
        h = max(1, horizon - (k * horizon) // calls)
        agent, distractor = (torch.from_numpy(p).float().to(dev) for p in (worlds.agent, worlds.distractor))
        z0 = encoder(render(agent, distractor, closed)).float()
        plans = torch.cat([plan_fn(z0[i:i + chunk], zg[i:i + chunk], h) for i in range(0, len(z0), chunk)])
        for block in plans[:, :n_exec].unbind(1):
            for u in (block.view(-1, fs, 2).cpu().numpy() * a_std + a_mean).transpose(1, 0, 2):
                worlds.step(u)
                best = np.minimum(best, np.linalg.norm(worlds.agent - goal_xy, axis=1))
    return best < GOAL_RADIUS, best


def probe_nmse(f_train, y_train, f_test, y_test, steps=3000, seed=0):
    """Fit a small MLP that reads y from frozen features f, return its normalised error on the test set.

    f : (N, D) features, y : (N, K) targets. The error is the mean squared error divided by the variance of each
    target, averaged over the K targets: 0 = y is read perfectly, 1 = no better than always answering the mean.
    """
    torch.manual_seed(seed)
    mean, std = y_train.mean(0), y_train.std(0)
    f_mean, f_std = f_train.mean(0), f_train.std(0) + 1e-6
    f_train, f_test = (f_train - f_mean) / f_std, (f_test - f_mean) / f_std
    y_train, y_test = (y_train - mean) / std, (y_test - mean) / std
    with torch.enable_grad():
        probe = nn.Sequential(nn.Linear(f_train.shape[1], 512), nn.LayerNorm(512), nn.GELU(),
                              nn.Linear(512, y_train.shape[1])).to(f_train.device)
        opt = torch.optim.AdamW(probe.parameters(), lr=1e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
        for _ in range(steps):
            i = torch.randint(len(f_train), (1024,), device=f_train.device)
            loss = ((probe(f_train[i]) - y_train[i]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
    with torch.no_grad():
        return ((probe(f_test) - y_test) ** 2).mean().item()


def effective_rank(z):
    """Effective rank of features z (N, D): exp of the entropy of the normalised covariance spectrum."""
    s = torch.linalg.svdvals((z - z.mean(0)).double()) ** 2
    p = s / s.sum()
    return torch.exp(-(p * (p + 1e-12).log()).sum()).item()
