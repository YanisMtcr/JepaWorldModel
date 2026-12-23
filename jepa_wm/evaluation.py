"""Evaluation of a trained world model: what its latents contain, and how well it plans."""
import math
import warnings

import numpy as np
import torch

from .models import encode_seq


@torch.no_grad()
def encode_frames(encoder, dataset, idx, batch=256):
    """Latents of the images idx (N,) of a dataset, computed by batches. Returns (N, D)."""
    return torch.cat([encoder(dataset.frames(idx[k:k + batch])) for k in range(0, len(idx), batch)]).float()


def nearest_state(Z_ref, S_ref, Z):
    """Nearest-neighbour probe: the state of the closest reference latent.

    Z_ref (M, D) latents with known states S_ref (M, 7); Z (N, D) query latents. Returns (N, 7).
    """
    return torch.cat([S_ref[torch.cdist(Z[k:k + 500], Z_ref).argmin(dim=1)] for k in range(0, len(Z), 500)])


def state_errors(S_hat, S):
    """Mean errors between estimated states S_hat and true states S, both (N, 7).

    Returns [agent, block, angle]: position errors in pixels of the 512 x 512 scene, block angle error in degrees.
    """
    angle = S_hat[:, 4] - S[:, 4]
    angle = torch.atan2(angle.sin(), angle.cos()).abs() * 180 / math.pi
    return [
        (S_hat[:, :2] - S[:, :2]).norm(dim=1).mean().item(),
        (S_hat[:, 2:4] - S[:, 2:4]).norm(dim=1).mean().item(),
        angle.mean().item(),
    ]


@torch.no_grad()
def evaluate_latents(encoder, predictor, train, test, n=4000, n_ref=50000, verbose=True):
    """Measure, on test windows, how well the state of the last image can be read from a latent.

    The state is read with the nearest-neighbour probe, against n_ref latents of training images.
    Returns a dictionary:
        std, erank   : mean std per dimension and effective rank of the test latents
        probe        : errors from the latent of the true last image (what the encoder keeps)
        persistence  : errors from the latent of the image before (baseline: nothing moves)
        predictor_C  : errors from the latent predicted from the C previous images, C = 1 .. history
    Errors are [agent px, block px, angle deg].
    """
    encoder.eval()
    predictor.eval()
    H, dev = test.history, test.device
    g = torch.Generator(device=dev).manual_seed(0)

    i_ref = torch.randint(len(train), (n_ref,), device=dev, generator=g)
    Z_ref, S_ref = encode_frames(encoder, train, i_ref), train.state[i_ref]
    Z = encode_frames(encoder, test, torch.arange(len(test), device=dev))

    sv = torch.linalg.svdvals(Z - Z.mean(0))
    p = sv**2 / (sv**2).sum()
    res = {"std": Z.std(0).mean().item(), "erank": torch.exp(-(p * torch.log(p + 1e-12)).sum()).item()}

    # The windows are encoded 64 at a time: at 224 px, all of them at once do not fit on a GPU.
    i = test.sample_starts(n, generator=g)
    a = test.action_blocks(i, H)
    z = torch.cat([encode_seq(encoder, test.windows(i[k:k + 64])[0]) for k in range(0, n, 64)]).float()
    S_last = test.state[i + test.frameskip * H]

    res["probe"] = state_errors(nearest_state(Z_ref, S_ref, z[:, H]), S_last)
    res["persistence"] = state_errors(nearest_state(Z_ref, S_ref, z[:, H - 1]), S_last)
    for C in range(1, H + 1):
        pred = predictor(z[:, H - C:H], a[:, H - C:H])[:, -1].float()
        res[f"predictor_{C}"] = state_errors(nearest_state(Z_ref, S_ref, pred), S_last)

    if verbose:
        print(f"{'latents':14s} | std {res['std']:.2f} | effective rank {res['erank']:.1f} / {Z.shape[1]}")
        for key, errors in res.items():
            if isinstance(errors, list):
                print("%-14s | agent %5.1f px | block %5.1f px | angle %5.1f deg" % (key, *errors))
    return res


@torch.no_grad()
def rollout(predictor, z_hist, a_hist, plans):
    """Imagine the future for K candidate plans.

    z_hist : (C, D) latents of the last C real images, C <= predictor.max_len
    a_hist : (C - 1, a_dim) action blocks between them
    plans  : (K, H, a_dim) candidate plans
    Returns the K imagined trajectories (K, H, D). Each step feeds the predictor with its own previous predictions.
    """
    K, H = plans.shape[:2]
    C, L = len(z_hist), predictor.max_len
    z = z_hist.expand(K, -1, -1)
    a = torch.cat([a_hist.expand(K, -1, -1), plans], dim=1)
    for h in range(H):
        nxt = predictor(z[:, -L:], a[:, :C + h][:, -L:])[:, -1:].float()
        z = torch.cat([z, nxt], dim=1)
    return z[:, C:]


def make_tasks(test, n_tasks=50, goal_offset=25, seed=0):
    """Draw n_tasks tasks in the test episodes.

    A task = (index of a start image, index of the goal image `goal_offset` simulator steps later).
    """
    rng = np.random.default_rng(seed)
    first = np.concatenate([[0], np.cumsum(test.ep_len)[:-1]])
    tasks = []
    for e in rng.choice(len(first), n_tasks, replace=False):
        t0 = int(first[e] + rng.integers(0, test.ep_len[e] - goal_offset))
        tasks.append((t0, t0 + goal_offset))
    return tasks


@torch.no_grad()
def run_mpc(encoder, predictor, planner, test, n_tasks=50, budget=50, n_exec=5, goal_offset=25,
            cost="terminal", seed=0):
    """Closed-loop planning in the Push-T simulator, on tasks taken from the test episodes.

    Loop: planner(cost_fn) returns a plan (H, a_dim); its first n_exec blocks are executed in the simulator;
    the new images are encoded; and so on until `budget` simulator steps are spent.

    cost_fn maps K plans to K costs: squared distance between the imagined latent and the latent of the goal image,
    at the last step of the plan (cost="terminal") or averaged over the plan (cost="mean").

    A task is a success if, at some step, the simulator finds the agent and the block within 20 pixels of the goal
    and the block angle within 20 degrees.
    Returns (success (n_tasks,) booleans, final block distance to the goal in pixels (n_tasks,)).
    """
    import cv2, gymnasium as gym, stable_worldmodel  # noqa: F401  (stable_worldmodel registers the environment)

    warnings.filterwarnings("ignore")
    encoder.eval()
    predictor.eval()
    torch.manual_seed(seed)
    dev, fs, L = test.device, test.frameskip, predictor.max_len
    a_mean, a_std = test.action_stats
    env = gym.make("swm/PushT-v1")
    sim = env.unwrapped

    def see():
        """Current image of the simulator -> latent (D,)."""
        image = cv2.resize(sim.render(), (test.size, test.size), interpolation=cv2.INTER_AREA)
        return encoder(torch.from_numpy(image).to(dev).movedim(-1, 0).float().div(127.5).sub(1)[None])[0].float()

    success, distance = [], []
    for start, goal in make_tasks(test, n_tasks, goal_offset, seed):
        env.reset(seed=0)
        s_goal = test.state[goal].cpu().numpy()
        sim._set_state(test.state[start].cpu().numpy())
        sim._set_goal_state(s_goal)
        z_goal = encoder(test.frames(torch.tensor([goal], device=dev)))[0].float()

        zs, blocks, queue, done = [see()], [], [], False
        for _ in range(budget // fs):
            if not queue:
                z_hist = torch.stack(zs[-L:])
                n_past = len(z_hist) - 1
                a_hist = torch.stack(blocks[-n_past:]) if n_past else torch.zeros(0, test.a_dim, device=dev)

                def cost_fn(plans):
                    d = ((rollout(predictor, z_hist, a_hist, plans) - z_goal)**2).sum(-1)
                    return d[:, -1] if cost == "terminal" else d.mean(1)

                queue = list(planner(cost_fn)[:n_exec])

            block = queue.pop(0)
            for u in (block.view(fs, 2) * a_std + a_mean).clamp(-1, 1).cpu().numpy():
                obs, _, terminated, _, _ = env.step(u)
                done = done or bool(terminated)
            blocks.append(block)
            zs.append(see())
            if done:
                break

        success.append(done)
        distance.append(float(np.linalg.norm(obs["state"][2:4] - s_goal[2:4])))
    return np.array(success), np.array(distance)
