"""End-to-end check on a tiny fake dataset: train a few steps, reload the run, evaluate its latents.

Also checks that a run that stopped before its last step is trained again, and a finished one is not.

    python -m pytest tests/
"""
import os
import subprocess
import sys
import tempfile

import numpy as np
import torch
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from jepa_wm.config import load_config  # noqa: E402
from jepa_wm.data import subset_dir  # noqa: E402
from jepa_wm.evaluation import evaluate_latents, rollout  # noqa: E402
from jepa_wm.planners import PLANNERS, make_planner  # noqa: E402
from jepa_wm.runs import load_run, trained_steps  # noqa: E402


def fake_subset(folder, size, n_train, n_test, rng):
    out = subset_dir(folder, size, n_train, n_test)
    os.makedirs(out)
    for name, n_ep in (("train", n_train), ("test", n_test)):
        ep_len = rng.integers(40, 60, n_ep)
        n = int(ep_len.sum())
        np.savez(
            os.path.join(out, f"{name}.npz"),
            pixels=rng.integers(0, 255, (n, size, size, 3), dtype=np.uint8),
            action=rng.uniform(-1, 1, (n, 2)).astype(np.float32),
            state=rng.uniform(0, 512, (n, 7)).astype(np.float32),
            ep_len=ep_len,
        )


def test_smoke():
    cfg = load_config(os.path.join(ROOT, "configs", "pusht.yaml"))
    with tempfile.TemporaryDirectory() as tmp:
        cfg = dict(cfg, name="smoke", runs_folder=os.path.join(tmp, "runs"))
        cfg["data"] = dict(cfg["data"], folder=os.path.join(tmp, "data"), size=32, n_train=12, n_test=6,
                           frameskip=2, history=2)
        cfg["encoder"] = dict(cfg["encoder"], d=32, blocks=1, z_dim=16, proj_dim=64)
        cfg["predictor"] = dict(cfg["predictor"], d=32, blocks=1)
        cfg["train"] = dict(cfg["train"], steps=6, batch=8, log_every=2, save_every=3, sigreg_dirs=64)
        fake_subset(cfg["data"]["folder"], 32, 12, 6, np.random.default_rng(0))
        path = os.path.join(tmp, "smoke.yaml")
        yaml.safe_dump(cfg, open(path, "w"), sort_keys=False)

        env = dict(os.environ, PYTHONPATH=ROOT)
        command = [sys.executable, os.path.join(ROOT, "scripts", "train.py"), path]
        subprocess.run(command, check=True, env=env)

        folder = os.path.join(tmp, "runs", "smoke")
        assert trained_steps(folder) == 6
        assert subprocess.run(command, env=env).returncode != 0  # finished: refused without --overwrite
        checkpoint = os.path.join(folder, "checkpoint.pt")
        torch.save(dict(torch.load(checkpoint, weights_only=True), step=3), checkpoint)  # as if it had stopped early
        subprocess.run(command, check=True, env=env)
        assert trained_steps(folder) == 6

        _, encoder, predictor, train, test = load_run(os.path.join(tmp, "runs", "smoke"), "cpu")
        res = evaluate_latents(encoder, predictor, train, test, n=64, n_ref=200)
        assert set(res) == {"std", "erank", "probe", "persistence", "predictor_1", "predictor_2"}

        o, a, _ = test.get_batch(1)
        z = encoder(o[0])
        goal = z[-1]
        cost_fn = lambda plans: ((rollout(predictor, z[:2], a[0, :1], plans) - goal)**2).sum(-1)[:, -1]
        for name in PLANNERS:
            plan = make_planner(name, test, horizon=3)(cost_fn)
            assert plan.shape == (3, test.a_dim), name
    print("smoke test passed")


if __name__ == "__main__":
    test_smoke()
