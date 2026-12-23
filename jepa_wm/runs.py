"""A run is a folder: <runs_folder>/<name>/ holds config.yaml, train_log.csv, checkpoint.pt and metrics.json."""
import os

import torch

from .config import load_config
from .data import load_data
from .models import build_models


def run_dir(cfg):
    return os.path.join(cfg.runs_folder, cfg.name)


def save_checkpoint(folder, encoder, predictor, step):
    """Write the weights of the two networks and the number of training steps done."""
    state = {"encoder": encoder.state_dict(), "predictor": predictor.state_dict(), "step": step}
    tmp = os.path.join(folder, "checkpoint.pt.tmp")
    torch.save(state, tmp)
    os.replace(tmp, os.path.join(folder, "checkpoint.pt"))  # never leaves a half-written checkpoint


def trained_steps(folder):
    """Number of training steps done by the checkpoint of a run folder. 0 if the folder has no checkpoint."""
    path = os.path.join(folder, "checkpoint.pt")
    if not os.path.exists(path):
        return 0
    return torch.load(path, map_location="cpu", weights_only=True)["step"]


def load_run(folder, device):
    """Rebuild a trained run from its folder. Returns (cfg, encoder, predictor, train, test)."""
    cfg = load_config(os.path.join(folder, "config.yaml"))
    train, test = load_data(cfg, device)
    encoder, predictor = build_models(cfg, train.a_dim, device)
    state = torch.load(os.path.join(folder, "checkpoint.pt"), map_location=device, weights_only=True)
    if state["step"] < cfg.train.steps:
        print(f"warning: {folder} stopped at step {state['step']} of {cfg.train.steps}", flush=True)
    encoder.load_state_dict(state["encoder"])
    predictor.load_state_dict(state["predictor"])
    return cfg, encoder.eval(), predictor.eval(), train, test
