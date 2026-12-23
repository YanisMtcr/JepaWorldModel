"""Train a world model from a config file.

    python scripts/train.py configs/pusht.yaml
    python scripts/train.py configs/pusht.yaml name=small data.n_train=500

Values given after the file replace those of the file. Runs on the GPU when there is one, else on the CPU.

Writes in <runs_folder>/<name>/ :
    config.yaml     copy of the config used
    train_log.csv   step, pred_loss, reg, latent_std, lr, seconds
    events.out.*    the same curves for TensorBoard
    checkpoint.pt   weights of the encoder and the predictor
"""
import argparse
import csv
import os
import sys
import time

import torch
from torch.utils.tensorboard import SummaryWriter

from jepa_wm.config import default_device, load_config, save_config, seed_everything
from jepa_wm.data import load_data
from jepa_wm.losses import lewm_loss
from jepa_wm.models import build_models, encode_seq
from jepa_wm.runs import run_dir, save_checkpoint, trained_steps


def train(cfg, encoder, predictor, data, folder):
    """Train the two networks in place on windows drawn from `data`, logging and saving in `folder`."""
    t, device = cfg.train, data.device
    use_amp = device == "cuda"  # half precision only exists on GPU

    params = list(encoder.parameters()) + list(predictor.parameters())
    optimizer = torch.optim.AdamW(params, lr=t.lr, weight_decay=t.weight_decay)
    warmup = max(t.warmup, 2 / t.steps)  # the schedule needs at least two warmup steps
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=t.lr, total_steps=t.steps, pct_start=warmup)
    scaler = torch.amp.GradScaler(device, enabled=use_amp)

    log_file = open(os.path.join(folder, "train_log.csv"), "w", newline="")
    log = csv.writer(log_file)
    columns = ["step", "pred_loss", "reg", "latent_std", "lr", "seconds"]
    log.writerow(columns)
    board = SummaryWriter(folder)
    start = time.time()

    encoder.train()
    predictor.train()
    for step in range(1, t.steps + 1):
        o, a, _ = data.get_batch(t.batch)

        # Forward pass in half precision; the loss is computed in full precision.
        with torch.autocast(device, dtype=torch.float16, enabled=use_amp):
            z = encode_seq(encoder, o)
            z_pred = predictor(z[:, :-1], a)
        z, z_pred = z.float(), z_pred.float()
        loss, pred_loss, reg = lewm_loss(z, z_pred, t.lam, t.sigreg_dirs)

        optimizer.zero_grad()
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(params, t.grad_clip)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()

        if step % t.log_every == 0 or step in (1, t.steps):
            std = z.detach().std(0).mean().item()
            row = [step, pred_loss.item(), reg.item(), std, scheduler.get_last_lr()[0], time.time() - start]
            log.writerow([f"{v:.6g}" for v in row])
            log_file.flush()
            for name, value in zip(columns[1:5], row[1:5]):
                board.add_scalar(f"train/{name}", value, step)
            print(f"step {step:6d} | pred {row[1]:.4f} | reg {row[2]:.4f} | std {std:.3f} | {row[5]:.0f} s", flush=True)

        if step % t.save_every == 0 or step == t.steps:
            save_checkpoint(folder, encoder, predictor, step)

    log_file.close()
    board.close()


def run(cfg, overwrite=False):
    """Train the run described by cfg. Returns False, without training, if the run is already trained.

    A run is trained when its checkpoint reached the last step. A run that stopped before is trained again
    from the start.
    """
    folder = run_dir(cfg)
    done = trained_steps(folder)
    if done >= cfg.train.steps and not overwrite:
        return False
    if 0 < done < cfg.train.steps:
        print(f"{folder} stopped at step {done} of {cfg.train.steps}: training it again from the start", flush=True)
    os.makedirs(folder, exist_ok=True)
    save_config(cfg, os.path.join(folder, "config.yaml"))

    device = default_device()
    seed_everything(cfg.seed)
    data, _ = load_data(cfg, device)
    encoder, predictor = build_models(cfg, data.a_dim, device)
    n_params = sum(p.numel() for m in (encoder, predictor) for p in m.parameters())
    print(f"run {cfg.name} | device {device} | {n_params / 1e6:.2f} M parameters", flush=True)

    train(cfg, encoder, predictor, data, folder)
    print("saved :", folder, flush=True)
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config", help="path of a YAML config, e.g. configs/pusht.yaml")
    parser.add_argument("overrides", nargs="*", help="values to replace, e.g. name=small data.n_train=500")
    parser.add_argument("--overwrite", action="store_true", help="train again a run that already has a checkpoint")
    args = parser.parse_args()

    cfg = load_config(args.config, args.overrides)
    if not run(cfg, args.overwrite):
        sys.exit(f"{run_dir(cfg)} already holds a trained run. Change `name`, or pass --overwrite.")


if __name__ == "__main__":
    main()
