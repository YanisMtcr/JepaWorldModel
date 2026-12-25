"""Training loop for hierarchical world models on FourRoom."""
import csv
import os
import time

import torch


def train_hjepa(model, data, steps, lam, folder, batch=128, lr=3e-4, upper_lr_scale=0.2, log_every=500):
    """Train `model` in place on clips drawn from `data`, logging and saving in `folder`.

    The model must provide
        model.n_frames()       number of level-1 frames in a clip
        model.loss(o, a, lam)  -> (loss, logs), with logs a dict of floats such as {"pred1": ..., "reg1": ...}
        model.upper            the modules of the levels above the first (may be empty)
    Level 1 is trained with a peak learning rate `lr` (AdamW, one-cycle schedule); the levels above with
    `lr * upper_lr_scale`.

    Writes in `folder`: train_log.csv (step, the logs, seconds) and checkpoint.pt (the weights).
    """
    os.makedirs(folder, exist_ok=True)
    device = data.device
    use_amp = device == "cuda"  # half precision only exists on GPU

    upper = list(model.upper.parameters())
    upper_ids = {id(p) for p in upper}
    lower = [p for p in model.parameters() if id(p) not in upper_ids]
    groups = [{"params": lower}] + ([{"params": upper}] if upper else [])
    optimizer = torch.optim.AdamW(groups, lr=lr, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=[lr, lr * upper_lr_scale][:len(groups)], total_steps=steps, pct_start=max(0.05, 2 / steps))
    scaler = torch.amp.GradScaler(device, enabled=use_amp)

    n_frames = model.n_frames()
    log_file, log, start = open(os.path.join(folder, "train_log.csv"), "w", newline=""), None, time.time()
    model.train()
    for step in range(1, steps + 1):
        o, a, _ = data.get_clip(batch, n_frames)
        with torch.autocast(device, dtype=torch.float16, enabled=use_amp):
            loss, logs = model.loss(o, a, lam)

        optimizer.zero_grad()
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()

        if step % log_every == 0 or step in (1, steps):
            if log is None:
                log = csv.writer(log_file)
                log.writerow(["step", *logs, "seconds"])
            log.writerow([step, *(f"{v:.6g}" for v in logs.values()), f"{time.time() - start:.0f}"])
            log_file.flush()
            terms = " | ".join(f"{k} {v:.4f}" for k, v in logs.items())
            print(f"step {step:6d} | {terms} | {time.time() - start:.0f} s", flush=True)

    log_file.close()
    torch.save(model.state_dict(), os.path.join(folder, "checkpoint.pt"))
    print("saved :", folder, flush=True)


def load_hjepa(model, folder, device):
    """Load trained weights into `model`, in eval mode with frozen parameters, ready for planning and probes."""
    model.load_state_dict(torch.load(os.path.join(folder, "checkpoint.pt"), map_location=device))
    return model.to(device).eval().requires_grad_(False)
