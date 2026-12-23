"""Training loss of LeWM: latent prediction + SIGReg."""
import torch
from torch.nn.functional import mse_loss


def sigreg(z, n_dirs=1024):
    """SIGReg: how far a batch of latents is from a standard Gaussian (0 = Gaussian).

    z : (B, D). The latents are projected on n_dirs random unit directions. For each direction, the Epps-Pulley
    statistic compares the 1D projections to a standard Gaussian, on 17 frequencies between 0 and 3.
    Returns the mean over the directions, a scalar.
    """
    t = torch.linspace(0, 3, 17, device=z.device)
    target = torch.exp(-t**2 / 2)

    # Trapezoid weights of the integral over t, times the Gaussian window.
    w = torch.full((17,), 2 * 3 / 16, device=z.device)
    w[[0, -1]] = 3 / 16
    w = w * target

    dirs = torch.randn(z.shape[1], n_dirs, device=z.device)
    dirs = dirs / dirs.norm(dim=0)
    x = (z @ dirs).unsqueeze(-1) * t
    err = (x.cos().mean(0) - target)**2 + x.sin().mean(0)**2
    return ((err @ w) * len(z)).mean()


def lewm_loss(z, z_pred, lam, n_dirs=1024):
    """LeWM loss on a batch of windows.

    z      : (B, T + 1, D) latents of the T + 1 frames of each window.
    z_pred : (B, T, D) predictions, where z_pred[:, t] predicts z[:, t + 1].
    Returns (loss, pred_loss, reg) with loss = pred_loss + lam * reg.
    SIGReg is applied position by position, so that each call sees B independent latents.
    """
    pred_loss = mse_loss(z_pred, z[:, 1:])
    reg = sum(sigreg(z[:, t], n_dirs) for t in range(z.shape[1])) / z.shape[1]
    return pred_loss + lam * reg, pred_loss, reg
