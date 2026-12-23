"""Figures read from run folders."""
import glob
import json
import os

import matplotlib.pyplot as plt
import pandas as pd

INK, INK_LIGHT, GREY, GRID = "#0b0b0b", "#52514e", "#9a9a9a", "#e6e5e0"
BLUE, ORANGE, GREEN = "#2a78d6", "#eb6834", "#1baf7a"
RUN_COLORS = (BLUE, ORANGE, GREEN)  # one colour per run, in this order; further runs are grey

STYLE = {
    "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "legend.fontsize": 8, "legend.frameon": False,
    "text.color": INK, "axes.labelcolor": INK_LIGHT, "xtick.color": INK_LIGHT, "ytick.color": INK_LIGHT,
    "axes.edgecolor": INK_LIGHT, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "axes.titlelocation": "left",
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "lines.linewidth": 1.5, "figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": "tight",
}

def _finish(fig, save):
    """Tighten the layout, write the figure to `save` if given (.pdf, .png, ...), and show it."""
    fig.tight_layout()
    if save:
        fig.savefig(save)
    plt.show()


def plot_training(runs_folder="runs", names=None, save=None):
    """Training curves of the runs of a folder: prediction loss, SIGReg and latent std against the step.

    names : run names to show; default, all the runs that have a train_log.csv.
    save  : path of a file to write the figure to.
    """
    paths = sorted(glob.glob(os.path.join(runs_folder, "*", "train_log.csv")))
    logs = {os.path.basename(os.path.dirname(p)): pd.read_csv(p) for p in paths}
    logs = {name: log for name, log in logs.items() if names is None or name in names}
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 3, figsize=(7, 2.2))
        for k, (name, log) in enumerate(logs.items()):
            color = RUN_COLORS[k] if k < len(RUN_COLORS) else GREY
            for ax, column in zip(axes, ["pred_loss", "reg", "latent_std"]):
                ax.plot(log["step"], log[column], color=color, label=name)
        for ax, title in zip(axes, ["Prediction loss", "SIGReg", "Latent std"]):
            ax.set_title(title)
            ax.set_xlabel("Training step")
        axes[0].set_yscale("log")
        if len(logs) > 1:
            axes[2].legend()
        _finish(fig, save)


def plot_latents(run, save=None):
    """State errors of one run, read from <run>/metrics.json: how well the state can be read from a latent.

    One row per source of the latent: the encoder on the true image, the predictor from the C previous images,
    and the encoder on the previous image (baseline: nothing moves). One panel per part of the state.
    """
    latents = json.load(open(os.path.join(run, "metrics.json")))["latents"]
    history = sorted((k for k in latents if k.startswith("predictor_")), reverse=True)
    rows = {"Encoder": latents["probe"]}
    rows.update({f"Predictor, history {k.split('_')[1]}": latents[k] for k in history})
    rows["Previous image"] = latents["persistence"]
    colors = [BLUE] * (len(rows) - 1) + [GREY]
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 3, figsize=(7, 0.6 + 0.3 * len(rows)), sharey=True)
        for j, (ax, title) in enumerate(zip(axes, ["Agent position (px)", "Block position (px)", "Block angle (deg)"])):
            values = [errors[j] for errors in rows.values()]
            ax.barh(list(rows), values, height=0.6, color=colors)
            for y, value in enumerate(values):
                ax.text(value + 0.02 * max(values), y, f"{value:.1f}", va="center", fontsize=8)
            ax.set_xlim(0, 1.18 * max(values))
            ax.set_title(title)
            ax.grid(axis="y", visible=False)
            ax.tick_params(axis="y", length=0)
        axes[0].invert_yaxis()
        _finish(fig, save)
