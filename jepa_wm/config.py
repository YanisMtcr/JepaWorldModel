"""Experiment configuration: one YAML file describes one run."""
import os
import random

import numpy as np
import torch
import yaml


class Config(dict):
    """A dictionary whose keys can also be read as attributes: cfg.train.lr is cfg["train"]["lr"]."""

    def __getattr__(self, key):
        try:
            value = self[key]
        except KeyError:
            raise AttributeError(f"missing config key: {key}") from None
        return Config(value) if isinstance(value, dict) else value


DEFAULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "defaults.yaml")

# Sections that a file or the command line replaces as a whole instead of key by key.
# The planners section lists the planners to run: naming one must not keep the default ones.
REPLACED_WHOLE = ("eval.mpc.planners",)


def load_config(path, overrides=()):
    """Read an experiment file into a Config.

    The values of the file replace those of defaults.yaml, so a file only lists what it changes.
    overrides : strings "section.key=value" that replace values in turn, e.g. ["train.steps=300"].
    A key that does not exist in defaults.yaml is an error.
    """
    with open(DEFAULTS) as f:
        cfg = yaml.safe_load(f)
    for key in REPLACED_WHOLE:
        node = cfg
        for part in key.split("."):
            if not isinstance(node, dict) or part not in node:
                raise KeyError(f"REPLACED_WHOLE names {key}, which is not in defaults.yaml")
            node = node[part]
    with open(path) as f:
        _merge(cfg, yaml.safe_load(f) or {}, where="")
    for item in overrides:
        key, _, value = item.partition("=")
        node = {}
        leaf = node
        *parents, last = key.split(".")
        for parent in parents:
            leaf[parent] = {}
            leaf = leaf[parent]
        leaf[last] = _parse(value)
        _merge(cfg, node, where="")
    return Config(cfg)


def _merge(base, new, where):
    """Copy the values of `new` into `base`, section by section. Unknown keys are refused."""
    for key, value in new.items():
        if key not in base:
            raise KeyError(f"unknown config key: {where}{key}")
        if isinstance(base[key], dict) and isinstance(value, dict) and where + key not in REPLACED_WHOLE:
            _merge(base[key], value, where + key + ".")
        else:
            base[key] = value


def _parse(text):
    """Text typed on the command line -> number, boolean, list or string."""
    value = yaml.safe_load(text)
    if isinstance(value, str):
        try:
            return float(value)  # YAML reads "3e-4" as a string
        except ValueError:
            pass
    return value


def save_config(cfg, path):
    """Write a Config to a YAML file, keeping the order of the keys."""
    with open(path, "w") as f:
        yaml.safe_dump(dict(cfg), f, sort_keys=False)


def seed_everything(seed):
    """Fix the random generators of Python, NumPy and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def default_device():
    return "cuda" if torch.cuda.is_available() else "cpu"
