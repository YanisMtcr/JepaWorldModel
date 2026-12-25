"""Encoder and predictor of the world model."""
import math

import torch
from torch import nn


def attention(q, k, v, causal=False):
    """Scaled dot-product attention.

    q, k, v : (B, T, d). With causal=True, token t only attends to tokens s <= t.
    Returns the output (B, T, d) and the attention weights (B, T, T). Each row of the weights sums to 1.
    """
    T, d = q.shape[-2], q.shape[-1]
    scores = (q @ k.transpose(-2, -1)) / math.sqrt(d)
    if causal:
        future = torch.triu(torch.ones(T, T, device=q.device), diagonal=1).bool()
        scores = scores.masked_fill(future, float("-inf"))
    weights = torch.softmax(scores, dim=-1)
    return weights @ v, weights


class SelfAttention(nn.Module):
    """Single-head self-attention. (B, T, d) -> (B, T, d).

    After each call, self.weights holds the attention weights (B, T, T), detached, for inspection.
    """

    def __init__(self, d, causal):
        super().__init__()
        self.causal = causal
        self.q = nn.Linear(d, d)
        self.k = nn.Linear(d, d)
        self.v = nn.Linear(d, d)

    def forward(self, x):
        out, weights = attention(self.q(x), self.k(x), self.v(x), self.causal)
        self.weights = weights.detach()
        return out


class MultiHeadAttention(nn.Module):
    """Multi-head self-attention. (B, T, d) -> (B, T, d).

    The vector of each token is cut into `heads` slices of size d / heads; each slice runs its own attention.
    After each call, self.weights holds the attention weights (B, heads, T, T), detached, for inspection.
    """

    def __init__(self, d, heads, causal):
        super().__init__()
        assert d % heads == 0, "d must be a multiple of heads"
        self.heads = heads
        self.causal = causal
        self.q = nn.Linear(d, d)
        self.k = nn.Linear(d, d)
        self.v = nn.Linear(d, d)
        self.out = nn.Linear(d, d)

    def split(self, x):
        """(B, T, d) -> (B, heads, T, d / heads)."""
        B, T, d = x.shape
        return x.reshape(B, T, self.heads, d // self.heads).transpose(1, 2)

    def forward(self, x):
        B, T, d = x.shape
        out, weights = attention(self.split(self.q(x)), self.split(self.k(x)), self.split(self.v(x)), self.causal)
        self.weights = weights.detach()
        return self.out(out.transpose(1, 2).reshape(B, T, d))


class Block(nn.Module):
    """Pre-norm transformer block: attention then MLP, each added to its input. (B, T, d) -> (B, T, d)."""

    def __init__(self, d, causal):
        super().__init__()
        self.norm1 = nn.LayerNorm(d)
        self.norm2 = nn.LayerNorm(d)
        self.attn = SelfAttention(d, causal)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x):
        h = x + self.attn(self.norm1(x))
        return h + self.mlp(self.norm2(h))


class ViT(nn.Module):
    """Vision transformer encoder. Image (N, 3, img_size, img_size) -> latent (N, z_dim).

    The image is cut into (img_size / patch)^2 square patches. A CLS token is added in first position.
    After the blocks, the CLS token is normalised and sent through the projector to give the latent.
    """

    def __init__(self, img_size=64, patch=8, d=192, n_blocks=6, z_dim=192, proj_dim=2048):
        super().__init__()
        if img_size % patch:
            raise ValueError(f"img_size ({img_size}) must be a multiple of patch ({patch})")
        n_patches = (img_size // patch) ** 2
        self.conv = nn.Conv2d(3, d, kernel_size=patch, stride=patch)
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        self.pos = nn.Parameter(0.02 * torch.randn(1, n_patches + 1, d))
        self.blocks = nn.ModuleList([Block(d, causal=False) for _ in range(n_blocks)])
        self.norm = nn.LayerNorm(d)
        self.projector = nn.Sequential(
            nn.Linear(d, proj_dim), nn.BatchNorm1d(proj_dim), nn.GELU(), nn.Linear(proj_dim, z_dim)
        )

    def forward(self, x):
        x = self.conv(x).flatten(2).transpose(1, 2)
        x = torch.cat([self.cls.expand(len(x), -1, -1), x], dim=1) + self.pos
        for block in self.blocks:
            x = block(x)
        return self.projector(self.norm(x[:, 0]))


class TransformerPredictor(nn.Module):
    """Causal transformer predictor.

    z : (B, T, z_dim) latents, a : (B, T, a_dim) actions, with T <= max_len.
    Returns (B, T, z_dim): output[:, t] predicts the latent after z[:, t], using z[:, :t+1] and a[:, :t+1] only.
    """

    def __init__(self, z_dim, a_dim, d=192, n_blocks=4, max_len=3):
        super().__init__()
        self.max_len = max_len
        self.inp = nn.Linear(z_dim + a_dim, d)
        self.pos = nn.Embedding(max_len, d)
        self.blocks = nn.ModuleList([Block(d, causal=True) for _ in range(n_blocks)])
        self.out = nn.Linear(d, z_dim)

    def forward(self, z, a):
        positions = torch.arange(z.shape[1], device=z.device)
        x = self.inp(torch.cat([z, a], dim=-1)) + self.pos(positions)
        for block in self.blocks:
            x = block(x)
        return self.out(x)


def encode_seq(encoder, o):
    """Encode a batch of image sequences. o : (B, T, C, H, W) -> latents (B, T, z_dim)."""
    B, T = o.shape[:2]
    return encoder(o.flatten(0, 1)).view(B, T, -1)


def build_models(cfg, a_dim, device):
    """Create the encoder and the predictor described by a config. Returns (encoder, predictor) on `device`."""
    encoder = ViT(
        img_size=cfg.data.size,
        patch=cfg.encoder.patch,
        d=cfg.encoder.d,
        n_blocks=cfg.encoder.blocks,
        z_dim=cfg.encoder.z_dim,
        proj_dim=cfg.encoder.proj_dim,
    )
    predictor = TransformerPredictor(
        z_dim=cfg.encoder.z_dim,
        a_dim=a_dim,
        d=cfg.predictor.d,
        n_blocks=cfg.predictor.blocks,
        max_len=cfg.data.history,
    )
    return encoder.to(device), predictor.to(device)
