"""Hierarchical JEPA world model: attention blocks, predictor, upper levels and the full HJEPA."""
import math

import torch
import torch.nn.functional as F
from torch import nn

from .losses import lewm_loss, sigreg
from .models import ViT , attention , encode_seq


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
    

class ConditionedBlock(nn.Module):
    """Pre-norm transformer block modulated by a condition (the action). (B, T, d), (B, T, d) -> (B, T, d).

    The condition c gives, for the attention and for the MLP, three vectors of size d:
        shift, scale : applied to the normalised input,  norm(x) * (1 + scale) + shift
        gate         : multiplies the output before it is added to the input
    The layer that produces them starts at zero, so a new block returns its input unchanged.
    """

    def __init__(self, d, heads, causal):
        super().__init__()

        self.norm1 = nn.LayerNorm(d)
        self.norm2 = nn.LayerNorm(d)

        self.attn = MultiHeadAttention(d, heads, causal)

        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

        self.modulation = nn.Sequential(nn.SiLU(), nn.Linear(d, 6 * d))

        nn.init.zeros_(self.modulation[1].weight)
        nn.init.zeros_(self.modulation[1].bias)

    def forward(self, x, c):
        shift1, scale1, gate1, shift2, scale2, gate2 = self.modulation(c).chunk(6, dim=-1)
        h = x + gate1 * self.attn(self.norm1(x) * (1 + scale1) + shift1)
        return h + gate2 * self.mlp(self.norm2(h) * (1 + scale2) + shift2)
    


class Predictor(nn.Module):
    def __init__(self, z_dim, a_dim, d=192, n_blocks=4,heads=4, max_len=3):
        super().__init__()

        self.max_len = max_len
        self.action_emb= nn.Sequential(nn.Linear(a_dim,d), nn.SiLU(), nn.Linear(d, d))
        self.inp = nn.Linear(z_dim , d)
        self.pos = nn.Embedding(max_len, d)
        self.blocks = nn.ModuleList([ConditionedBlock(d,heads,causal=True) for _ in range(n_blocks)])
        self.out = nn.Linear(d, z_dim)

    def forward(self, z, a):
        positions = torch.arange(z.shape[1], device=z.device)
        x = self.inp(z) + self.pos(positions)
        c = self.action_emb(a)
        for block in self.blocks:
            x = block(x,c)
        return self.out(x)



class UpperLevel(nn.Module):
    """One level above the first: its own state encoder, action encoder and predictor.

    z_in, a_in   : size of a latent and of an action block of the level below
    z_dim, a_dim : size of a state and of a macro-action of this level
    stride       : steps of the level below in one step of this level
    identity     : True keeps the states of the level below (no encoder), as in HWM
    """
    def __init__(self, z_in, a_in, z_dim=192, a_dim=4, stride=2, hidden=384, identity=False, **pred):
        super().__init__()
        self.stride = stride
        self.identity = identity
        if identity:
            z_dim = z_in
            self.encoder = nn.Identity()
        else:
            self.encoder = nn.Sequential(nn.LayerNorm(z_in), nn.Linear(z_in, hidden), nn.GELU(), nn.Linear(hidden, z_dim))

        self.action_encoder = nn.Sequential(nn.Linear(stride * a_in, 64), nn.GELU(), nn.Linear(64, a_dim), nn.LayerNorm(a_dim))
        self.predictor = Predictor(z_dim, a_dim, **pred)

    def encode(self, z):
        return self.encoder(z)
    
    def macro(self, a):
        groups = a.reshape(*a.shape[:-2], -1, self.stride * a.shape[-1])
        return self.action_encoder(groups)
    

class HJEPA(nn.Module):
    """LeWM (level 1) with levels - 1 upper levels on top. With levels=1 it is a LeWM."""

    def __init__(self, a_dim, levels=2, identity=False, enc_blocks=6, heads=8):
        super().__init__()
        self.encoder = ViT(img_size=64, patch=8, d=192, n_blocks=enc_blocks, z_dim=192)
        self.predictor = Predictor(192, a_dim, heads=heads)
        self.upper = nn.ModuleList([UpperLevel(192, a_dim, identity=identity, heads=heads) for _ in range(levels - 1)])

    def n_frames(self, T=4):
        """Images of a clip that gives T states at the top level."""
        n = T
        for up in self.upper:
            n = (n - 1) * up.stride + 1          
        return n

    def loss(self, o, a, lam, T=4):
        """o (B, n, 3, 64, 64), a (B, n - 1, a_dim), as given by get_clip. Returns (total, logs)."""

        z = encode_seq(self.encoder, o).float()          

        offset = torch.randint(z.shape[1] - T + 1, (1,)).item()

        z1, a1 = z[:, offset:offset + T], a[:, offset:offset + T - 1]
        total, pred, reg = lewm_loss(z1, self.predictor(z1[:, :-1], a1).float(), lam)
        logs = {"pred1": pred.item(), "reg1": reg.item()}

        for level, up in enumerate(self.upper, start=2):
            z, a = up.encode(z[:, ::up.stride]), up.macro(a)
            loss, pred, reg = lewm_loss(z, up.predictor(z[:, :-1], a).float(), 0.0 if up.identity else lam)
            total = total + loss
            logs[f"pred{level}"], logs[f"reg{level}"] = pred.item(), reg.item()

        return total, logs





        
