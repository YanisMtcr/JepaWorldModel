"""Checks of the hierarchical world model and of its planners. Run with: python -m pytest tests/test_hjepa.py -q"""
import torch

from jepa_wm.hjepa import HJEPA, AdaLNBlock, MultiHeadAttention, Predictor, UpperLevel
from jepa_wm.hplan import grad_plan, rollout


def test_attention_shape_and_weights():
    attn = MultiHeadAttention(d=48, heads=4, causal=False)
    y = attn(torch.randn(2, 5, 48))
    assert y.shape == (2, 5, 48)
    assert attn.weights.shape == (2, 4, 5, 5)
    assert torch.allclose(attn.weights.sum(-1), torch.ones(2, 4, 5), atol=1e-5)


def test_attention_is_causal():
    torch.manual_seed(0)
    attn = MultiHeadAttention(d=48, heads=4, causal=True)
    x = torch.randn(2, 5, 48)
    x2 = x.clone()
    x2[:, 3:] += 1.0                                    # change the last two tokens only
    assert torch.allclose(attn(x)[:, :3], attn(x2)[:, :3], atol=1e-6)
    assert not torch.allclose(attn(x)[:, 3:], attn(x2)[:, 3:], atol=1e-6)


def test_attention_heads_differ():
    torch.manual_seed(0)
    attn = MultiHeadAttention(d=48, heads=4, causal=False)
    attn(torch.randn(1, 6, 48))
    assert not torch.allclose(attn.weights[0, 0], attn.weights[0, 1], atol=1e-4)


def test_adaln_block_starts_as_identity():
    block = AdaLNBlock(d=48, heads=4)
    x, c = torch.randn(2, 3, 48), torch.randn(2, 3, 48)
    assert torch.allclose(block(x, c), x)                # the gates are zero before training


def test_adaln_block_uses_the_condition():
    torch.manual_seed(0)
    block = AdaLNBlock(d=48, heads=4)
    for p in block.parameters():
        torch.nn.init.normal_(p, std=0.1)
    x = torch.randn(2, 3, 48)
    assert not torch.allclose(block(x, torch.randn(2, 3, 48)), block(x, torch.randn(2, 3, 48)), atol=1e-4)


def _randomise(module):
    for p in module.parameters():
        torch.nn.init.normal_(p, std=0.1)
    return module


def test_predictor():
    torch.manual_seed(0)
    pred = _randomise(Predictor(z_dim=32, a_dim=10, d=48, n_blocks=2, heads=4, max_len=3))
    z, a = torch.randn(2, 3, 32), torch.randn(2, 3, 10)
    out = pred(z, a)
    assert out.shape == (2, 3, 32)
    a2 = a.clone()
    a2[:, 2] += 1.0                                      # a later action must not change earlier outputs
    assert torch.allclose(out[:, :2], pred(z, a2)[:, :2], atol=1e-5)
    assert not torch.allclose(out[:, 2], pred(z, a2)[:, 2], atol=1e-5)
    assert pred(z[:, :1], a[:, :1]).shape == (2, 1, 32)  # works on a single state, as in planning


def test_upper_level():
    up = UpperLevel(z_in=32, a_in=10, z_dim=24, a_dim=4, stride=2, d=48, n_blocks=1, heads=4)
    assert up.encode(torch.randn(5, 4, 32)).shape == (5, 4, 24)
    assert up.encode(torch.randn(7, 32)).shape == (7, 24)
    assert up.macro(torch.randn(5, 6, 10)).shape == (5, 3, 4)
    hwm = UpperLevel(z_in=32, a_in=10, stride=2, identity=True, d=48, n_blocks=1, heads=4)
    z = torch.randn(5, 4, 32)
    assert torch.equal(hwm.encode(z), z)


def test_macro_groups_consecutive_blocks():
    torch.manual_seed(0)
    up = UpperLevel(z_in=32, a_in=10, stride=2, d=48, n_blocks=1, heads=4)
    a = torch.randn(1, 6, 10)
    a2 = a.clone()
    a2[:, 2] += 1.0                                      # block 2 belongs to macro-action 1 only
    m, m2 = up.macro(a), up.macro(a2)
    assert torch.allclose(m[:, [0, 2]], m2[:, [0, 2]], atol=1e-6) and not torch.allclose(m[:, 1], m2[:, 1], atol=1e-6)


def test_clip_length():
    assert HJEPA(a_dim=10, levels=1).n_frames(4) == 4
    assert HJEPA(a_dim=10, levels=2).n_frames(4) == 7


def test_loss_trains_the_encoder_through_level_2():
    torch.manual_seed(0)
    model = HJEPA(a_dim=10, levels=2, enc_blocks=1)
    o, a = torch.randn(4, 7, 3, 64, 64), torch.randn(4, 6, 10)
    loss, logs = model.loss(o, a, lam=0.1)
    assert loss.ndim == 0 and set(logs) == {"pred1", "reg1", "pred2", "reg2"}
    z = torch.randn(4, 4, 192, requires_grad=True)       # level-1 latents -> level-2 prediction error
    up = model.upper[0]
    Z = up.encode(z)
    ((up.predictor(Z[:, :-1], torch.randn(4, 3, 4)) - Z[:, 1:]) ** 2).mean().backward()
    assert z.grad.abs().sum() > 0                        # no stop-gradient between the levels


def test_rollout():
    torch.manual_seed(0)
    pred = _randomise(Predictor(z_dim=32, a_dim=10, d=48, n_blocks=1, heads=4))
    z0, plans = torch.randn(6, 32), torch.randn(6, 5, 10)
    out = rollout(pred, z0, plans)
    assert out.shape == (6, 5, 32)
    first = pred(z0[:, None], plans[:, :1])[:, 0]
    assert torch.allclose(out[:, 0], first, atol=1e-5)
    assert torch.allclose(out[:, 1], pred(first[:, None], plans[:, 1:2])[:, 0], atol=1e-5)


def test_grad_plan_finds_a_minimum_inside_the_bounds():
    torch.manual_seed(0)
    target = torch.tensor([0.5, -2.0, 3.0])
    cost = lambda plans: ((plans - target) ** 2).sum((-1, -2))          # (E, S, H, A) -> (E, S)
    low, high = torch.full((3,), -1.0), torch.full((3,), 1.0)
    best = grad_plan(cost, torch.randn(2, 8, 4, 3), low, high, lr=0.1, n_iters=200)
    assert best.shape == (2, 4, 3)
    assert torch.allclose(best, torch.tensor([0.5, -1.0, 1.0]).expand(2, 4, 3), atol=0.05)
