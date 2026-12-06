import math

import numpy as np
import pytest
import torch
from scipy import stats

from wm import KGW, Gumbel, delete, detect, substitute
from wm.prf import context_seed, mix, mix_reference, uniforms, uniforms_at


def test_mix_matches_the_reference_bit_for_bit():
    xs = [0, 1, 2, 12345, (1 << 63) - 1, (1 << 64) - 1, 0x9E3779B97F4A7C15]
    t = torch.tensor([x - (1 << 64) if x >= 1 << 63 else x for x in xs], dtype=torch.int64)
    got = [int(v) & ((1 << 64) - 1) for v in mix(t)]
    assert got == [mix_reference(x) for x in xs]


def test_uniforms_are_uniform_deterministic_and_pointwise_consistent():
    seed = context_seed(7, torch.arange(400).reshape(200, 2))
    u = uniforms(seed, 1000)
    assert torch.equal(u, uniforms(seed, 1000))
    assert stats.kstest(u.flatten().numpy(), "uniform").pvalue > 1e-3
    tok = torch.randint(0, 1000, (200,))
    assert torch.equal(uniforms_at(seed, tok), u[torch.arange(200), tok])
    assert not torch.equal(u, uniforms(context_seed(8, torch.arange(400).reshape(200, 2)), 1000))


def test_green_list_has_fraction_gamma():
    s = KGW(gamma=0.25)
    g = s.green(torch.arange(50)[:, None], 50000)
    assert abs(float(g.float().mean()) - 0.25) < 0.005
    assert torch.equal(KGW(h=0).green(torch.arange(5)[:, None], 100)[0],
                       KGW(h=0).green(torch.arange(5)[:, None], 100)[4])  # fmt: skip


@pytest.mark.parametrize("scheme", [KGW(), KGW(h=2), Gumbel()])
def test_null_statistic_is_calibrated_on_unwatermarked_text(scheme):
    rng = np.random.default_rng(0)
    ps = [detect(scheme, rng.integers(0, 5000, 200).tolist())[1] for _ in range(300)]
    assert stats.kstest(ps, "uniform").pvalue > 1e-3  # p-values uniform under H₀
    assert np.mean(np.array(ps) < 0.05) < 0.1


def _generate(scheme, steps=200, V=1000, entropy=3.0, seed=0):
    """Sample from a random 'language model' whose logits depend on the last token."""
    g = torch.Generator().manual_seed(seed)
    table = torch.randn(V, V, generator=g) * entropy
    toks = [0]
    for _ in range(steps):
        ctx = torch.tensor([toks[-2:] if len(toks) > 1 else [0, toks[-1]]])
        toks.append(int(scheme.sample(table[toks[-1]][None], ctx, gen=g)))
    return toks[1:]


@pytest.mark.parametrize("scheme", [KGW(delta=2.0), Gumbel()])
def test_watermarked_text_is_detected_and_other_keys_see_nothing(scheme):
    toks = _generate(scheme)
    z, p, n = detect(scheme, toks, prefix=[0])
    # Gumbel is deterministic given the context, so a toy model loops and dedup keeps few
    # pairs; detection is still overwhelming.
    assert p < 1e-6 and n > 30
    other = type(scheme)(key=scheme.key + 1)
    assert detect(other, toks, prefix=[0])[1] > 1e-3


def test_gumbel_sampling_is_distortion_free():
    """Over independent contexts, the token chosen is distributed exactly as p."""
    p = torch.tensor([0.5, 0.25, 0.15, 0.07, 0.03])
    logits = p.log()[None].repeat(40000, 1)
    ctx = torch.arange(40000)[:, None]
    picks = Gumbel().sample(logits, ctx)
    counts = torch.bincount(picks, minlength=5).numpy()
    assert stats.chisquare(counts, 40000 * p.numpy()).pvalue > 1e-3


def test_kgw_shifts_the_distribution_toward_green():
    """KGW is not distortion-free: with δ = 2 a uniform step makes green ≈ γe²/(γe²+1−γ)."""
    s = KGW(gamma=0.25, delta=2.0)
    ctx = torch.arange(20000)[:, None]
    logits = torch.zeros(20000, 200)
    picks = s.sample(logits, ctx, gen=torch.Generator().manual_seed(0))
    green = s.green(ctx, 200)[torch.arange(20000), picks].float().mean()
    gam_eff = s.green(ctx, 200).float().mean(1)  # realised green fraction per row
    e2 = math.exp(2.0)
    expect = float((gam_eff * e2 / (gam_eff * e2 + 1 - gam_eff)).mean())
    assert abs(float(green) - expect) < 0.01


def test_low_entropy_text_carries_little_watermark():
    """Peaked distributions leave no room to choose: KGW's z collapses."""
    s = KGW(delta=2.0)
    z_hi = detect(s, _generate(s, entropy=1.0), [0])[0]
    z_lo = detect(s, _generate(s, entropy=30.0), [0])[0]
    assert z_hi > 3 * max(z_lo, 0.5)


def test_dedup_removes_repeated_pairs_and_keeps_the_null():
    s = KGW()
    rep = [5, 6] * 100  # a loop: only two distinct (context, token) pairs
    assert detect(s, rep, dedup=True)[2] <= 2
    assert detect(s, rep, dedup=False)[2] == 199


def test_attacks_reduce_the_evidence_monotonically():
    s = KGW(delta=4.0)
    toks = _generate(s, steps=400)
    zs = [detect(s, substitute(toks, e, 1000, seed=1), [0])[0] for e in (0.0, 0.2, 0.4, 0.8)]
    assert all(a > b for a, b in zip(zs, zs[1:], strict=False))
    assert len(delete(toks, 0.25)) == 300
