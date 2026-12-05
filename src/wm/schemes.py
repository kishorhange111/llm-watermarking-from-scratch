"""Two watermarks and their detectors.

**KGW** (Kirchenbauer et al. 2023). At each step the key and the previous h tokens split
the vocabulary into a green list (fraction γ) and a red list. δ is added to the green
logits before sampling. With no watermark, each token is green with probability γ,
independently of anything else. So for T scored tokens with G green ones,

    z = (G − γT) / √(T γ (1 − γ))   is ≈ N(0, 1) under H₀.

The watermark *changes* the distribution: low-entropy steps barely move, and
high-entropy steps shift mass toward green tokens.

**Gumbel / exponential-minimum sampling** (Aaronson 2022; Kuditipudi et al. 2023 study
its robust variant). The key and the context give uniforms r_v. The sampler emits
argmax_v r_v^(1/p_v). For independent uniforms that selects v with probability exactly
p_v: it is the Gumbel-max trick with key-derived noise. **So one sample is distributed
exactly as the model's**. The watermark is in the *correlation* between the token
chosen and its r. Detection sums s_t = −log(1 − r_{x_t}). Under H₀ each term is Exp(1),
so the sum is Gamma(T, 1); watermarked tokens have large r and push it up. The price is
determinism: the same prompt and key always give the same text.

Detection scores each (context, token) pair once. Repeated n-grams would otherwise count
as independent evidence when they are not, and the null would no longer hold (Fernandez
et al. 2023).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from scipy import stats

from .prf import context_seed, uniforms, uniforms_at


@dataclass
class KGW:
    key: int = 15485863
    gamma: float = 0.25
    delta: float = 2.0
    h: int = 1  # context width; 0 = one fixed green list (Unigram, Zhao et al. 2023)

    def _seed(self, ctx):
        return context_seed(self.key, ctx[:, -self.h :] if self.h else ctx[:, :0])

    def green(self, ctx, V):
        return uniforms(self._seed(ctx), V) < self.gamma

    def sample(self, logits, ctx, gen=None, temperature=1.0):
        bias = self.green(ctx, logits.shape[-1]).to(logits.dtype) * self.delta
        p = torch.softmax((logits / temperature + bias).float(), -1)
        return torch.multinomial(p, 1, generator=gen)[:, 0]

    def token_scores(self, ctx, tokens):
        return (uniforms_at(self._seed(ctx), tokens) < self.gamma).double()

    def test(self, green_flags):
        T = len(green_flags)
        g = float(sum(green_flags))
        z = (g - self.gamma * T) / math.sqrt(T * self.gamma * (1 - self.gamma)) if T else 0.0
        return z, float(stats.norm.sf(z))


@dataclass
class Gumbel:
    key: int = 15485863
    h: int = 1

    def _seed(self, ctx):
        return context_seed(self.key, ctx[:, -self.h :])

    def sample(self, logits, ctx, gen=None, temperature=1.0):
        logp = torch.log_softmax(logits.double() / temperature, -1)
        r = uniforms(self._seed(ctx), logits.shape[-1])
        # argmax r^(1/p) = argmax log(r) / p; p = 0 gives −inf
        return (torch.log(r) / logp.exp()).argmax(-1)

    def token_scores(self, ctx, tokens):
        return -torch.log1p(-uniforms_at(self._seed(ctx), tokens))

    def test(self, scores):
        T, s = len(scores), float(sum(scores))
        p = float(stats.gamma.sf(s, a=T)) if T else 1.0
        # report a z on the same scale as KGW: (s − T)/√T, the Gamma(T,1) standardised sum
        return ((s - T) / math.sqrt(T) if T else 0.0), p


def detect(scheme, tokens, prefix=(), dedup=True):
    """Score generated ``tokens`` (1-D) whose preceding context is ``prefix``.

    Returns (statistic, p-value, number of scored tokens)."""
    seq = torch.tensor(list(prefix) + list(tokens), dtype=torch.int64)
    h = max(scheme.h, 1)
    start = max(len(prefix), h)
    if start >= len(seq):
        return 0.0, 1.0, 0
    idx = torch.arange(start, len(seq))
    ctx = torch.stack([seq[i - h : i] for i in idx.tolist()])
    tok = seq[idx]
    keep = torch.ones(len(idx), dtype=torch.bool)
    if dedup:
        seen = set()
        for j, (c, t) in enumerate(zip(ctx.tolist(), tok.tolist(), strict=True)):
            k = (tuple(c[-scheme.h :]) if scheme.h else (), t)
            keep[j] = k not in seen
            seen.add(k)
    sc = scheme.token_scores(ctx[keep], tok[keep])
    stat, p = scheme.test(sc.tolist())
    return stat, p, int(keep.sum())
