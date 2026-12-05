"""A keyed pseudorandom function, vectorised over the vocabulary, in plain int64 torch.

Both watermarks need, at every step, one uniform number per vocabulary entry that
depends only on (secret key, preceding tokens, candidate token). Generation and detection
must reproduce those numbers exactly. The detector has only the text and the key.

The hash is SplitMix64's finaliser (Steele et al. 2014). Its multiplications wrap
modulo 2⁶⁴ in int64, which torch does on CPU and CUDA alike. The right shifts are made
logical by masking. Results are bit-identical across devices, which a test checks
against a pure-Python reference.
"""

from __future__ import annotations

import torch

_M1 = 0xBF58476D1CE4E5B9 - (1 << 64)
_M2 = 0x94D049BB133111EB - (1 << 64)
_GOLDEN = 0x9E3779B97F4A7C15 - (1 << 64)


def _srl(x, s):
    return (x >> s) & ((1 << (64 - s)) - 1)


def mix(x: torch.Tensor) -> torch.Tensor:
    x = x.to(torch.int64)
    x = (x ^ _srl(x, 30)) * _M1
    x = (x ^ _srl(x, 27)) * _M2
    return x ^ _srl(x, 31)


def context_seed(key: int, ctx: torch.Tensor) -> torch.Tensor:
    """One seed per row from the key and the last h tokens, ctx of shape (B, h)."""
    s = torch.full(ctx.shape[:1], key & ((1 << 63) - 1), dtype=torch.int64, device=ctx.device)
    for j in range(ctx.shape[1]):
        s = mix(s ^ mix(ctx[:, j].to(torch.int64) + _GOLDEN))
    return s


def uniforms(seed: torch.Tensor, V: int) -> torch.Tensor:
    """(B, V) float64 uniforms in (0, 1), one per (seed, token)."""
    v = torch.arange(V, device=seed.device, dtype=torch.int64)
    h = mix(seed[:, None] + (v[None, :] + 1) * _GOLDEN)
    return (_srl(h, 11).double() + 0.5) / float(1 << 53)


def uniforms_at(seed: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
    """The same uniforms, only at the given token per row (for detection)."""
    h = mix(seed + (tokens.to(torch.int64) + 1) * _GOLDEN)
    return (_srl(h, 11).double() + 0.5) / float(1 << 53)


def mix_reference(x: int) -> int:
    """Pure-Python SplitMix64 finaliser on unsigned 64-bit ints, for testing."""
    m = (1 << 64) - 1
    x &= m
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & m
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & m
    return x ^ (x >> 31)
