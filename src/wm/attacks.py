"""Edits an adversary can make without the key."""

from __future__ import annotations

import random


def substitute(tokens, eps, vocab, seed=0):
    """Replace a fraction eps of tokens with uniformly random ones.

    Each substitution can also break the next token's context, so with h = 1 one edit
    can spoil up to two scored tokens."""
    rng = random.Random(seed)
    out = list(tokens)
    for i in rng.sample(range(len(out)), int(round(eps * len(out)))):
        out[i] = rng.randrange(vocab)
    return out


def delete(tokens, eps, seed=0):
    rng = random.Random(seed)
    drop = set(rng.sample(range(len(tokens)), int(round(eps * len(tokens)))))
    return [t for i, t in enumerate(tokens) if i not in drop]
