"""Tiny deterministic 'language models' so the algorithm can be tested without a GPU."""
from __future__ import annotations

import hashlib
from typing import Sequence

import numpy as np


def _softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max())
    return e / e.sum()


def _context_logits(context: Sequence[int], vocab: int, salt: str) -> np.ndarray:
    """Stable pseudo-random logits that depend on the last 2 context tokens."""
    key = f"{salt}:{tuple(context[-2:])}".encode()
    seed = int.from_bytes(hashlib.sha256(key).digest()[:8], "little")
    return np.random.default_rng(seed).normal(0.0, 1.5, vocab)


class StubTarget:
    def __init__(self, vocab: int = 6):
        self.vocab = vocab

    def next_probs(self, context: Sequence[int]) -> np.ndarray:
        return _softmax(_context_logits(context, self.vocab, "target"))

    def verify_probs(self, context: Sequence[int], drafts: Sequence[int]) -> np.ndarray:
        ctx = list(context)
        rows = [self.next_probs(ctx)]
        for d in drafts:
            ctx.append(d)
            rows.append(self.next_probs(ctx))
        return np.stack(rows)


class StubDraft:
    """Target logits plus noise. `noise` controls how well the draft imitates the target."""

    def __init__(self, vocab: int = 6, noise: float = 0.8):
        self.vocab, self.noise = vocab, noise

    def next_probs(self, context: Sequence[int]) -> np.ndarray:
        base = _context_logits(context, self.vocab, "target")
        wobble = _context_logits(context, self.vocab, "draft")
        return _softmax(base + self.noise * wobble)
