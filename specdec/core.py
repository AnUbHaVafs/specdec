"""Speculative decoding core (Leviathan et al. 2023, modified rejection sampling).

Models only need to satisfy the small protocols below, so the same algorithm
runs against stub models (tests) and real HF models (Kaggle).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Protocol, Sequence

import numpy as np


class DraftModel(Protocol):
    def next_probs(self, context: Sequence[int]) -> np.ndarray:
        """Distribution over the vocab for the token following `context`. Shape (V,)."""


class TargetModel(Protocol):
    def verify_probs(self, context: Sequence[int], drafts: Sequence[int]) -> np.ndarray:
        """Distributions at K+1 positions in ONE forward pass.

        Row i is the target distribution for the token after context + drafts[:i].
        Shape (K+1, V).
        """


@dataclass
class RoundStats:
    k: int
    accepted: int          # drafted tokens accepted this round (0..k)
    bonus: bool            # True when all k accepted and a bonus token was sampled
    tokens_emitted: int    # accepted + 1 (resampled or bonus token)
    draft_ms: float
    verify_ms: float
    drafts: list[int] = field(default_factory=list)


@dataclass
class GenerationResult:
    tokens: list[int]
    rounds: list[RoundStats] = field(default_factory=list)

    @property
    def acceptance_rate(self) -> float:
        drafted = sum(r.k for r in self.rounds)
        return sum(r.accepted for r in self.rounds) / drafted if drafted else 0.0

    @property
    def tokens_per_round(self) -> float:
        return sum(r.tokens_emitted for r in self.rounds) / len(self.rounds) if self.rounds else 0.0


def _sample(probs: np.ndarray, rng: np.random.Generator) -> int:
    probs = np.asarray(probs, dtype=np.float64)
    return int(rng.choice(len(probs), p=probs / probs.sum()))


def speculative_step(
    draft: DraftModel,
    target: TargetModel,
    context: Sequence[int],
    k: int,
    rng: np.random.Generator,
) -> tuple[list[int], RoundStats]:
    """One draft -> verify -> accept/reject round. Emits between 1 and k+1 tokens."""
    ctx = list(context)

    # Phase 1: draft k tokens autoregressively with the small model.
    t0 = time.perf_counter()
    drafts: list[int] = []
    q_rows: list[np.ndarray] = []
    for _ in range(k):
        q = draft.next_probs(ctx + drafts)
        q_rows.append(q)
        drafts.append(_sample(q, rng))
    draft_ms = (time.perf_counter() - t0) * 1000

    # Phase 2: one batched target pass scores all k+1 positions.
    t1 = time.perf_counter()
    p = target.verify_probs(ctx, drafts)
    verify_ms = (time.perf_counter() - t1) * 1000
    if p.shape[0] != k + 1:
        raise ValueError(f"target returned {p.shape[0]} rows, expected {k + 1}")

    # Phase 3: modified rejection sampling, stopping at the first rejection.
    out: list[int] = []
    for i, x in enumerate(drafts):
        accept_prob = min(1.0, p[i][x] / q_rows[i][x]) if q_rows[i][x] > 0 else 0.0
        if rng.random() < accept_prob:
            out.append(x)
        else:
            residual = np.maximum(p[i] - q_rows[i], 0.0)
            total = residual.sum()
            # total == 0 only if p == q exactly at i, in which case rejection is impossible;
            # fall back to p for numerical safety.
            residual = residual / total if total > 0 else p[i]
            out.append(_sample(residual, rng))
            stats = RoundStats(k, i, False, len(out), draft_ms, verify_ms, drafts)
            return out, stats

    # Phase 4: all k accepted -> free bonus token from the target's last row.
    out.append(_sample(p[k], rng))
    return out, RoundStats(k, k, True, len(out), draft_ms, verify_ms, drafts)


def generate(
    draft: DraftModel,
    target: TargetModel,
    prompt: Sequence[int],
    max_new_tokens: int,
    k: int,
    seed: int = 0,
    eos_id: int | None = None,
) -> GenerationResult:
    """Speculative generation. k=0 degenerates to plain autoregressive sampling."""
    rng = np.random.default_rng(seed)
    tokens: list[int] = []
    rounds: list[RoundStats] = []
    while len(tokens) < max_new_tokens:
        new, stats = speculative_step(draft, target, list(prompt) + tokens, k, rng)
        rounds.append(stats)
        for t in new:
            tokens.append(t)
            if eos_id is not None and t == eos_id:
                return GenerationResult(tokens[:max_new_tokens], rounds)
        # (tokens may overshoot max_new_tokens by up to k; trimmed below)
    return GenerationResult(tokens[:max_new_tokens], rounds)
