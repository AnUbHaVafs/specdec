"""The key guarantee: speculative decoding must sample from EXACTLY the target distribution."""
import unittest
from collections import Counter

import numpy as np

from specdec.core import generate, speculative_step
from specdec.stubs import StubDraft, StubTarget

V = 6
N = 40_000


def total_variation(a: np.ndarray, b: np.ndarray) -> float:
    return 0.5 * float(np.abs(a - b).sum())


class TestDistributionPreserved(unittest.TestCase):
    def _first_token_dist(self, noise: float, k: int) -> np.ndarray:
        draft, target = StubDraft(V, noise), StubTarget(V)
        rng = np.random.default_rng(123)
        counts = Counter()
        for _ in range(N):
            out, _ = speculative_step(draft, target, [1, 2], k, rng)
            counts[out[0]] += 1
        return np.array([counts[i] for i in range(V)]) / N

    def test_first_token_matches_target_across_k_and_draft_quality(self):
        target = StubTarget(V)
        expected = target.next_probs([1, 2])
        for noise in (0.0, 0.8, 3.0):          # perfect, decent, terrible draft
            for k in (1, 3, 5):
                got = self._first_token_dist(noise, k)
                self.assertLess(total_variation(got, expected), 0.02, f"noise={noise}, k={k}")

    def test_two_token_joint_matches_target(self):
        """Checks tokens 1 AND 2 jointly, which catches errors in the residual/bonus logic."""
        draft, target = StubDraft(V, 1.5), StubTarget(V)
        rng = np.random.default_rng(7)
        counts = Counter()
        for _ in range(N):
            toks = []
            ctx = [3]
            while len(toks) < 2:
                out, _ = speculative_step(draft, target, ctx + toks, 3, rng)
                toks.extend(out)
            counts[(toks[0], toks[1])] += 1
        expected = np.zeros((V, V))
        p0 = target.next_probs([3])
        for a in range(V):
            p1 = target.next_probs([3, a])
            for b in range(V):
                expected[a, b] = p0[a] * p1[b]
        got = np.array([[counts[(a, b)] for b in range(V)] for a in range(V)]) / N
        self.assertLess(total_variation(got.ravel(), expected.ravel()), 0.03)


class TestBehaviour(unittest.TestCase):
    def test_k0_is_plain_autoregressive(self):
        res = generate(StubDraft(V), StubTarget(V), [0], max_new_tokens=20, k=0, seed=1)
        self.assertEqual(len(res.tokens), 20)
        self.assertTrue(all(r.tokens_emitted == 1 for r in res.rounds))

    def test_perfect_draft_accepts_everything(self):
        res = generate(StubDraft(V, noise=0.0), StubTarget(V), [0], max_new_tokens=40, k=4, seed=2)
        self.assertEqual(res.acceptance_rate, 1.0)
        self.assertEqual(res.tokens_per_round, 5.0)   # k accepted + 1 bonus

    def test_worse_draft_lowers_acceptance(self):
        good = generate(StubDraft(V, 0.3), StubTarget(V), [0], 400, k=4, seed=3).acceptance_rate
        bad = generate(StubDraft(V, 4.0), StubTarget(V), [0], 400, k=4, seed=3).acceptance_rate
        self.assertGreater(good, bad)

    def test_length_is_respected(self):
        for n in (1, 7, 33):
            res = generate(StubDraft(V), StubTarget(V), [0], max_new_tokens=n, k=4, seed=4)
            self.assertEqual(len(res.tokens), n)


if __name__ == "__main__":
    unittest.main()
