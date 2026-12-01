"""astra 换牌模型的独立回归测试；从仓库根目录运行 unittest。"""
import random
import unittest
from collections import Counter
from unittest.mock import patch

from contenders.astra.assistant import swap_v2 as swap
from contenders.astra.assistant.void_v3 import score_void_candidates_v3


def hand(seed, n=13):
    deck = [i for i in range(27) for _ in range(4)]
    random.Random(seed).shuffle(deck)
    counts = Counter(deck[:n])
    return tuple(counts[i] for i in range(27))


class StrategyTests(unittest.TestCase):
    def test_wall_mass_is_not_opponent_holdings(self):
        from contenders.astra.assistant.counting import wall_backed_count, wait_mass
        row = {'remaining': 4, 'wall_expected': 0.85, 'active_opp_expected': 2.0}
        self.assertAlmostEqual(wall_backed_count(row), 0.85)
        self.assertAlmostEqual(wait_mass(row, 0, 3), 1.25)
        self.assertAlmostEqual(wait_mass(row, 3, 3), 2.81)
        self.assertEqual(wall_backed_count({'remaining': 2, 'wall_expected': 8}), 2)
        self.assertEqual(wall_backed_count({'remaining': 2, 'wall_expected': 0}), 0)
        self.assertEqual(wall_backed_count({'remaining': 2}), 2)
        self.assertEqual(wall_backed_count({'remaining': 0, 'wall_expected': 2}), 0)

    def test_probability_conservation_and_prior(self):
        for seed in range(20):
            suits = swap.split_suits(hand(seed))
            prior = swap.empirical_incoming_suit_weights(tuple(map(sum, suits)))
            for exact in (False, True):
                rows = swap._incoming_distribution(suits, exact)
                self.assertAlmostEqual(sum(r[4] for r in rows), 1)
                for si in range(3):
                    self.assertAlmostEqual(sum(r[4] for r in rows if r[0] == si), prior[si])
                for si, a, b, c, probability in rows:
                    self.assertGreater(probability, 0)
                    for rank, n in Counter((a, b, c)).items():
                        self.assertLessEqual(suits[si][rank] + n, 4)

    def test_pair_mass_and_mirrors(self):
        suits = ((0,) * 9,) * 3
        for exact in (False, True):
            rows = swap._incoming_distribution(suits, exact)
            self.assertAlmostEqual(sum(w for si, a, b, c, w in rows if len({a, b, c}) == 2), 0.10)
            base = {(si, tuple(sorted((a, b, c)))): w for si, a, b, c, w in rows}
            for (si, ranks), w in base.items():
                self.assertAlmostEqual(base[(si, tuple(sorted(8-r for r in ranks)))], w)

    def test_suit_permutation(self):
        suits = swap.split_suits(hand(52))
        permutation = (2, 0, 1)
        for exact in (False, True):
            original = {(si, a, b, c): w for si, a, b, c, w in swap._incoming_distribution(suits, exact)}
            for si, a, b, c, w in swap._incoming_distribution(tuple(suits[i] for i in permutation), exact):
                self.assertAlmostEqual(original[(permutation[si], a, b, c)], w)

    def test_actual_void_and_cache_context(self):
        for seed in range(4):
            counts = hand(seed, 14)
            suits = swap.split_suits(counts)
            for dealer in (False, True):
                for outgoing, incoming in ((0, 0), (1, 2)):
                    expected = score_void_candidates_v3(counts, is_dealer=dealer, swap_out_suit=outgoing, swap_in_suit=incoming, swap_direction=2)[0]
                    self.assertEqual(swap._predicted_void(suits, dealer, outgoing, incoming, 2), (expected['suit_idx'], expected['shanten']))
        before = swap._predicted_void.cache_info().hits
        swap._predicted_void(suits, dealer, outgoing, incoming, 2)
        self.assertGreater(swap._predicted_void.cache_info().hits, before)

    def test_post_swap_matches_actual_v3(self):
        for seed in range(4):
            for dealer in (False, True):
                counts = hand(seed, 14 if dealer else 13)
                suits = swap.split_suits(counts)
                trips = tuple(tuple(r for r, c in enumerate(suit) if c >= 3) for suit in suits)
                for outgoing, incoming, direction in ((None, None, None), (0, 0, 1), (1, 2, 2), (2, 1, 3)):
                    context = dict(swap_out_suit=outgoing, swap_in_suit=incoming, swap_direction=direction)
                    expected = score_void_candidates_v3(counts, is_dealer=dealer, **context)[0]
                    max_main = max(sum(suits[si]) for si in range(3) if si != expected['suit_idx'])
                    flush = int(max_main >= 9 and expected['void_cnt'] <= (3 if dealer else 2))
                    for exact in (False, True):
                        for initial in (((), (), ()), trips):
                            with self.subTest(seed=seed, dealer=dealer, context=context, exact=exact, initial=initial):
                                actual = swap._eval_post_swap_self_cost_v2(
                                    suits, dealer, exact_live=exact, init_trip_ranks=initial, **context,
                                )
                                self.assertEqual(actual, (
                                    expected['total_cost'], expected['shanten'],
                                    expected['void_cnt'], expected['live'], flush,
                                ))

    def test_post_swap_reuses_v3_tuple_cache(self):
        suits = swap.split_suits(hand(101, 14))
        swap._predicted_void_row.cache_clear()
        swap._predicted_void.cache_clear()
        with patch('contenders.astra.assistant.void_v3.score_void_candidates_v3', wraps=score_void_candidates_v3) as score:
            predicted = swap._predicted_void(suits, True, 1, 2, 2)
            first = swap._eval_post_swap_self_cost_v2(suits, True, swap_out_suit=1, swap_in_suit=2, swap_direction=2)
            second = swap._eval_post_swap_self_cost_v2(
                suits, True, exact_live=False, init_trip_ranks=((0,), (1,), (2,)),
                swap_out_suit=1, swap_in_suit=2, swap_direction=2,
            )
            self.assertEqual(first, second)
            self.assertEqual(first[1], predicted[1])
            self.assertEqual(score.call_count, 1)
            self.assertIsInstance(swap._predicted_void_row(suits, True, 1, 2, 2), tuple)
            self.assertGreaterEqual(swap._predicted_void_row.cache_info().hits, 3)

    def test_legal_deterministic_and_exact_finalists(self):
        for seed in (17, 25, 52):
            counts = hand(seed)
            for exact in (False, True):
                ranked = swap.score_swap_candidates_v2(counts, exact_live=exact)
                self.assertEqual(ranked, swap.score_swap_candidates_v2(counts, exact_live=exact))
                for row in ranked:
                    chosen = row['tile_indices']
                    self.assertEqual(len(chosen), 3)
                    self.assertEqual(len({i // 9 for i in chosen}), 1)
                    for i, n in Counter(chosen).items():
                        self.assertLessEqual(n, counts[i])
                if exact:
                    self.assertTrue(all(row['exact_live'] for row in ranked[:3]))
                probs = swap.swap_v2_sampling_probs(ranked)
                self.assertAlmostEqual(sum(probs), 1)


if __name__ == '__main__':
    unittest.main(verbosity=2)
