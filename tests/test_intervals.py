"""
Tests for giglib.intervals, the operations on sets of intervals used when tracing
ancestry, checked against the portion library
"""

import math

import numpy as np
import portion as P
import pytest

from giglib import intervals


def random_intervals(rng, num=4, length=30):
    """A list of up to ``num`` random intervals within 0-``length`` (they may overlap)"""
    result = []
    for _ in range(rng.integers(num + 1)):
        left = int(rng.integers(length))
        result.append((left, left + int(rng.integers(1, 10))))
    return result


def as_portion(interval_list):
    result = P.empty()
    for left, right in interval_list:
        result |= P.closedopen(left, right)
    return result


def as_list(portion_interval):
    return [(i.lower, i.upper) for i in portion_interval if not i.empty]


class TestNormalise:
    def test_merges_overlapping_and_touching(self):
        assert intervals.normalise([(5, 8), (0, 3), (3, 4), (7, 10), (12, 12)]) == [(0, 4), (5, 10)]

    def test_infinite(self):
        assert intervals.normalise([(5, math.inf), (0, 6)]) == [(0, math.inf)]


class TestAgainstPortion:
    @pytest.mark.parametrize("seed", range(100))
    def test_operations(self, seed):
        rng = np.random.default_rng(seed)
        a = intervals.normalise(random_intervals(rng))
        b = intervals.normalise(random_intervals(rng))
        assert a == as_list(as_portion(a))  # normalised as portion would
        assert intervals.union(a, b) == as_list(as_portion(a) | as_portion(b))
        assert intervals.intersect(a, b) == as_list(as_portion(a) & as_portion(b))
        assert intervals.subtract(a, b) == as_list(as_portion(a) - as_portion(b))
        for x in range(-1, 42):
            assert intervals.contains(a, x) == (x in as_portion(a))


class TestPieces:
    def test_example(self):
        u_sets = {"a": [(0, 10)], "b": [(5, 20)]}
        v_sets = {"x": [(0, 15)]}
        assert intervals.pieces(u_sets, v_sets) == [
            (0, 5, {"a"}, {"x"}),
            (5, 10, {"a", "b"}, {"x"}),
            (10, 15, {"b"}, {"x"}),
        ]

    def test_adjacent_pieces_with_the_same_keys_are_joined(self):
        # Two intervals of the same key that touch would be one interval; but two keys
        # that hand over to each other give separate pieces
        assert intervals.pieces({"a": [(0, 10)]}, {"x": [(0, 5)], "y": [(5, 10)]}) == [
            (0, 5, {"a"}, {"x"}),
            (5, 10, {"a"}, {"y"}),
        ]

    @pytest.mark.parametrize("seed", range(100))
    def test_against_each_position(self, seed):
        # Each position covered by both sides is in exactly one piece, with the keys that
        # cover it
        rng = np.random.default_rng(seed)
        u_sets = {key: intervals.normalise(random_intervals(rng)) for key in "ab"}
        v_sets = {key: intervals.normalise(random_intervals(rng)) for key in "xyz"}
        expected = {}
        for x in range(40):
            u_keys = {k for k, ivls in u_sets.items() if any(left <= x < right for left, right in ivls)}
            v_keys = {k for k, ivls in v_sets.items() if any(left <= x < right for left, right in ivls)}
            if u_keys and v_keys:
                expected[x] = (u_keys, v_keys)
        found = {}
        for left, right, u_keys, v_keys in intervals.pieces(u_sets, v_sets):
            for x in range(left, right):
                assert x not in found
                found[x] = (u_keys, v_keys)
        assert found == expected


class TestCoveredMoreThanOnce:
    def test_example(self):
        sets = {"a": [(0, 10), (20, 30)], "b": [(5, 25)], "c": [(28, 40)]}
        # a and b overlap at 5-10 and 20-25, and a and c at 28-30
        assert intervals.covered_more_than_once(sets) == [(5, 10), (20, 25), (28, 30)]

    def test_touching_intervals_dont_overlap(self):
        assert intervals.covered_more_than_once({"a": [(0, 5)], "b": [(5, 10)]}) == []

    def test_infinite(self):
        assert intervals.covered_more_than_once({"a": [(0, math.inf)], "b": [(3, math.inf)]}) == [(3, math.inf)]

    @pytest.mark.parametrize("seed", range(100))
    def test_against_each_position(self, seed):
        rng = np.random.default_rng(seed)
        sets = {key: intervals.normalise(random_intervals(rng)) for key in "abcd"}
        result = intervals.covered_more_than_once(sets)
        for x in range(-1, 42):
            count = sum(intervals.contains(s, x) for s in sets.values())
            assert intervals.contains(result, x) == (count > 1)
        assert result == intervals.normalise(result)


class TestOverlapping:
    def test_example(self):
        a = [(0, 5), (10, 15), (20, 25), (30, 35)]
        assert intervals.overlapping(a, 12, 22) == [(10, 15), (20, 25)]
        assert intervals.overlapping(a, 5, 10) == []  # touching isn't overlapping
        assert intervals.overlapping(a, 4, 11) == [(0, 5), (10, 15)]
        assert intervals.overlapping([], 0, 10) == []

    @pytest.mark.parametrize("seed", range(100))
    def test_against_intersect(self, seed):
        rng = np.random.default_rng(seed)
        a = intervals.normalise(random_intervals(rng, num=8))
        left = int(rng.integers(-2, 35))
        right = left + int(rng.integers(1, 15))
        result = intervals.overlapping(a, left, right)
        assert result == [(x, y) for x, y in a if x < right and y > left]


class TestAdd:
    def test_example(self):
        a = [(0, 5), (10, 15), (20, 25)]
        intervals.add(a, 15, 18)  # touching the interval before
        assert a == [(0, 5), (10, 18), (20, 25)]
        intervals.add(a, 3, 21)  # overlapping three
        assert a == [(0, 25)]
        intervals.add(a, 30, math.inf)
        assert a == [(0, 25), (30, math.inf)]
        intervals.add(a, 26, 26)  # empty
        assert a == [(0, 25), (30, math.inf)]

    @pytest.mark.parametrize("seed", range(100))
    def test_against_portion(self, seed):
        rng = np.random.default_rng(seed)
        a = intervals.normalise(random_intervals(rng, num=8))
        expected = as_portion(a)
        for left, right in random_intervals(rng):
            intervals.add(a, left, right)
            expected |= P.closedopen(left, right)
        assert a == as_list(expected)
