"""
Exact results for unlinked copies of a transposable element (those in the pool, with nothing
on the focal chromosome), shared by the scripts here. Each copy a parent has is passed on to
a gamete with probability 1/2; if it is, it is excised with probability ``v`` and makes a new
copy with probability ``u`` (independently), and each of the two then survives (isn't mutated)
with probability ``s`` (e.g. ``exp(-mu L)``, or ``1 - silencing_rate``: a copy in the pool that
dies is dropped). So a parent's copy gives a gamete 0, 1 or 2 copies, and
as copies are inherited independently, the distribution of copy number in a gamete depends
only on the parent's copy number.

Usage: python evaluation/theory/te_theory.py -u 0.1 -v 0.02 -b 0.008   (prints the equilibrium)
"""

import argparse
import math

import numpy as np


def copy_distribution(u, v, survival=1):
    """
    The probabilities that one of a parent's copies gives a gamete 0, 1 or 2 copies
    """
    original = (1 - v) * survival  # the copy itself, if passed on
    new = u * survival  # a new copy made from it, if passed on
    two = 0.5 * original * new
    one = 0.5 * (original * (1 - new) + new * (1 - original))
    return np.array([1 - one - two, one, two])


def ratio_recursion(u, v, survival, ratio, gens):
    """
    The variance over the mean of copy number (per genome, or per diploid: the same) after
    each of ``gens`` generations with no selection, from the ratio ``ratio`` at the start:
    ``r' = Var(c) / E(c) + E(c) r``, where ``c`` is the number of copies one of a parent's
    copies gives a gamete. Returns a list of ``gens + 1`` ratios, the first being ``ratio``
    """
    q = copy_distribution(u, v, survival)
    mean = q[1] + 2 * q[2]
    variance = q[1] + 4 * q[2] - mean**2
    ratios = [ratio]
    for _ in range(gens):
        ratios.append(variance / mean + mean * ratios[-1])
    return ratios


def exact_generations(u, v, a, b, *, start, survival=1, max_copies=400):
    """
    The distribution of copy number per diploid in each generation (as an array, indexed by
    copy number) in an infinite population, from founders that all have ``start`` copies, each
    copy surviving each generation with probability ``survival`` (see :func:`copy_distribution`),
    with fitness ``exp(-a n - b n^2 / 2)`` of an individual with ``n`` copies (viability
    selection of each parent): selection, then each parent's gamete, then two independent
    gametes for each child. No Poisson or weak-selection approximation is made, so the
    result is exact for this model of an infinite population, apart from leaving out copy
    numbers above ``max_copies`` (an error is raised if they become likely). An endless
    generator, starting with the founders
    """
    q = copy_distribution(u, v, survival)
    n = np.arange(max_copies + 1)
    # gametes[x] is the distribution of the copies in a gamete from a parent with x copies
    gametes = np.zeros((max_copies + 1, max_copies + 1))
    dist = np.zeros(1)
    dist[0] = 1
    for x in range(max_copies + 1):
        gametes[x, : len(dist)] = dist[: max_copies + 1]
        dist = np.convolve(dist, q)[: max_copies + 1]
    log_fitness = -a * n - b * n * n / 2
    p = np.zeros(max_copies + 1)
    p[start] = 1
    while True:
        if p[-20:].sum() > 1e-9:
            raise ValueError("Copy number reaches max_copies: increase it")
        yield p
        # The parents, in proportion to p times fitness, scaled in logs over the copy numbers
        # that occur (so that fitness can't underflow to zero for all of them)
        occupied = p > 0
        log_parents = np.full(max_copies + 1, -np.inf)
        log_parents[occupied] = np.log(p[occupied]) + log_fitness[occupied]
        parents = np.exp(log_parents - log_parents.max())
        gamete = (parents / parents.sum()) @ gametes
        p = np.convolve(gamete, gamete)[: max_copies + 1]
        p /= p.sum()


def mean_and_variance(p):
    """
    The mean and variance of a distribution of copy number
    """
    n = np.arange(len(p))
    mean = (n * p).sum()
    return mean, (n * n * p).sum() - mean**2


def exact_means(u, v, a, b, *, start, gens, survival=1, max_copies=400):
    """
    The mean copy number per diploid in each of generations 0 to ``gens`` (see
    :func:`exact_generations`)
    """
    generations = exact_generations(u, v, a, b, start=start, survival=survival, max_copies=max_copies)
    return [mean_and_variance(next(generations))[0] for _ in range(gens + 1)]


def exact_equilibrium(u, v, a, b, *, start=4, tolerance=1e-12, survival=1, max_copies=400):
    """
    The mean and variance of copy number per diploid at equilibrium (see
    :func:`exact_generations`), once the distribution stops changing
    """
    last = None
    for i, p in enumerate(exact_generations(u, v, a, b, start=start, survival=survival, max_copies=max_copies)):
        if last is not None and np.abs(p - last).sum() < tolerance:
            return mean_and_variance(p)
        if i > 100_000:
            raise ValueError("The distribution didn't settle")
        last = p


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("-u", type=float, default=0.1, help="transposition rate")
    parser.add_argument("-v", type=float, default=0.02, help="excision rate")
    parser.add_argument("-a", type=float, default=0.0)
    parser.add_argument("-b", type=float, default=0.008)
    parser.add_argument("--survival", type=float, default=1, help="the chance that a copy survives each generation")
    parser.add_argument("--max-copies", type=int, default=400, help="the largest copy number in the calculation")
    args = parser.parse_args()
    mean, variance = exact_equilibrium(
        args.u, args.v, args.a, args.b, survival=args.survival, max_copies=args.max_copies
    )
    simple = (args.u - args.v - args.a) / args.b if args.b > 0 else math.nan
    print(
        f"exact mean {mean:.3f}, variance {variance:.3f}, variance/mean {variance / mean:.3f}; "
        f"simple formula {simple:.2f}"
    )


if __name__ == "__main__":
    main()
