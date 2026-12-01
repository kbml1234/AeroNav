
from math import comb, sqrt


def wilson_interval(successes, n, z=1.96):
    if n == 0:
        raise ValueError("n must be at least 1")
    p = successes / n
    z_squared = z * z
    denominator = 1 + z_squared / n
    centre = (p + z_squared / (2 * n)) / denominator
    variance_part = p * (1 - p) / n
    adjustment = z_squared / (4 * n * n)
    half = z * sqrt(variance_part + adjustment) / denominator
    low = 0.0 if successes == 0 else centre - half        # exact ends (no rounding fuzz) at 0% and 100%
    high = 1.0 if successes == n else centre + half
    return low, high


def paired_counts(a_success, b_success):
    # counts maps where only A or only B succeeded
    if len(a_success) != len(b_success):
        raise ValueError("the two lists must cover the same flights")
    only_a = 0
    only_b = 0
    for a, b in zip(a_success, b_success):
        if a and not b:
            only_a += 1
        if b and not a:
            only_b += 1
    return only_a, only_b


def paired_p_value(only_a, only_b):
    # exact McNemar test, two-sided
    n = only_a + only_b
    if n == 0:
        return 1.0
    k = min(only_a, only_b)
    total = 0
    for i in range(k + 1):
        total += comb(n, i)
    tail = total / (2 ** n)
    p_value = 2 * tail
    return min(1.0, p_value)


def seed_spread(values):
    average = sum(values) / len(values)
    lowest = min(values)
    highest = max(values)
    return average, lowest, highest
