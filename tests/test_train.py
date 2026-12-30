import numpy as np

from src.train import choose_threshold, expected_cost, trivial_costs


def test_expected_cost_counts_both_error_types():
    y = np.array([1, 1, 0, 0])
    p = np.array([0.9, 0.1, 0.8, 0.2])
    # at 0.5: rejects #1 and #3; misses bad #2 (fn=1, cost 5); rejects good #3 (fp=1, cost 1)
    assert expected_cost(y, p, 0.5) == 6


def test_choose_threshold_rejects_more_when_a_miss_is_expensive():
    y = np.array([1] * 5 + [0] * 5)
    p = np.array([0.30, 0.35, 0.40, 0.45, 0.50, 0.05, 0.10, 0.15, 0.20, 0.25])
    assert choose_threshold(y, p) <= 0.30  # catches every bad applicant


def test_trivial_costs():
    y = np.array([1, 0, 0, 0])
    assert trivial_costs(y) == {"approve_everyone": 5, "reject_everyone": 3}
