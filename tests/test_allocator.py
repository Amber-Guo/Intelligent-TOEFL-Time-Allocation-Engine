"""时间分配优化器测试。"""

import numpy as np
import pytest

from toefl_ml.config import MODULE_IDS
from toefl_ml.optimize.allocator import optimal_allocation, weekly_plan

W = {"listening": 2.0, "speaking": 1.2, "reading": 2.5, "writing": 1.5}
B = {"listening": 6.0, "speaking": 9.0, "reading": 5.0, "writing": 8.0}
NO_CAP = {m: 1e6 for m in MODULE_IDS}


def test_budget_fully_used_without_caps():
    res = optimal_allocation(W, B, cap=NO_CAP, budget=100.0)
    assert res.total_hours == pytest.approx(100.0, abs=1e-6)
    assert all(v >= 0 for v in res.hours.values())


def test_marginals_equalized_at_optimum():
    res = optimal_allocation(W, B, cap=NO_CAP, budget=60.0)
    active = [m for m in MODULE_IDS if res.hours[m] > 1e-6]
    marg = [res.marginals[m] for m in active]
    assert max(marg) - min(marg) < 1e-4, f"边际收益未均衡: {marg}"


def test_caps_respected():
    caps = {m: 10.0 for m in MODULE_IDS}
    res = optimal_allocation(W, B, cap=caps, budget=100.0)
    assert all(res.hours[m] <= caps[m] + 1e-6 for m in MODULE_IDS)
    assert res.budget_unused == pytest.approx(100.0 - 40.0, abs=1e-6)


def test_zero_budget():
    res = optimal_allocation(W, B, cap=NO_CAP, budget=0.0)
    assert all(v == 0 for v in res.hours.values())
    assert res.total_gain == 0.0


def test_single_best_module_gets_everything_when_budget_small():
    res = optimal_allocation(W, B, cap=NO_CAP, budget=1.0)
    # 边际收益最高的是 reading（w/B 最大），小预算下应全部投给它
    best = max(W, key=lambda m: W[m] / B[m])
    assert res.hours[best] == pytest.approx(1.0, abs=1e-6)


def test_monotonic_gain_in_budget():
    g_small = optimal_allocation(W, B, cap=NO_CAP, budget=20.0).total_gain
    g_large = optimal_allocation(W, B, cap=NO_CAP, budget=100.0).total_gain
    assert g_large > g_small


def test_beats_equal_split():
    for budget in [10.0, 30.0, 80.0]:
        res = optimal_allocation(W, B, cap=NO_CAP, budget=budget)
        assert res.total_gain >= res.baseline_gain - 1e-9
        assert res.improvement_vs_baseline >= -1e-9


def test_weekly_plan():
    res = optimal_allocation(W, B, cap=NO_CAP, budget=80.0)
    plan = weekly_plan(res, weeks_left=4.0, max_hours_per_week=40.0)
    assert sum(plan.values()) <= 40.0 + 1e-9
    for m in MODULE_IDS:
        assert plan[m] == pytest.approx(res.hours[m] / 4.0, abs=1e-6)


def test_weekly_plan_compresses_over_budget():
    res = optimal_allocation(W, B, cap=NO_CAP, budget=200.0)
    plan = weekly_plan(res, weeks_left=4.0, max_hours_per_week=30.0)
    assert sum(plan.values()) <= 30.0 + 1e-9
    assert sum(plan.values()) > 0


def test_allocator_deterministic():
    a = optimal_allocation(W, B, cap=NO_CAP, budget=50.0)
    b = optimal_allocation(W, B, cap=NO_CAP, budget=50.0)
    assert a.to_dict() == b.to_dict()
